// Property tests of the archive tier selection rules (src/archive_tiers.h): an independent set-based reference
// model over seeded randomized views plus handcrafted boundary cases (zero sessions, duplicate ticks,
// expired/protected combinations), sibling rescan as set differences over only *.qkv names, flush_may_start at
// its exact boundary, and one bounded filesystem-backed TieredStore sequence on the store's injectable clock
// and usage hooks (index == disk, latest checkpoint only, LRU eviction, TTL boundary, free-space floor).
#include "archive_tiers.h"

#include <algorithm>
#include <dirent.h>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace qe_archive_store;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)

template <class T>
static std::set<T> sset(const std::vector<T>& v) { return std::set<T>(v.begin(), v.end()); }

// --- independent reference sets (membership, order-independent; session 0 is never grouped)
static std::set<size_t> ref_delete(const std::vector<View>& v, uint64_t s) {
    std::set<size_t> r;
    if (s == 0) return r;
    for (size_t i = 0; i < v.size(); ++i)
        if (v[i].session == s && !v[i].protect) r.insert(i);
    return r;
}
static std::set<size_t> ref_expired(const std::vector<View>& v, int64_t now) {
    std::set<size_t> r;
    for (size_t i = 0; i < v.size(); ++i)
        if (v[i].expires > 0 && v[i].expires <= now && !v[i].protect) r.insert(i);
    return r;
}
static std::set<size_t> ref_older(const std::vector<View>& v, size_t keep) {
    std::set<size_t> r;
    if (v[keep].session == 0) return r;
    for (size_t j = 0; j < v.size(); ++j)
        if (j != keep && v[j].session == v[keep].session && v[j].used < v[keep].used && !v[j].protect) r.insert(j);
    return r;
}
static bool ref_superseded(const std::vector<View>& v, size_t i) {
    if (v[i].session == 0) return false;
    for (size_t j = 0; j < v.size(); ++j)
        if (j != i && v[j].session == v[i].session && v[j].used > v[i].used && !v[j].protect) return true;
    return false;
}

// --- handcrafted boundary cases
static void test_handcrafted() {
    // zero session: never grouped, never delete-targeted, never superseded, never "older"
    {
        std::vector<View> v = {{0, 100, 5, false}, {0, 0, 5, true}, {0, 50, 5, false}};
        CHECK(delete_targets(v, 0).empty());
        CHECK(delete_targets(v, 9).empty());  // no record of session 9
        CHECK(older_in_session(v, 0).empty());
        CHECK(!superseded_in_session(v, 0));
    }
    // duplicate ticks: equal ticks are neither superseded nor older; a strictly newer protected record is ignored
    {
        std::vector<View> t = {{7, 0, 4, false}, {7, 0, 4, false}, {7, 0, 9, true}};
        CHECK(!superseded_in_session(t, 0));
        CHECK(!superseded_in_session(t, 1));
        CHECK(older_in_session(t, 0).empty());  // equal tick survives, not "older"
        std::vector<View> p = {{7, 0, 4, false}, {7, 0, 6, true}};
        CHECK(!superseded_in_session(p, 0));  // newer record is protected: ignored
        CHECK(sset(older_in_session(p, 1)) == sset(std::vector<size_t>{0}));
    }
    // expired boundary: expires == now included (<=), expires 0 never, protected excluded
    {
        std::vector<View> e = {{0, 100, 0, false}, {0, 99, 0, false}, {0, 101, 0, false}, {0, 0, 0, false},
                               {0, 100, 0, true}, {5, 100, 0, false}};
        CHECK(sset(expired_targets(e, 100)) == sset(std::vector<size_t>{0, 1, 5}));
        CHECK(sset(delete_targets(e, 5)) == sset(std::vector<size_t>{5}));
    }
    // sibling rescan as set differences: only *.qkv names (never bare "qkv"/".qkv", ".tmp", ".txt"), duplicates dedup,
    // indexed names that vanished are forgotten
    {
        std::set<std::string> known = {"a.qkv", "b.qkv", "gone.qkv", "own.qkv"};  // every name this arm ever indexed
        std::set<std::string> indexed = {"gone.qkv", "b.qkv"};  // gone.qkv: indexed, then vanished (evicted elsewhere)
        std::vector<std::string> listing = {"a.qkv", "b.qkv", "c.qkv", "cd.qkv", "c.qkv", "w.tmp", "qkv", ".qkv",
                                            "x.txt"};
        SiblingDelta d = sibling_rescan_delta(known, indexed, listing);
        CHECK(sset(std::vector<std::string>(d.add.begin(), d.add.end())) == (std::set<std::string>{"c.qkv", "cd.qkv"}));
        CHECK(sset(std::vector<std::string>(d.forget.begin(), d.forget.end())) == (std::set<std::string>{"gone.qkv"}));
    }
    // flush_may_start at the exact boundary: deadline <= 0 means no budget (always start), otherwise inclusive
    {
        CHECK(flush_may_start(0.0, 0.0, 1e9));
        CHECK(flush_may_start(0.0, -5.0, 1e9));
        CHECK(flush_may_start(0.0, 5.0, 5.0));
        CHECK(!flush_may_start(0.0, 5.0, 5.0 + 1e-9));
        CHECK(flush_may_start(2.5, 7.5, 5.0));
        CHECK(!flush_may_start(2.5, 7.5, 5.0 + 1e-9));
    }
}

// --- seeded randomized views: reference membership plus structural invariants
static void test_random_reference() {
    std::mt19937_64 rng(20261203);
    size_t checks = 0;
    for (int trial = 0; trial < 600; ++trial) {
        const size_t n = rng() % 17;
        const uint64_t s = rng() % 4;  // small session domain: session 0 and shared sessions recur
        const int64_t now = (int64_t)(rng() % 45);
        std::vector<View> v(n);
        for (auto& x : v) {
            x.session = rng() % 4;
            x.expires = (rng() % 3 == 0) ? 0 : (int64_t)(rng() % 50);
            x.used = rng() % 7;  // small domain: duplicate ticks recur
            x.protect = rng() % 5 == 0;
        }
        // delete_targets / expired_targets: reference membership, and a protected record is never a victim
        const std::vector<size_t> del = delete_targets(v, s), exp = expired_targets(v, now);
        CHECK(sset(del) == ref_delete(v, s));
        CHECK(sset(exp) == ref_expired(v, now));
        for (size_t i : del) CHECK(!v[i].protect && s != 0 && v[i].session == s);
        for (size_t i : exp) CHECK(!v[i].protect && v[i].expires > 0 && v[i].expires <= now);
        // older_in_session: strictly smaller used, equal ticks survive, keep of session 0 ungrouped
        for (size_t keep = 0; keep < n; ++keep) {
            const std::vector<size_t> got = older_in_session(v, keep);
            CHECK(sset(got) == ref_older(v, keep));
            const uint64_t ks = v[keep].session;
            if (ks == 0) CHECK(got.empty());
            for (size_t j = 0; j < n; ++j)
                if (j != keep && !v[j].protect && v[j].session == ks && v[j].used == v[keep].used)
                    CHECK(std::find(got.begin(), got.end(), j) == got.end());  // tie survives
            for (size_t j : got) CHECK(v[j].session == ks && v[j].used < v[keep].used && !v[j].protect);
        }
        // superseded_in_session: reference membership; protected newer records are ignored
        for (size_t i = 0; i < n; ++i) {
            if (superseded_in_session(v, i) != ref_superseded(v, i))
                std::printf("FAIL superseded trial=%d i=%zu\n", trial, i), ++fails;
            else ++checks;
        }
    }
    std::printf("random reference: %zu superseded checks ok\n", checks);
}

// --- sibling rescan as set differences under seeded random listings
static void test_sibling_random() {
    static const std::string pool[] = {"a.qkv", "b.qkv", "c.qkv", "d.qkv", "e.qkv", "w.tmp", "qkv", ".qkv",
                                        "x.txt", "ab.qkv", "cqqkv"};
    const size_t np = 11;
    std::mt19937_64 rng(9973);
    auto qkv = [](const std::string& nm) { return nm.size() >= 5 && nm.compare(nm.size() - 4, 4, ".qkv") == 0; };
    for (int trial = 0; trial < 400; ++trial) {
        std::set<std::string> known, indexed;
        for (size_t k = 0, nk = rng() % 8; k < nk; ++k) known.insert(pool[rng() % np]);
        for (size_t k = 0, ni = rng() % 6; k < ni; ++k) indexed.insert(pool[rng() % np]);
        std::vector<std::string> listing;
        for (size_t k = 0, nl = rng() % 10; k < nl; ++k) listing.push_back(pool[rng() % np]);
        // independent expected sets: add = qkv(listing) \ known, forget = indexed \ qkv(listing)
        std::set<std::string> present, want_add;
        for (const auto& nm : listing)
            if (qkv(nm)) present.insert(nm);
        want_add = present;
        for (auto it = want_add.begin(); it != want_add.end();) it = known.count(*it) ? want_add.erase(it) : ++it;
        std::set<std::string> want_forget = indexed;
        for (auto it = want_forget.begin(); it != want_forget.end();)
            it = present.count(*it) ? want_forget.erase(it) : ++it;
        SiblingDelta d = sibling_rescan_delta(known, indexed, listing);
        CHECK(sset(std::vector<std::string>(d.add.begin(), d.add.end())) == want_add);
        CHECK(sset(std::vector<std::string>(d.forget.begin(), d.forget.end())) == want_forget);
        for (const auto& nm : d.add) CHECK(qkv(nm));  // only *.qkv names are candidates
    }
}

// bytes of the regular files in a directory (what the filesystem really holds)
static size_t dir_bytes(const std::string& d) {
    size_t sum = 0;
    if (DIR* dir = opendir(d.c_str())) {
        while (dirent* e = readdir(dir)) {
            struct stat st{};
            const std::string p = d + "/" + e->d_name;
            if (stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode)) sum += st.st_size;
        }
        closedir(dir);
    }
    return sum;
}

// --- one bounded filesystem-backed sequence: the index must agree with the disk at every step
static void test_store_sequence() {
    char tmpl[] = "/tmp/q27-tiers-props-XXXXXX";
    if (!mkdtemp(tmpl)) { std::printf("SKIP store sequence: no temp dir\n"); return; }
    const std::string dir(tmpl);
    TieredStore st;
    int64_t now = 1000;
    bool full = false;
    st.clock = [&now] { return now; };  // injected clock: deterministic expiry
    st.usage = [&full](const std::string&, size_t& total, size_t& avail) {  // injected free-space floor hook
        if (full) { total = 1000; avail = 0; }
        else { total = 1u << 30; avail = 1u << 29; }
        return true;
    };
    const int t = st.add_tier("nvme", dir, false, 3000, 85);
    const char payload[300] = {};
    std::set<uint64_t> live;  // sessions that still own a checkpoint, tracked independently
    std::vector<uint64_t> order;  // live sessions by their last write seq: the LRU loop evicts the front
    auto invariant = [&] {
        CHECK(dir_bytes(dir) == 300 * live.size());
        CHECK(st.tier(t).bytes == 300 * live.size());
        CHECK(st.tier(t).objects == live.size());
        for (uint64_t s = 1; s <= 20; ++s)
            CHECK(st.session_paths(s).size() == (live.count(s) ? 1 : 0));
    };
    // latest checkpoint only + the hard cap: a put writes only when the tier holds at most 9 checkpoints, so once the
    // cap is full every put first evicts the oldest other session's checkpoint (s1, then s2); a session's own older
    // checkpoints are superseded by its new one
    for (uint64_t s = 1; s <= 11; ++s)
        for (int c = 0; c < 3; ++c) {
            CHECK(st.put(t, "s" + std::to_string(s) + "_" + std::to_string(c) + ".qkv", payload, sizeof payload, s));
            if (order.size() == 10) { live.erase(order.front()); order.erase(order.begin()); }
            order.erase(std::remove(order.begin(), order.end(), s), order.end());
            order.push_back(s);
            live.insert(s);
            invariant();
        }
    CHECK(!st.has(dir + "/s1_2.qkv"));  // evicted by the LRU loop
    // TTL at the boundary: put happened at now == 1000 with ttl 50, so the object expires at 1050; nine checkpoints
    // are live, so this put fits without eviction
    live.insert(20);
    CHECK(st.put(t, "s20.qkv", payload, sizeof payload, 20, 50));
    invariant();
    now = 1049;
    CHECK(st.gc(now) == 0);  // one tick before expiry: nothing goes
    now = 1050;
    CHECK(st.gc(now) == 1);  // expires == now: the <= boundary includes it
    live.erase(20);
    CHECK(!st.has(dir + "/s20.qkv"));
    invariant();
    // free-space floor: with the injected hook reporting no free bytes, the put is refused and nothing written
    full = true;
    CHECK(!st.floor_ok(t, 100));
    CHECK(!st.put(t, "s99.qkv", payload, sizeof payload, 99));
    CHECK(!st.has(dir + "/s99.qkv"));
    full = false;
    CHECK(st.floor_ok(t, 100));
    invariant();
    {
        DIR* dp = opendir(dir.c_str());
        if (dp) {
            while (dirent* e = readdir(dp)) unlink((dir + "/" + e->d_name).c_str());
            closedir(dp);
        }
    }
    rmdir(dir.c_str());
}

int main() {
    test_handcrafted();
    test_random_reference();
    test_sibling_random();
    test_store_sequence();
    if (fails) { std::printf("archive_tiers_properties: %d FAILURES\n", fails); return 1; }
    std::printf("archive_tiers_properties: ok\n");
    return 0;
}
