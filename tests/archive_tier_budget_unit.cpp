// CPU-only unit test of the archive allocation helpers (src/archive_tier_budget.h): the tier victim scan
// (tier_lru), the RAM cap of Engine::ram_budget (ram_cap), and the file-plan rule of Engine::file_plan
// (add_split_sub). Built and run by tests/run_cpu.sh and ctest.
#include "archive_tier_budget.h"

#include <cstdint>
#include <cstdio>
#include <iterator>
#include <list>
#include <random>
#include <vector>

using qe_archive_tier::add_split_sub;
using qe_archive_tier::ram_cap;
using qe_archive_tier::tier_lru;

static int fails = 0;
#define EXPECT(c)                                                                              \
    do {                                                                                       \
        if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; }   \
    } while (0)

struct Entry {
    int tier;
    size_t used;
    bool ok;  // eligible (not pinned / not held / not a sibling arm's read-only file)
};
static bool elig(const Entry& e) { return e.ok; }
static size_t used_of(const Entry& e) { return e.used; }

// empty list, a tier nobody has, and every entry ineligible: end()
static void test_tier_lru_none() {
    std::vector<Entry> l;
    EXPECT(tier_lru(l, 0, elig, used_of) == l.end());  // empty
    std::vector<Entry> l2{{1, 50, true}, {2, 10, true}, {1, 30, false}, {1, 20, true}};
    EXPECT(tier_lru(l2, 0, elig, used_of) == l2.end());  // no entry of the tier
    EXPECT(tier_lru(l2, 1, [](const Entry&) { return false; }, used_of) == l2.end());  // every entry ineligible
    // a vector and a std::list (the engine's archive list type)
    std::list<Entry> ll{{1, 5, true}, {2, 1, true}, {1, 2, true}};
    EXPECT(tier_lru(ll, 1, elig, used_of) == std::next(ll.begin(), 2));
}

// the least used among the eligible of the tier wins; ties keep the first in list order
static void test_tier_lru_min() {
    std::vector<Entry> l{{1, 50, true}, {2, 10, true}, {1, 30, false}, {1, 20, true}};
    EXPECT(tier_lru(l, 1, elig, used_of) == std::next(l.begin(), 3));  // 20 < 50 (30 is ineligible)
    EXPECT(tier_lru(l, 2, elig, used_of) == std::next(l.begin(), 1));
    std::vector<Entry> t{{1, 9, true}, {1, 5, true}, {0, 3, true}, {1, 5, true}, {1, 5, false}};
    EXPECT(tier_lru(t, 1, elig, used_of) == std::next(t.begin(), 1));  // tie at 5: the first in list order
}

// against a plain reference scan on random lists (first eligible of the tier with the least used)
static void test_tier_lru_random() {
    std::mt19937 rng(20261203u);
    for (int it = 0; it < 500; it++) {
        std::vector<Entry> l;
        for (int i = 0; i < 40; i++) l.push_back({(int)(rng() % 3), rng() % 1000, (rng() % 100) < 60});
        const int want = (int)(rng() % 4) - 1;  // sometimes a tier no entry has
        auto ref = l.end();
        size_t ref_used = 0;
        for (auto it = l.begin(); it != l.end(); ++it)
            if (it->tier == want && it->ok && (ref == l.end() || it->used < ref_used)) ref = it, ref_used = it->used;
        if (tier_lru(l, want, elig, used_of) != ref) {
            fprintf(stderr, "FAIL tier_lru random: iteration %d, tier %d\n", it, want);
            fails++;
            break;
        }
    }
}

// min(budget, used + pinned_free + headroom), clamped to press_cap only while pressed; the SIZE_MAX sentinel means
// "not held" and leaves the cap untouched; no saturation of the (physically impossible) sum overflow
static void test_ram_cap() {
    EXPECT(ram_cap(1000, 400, 300, 300, false, SIZE_MAX) == 1000);  // exact fit: the sum is the budget
    EXPECT(ram_cap(500, 0, 0, 0, false, SIZE_MAX) == 0);            // zero: nothing used, pinned free, or headroom
    EXPECT(ram_cap(0, 100, 50, 25, false, SIZE_MAX) == 0);          // a zero budget stays zero
    EXPECT(ram_cap(5000, 600, 300, 300, false, SIZE_MAX) == 1200);  // the sum caps below the budget
    EXPECT(ram_cap(1000, 600, 300, 300, false, SIZE_MAX) == 1000);  // the budget caps below the sum
    // pressure on: clamped to the held level; below it, the cap is untouched
    EXPECT(ram_cap(1000, 600, 300, 300, true, 900) == 900);
    EXPECT(ram_cap(1000, 200, 100, 50, true, 900) == 350);
    // pressure off: no clamp
    EXPECT(ram_cap(1000, 600, 300, 300, false, 100) == 1000);
    // the SIZE_MAX sentinel: no clamp even while pressed
    EXPECT(ram_cap(1000, 600, 300, 300, true, SIZE_MAX) == 1000);
    EXPECT(ram_cap(5000, 600, 300, 300, true, SIZE_MAX) == 1200);
    // the clamp wins over both
    EXPECT(ram_cap(100, 600, 300, 300, true, 50) == 50);
    EXPECT(ram_cap(5000, 600, 300, 300, true, 400) == 400);
}

// newest first; past the cap the oldest own one gives way, the newest first max_subs-1 are kept, and the split is
// appended last; an already-present split leaves the subs untouched
static void test_add_split_sub() {
    std::vector<int> a;
    EXPECT(add_split_sub(a, 7, 4));  // empty: the split is the only entry
    EXPECT(a.size() == 1 && a[0] == 7);

    std::vector<int> b{9, 7, 3};
    EXPECT(!add_split_sub(b, 7, 4));  // duplicate: false, unchanged
    EXPECT(b.size() == 3 && b[0] == 9 && b[1] == 7 && b[2] == 3);

    std::vector<int> c{9, 3};
    EXPECT(add_split_sub(c, 5, 4));  // below the cap: appended last
    EXPECT(c.size() == 3 && c[0] == 9 && c[1] == 3 && c[2] == 5);

    std::vector<int> d{9, 8, 7, 3};
    EXPECT(add_split_sub(d, 5, 4));  // at the cap: the oldest gives way
    EXPECT(d.size() == 4 && d[0] == 9 && d[1] == 8 && d[2] == 7 && d[3] == 5);

    std::vector<int> e{9, 8, 7, 5};
    EXPECT(!add_split_sub(e, 5, 4));  // full and the split already there: unchanged (no resize either)
    EXPECT(e.size() == 4 && e[0] == 9 && e[1] == 8 && e[2] == 7 && e[3] == 5);

    std::vector<int> f{9, 8};
    EXPECT(add_split_sub(f, 5, 1));  // max_subs = 1: only the split survives
    EXPECT(f.size() == 1 && f[0] == 5);

    std::vector<int> g{100, 90, 80, 70, 60};
    EXPECT(add_split_sub(g, 5, 4));  // ordering: the newest first max_subs-1 kept, the oldest dropped, split last
    EXPECT(g.size() == 4 && g[0] == 100 && g[1] == 90 && g[2] == 80 && g[3] == 5);

    std::vector<size_t> h{5, 4, 3, 2};  // the positions may be size_t as well
    EXPECT(add_split_sub(h, (size_t)9, 4));
    EXPECT(h.size() == 4 && h[0] == 5 && h[1] == 4 && h[2] == 3 && h[3] == 9);
}

int main() {
    test_tier_lru_none();
    test_tier_lru_min();
    test_tier_lru_random();
    test_ram_cap();
    test_add_split_sub();
    if (fails) {
        fprintf(stderr, "archive_tier_budget_unit: %d FAILED\n", fails);
        return 1;
    }
    fprintf(stderr, "archive_tier_budget_unit: all passed\n");
    return 0;
}
