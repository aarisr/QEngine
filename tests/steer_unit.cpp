// CPU characterization of the steering header (src/steer.h): steer_resolve (a request's (mode, layers) against the
// vector's file layers), the GGUF v3 reader (steer_detail::parse_gguf), SHA-256 (steer_detail::sha256, pinned to
// FIPS test vectors), the vector loader (steer_load: spec syntax, sidecar contract, checkpoint identity, per-mode
// defaults, strength folding) and the environment loader (steer_load_env: QE_STEER / QE_STEER_DIR / QE_STEER_META /
// QE_STEER_DEFAULT). The behaviour is pinned as of today, including the exact refusal messages the server shows.
// The fixtures' vector_file_sha256 is computed with the header's own sha256 (so a mutation of the folding is
// caught there too); the digest itself is pinned by the known vectors below.
// Built by the g++ list in run_cpu.sh, or: g++ -O1 -std=c++20 -pthread -Isrc tests/steer_unit.cpp -o /tmp/steer_unit
#include "steer.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <sys/stat.h>
#include <sys/wait.h>
#include <tuple>
#include <unistd.h>
#include <vector>

static int fails = 0;
#define EXPECT(c)                                                                               \
    do {                                                                                        \
        if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; }    \
    } while (0)

// a call must throw, and its message must contain frag (the refusal text the server shows)
static void expect_err(const char* what, const std::function<void()>& f, const std::string& frag) {
    try {
        f();
    } catch (std::exception& e) {
        const std::string w = e.what();
        if (w.find(frag) == std::string::npos) {
            fprintf(stderr, "FAIL expect_err[%s]: got: %s\n    want-contains: %s\n", what, w.c_str(), frag.c_str());
            fails++;
        }
        return;
    }
    fprintf(stderr, "FAIL expect_err[%s]: no throw (want: %s)\n", what, frag.c_str());
    fails++;
}
// a load must succeed; on failure the dependent checks are skipped
static bool expect_load_ok(const char* what, const std::function<qsteer::SteerSpec()>& f, qsteer::SteerSpec* out) {
    try {
        *out = f();
        return true;
    } catch (std::exception& e) {
        fprintf(stderr, "FAIL expect_load_ok[%s]: %s\n", what, e.what());
        fails++;
        return false;
    }
}
static bool ffeq(float a, float b) { return std::fabs(a - b) <= 1e-5f * std::fmax(1.f, std::fmax(std::fabs(a), std::fabs(b))); }

// ---- GGUF v3 writer (little-endian) for the fixtures ------------------------------------------------

struct W {
    std::string s;
    void u32(uint32_t v) { char c[4]; memcpy(c, &v, 4); s.append(c, 4); }
    void u64(uint64_t v) { char c[8]; memcpy(c, &v, 8); s.append(c, 8); }
    void str(const std::string& v) { u64(v.size()); s += v; }
    void raw(const std::string& v) { s += v; }
};

// minimal GGUF v3 file; kvs: (name, value type, value bytes); tensors: (name, dims, type, offset)
static std::string gguf_raw(uint32_t version,
                            const std::vector<std::tuple<std::string, uint32_t, std::string>>& kvs,
                            const std::vector<std::tuple<std::string, std::vector<uint64_t>, uint32_t, uint64_t>>& tensors) {
    W w;
    w.raw("GGUF");
    w.u32(version);
    w.u64(tensors.size());
    w.u64(kvs.size());
    for (const auto& [k, t, b] : kvs) {
        w.str(k);
        w.u32(t);
        w.raw(b);
    }
    for (const auto& [n, d, t, o] : tensors) {
        w.str(n);
        w.u32(d.size());
        for (uint64_t x : d) w.u64(x);
        w.u32(t);
        w.u64(o);
    }
    return w.s;
}

// a GGUF string value: length-prefixed (the reader's gstr)
static std::string gstrv(const std::string& s) {
    W w;
    w.str(s);
    return w.s;
}

// a controlvector GGUF: general.architecture, optional general.alignment / controlvector.layer_count, F32 [H]
// direction.<L> tensors at contiguous offsets, padded to the (default 32) alignment, then the floats.
struct Cv {
    std::map<int, std::vector<float>> layers;  // sorted: the tensor table order
    std::string arch = "controlvector";        // "" omits the kv
    long long layer_count = -1;                // -1 omits the kv
    long long alignment = 0;                   // 0 omits the kv (reader default 32)
    uint32_t tensor_type = 0;                  // 0 = F32
    uint32_t version = 3;
    bool bad_magic = false;
    size_t cut_to = 0;                         // truncate the file to this size (error fixtures)
    std::vector<std::tuple<std::string, std::vector<uint64_t>, uint32_t, uint64_t>> extra_tensors;
};
static std::string cv_bytes(const Cv& c) {
    std::vector<std::tuple<std::string, uint32_t, std::string>> kvs;
    if (!c.arch.empty()) kvs.push_back({"general.architecture", 8, gstrv(c.arch)});
    if (c.alignment) {
        W t;
        t.u32((uint32_t)c.alignment);
        kvs.push_back({"general.alignment", 4, t.s});
    }
    if (c.layer_count >= 0) {
        W t;
        t.u64((uint64_t)c.layer_count);
        kvs.push_back({"controlvector.layer_count", 10, t.s});
    }
    std::vector<std::tuple<std::string, std::vector<uint64_t>, uint32_t, uint64_t>> tensors;
    uint64_t off = 0;
    for (const auto& [L, v] : c.layers) {
        tensors.push_back({"direction." + std::to_string(L), {v.size()}, c.tensor_type, off});
        off += v.size() * 4;
    }
    for (auto& t : c.extra_tensors) tensors.push_back(t);
    std::string s = gguf_raw(c.version, kvs, tensors);
    if (c.bad_magic) s.replace(0, 4, "XXXX");
    if (c.cut_to) {
        s.erase(c.cut_to);
        return s;
    }
    const long long al = c.alignment ? c.alignment : 32;
    const size_t d0 = (s.size() + al - 1) / al * al;
    s.append(d0 - s.size(), '\0');
    for (const auto& [L, v] : c.layers)
        for (float x : v) {
            char b[4];
            memcpy(b, &x, 4);
            s.append(b, 4);
        }
    return s;
}

static void wr(const std::string& p, const std::string& b) {
    FILE* f = fopen(p.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "FAIL cannot write %s\n", p.c_str());
        exit(2);
    }
    fwrite(b.data(), 1, b.size(), f);
    fclose(f);
}

// ---- fixture vectors (hidden 4, a checkpoint with 6 layers 0..5) ---------------------------------------

static const int H = 4;   // the engine's hidden size
static const int LY = 6;  // the checkpoint's layer count

// the standard vector: layers 3 and 4, direction.3 = [1,0,0,0] (norm 1), direction.4 = [0,2,0,0] (norm 2)
static std::string std_gguf_bytes() {
    Cv c;
    c.layers = {{3, std::vector<float>{1, 0, 0, 0}}};
    c.layers[4] = {0, 2, 0, 0};
    c.layer_count = 2;
    return cv_bytes(c);
}

// the add-mode sidecar: the full contract (name, direction, effects.intended, mode, hidden, range, scale,
// per-layer strength, the file's sha256, checkpoint compatibility)
static std::string sidecar_add(const std::string& sha) {
    return "{\"name\": \"vec\", \"direction\": \"measured on a contrast corpus\", "
           "\"effects\": {\"intended\": \"more formal register\"}, \"description\": \"demo vector\", "
           "\"mode\": \"add\", \"hidden_size\": " +
           std::to_string(H) + ", \"layer_range\": [3, 4], \"scale\": 2, "
           "\"per_layer_strength\": {\"4\": 3}, \"vector_file_sha256\": \"" +
           sha + "\", \"compatibility\": {\"model\": \"ckpt-777\"}}";
}

// the bare sidecar of the env section (no compatibility, no range: the defaults are the file's layers, scale 1)
static std::string sidecar_min(const std::string& name, const std::string& sha) {
    return "{\"name\": \"" + name + "\", \"direction\": \"d\", \"effects\": {\"intended\": \"i\"}, "
           "\"mode\": \"add\", \"hidden_size\": " +
           std::to_string(H) + ", \"vector_file_sha256\": \"" + sha + "\"}";
}

int main(int argc, char** argv) {
    // fresh-process branch for the QE_STEER_MODEL_CHECK=0 case (a fork inherits the already-pinned static)
    if (argc > 1 && std::string(argv[1]) == "--steer-model-check-0") {
        bool ok = false;
        try {
            const qsteer::SteerSpec r = qsteer::steer_load(argv[2], "", H, LY, argv[3]);
            ok = (r.name == "vec");
        } catch (...) {
        }
        return ok ? 0 : 1;
    }
    unsetenv("QE_STEER");
    unsetenv("QE_STEER_DIR");
    unsetenv("QE_STEER_META");
    unsetenv("QE_STEER_DEFAULT");
    unsetenv("QE_STEER_MODEL_CHECK");
    char tmpl[] = "/tmp/qe-steer-unit-XXXXXX";
    char* t = mkdtemp(tmpl);
    if (!t) {
        fprintf(stderr, "mkdtemp failed\n");
        return 2;
    }
    const std::string dir(t);

    // ============================ 1. sha256: the FIPS vectors =======================================

    using qsteer::steer_detail::sha256;
    EXPECT(sha256("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    EXPECT(sha256("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    EXPECT(sha256("The quick brown fox jumps over the lazy dog") ==
           "d7a8fbb307d7809469ca9abcb0082e4f8d5651e46d3cdb762d02d0bf37c9e592");
    // 55 bytes fills one 55-byte block with room for the 8-byte length only in the next block; 64 and 120 are
    // exact block boundaries
    EXPECT(sha256(std::string(55, 'a')) == "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318");
    EXPECT(sha256(std::string(64, 'b')) == "a0fab1377f49a759b57f63318262ebe89fabfc990e8e93ceac2984561482b9d4");
    EXPECT(sha256(std::string(120, 'c')) == "7ef3263e5e030ae4a2a22e6825395290217a9bcd975f220cc14e91897fa30be9");

    // ============================ 2. parse_gguf ======================================================

    using qsteer::steer_detail::parse_gguf;
    {
        // well formed: string / integer kvs, an f32 and an array kv (both consumed, nothing stored), two
        // direction tensors; the data is padded to the default alignment 32
        Cv c;
        c.layers = {{3, std::vector<float>{1, 2, 3, 4}}};
        c.layer_count = 2;
        W fl;
        {
            float f = 0.25f;
            char b[4];
            memcpy(b, &f, 4);
            fl.s.append(b, 4);
        }
        W ar;
        ar.u32(4);  // the array's element type
        ar.u64(2);  // and its count; then two u32 elements
        ar.u32(7);
        ar.u32(8);
        std::vector<std::tuple<std::string, uint32_t, std::string>> kvs = {
            {"general.architecture", 8, gstrv("controlvector")},
            {"x.f", 6, fl.s},
            {"x.arr", 9, ar.s},
        };
        W lc;
        lc.u64(2);
        kvs.push_back({"controlvector.layer_count", 10, lc.s});
        std::vector<std::tuple<std::string, std::vector<uint64_t>, uint32_t, uint64_t>> tensors = {
            {"direction.3", {4}, 0, 0},
            {"direction.4", {4}, 0, 16},
        };
        std::string hdr = gguf_raw(3, kvs, tensors);
        const size_t d0 = (hdr.size() + 31) / 32 * 32;
        std::string bytes = hdr;
        bytes.append(d0 - hdr.size(), '\0');
        for (float x : std::vector<float>{1, 2, 3, 4, 0.5f, -1, 0, 2}) {
            char b[4];
            memcpy(b, &x, 4);
            bytes.append(b, 4);
        }
        wr(dir + "/ok.gguf", bytes);
        qsteer::steer_detail::Gguf g = parse_gguf(dir + "/ok.gguf");
        EXPECT(g.str.at("general.architecture") == "controlvector");
        EXPECT(g.num.at("controlvector.layer_count") == 2);
        EXPECT(!g.str.count("x.f") && !g.num.count("x.f"));  // the f32 kv is skipped, not stored
        EXPECT(!g.num.count("x.arr") && !g.str.count(""));   // the array kv is consumed, nothing stored
        EXPECT(g.tensors.size() == 2);
        EXPECT(g.tensors[0].name == "direction.3" && g.tensors[0].dims.size() == 1 && g.tensors[0].dims[0] == 4 &&
               g.tensors[0].type == 0 && g.tensors[0].off == 0);
        EXPECT(g.tensors[1].name == "direction.4" && g.tensors[1].off == 16);
        EXPECT(g.data0 == d0);
        const float* p3 = reinterpret_cast<const float*>(g.bytes.data() + g.data0);
        EXPECT(ffeq(p3[0], 1) && ffeq(p3[1], 2) && ffeq(p3[2], 3) && ffeq(p3[3], 4));
        const float* p4 = reinterpret_cast<const float*>(g.bytes.data() + g.data0 + 16);
        EXPECT(ffeq(p4[0], 0.5f) && ffeq(p4[1], -1) && ffeq(p4[2], 0) && ffeq(p4[3], 2));
    }
    {
        // an explicit alignment 16 moves data0 (the expected offset from the same header the writer produced)
        Cv c;
        c.layers = {{3, std::vector<float>{1, 0, 0, 0}}};
        c.layer_count = 1;
        c.alignment = 16;
        std::string bytes = cv_bytes(c);
        wr(dir + "/al16.gguf", bytes);
        W t16;
        t16.u32(16);
        W lc;
        lc.u64(1);
        std::vector<std::tuple<std::string, uint32_t, std::string>> kvs = {
            {"general.architecture", 8, gstrv("controlvector")},
            {"general.alignment", 4, t16.s},
            {"controlvector.layer_count", 10, lc.s},
        };
        std::string hdr = gguf_raw(3, kvs, {{"direction.3", {4}, 0, 0}});
        EXPECT(parse_gguf(dir + "/al16.gguf").data0 == (hdr.size() + 15) / 16 * 16);
    }
    {
        Cv c;
        c.layers = {{3, std::vector<float>{1, 0, 0, 0}}};
        c.layer_count = 1;
        std::vector<std::tuple<std::string, uint32_t, std::string>> kvs = {
            {"general.architecture", 8, gstrv("controlvector")},
            {"x", 13, ""},  // value type 13 is outside the table
        };
        wr(dir + "/badtype.gguf", gguf_raw(3, kvs, {}));
        expect_err("bad value type", [&] { parse_gguf(dir + "/badtype.gguf"); }, "bad GGUF value type 13");
    }
    {
        Cv c;
        c.layers = {{3, std::vector<float>{1, 0, 0, 0}}};
        c.layer_count = 1;
        c.bad_magic = true;
        wr(dir + "/badmagic.gguf", cv_bytes(c));
        expect_err("bad magic", [&] { parse_gguf(dir + "/badmagic.gguf"); }, "not a GGUF file (bad magic)");
    }
    {
        Cv c;
        c.layers = {{3, std::vector<float>{1, 0, 0, 0}}};
        c.layer_count = 1;
        c.version = 2;
        wr(dir + "/v2.gguf", cv_bytes(c));
        expect_err("version 2", [&] { parse_gguf(dir + "/v2.gguf"); }, "GGUF version 2, v3 required");
    }
    {
        Cv c;
        c.layers = {{3, std::vector<float>{1, 0, 0, 0}}};
        c.layer_count = 1;
        c.cut_to = 8;  // magic + version only
        wr(dir + "/cut.gguf", cv_bytes(c));
        expect_err("truncated", [&] { parse_gguf(dir + "/cut.gguf"); }, "is truncated (not a GGUF file?)");
    }
    {
        // a 5-dim tensor is refused by the reader itself
        std::vector<std::tuple<std::string, uint32_t, std::string>> kvs = {{"general.architecture", 8, gstrv("controlvector")}};
        wr(dir + "/dim5.gguf", gguf_raw(3, kvs, {{"direction.3", {4, 4, 4, 4, 4}, 0, 0}}));
        expect_err("5 dims", [&] { parse_gguf(dir + "/dim5.gguf"); }, "has 5 dims");
    }

    // ============================ 3. steer_resolve ===================================================
    // a vector whose file has layers 2..5: the add default is 2..5 (scale 1), the project default 3..4 (scale 2)

    {
        qsteer::SteerSpec v;
        v.file = "f.gguf";
        v.name = "vec";
        v.mode = 0;
        v.flo = 2;
        v.fhi = 5;
        v.md[0].lo = 2;
        v.md[0].hi = 5;
        v.md[0].scale = 1.f;
        v.md[1].lo = 3;
        v.md[1].hi = 4;
        v.md[1].scale = 2.f;
        int mode, lo, hi;
        // defaults: the vector's mode and that mode's default range
        mode = -1; lo = -1; hi = -1;
        EXPECT(qsteer::steer_resolve(v, mode, lo, hi) == "" && mode == 0 && lo == 2 && hi == 5);
        mode = 1; lo = -1; hi = -1;
        EXPECT(qsteer::steer_resolve(v, mode, lo, hi) == "" && mode == 1 && lo == 3 && hi == 4);
        mode = 0; lo = -1; hi = -1;
        EXPECT(qsteer::steer_resolve(v, mode, lo, hi) == "" && mode == 0 && lo == 2 && hi == 5);
        // an explicit range within the file beats the mode's default (either mode)
        mode = -1; lo = 3; hi = 4;
        EXPECT(qsteer::steer_resolve(v, mode, lo, hi) == "" && mode == 0 && lo == 3 && hi == 4);
        mode = 1; lo = 2; hi = 4;
        EXPECT(qsteer::steer_resolve(v, mode, lo, hi) == "" && mode == 1 && lo == 2 && hi == 4);
        // the file's full extent, at the boundaries
        mode = 0; lo = 2; hi = 5;
        EXPECT(qsteer::steer_resolve(v, mode, lo, hi) == "" && lo == 2 && hi == 5);
        // refusals (the exact messages the server shows)
        mode = 2; lo = -1; hi = -1;
        EXPECT(qsteer::steer_resolve(v, mode, lo, hi) == "steering mode must be add or project");
        EXPECT(mode == 2 && lo == -1 && hi == -1);  // nothing resolved on refusal
        mode = -2; lo = -1; hi = -1;
        EXPECT(qsteer::steer_resolve(v, mode, lo, hi) == "steering mode must be add or project");
        mode = -1; lo = 3; hi = -1;
        EXPECT(qsteer::steer_resolve(v, mode, lo, hi) == "steering layers need both ends [lo, hi]");
        EXPECT(mode == 0);  // the mode default was applied before the range was refused
        mode = -1; lo = -1; hi = 4;
        EXPECT(qsteer::steer_resolve(v, mode, lo, hi) == "steering layers need both ends [lo, hi]");
        mode = 0; lo = 1; hi = 3;
        EXPECT(qsteer::steer_resolve(v, mode, lo, hi) == "steering layers [1, 3] not within the layers of vector 'vec' (2..5)");
        mode = 0; lo = 3; hi = 6;
        EXPECT(qsteer::steer_resolve(v, mode, lo, hi) == "steering layers [3, 6] not within the layers of vector 'vec' (2..5)");
        mode = 0; lo = 4; hi = 3;
        EXPECT(qsteer::steer_resolve(v, mode, lo, hi) == "steering layers [4, 3] not within the layers of vector 'vec' (2..5)");
    }

    // ============================ 4. steer_load ======================================================

    const std::string gguf = std_gguf_bytes();
    const std::string sha = sha256(gguf);
    wr(dir + "/v.gguf", gguf);
    wr(dir + "/v.json", sidecar_add(sha));
    {
        qsteer::SteerSpec r;
        if (expect_load_ok("std add", [&] { return qsteer::steer_load(dir + "/v.gguf", "", H, LY, ""); }, &r)) {
            EXPECT(r.name == "vec");
            EXPECT(r.description == "demo vector");
            EXPECT(r.intended == "more formal register");
            EXPECT(r.file == dir + "/v.gguf");
            EXPECT(r.meta == dir + "/v.json");  // the stem sidecar, next to the file
            EXPECT(r.mode == 0 && r.flo == 3 && r.fhi == 4);
            EXPECT(r.lo == 3 && r.hi == 4 && r.scale == 2);
            EXPECT(r.md[1].lo == 3 && r.md[1].hi == 4 && r.md[1].scale == 1);  // no modes.project: the file's layers, scale 1
            // the fold: w[(mode * layers + L) * H ..]: add = v * scale * strength, project = a unit direction
            // times sqrt(scale * strength); zero outside the file's layers, for both modes
            const float* w0 = r.w.data();
            const float* w1 = r.w.data() + (size_t)LY * H;
            for (int L : {0, 1, 2, 5}) {
                EXPECT(ffeq(w0[(size_t)L * H], 0) && ffeq(w0[(size_t)L * H + 1], 0));
                EXPECT(ffeq(w1[(size_t)L * H], 0) && ffeq(w1[(size_t)L * H + 1], 0));
            }
            EXPECT(ffeq(w0[(size_t)3 * H], 2) && ffeq(w0[(size_t)3 * H + 1], 0));             // scale 2
            EXPECT(ffeq(w0[(size_t)4 * H], 0) && ffeq(w0[(size_t)4 * H + 1], 12));           // 2 * (scale 2 * strength 3) * 2
            EXPECT(ffeq(w1[(size_t)3 * H], 1) && ffeq(w1[(size_t)3 * H + 1], 0));            // norm 1, a = 1
            EXPECT(ffeq(w1[(size_t)4 * H], 0) && ffeq(w1[(size_t)4 * H + 1], 1));            // [0,2] / norm 2 * sqrt(1)
            EXPECT(r.log_line() ==
                   "steering: " + r.file + ", mode=add, layers 3..4 (2 steered), scale 2, name vec; file layers 3..4, "
                   "other mode project layers 3..4");
        }
    }
    {
        // the ":scale" suffix overrides the default mode's scale
        qsteer::SteerSpec r;
        if (expect_load_ok("scale override", [&] { return qsteer::steer_load(dir + "/v.gguf:0.5", "", H, LY, ""); }, &r)) {
            EXPECT(r.scale == 0.5f);
            EXPECT(ffeq(r.w[(size_t)3 * H], 0.5f));
        }
    }
    {
        // the sidecar fallback: no <stem>.json next to the file, <file>.json found
        wr(dir + "/u.gguf", gguf);
        wr(dir + "/u.gguf.json", sidecar_add(sha));
        qsteer::SteerSpec r;
        if (expect_load_ok("gguf.json sidecar", [&] { return qsteer::steer_load(dir + "/u.gguf", "", H, LY, ""); }, &r))
            EXPECT(r.meta == dir + "/u.gguf.json");
    }
    {
        // project as the default mode: the project defaults are the top-level fields; the fold still covers every
        // file layer of both modes (the range is only the default of a request)
        const std::string sp = "{\"name\": \"proj\", \"direction\": \"d\", \"effects\": {\"intended\": \"i\"}, "
                               "\"mode\": \"project\", \"hidden_size\": " +
                               std::to_string(H) + ", \"layer_range\": [3, 3], \"scale\": 1, \"vector_file_sha256\": \"" +
                               sha + "\", \"compatibility\": {\"model\": \"ckpt-777\"}}";
        wr(dir + "/p.gguf", gguf);
        wr(dir + "/p.json", sp);
        qsteer::SteerSpec r;
        if (expect_load_ok("project default", [&] { return qsteer::steer_load(dir + "/p.gguf", "", H, LY, ""); }, &r)) {
            EXPECT(r.mode == 1 && r.lo == 3 && r.hi == 3 && r.scale == 1);
            EXPECT(r.md[0].lo == 3 && r.md[0].hi == 4 && r.md[0].scale == 1);  // the other mode: the file's layers
            const float* w1 = r.w.data() + (size_t)LY * H;
            EXPECT(ffeq(w1[(size_t)3 * H], 1));
            EXPECT(ffeq(w1[(size_t)4 * H + 1], 1));  // layer 4 folded although outside the default range
            int mode = -1, lo = -1, hi = -1;
            EXPECT(qsteer::steer_resolve(r, mode, lo, hi) == "" && mode == 1 && lo == 3 && hi == 3);
        }
    }
    {
        // modes.project present: the other mode's own range, scale and per-layer strength (src/steer.h:399-431). The
        // fold still covers every file layer for both modes, so layer 3 (outside project's range) uses project's
        // scale with its default strength there, and layer 4 uses project's own strength.
        const std::string sp =
            "{\"name\": \"vec2\", \"direction\": \"d\", \"effects\": {\"intended\": \"i\"}, \"mode\": \"add\", "
            "\"hidden_size\": " + std::to_string(H) + ", \"layer_range\": [3, 4], \"scale\": 2, "
            "\"per_layer_strength\": {\"4\": 3}, "
            "\"modes\": {\"project\": {\"layer_range\": [4, 4], \"scale\": 0.5, \"per_layer_strength\": {\"4\": 2}}}, "
            "\"vector_file_sha256\": \"" + sha + "\"}";
        wr(dir + "/mm.gguf", gguf);
        wr(dir + "/mm.json", sp);
        qsteer::SteerSpec r;
        if (expect_load_ok("modes.project", [&] { return qsteer::steer_load(dir + "/mm.gguf", "", H, LY, ""); }, &r)) {
            EXPECT(r.mode == 0 && r.lo == 3 && r.hi == 4 && r.scale == 2);  // the default mode stays the top-level fields
            EXPECT(r.md[1].lo == 4 && r.md[1].hi == 4 && r.md[1].scale == 0.5f);  // project's block, not the file's range
            const float* w0 = r.w.data();
            const float* w1 = r.w.data() + (size_t)LY * H;
            EXPECT(ffeq(w0[(size_t)3 * H], 2) && ffeq(w0[(size_t)4 * H + 1], 12));  // add: scale 2, strength 3 at layer 4
            EXPECT(ffeq(w1[(size_t)3 * H], std::sqrt(0.5f)) && ffeq(w1[(size_t)3 * H + 1], 0));  // project: sqrt(0.5 * 1)
            EXPECT(ffeq(w1[(size_t)4 * H], 0) && ffeq(w1[(size_t)4 * H + 1], 1));  // sqrt(0.5 * 2) on the unit direction
            EXPECT(r.log_line().find("other mode project layers 4..4") != std::string::npos);
        }
    }
    {
        // the name defaults to the file stem when the sidecar has none
        wr(dir + "/s.gguf", gguf);
        wr(dir + "/s.json", "{\"direction\": \"d\", \"mode\": \"add\", \"hidden_size\": 4, "
                            "\"effects\": {\"intended\": \"i\"}, \"vector_file_sha256\": \"" +
                            sha + "\"}");
        qsteer::SteerSpec r;
        if (expect_load_ok("name fallback", [&] { return qsteer::steer_load(dir + "/s.gguf", "", H, LY, ""); }, &r))
            EXPECT(r.name == "s");
    }
    {
        // a zero direction: refused only where project is the default mode; in add it stays zero in both folds
        Cv c;
        c.layers = {{3, std::vector<float>{1, 0, 0, 0}}};
        c.layers[4] = {0, 0, 0, 0};
        c.layer_count = 2;
        std::string z = cv_bytes(c);
        wr(dir + "/z.gguf", z);
        wr(dir + "/z.json", sidecar_add(sha256(z)));
        expect_err("zero + project", [&] {
            const std::string sp = "{\"direction\": \"d\", \"mode\": \"project\", \"hidden_size\": " + std::to_string(H) +
                                   ", \"effects\": {\"intended\": \"i\"}, \"vector_file_sha256\": \"" + sha256(z) + "\"}";
            wr(dir + "/zp.json", sp);
            wr(dir + "/zp.gguf", z);
            qsteer::steer_load(dir + "/zp.gguf", "", H, LY, "");
        }, "direction.4 is zero (project needs a direction)");
        qsteer::SteerSpec r;
        if (expect_load_ok("zero + add", [&] { return qsteer::steer_load(dir + "/z.gguf", "", H, LY, ""); }, &r)) {
            const float* w1 = r.w.data() + (size_t)LY * H;
            for (int d = 0; d < H; d++)
                EXPECT(ffeq(r.w[(size_t)4 * H + d], 0) && ffeq(w1[(size_t)4 * H + d], 0));
            EXPECT(ffeq(r.w[(size_t)3 * H], 2));  // layer 3 still folded
        }
    }

    // the refusal catalogue: one fixture per check, the message fragment the server would show
    auto load_expect_err = [&](const char* what, const std::string& gguf_name, const std::string& bytes,
                               const std::string& meta, const std::string& json, const std::string& frag) {
        wr(dir + "/" + gguf_name, bytes);
        if (!meta.empty()) wr(dir + "/" + meta, json);
        const std::string spec = dir + "/" + gguf_name;
        expect_err(what, [&] { qsteer::steer_load(spec, "", H, LY, ""); }, frag);
    };
    {
        // spec syntax
        expect_err("two files in one spec", [&] { qsteer::steer_load(dir + "/v.gguf," + dir + "/v.gguf", "", H, LY, ""); },
                   "takes one vector file and names a second one: '" + dir + "/v.gguf' and '" + dir + "/v.gguf'");
        // the sidecar contract
        wr(dir + "/nomet.gguf", gguf);  // neither <stem>.json nor nomet.gguf.json
        expect_err("no sidecar", [&] { qsteer::steer_load(dir + "/nomet.gguf", "", H, LY, ""); },
                   "no sidecar for " + dir + "/nomet.gguf (looked for " + dir + "/nomet.gguf.json; set QE_STEER_META)");
        load_expect_err("bad json", "r1.gguf", gguf, "r1.json", "{not json", "is not valid JSON");
        load_expect_err("not an object", "r2.gguf", gguf, "r2.json", "[1, 2]", "is not a JSON object");
        load_expect_err("direction missing", "r3.gguf", gguf, "r3.json",
                        "{\"mode\": \"add\", \"hidden_size\": 4}", "lacks 'direction'");
        load_expect_err("direction placeholder", "r4.gguf", gguf, "r4.json",
                        "{\"direction\": \"<measured>\", \"mode\": \"add\", \"hidden_size\": 4, "
                        "\"effects\": {\"intended\": \"i\"}}",
                        "lacks 'direction'");
        load_expect_err("intended missing", "r5.gguf", gguf, "r5.json",
                        "{\"direction\": \"d\", \"mode\": \"add\", \"hidden_size\": 4}", "lacks 'effects.intended'");
        load_expect_err("mode missing", "r6.gguf", gguf, "r6.json",
                        "{\"direction\": \"d\", \"hidden_size\": 4, \"effects\": {\"intended\": \"i\"}}",
                        "'mode' must be \"project\" or \"add\"");
        load_expect_err("mode wrong", "r7.gguf", gguf, "r7.json",
                        "{\"direction\": \"d\", \"mode\": \"multiply\", \"hidden_size\": 4, "
                        "\"effects\": {\"intended\": \"i\"}}",
                        "'mode' must be \"project\" or \"add\"");
        load_expect_err("dir wrong", "r8.gguf", gguf, "r8.json",
                        "{\"direction\": \"d\", \"mode\": \"add\", \"hidden_size\": 4, \"effects\": {\"intended\": "
                        "\"i\"}, \"dir\": \"shared\"}",
                        "dir 'shared' is not supported");
        // checkpoint identity (sidecar side)
        load_expect_err("hidden_size mismatch", "r9.gguf", gguf, "r9.json",
                        "{\"direction\": \"d\", \"mode\": \"add\", \"hidden_size\": 8, "
                        "\"effects\": {\"intended\": \"i\"}}",
                        "was measured on another checkpoint (hidden_size 8, this checkpoint 4)");
        // tensor table
        {
            Cv c;
            c.layers = {{3, std::vector<float>{1, 0, 0, 0}}};
            c.layer_count = 1;
            c.extra_tensors = {{"other", {4}, 0, 16}};
            load_expect_err("unexpected tensor", "r10.gguf", cv_bytes(c), "r10.json", sidecar_add(sha256(cv_bytes(c))),
                             "unexpected tensor 'other' (only direction.<L>)");
        }
        {
            Cv c;
            c.layers = {{3, std::vector<float>{1, 0, 0, 0}}};
            c.layer_count = 1;
            c.extra_tensors = {{"direction.3", {4}, 0, 16}};
            load_expect_err("two directions, one layer", "r11.gguf", cv_bytes(c), "r11.json",
                             sidecar_add(sha256(cv_bytes(c))), "two directions for layer 3");
        }
        {
            Cv c;
            c.layers = {{3, std::vector<float>{1, 0, 0, 0}}};
            c.layer_count = 1;
            c.tensor_type = 1;  // F16
            load_expect_err("not F32", "r12.gguf", cv_bytes(c), "r12.json", sidecar_add(sha256(cv_bytes(c))),
                             "direction.3 is not F32");
        }
        {
            Cv c;
            c.extra_tensors = {{"direction.3", {4, 4}, 0, 0}};  // 2-D
            load_expect_err("not 1-D", "r13.gguf", cv_bytes(c), "r13.json", sidecar_add(sha256(cv_bytes(c))),
                             "direction.3 is not 1-D [H]");
        }
        {
            Cv c;
            c.layers = {{3, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8}}};  // 8 values, hidden 4
            c.layer_count = 1;
            load_expect_err("tensor width mismatch", "r14.gguf", cv_bytes(c), "r14.json",
                             sidecar_add(sha256(cv_bytes(c))), "direction.3 has 8 values, hidden size 4");
        }
        {
            Cv c;
            c.layers = {{3, std::vector<float>{1, 0, 0, 0}}};
            c.layer_count = 2;
            std::string z = cv_bytes(c);
            z.erase(z.size() - 4);  // the second direction loses its last float
            load_expect_err("data truncated", "r15.gguf", z, "r15.json", sidecar_add(sha256(z)), "data truncated");
        }
        {
            Cv c;
            c.layers = {};  // no direction tensors at all
            load_expect_err("no directions", "r16.gguf", cv_bytes(c), "r16.json", sidecar_add(sha256(cv_bytes(c))),
                             "no direction tensors");
        }
        {
            Cv c;
            c.layers = {{3, std::vector<float>{1, 0, 0, 0}}};
            c.layers[5] = {0, 1, 0, 0};  // a gap at layer 4
            c.layer_count = 2;
            load_expect_err("layers not contiguous", "r17.gguf", cv_bytes(c), "r17.json",
                             sidecar_add(sha256(cv_bytes(c))), "layers not contiguous (direction.4 missing in 3..5)");
        }
        {
            Cv c;
            c.layers = {{3, std::vector<float>{1, 0, 0, 0}}};
            c.layers[4] = {0, 1, 0, 0};
            c.layers[5] = {0, 0, 1, 0};
            c.layers[6] = {0, 0, 0, 1};  // layer 6 of a 6-layer checkpoint
            c.layer_count = 4;
            load_expect_err("beyond the checkpoint", "r18.gguf", cv_bytes(c), "r18.json",
                             sidecar_add(sha256(cv_bytes(c))), "direction.6, this checkpoint has layers 0..5");
        }
        {
            Cv c;
            c.layers = {{3, std::vector<float>{1, 0, 0, 0}}};
            c.layers[4] = {0, 2, 0, 0};
            c.layer_count = 3;  // the file has 2
            load_expect_err("layer_count wrong", "r19.gguf", cv_bytes(c), "r19.json",
                             sidecar_add(sha256(cv_bytes(c))), "controlvector.layer_count 3 != the 2 directions of the file");
        }
        {
            Cv c;
            c.layers = {{3, std::vector<float>{1, 0, 0, 0}}};
            c.layers[4] = {0, 2, 0, 0};
            c.layer_count = -1;  // the kv is absent
            load_expect_err("layer_count missing", "r20.gguf", cv_bytes(c), "r20.json",
                             sidecar_add(sha256(cv_bytes(c))), "controlvector.layer_count missing");
        }
        // integrity and the per-mode defaults
        load_expect_err("sha mismatch", "r21.gguf", gguf, "r21.json",
                        "{\"direction\": \"d\", \"mode\": \"add\", \"hidden_size\": 4, "
                        "\"effects\": {\"intended\": \"i\"}, "
                        "\"vector_file_sha256\": \"0000000000000000000000000000000000000000000000000000000000000000\"}",
                        "sha256 " + sha + " != sidecar vector_file_sha256");
        {
            // a plain sidecar (no modes), the basis of the per-mode default checks
            const std::string plain = "{\"direction\": \"d\", \"mode\": \"add\", \"hidden_size\": 4, "
                                      "\"effects\": {\"intended\": \"i\"}, \"vector_file_sha256\": \"" +
                                      sha + "\"";
            load_expect_err("modes key not add/project", "r22.gguf", gguf, "r22.json",
                             plain + ", \"modes\": {\"x\": {}}}", "modes key 'x' is not add or project");
            load_expect_err("modes repeats the default", "r23.gguf", gguf, "r23.json",
                             plain + ", \"modes\": {\"add\": {\"scale\": 2}}}", "modes.add repeats the default mode");
            load_expect_err("layer_range outside the file", "r24.gguf", gguf, "r24.json",
                             plain + ", \"layer_range\": [0, 2]}", "layer_range [0, 2] lies outside the file's layers 3..4");
            load_expect_err("layer_range empty", "r25.gguf", gguf, "r25.json",
                             plain + ", \"layer_range\": [4, 3]}", "layer_range [4, 3] is empty");
            load_expect_err("layer_range beyond the checkpoint", "r26.gguf", gguf, "r26.json",
                             plain + ", \"layer_range\": [3, 6]}", "layer_range ends at 6, this checkpoint has layers 0..5");
            load_expect_err("per_layer_strength key", "r27.gguf", gguf, "r27.json",
                             plain + ", \"per_layer_strength\": {\"9\": 1}}",
                             "per_layer_strength key '9' outside the file's layers or not a number");
            load_expect_err("project negative scale", "r28.gguf", gguf, "r28.json",
                             "{\"direction\": \"d\", \"mode\": \"project\", \"hidden_size\": 4, "
                             "\"effects\": {\"intended\": \"i\"}, \"scale\": -1, \"vector_file_sha256\": \"" + sha + "\"}",
                             "project mode needs strength >= 0 (layer 3: -1.000000)");
        }
        {
            Cv c;
            c.layers = {{3, std::vector<float>{INFINITY, 0, 0, 0}}};
            c.layer_count = 1;
            load_expect_err("non-finite direction", "r29.gguf", cv_bytes(c), "r29.json",
                             "{\"direction\": \"d\", \"mode\": \"add\", \"hidden_size\": 4, \"effects\": {\"intended\": \"i\"}, "
                             "\"vector_file_sha256\": \"" +
                             sha256(cv_bytes(c)) + "\"}",
                             "direction.3 has a non-finite value");
        }
    }

    // ============================ 5. steer_load with a checkpoint (model_dir) =========================
    // the first call with a non-empty model_dir pins QE_STEER_MODEL_CHECK (here the default: on)

    {
        const std::string mdir = dir + "/m";
        mkdir(mdir.c_str(), 0755);
        wr(mdir + "/config.json", "{\"hidden_size\": " + std::to_string(H) + ", \"qengine_checkpoint\": \"ckpt-777\"}");
        qsteer::SteerSpec r;
        if (expect_load_ok("model match", [&] { return qsteer::steer_load(dir + "/v.gguf", "", H, LY, mdir); }, &r))
            EXPECT(r.name == "vec");
    }
    {
        const std::string bad = dir + "/mhidden";
        mkdir(bad.c_str(), 0755);
        wr(bad + "/config.json", "{\"hidden_size\": 8}");
        expect_err("config hidden mismatch", [&] { qsteer::steer_load(dir + "/v.gguf", "", H, LY, bad); },
                   "engine hidden size 4 != config.json 8");
    }
    {
        const std::string iddir = dir + "/mid";
        mkdir(iddir.c_str(), 0755);
        wr(iddir + "/config.json", "{\"hidden_size\": " + std::to_string(H) + ", \"qengine_checkpoint\": \"ckpt-777\"}");
        const std::string side = "{\"name\": \"vec\", \"direction\": \"d\", \"mode\": \"add\", \"hidden_size\": 4, "
                                  "\"effects\": {\"intended\": \"i\"}, \"vector_file_sha256\": \"" + sha +
                                  "\", \"compatibility\": {\"model\": \"other-999\"}}";
        wr(dir + "/cm.gguf", gguf);
        wr(dir + "/cm.json", side);
        expect_err("compatibility mismatch", [&] { qsteer::steer_load(dir + "/cm.gguf", "", H, LY, iddir); },
                   "was measured on another checkpoint (compatibility.model 'other-999', this checkpoint id 'ckpt-777'; "
                   "QE_STEER_MODEL_CHECK=0 skips this check)");
        // a list of acceptable checkpoint names
        const std::string side2 = "{\"name\": \"vec\", \"direction\": \"d\", \"mode\": \"add\", \"hidden_size\": 4, "
                                   "\"effects\": {\"intended\": \"i\"}, \"vector_file_sha256\": \"" + sha +
                                   "\", \"compatibility\": {\"model\": [\"a\", \"ckpt-777\"]}}";
        wr(dir + "/cl.gguf", gguf);
        wr(dir + "/cl.json", side2);
        qsteer::SteerSpec r;
        if (expect_load_ok("compatibility list", [&] { return qsteer::steer_load(dir + "/cl.gguf", "", H, LY, iddir); }, &r))
            EXPECT(r.name == "vec");
        // the text_config fallback of config.json
        const std::string tcdir = dir + "/mtc";
        mkdir(tcdir.c_str(), 0755);
        wr(tcdir + "/config.json", "{\"text_config\": {\"hidden_size\": " + std::to_string(H) +
                                   "}, \"qengine_checkpoint\": \"ckpt-777\"}");
        qsteer::SteerSpec r2;
        if (expect_load_ok("text_config", [&] { return qsteer::steer_load(dir + "/cl.gguf", "", H, LY, tcdir); }, &r2))
            EXPECT(r2.name == "vec");
    }
    {
        // no qengine_checkpoint id in config.json: the checkpoint directory name decides
        const std::string dndir = dir + "/ckpt-777";
        mkdir(dndir.c_str(), 0755);
        wr(dndir + "/config.json", "{\"hidden_size\": " + std::to_string(H) + "}");
        const std::string side = "{\"name\": \"vec\", \"direction\": \"d\", \"mode\": \"add\", \"hidden_size\": 4, "
                                  "\"effects\": {\"intended\": \"i\"}, \"vector_file_sha256\": \"" + sha +
                                  "\", \"compatibility\": {\"model\": \"ckpt-777\"}}";
        wr(dir + "/dn.gguf", gguf);
        wr(dir + "/dn.json", side);
        qsteer::SteerSpec r;
        if (expect_load_ok("dir name match", [&] { return qsteer::steer_load(dir + "/dn.gguf", "", H, LY, dndir); }, &r))
            EXPECT(r.name == "vec");
        const std::string side2 = "{\"direction\": \"d\", \"mode\": \"add\", \"hidden_size\": 4, "
                                   "\"effects\": {\"intended\": \"i\"}, \"vector_file_sha256\": \"" + sha +
                                   "\", \"compatibility\": {\"model\": \"nope\"}}";
        wr(dir + "/dn2.gguf", gguf);
        wr(dir + "/dn2.json", side2);
        expect_err("dir name mismatch", [&] { qsteer::steer_load(dir + "/dn2.gguf", "", H, LY, dndir); },
                   "was measured on another checkpoint (compatibility.model 'nope', this checkpoint directory 'ckpt-777'");
    }
    {
        const std::string nodir = dir + "/mnoconfig";
        mkdir(nodir.c_str(), 0755);
        expect_err("config.json missing", [&] { qsteer::steer_load(dir + "/v.gguf", "", H, LY, nodir); },
                   "cannot open " + nodir + "/config.json");
    }
    {
        // QE_STEER_MODEL_CHECK=0 in a fresh process: the compatibility check is skipped (in this process the static
        // is pinned to the default, so the same mismatch above was refused)
        const std::string idddir = dir + "/mid";
        const std::string side = "{\"name\": \"vec\", \"direction\": \"d\", \"mode\": \"add\", \"hidden_size\": 4, "
                                  "\"effects\": {\"intended\": \"i\"}, \"vector_file_sha256\": \"" + sha +
                                  "\", \"compatibility\": {\"model\": \"WRONG\"}}";
        wr(dir + "/fw.gguf", gguf);
        wr(dir + "/fw.json", side);
        // an exec, not a fork: a fork would inherit this process' already-pinned QE_STEER_MODEL_CHECK static
        const pid_t pid = fork();
        if (pid == 0) {
            setenv("QE_STEER_MODEL_CHECK", "0", 1);
            execl("/proc/self/exe", "steer_unit", "--steer-model-check-0", (dir + "/fw.gguf").c_str(), idddir.c_str(),
                   (char*)nullptr);
            _exit(127);
        }
        int st = 0;
        waitpid(pid, &st, 0);
        EXPECT(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    }

    // ============================ 6. steer_load_env =====================================================

    {
        const std::string ed = dir + "/env";
        mkdir(ed.c_str(), 0755);
        Cv ca;
        ca.layers = {{3, std::vector<float>{1, 0, 0, 0}}};
        ca.layers[4] = {0, 1, 0, 0};
        ca.layer_count = 2;
        const std::string ga = cv_bytes(ca);
        Cv cb;
        cb.layers = {{3, std::vector<float>{1, 0, 0, 0}}};
        cb.layers[4] = {0, 0, 1, 0};
        cb.layer_count = 2;
        const std::string gb = cv_bytes(cb);
        wr(ed + "/a.gguf", ga);
        wr(ed + "/a.json", sidecar_min("alpha", sha256(ga)));
        wr(ed + "/b.gguf", gb);
        wr(ed + "/b.json", sidecar_min("beta", sha256(gb)));
        std::string bad(16, '\xAB');
        wr(ed + "/c.gguf", bad);
        wr(ed + "/c.json", sidecar_min("gamma", "0"));
        const std::string emeta = dir + "/meta";
        mkdir(emeta.c_str(), 0755);
        wr(emeta + "/d.gguf", ga);
        wr(emeta + "/d-sidecar.json", sidecar_min("delta", sha256(ga)));

        // QE_STEER_DIR alone: the loadable vectors in sorted order, the corrupt one dropped, no default
        setenv("QE_STEER_DIR", ed.c_str(), 1);
        {
            int def = -99;
            std::vector<qsteer::SteerSpec> v = qsteer::steer_load_env(H, LY, "", &def);
            EXPECT(v.size() == 2 && def == -1);
            if (v.size() == 2) EXPECT(v[0].name == "alpha" && v[1].name == "beta");
            const auto& d = qsteer::steer_dropped();
            EXPECT(d.size() == 1 && d[0].first == ed + "/c.gguf" && d[0].second.find("bad magic") != std::string::npos);
        }
        // QE_STEER_DEFAULT picks among them; "off" is an explicit no-default
        setenv("QE_STEER_DEFAULT", "beta", 1);
        {
            int def = -99;
            (void)qsteer::steer_load_env(H, LY, "", &def);
            EXPECT(def == 1);
        }
        setenv("QE_STEER_DEFAULT", "off", 1);
        {
            int def = -99;
            (void)qsteer::steer_load_env(H, LY, "", &def);
            EXPECT(def == -1);
        }
        setenv("QE_STEER_DEFAULT", "gamma", 1);  // not loaded, not dropped: a plain refusal
        expect_err("default unknown", [&] { int def; qsteer::steer_load_env(H, LY, "", &def); },
                   "QE_STEER_DEFAULT 'gamma' is not a loaded vector (loaded: alpha, beta)");
        setenv("QE_STEER_DEFAULT", "c", 1);  // the name of the dropped vector: the drop reason is appended
        expect_err("default is the dropped one", [&] { int def; qsteer::steer_load_env(H, LY, "", &def); },
                   "is not a loaded vector (loaded: alpha, beta): steering:");
        unsetenv("QE_STEER_DEFAULT");
        // a lone QE_STEER file: it must load, and it is the default
        unsetenv("QE_STEER_DIR");
        setenv("QE_STEER", (ed + "/a.gguf").c_str(), 1);
        {
            int def = -99;
            std::vector<qsteer::SteerSpec> v = qsteer::steer_load_env(H, LY, "", &def);
            EXPECT(v.size() == 1 && v[0].name == "alpha" && def == 0);
        }
        setenv("QE_STEER", (ed + "/c.gguf").c_str(), 1);
        expect_err("QE_STEER broken", [&] { int def; qsteer::steer_load_env(H, LY, "", &def); },
                   "QE_STEER " + ed + "/c.gguf cannot be used: ");
        // QE_STEER_META: the sidecar does not have to sit next to the file
        setenv("QE_STEER", (emeta + "/d.gguf").c_str(), 1);
        setenv("QE_STEER_META", (emeta + "/d-sidecar.json").c_str(), 1);
        {
            int def = -99;
            std::vector<qsteer::SteerSpec> v = qsteer::steer_load_env(H, LY, "", &def);
            EXPECT(v.size() == 1 && v[0].name == "delta" && def == 0);
        }
        unsetenv("QE_STEER");
        unsetenv("QE_STEER_META");
        // two vectors with the same name: the second is dropped, the server keeps the first
        const std::string dd = dir + "/dup";
        mkdir(dd.c_str(), 0755);
        wr(dd + "/e.gguf", ga);
        wr(dd + "/e.json", sidecar_min("dup", sha256(ga)));
        wr(dd + "/f.gguf", gb);
        wr(dd + "/f.json", sidecar_min("dup", sha256(gb)));
        setenv("QE_STEER_DIR", dd.c_str(), 1);
        {
            int def = -99;
            std::vector<qsteer::SteerSpec> v = qsteer::steer_load_env(H, LY, "", &def);
            const auto& dropped = qsteer::steer_dropped();
            EXPECT(v.size() == 1 && dropped.size() == 1);
            if (dropped.size() == 1) EXPECT(dropped[0].second.find("two vectors named 'dup'") != std::string::npos);
        }
        // an empty or unreadable QE_STEER_DIR is dropped with a warning, not fatal
        const std::string em = dir + "/empty";
        mkdir(em.c_str(), 0755);
        setenv("QE_STEER_DIR", em.c_str(), 1);
        {
            int def = -99;
            std::vector<qsteer::SteerSpec> v = qsteer::steer_load_env(H, LY, "", &def);
            const auto& dropped = qsteer::steer_dropped();
            EXPECT(v.empty() && def == -1 && dropped.size() == 1 && dropped[0].second == "no *.gguf in QE_STEER_DIR");
        }
        setenv("QE_STEER_DIR", (dir + "/nosuch").c_str(), 1);
        {
            int def = -99;
            std::vector<qsteer::SteerSpec> v = qsteer::steer_load_env(H, LY, "", &def);
            const auto& dropped = qsteer::steer_dropped();
            EXPECT(v.empty() && dropped.size() == 1 && dropped[0].second == "cannot open QE_STEER_DIR");
        }
        unsetenv("QE_STEER_DIR");
    }

    (void)system(("rm -rf " + dir).c_str());
    printf(fails ? "FAILED %d\n" : "ok\n", fails);
    return fails != 0;
}
