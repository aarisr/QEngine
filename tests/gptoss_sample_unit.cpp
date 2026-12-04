// CPU unit test of the pure part of the gpt-oss sampled decode head (src/gptoss/gptoss_sampcore.h, the code the
// kernels of gptoss_sample.cuh run — the .cuh includes the header, so what is characterised here is what the
// kernels call): the splitmix noise mix (exact values — any moved constant moves every seeded draw — and no
// collisions), the Gumbel noise (the same (seed, position, id) always redraws the same noise, distinct across the
// tokens of a step, finite and in the range the 24-bit u allows), the score (one fused multiply-add: equal to the C
// library's fmaf on a grid, on values where it differs from double rounding), and the penalty lookup (the slot's row,
// the step's token carries its value, store writes it). The callers guarantee sp->pen >= 1 before samp_pen (the
// kernels guard `if (sp->pen ...)`); pen = 0 (no penalty) is never passed.
// Built by run_cpu.sh (docker, g++) or: g++ -O2 -std=c++20 -Isrc tests/gptoss_sample_unit.cpp -o /tmp/gsu && /tmp/gsu
#include "gptoss/gptoss_sampcore.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <unordered_set>
using namespace gptoss;

static int fails = 0;
#define EXPECT(c)                                                                             \
    do {                                                                                      \
        if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; }   \
    } while (0)
static unsigned fbits(float f) {
    unsigned u;
    std::memcpy(&u, &f, 4);
    return u;
}

int main() {
    // --- samp_mix: the splitmix64 finalizer with the golden-ratio offset; exact values and a permutation (no
    // collisions on 2^16 inputs: the mix keeps the Gumbel inputs distinct per (position, token))
    EXPECT(samp_mix(0) == 0xE220A8397B1DCDAFULL);
    EXPECT(samp_mix(1) == 0x910A2DEC89025CC1ULL);
    EXPECT(samp_mix(42) == 0xBDD732262FEB6E95ULL);
    EXPECT(samp_mix(0xDEADBEEFULL) == 0x4ADFB90F68C9EB9BULL);
    {
        std::unordered_set<unsigned long long> seen;
        for (unsigned long long x = 0; x < (1ull << 16); x++) seen.insert(samp_mix(x));
        EXPECT(seen.size() == (size_t)(1 << 16));
    }
    // --- samp_gumbel: exact bits pin the mix chain and the 24-bit u; deterministic per (seed, position, id); every
    // draw finite and inside (-log(24 ln 2), 24 ln 2 + 2^-23] = (-2.812, 16.636), the image of u in [2^-24, 1 - 2^-24]
    EXPECT(fbits(samp_gumbel(0, 0, 0)) == 0x3F59D5B5u);
    EXPECT(fbits(samp_gumbel(0, 0, 10)) == 0xBF5D0606u);
    EXPECT(fbits(samp_gumbel(1, 0, 0)) == 0xBF9BED8Cu);
    EXPECT(fbits(samp_gumbel(1234, 57, 200018)) == 0x3E3FBF64u);
    EXPECT(samp_gumbel(7, 41, 999) == samp_gumbel(7, 41, 999));
    {
        float lo = 1e30f, hi = -1e30f;
        for (unsigned long long s : {0ull, 1ull, 1234ull})
            for (int p = 0; p < 100; p++)
                for (int id = 0; id < 500; id++) {
                    const float g = samp_gumbel(s, p, id);
                    EXPECT(std::isfinite(g) && g > -2.812f && g < 16.636f);
                    if (g < lo) lo = g;
                    if (g > hi) hi = g;
                }
        printf("gumbel range over 150000 draws: [%g, %g]\n", lo, hi);
    }
    {   // the same (seed, position) gives distinct noise across the tokens (a step's draw is per token, not per row)
        std::unordered_set<unsigned> seen;
        for (int id = 0; id < 2000; id++) seen.insert(fbits(samp_gumbel(1234ull, 57, id)));
        EXPECT(seen.size() == 2000u);
    }
    // --- samp_score: one fused multiply-add, the bits the device's __fmaf_rn rounds to: equal to the C library's
    // fmaf (the same IEEE fma, round-to-nearest) on the whole grid, and on a value pair where double rounding differs
    // from single rounding (a regression to a plain x * it + g shows up here)
    {
        int bad = 0;
        for (int a = -1000; a <= 1000; a++)
            for (int b = 0; b < 100; b++)
                for (int c = -100; c <= 100; c++) {
                    const float x = (float)a * 0.001f, it = (float)b * 0.01f, g = (float)c * 0.01f;
                    if (samp_score(x, it, g) != fmaf(x, it, g)) bad++;
                }
        EXPECT(bad == 0);
    }
    {
        const float x = 0x1.99999ap-4f, it = 0x1.581062p-6f, g = 0x1.ad7f2ap-24f;
        EXPECT(fmaf(x, it, g) != (x * it) + g);   // the pair separates the two roundings
        EXPECT(samp_score(x, it, g) == fmaf(x, it, g));
    }
    // --- samp_pen: the slot's row (pen = slot + 1), the step's token (pen_id) carries its value, store writes it
    // into the row, other tokens read the row; a different slot reads a different row
    {
        const int vn = 4;
        float pen[3][4] = {{1.f, 2.f, 3.f, 4.f}, {5.f, 6.f, 7.f, 8.f}, {9.f, 10.f, 11.f, 12.f}};
        SampParam sp{1.f, 0, 0, 0, 1, 2, 1, 99.f};   // slot 1 (pen = 2)
        EXPECT(samp_pen(&sp, pen[0], vn, 0, 0, false) == 5.f);
        EXPECT(samp_pen(&sp, pen[0], vn, 0, 1, false) == 99.f);
        EXPECT(pen[1][0] == 5.f);                    // store = false leaves the row
        samp_pen(&sp, pen[0], vn, 0, 1, true);
        EXPECT(pen[1][0] == 99.f);
        EXPECT(pen[0][0] == 1.f && pen[2][3] == 12.f);
        sp.pen = 3;                                  // slot 2 (pen = 3)
        EXPECT(samp_pen(&sp, pen[0], vn, 3, 3, false) == 12.f);
    }
    // --- the layout the kernels and the host share (SAMP_OUT floats of the per-card result, the 64 largest, ...)
    EXPECT(SAMP_K == 64 && SAMP_OUT == 4 + 2 * SAMP_K && SAMP_NTOK == 200019 && SAMP_ROWS == 2048);
    printf(fails ? "FAILED %d\n" : "ok\n", fails);
    return fails != 0;
}
