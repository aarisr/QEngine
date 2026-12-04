// [srv-gptoss-capi] The pure part of the sampled decode head (gptoss_sample.cuh), host-compilable: the splitmix noise
// (samp_mix / samp_gumbel), the score the kernels round to (samp_score), the per-token penalty lookup (samp_pen) and
// the per-row parameter block the kernels read (SampParam). gptoss_sample.cuh includes this file, so the kernels call
// the very functions the CPU unit test (tests/gptoss_sample_unit.cpp) characterises. The callers guarantee sp->pen
// >= 1 before a samp_pen call (the kernels guard it with `if (sp->pen ...)`); sp->pen = 0 means no penalty row.
// Host builds map the functions to plain inline (QE_GS_HD); on the host, samp_score rounds once like the device's
// __fmaf_rn (the C library's fmaf is the same IEEE fma with round-to-nearest).
#pragma once
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define QE_GS_HD __host__ __device__ __forceinline__
#else
#define QE_GS_HD inline
#endif

namespace gptoss {

constexpr int SAMP_K = 64, SAMP_ROWS = 2048, SAMP_NTOK = 200019;
constexpr int SAMP_OUT = 4 + 2 * SAMP_K;   // floats of the per-card result
struct SampParam {
    float inv_t;
    unsigned seed_lo, seed_hi;
    int cands;   // 0: the Gumbel draw only (plain temperature); 1: also M, S, the 64 largest and the logits on the host
    int draw;    // 1: Gumbel-max draw; 0: argmax (greedy row)
    // [gptoss-rel2-penalty] presence / frequency penalty of the row's sequence: pen = 1 + its slot (0: none). The slot's
    // penalty row pen[slot][vn] of every card holds, per token, presence * (c > 0) + frequency * c of the reply so far
    // (made on the host, Engine::pen_reset); the token this step feeds (the reply's newest) comes with the step:
    // pen_id / pen_val, stored into the row by the thread that owns the token. A penalised logit is l - pen in fp32,
    // taken before the temperature (OpenAI's definition); the bounds of the two-stage head get the same subtraction
    // (rounding is monotone, so lo - p <= l - p <= hi - p holds bit for bit).
    int pen, pen_id;
    float pen_val;
};
// the penalty of token i (global id gid) of the row with params sp (pen row base: the card's [slots][vn])
QE_GS_HD float samp_pen(const SampParam* sp, float* pen, int vn, int i, int gid, bool store) {
    float* q = pen + (size_t)(sp->pen - 1) * vn + i;
    if (gid == sp->pen_id) {
        if (store) *q = sp->pen_val;
        return sp->pen_val;
    }
    return *q;
}

QE_GS_HD unsigned long long samp_mix(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
// Gumbel noise of token `id` at sequence position `pos` (the reply's seed): the same seed and position give the same draw
QE_GS_HD float samp_gumbel(unsigned long long seed, int pos, int id) {
    const unsigned long long x = samp_mix(seed ^ samp_mix(((unsigned long long)(unsigned)pos << 32) | (unsigned)id));
    // 23 bits: u in [2^-24, 1 - 2^-24], exact in float (24 bits rounded 1 - 2^-25 up to 1.0: log(1) = 0 made the noise
    // +inf, and that token won the draw: ~1 % of the sampled steps picked a uniformly random token)
    const float u = ((float)(x >> 41) + 0.5f) * (1.0f / 8388608.0f);
    return -logf(-logf(u));
}

// score of a token in the Gumbel-max draw: one fused multiply-add, the same in the full head (k_samp_a) and in the
// screen's bounds (k_lm_gnoise), so a bound and the exact score are rounded by the same monotone function. fmaf is
// the single-rounding IEEE fma on host and device alike (the device builtin of __fmaf_rn), so the host build and the
// kernels round to the same bits
// (-DGPTOSS_SCORE_PLAIN: the expression k_samp_a had before round 15, for the check that seeded outputs did not move)
#ifdef GPTOSS_SCORE_PLAIN
QE_GS_HD float samp_score(float x, float it, float g) { return x * it + g; }
#else
QE_GS_HD float samp_score(float x, float it, float g) { return fmaf(x, it, g); }
#endif
}  // namespace gptoss

#undef QE_GS_HD
