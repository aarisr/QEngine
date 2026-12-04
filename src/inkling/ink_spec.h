// The spec-decode decisions of the inkling engine (ink.cu / ink_draft.cuh / ink_rows.cuh): pure, host-compilable,
// characterised by tests/ink_spec_unit.cpp (run_cpu.sh g++ list). The GPU call sites call these directly.
#pragma once
#include <algorithm>
#include "ink.h"

#ifdef __CUDACC__
#define QE_HD __host__ __device__ __forceinline__
#else
#define QE_HD inline
#endif

namespace ink {

// k_accept (ink_rows.cuh): the rows [f, end) of segment z, row f carries the anchor; arg[j] = the target greedy
// token after row j. acc = the largest m with d_1..d_m == arg[f..f+m-1], ending at the first stop token (the output
// ends there, so no row past it is committed).
QE_HD int accept_len(const int* toks, const int* arg, int f, int end, int stop) {
    int m = 0;
    while (f + m + 1 < end && toks[f + m + 1] == arg[f + m] && arg[f + m] != stop) m++;
    return m;
}

// the drafter's confidence stop (ink_draft.cuh): stop [tau, kmin] is decided before draft j + 1 once the running
// product of prob[1..j] < tau and j + 1 > kmin - 1
QE_HD bool mk_skip(const float* stop, const float* prob, int j) {
    if (!stop || j + 1 <= (int)stop[1] - 1) return false;
    float p = 1.f;
    for (int i = 1; i <= j; i++) p *= prob[i];
    return p < stop[0];
}

// spec_step_raw (ink.cu): clamp the requested rows k (signed: < 0 adaptive, the request is -k) to the context
// room and the attention-form thresholds (tb_min / tbl_min: a verify step stays on one side of each); the sign is
// kept, k == -1 -> 1 (one row is a plain step)
QE_HD int spec_clamp_k(int k, int room, int pos, int tb_min, int tbl_min) {
    if (k < 0) k = -std::min(-k, std::max(room, 1));
    else k = std::min(k, std::max(room, 1));
    if (k == -1) k = 1;
    for (int t0 : {tb_min - 1, tbl_min - 1}) {
        const int ak = k < 0 ? -k : k;
        if (t0 > 0 && pos < t0 && pos + ak > t0) k = k < 0 ? -std::max(t0 - pos, 1) : std::max(t0 - pos, 1);
        if (k == -1) k = 1;
    }
    return k;
}

// spec_step_raw (ink.cu), k < 0 drafted branch: the verify rows of the drafted block. The confidence trim (rows
// while the running product of hdp >= tau), the tau1 one-row rule (first draft unlikely), and the expected-tokens
// cap (k where E[k] / e_tv[k] beats the plain rate pol_m / e_tp). kcap: the cap changed k (st_kcap); plain: the cap
// took k to 1 (a plain step, not a one-row verify). kmax = min(-k, VR).
QE_HD int spec_pick_k(const float* hdp, int kmax, int kmin, float tau, float tau1, bool pol, int pos, int pol_min,
                      double e_tp, const double* e_tv, double pol_m, bool* kcap, bool* plain) {
    *kcap = false;
    *plain = false;
    int m = 0;
    float pr = 1.f;
    while (m < kmax - 1) {
        pr *= hdp[m + 1];
        if (pr < tau) break;
        m++;
    }
    int k = std::max(std::min(kmin, kmax), 1 + m);
    if (tau1 > 0.f && hdp[1] < tau1) k = 1;   // first draft unlikely: a one-row verify
    if (pol && pos >= pol_min && e_tp > 0 && e_tv[k] > 0) {
        double E[VR + 1], c = 1.0;
        E[1] = 1.0;
        for (int j = 2; j <= k; j++) E[j] = E[j - 1] + (c *= hdp[j - 1]);
        if (E[k] / e_tv[k] < pol_m / e_tp) {
            int kb = 1;
            double best = pol_m / e_tp;   // k = 1 -> a one-row verify
            for (int j = 2; j < k; j++)
                if (e_tv[j] > 0 && E[j] / e_tv[j] > best) best = E[j] / e_tv[kb = j];
            *kcap = kb != k;
            k = kb;
            *plain = k == 1;
        }
    }
    return k;
}
}  // namespace ink
#undef QE_HD
