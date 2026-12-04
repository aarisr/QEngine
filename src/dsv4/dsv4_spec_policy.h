// The spec-decode decisions of the dsv4 engine (src/dsv4/dsv4.cu): pure, host-compilable,
// characterised by tests/dsv4_spec_policy_unit.cpp (run_cpu.sh g++ list). The GPU call sites call these directly.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>

namespace dsv4spec {

// decode_spec: the confidence-gated block length — the leading drafts while the running product of their
// sigmoid confidences stays >= tau; tau <= 0 verifies all n drafts.
inline int conf_len(const float* conf, int n, float tau) {
    if (tau <= 0) return n;
    float cp = 1.f;
    int k = 0;
    while (k < n && (cp *= 1.f / (1.f + expf(-conf[k]))) >= tau) k++;
    return k;
}

// decode_spec: the lookup's drafts replace DSpark's when they are longer and agree on the first token.
inline bool use_lookup(int nlk, int nd, int lk0, int draft0) { return nlk > nd && (nd == 0 || lk0 == draft0); }

// decode_spec [dsv4-dec3-cap]: the shorter block when a cap is set (honest statistics).
inline int cap_len(int nd, int cap) { return cap > 0 ? std::min(nd, cap - 1) : nd; }

// decode_spec: the greedy acceptance — the leading drafts that match the verify head row by row.
inline int accept_greedy(const int* draft, const int* verify, int nd) {
    int a = 0;
    while (a < nd && draft[a] == verify[a]) a++;
    return a;
}

// decode_spec: stop at the first EOS (nothing after it is output or kept); returns the new accepted count.
inline int eos_cut(const int* g, int a, int eos) {
    for (int j = 0; j < a; j++)
        if (g[j] == eos) { a = j; break; }
    return a;
}

// decode_spec: the draft-block size clamp (both dspark_n sites).
inline int block_cap(int n) { return std::max(1, std::min(5, n)); }

// rollback(): the per-source decision — the compressed-KV clamp, the tail row count and the sv row to copy
// (-1: none). copy is true exactly where the original `if (odd)` block ran (copy_row may be out of range then:
// the DCHECK stays at the call site); the two cudaMemcpyAsync copies stay there too.
struct RollbackPlan {
    int tc;
    int tail_n;
    int copy_row;
    bool copy;
};
inline RollbackPlan rollback_plan(int L, int ratio, int tc, int tail_n, int sv_base, int sv_m) {
    if (ratio == 1) return {std::min(tc, L), tail_n, -1, false};
    tc = std::min(tc, L / 2);
    int odd = L % 2;
    if (odd && tail_n == 1 && sv_base + sv_m - 1 == L - 1) return {tc, 1, -1, false};   // the tail already holds L - 1
    return {tc, odd, odd ? L - 1 - sv_base : -1, odd != 0};
}

// decode_spec: room for a block of `rows` drafts at position `pos` (all the operands are int, as in the engine).
inline bool spec_room(int pos, int rows, int maxctx) { return pos + rows + 1 + 5 <= maxctx; }
}  // namespace dsv4spec
