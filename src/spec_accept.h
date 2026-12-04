// The pure acceptance arithmetic of the speculative-decode kernels (spec.cu accept_kernel /
// accept_tree_kernel, sample.cu accept_greedy_dev), header-only so tests/spec_accept_unit.cpp pins
// it on the CPU: the one-thread kernels are now one-line calls into it. SpecState lives here with
// the arithmetic: plain int* fields, no CUDA types.
#pragma once
#ifdef __CUDACC__
#define QE_SPEC_HD __host__ __device__ __forceinline__
#else
#define QE_SPEC_HD inline
#endif

// Device-side speculative decoding bookkeeping (MTP drafts). Every GPU runs the same kernels
// on identical inputs, so all GPUs agree on acceptance without host round trips.
struct SpecState {
    int* tokens = nullptr;    // [k+1] main-model input: last token + k drafts (== Worker::tokens_)
    int* pos = nullptr;       // main-model position of tokens[0]
    int* out = nullptr;       // [k+1] main-model argmax per input row
    int* emit = nullptr;      // [1 + k+1]: count, tokens   (read by the host)
    int* acc = nullptr;       // accepted draft count a
    int* mtp_tok = nullptr;   // [k+1] MTP input tokens
    int* mtp_pos = nullptr;   // MTP position of mtp_tok[0]
    int* mtp_out = nullptr;   // [k+1] MTP argmax per row
    int* hrow = nullptr;      // row of the hidden-state source the next MTP pass starts from
    int* drafts = nullptr;    // [k]
    int eos0 = -1, eos1 = -1; // end-of-turn ids: acceptance stops after one
};

namespace qe_spec {

// Greedy acceptance: a = #leading drafts matching the model (never past an emitted end-of-turn
// token: the tokens after it would enter the state), emit out[0..a], MTP tokens = out[0..k],
// mtp_pos = pos, hrow = 0.
QE_SPEC_HD void accept(const SpecState& s, int k) {
    const int n = *s.pos;
    int a = 0;
    while (a < k && s.tokens[a + 1] == s.out[a] && s.out[a] != s.eos0 && s.out[a] != s.eos1) a++;
    s.emit[0] = a + 1;
    for (int j = 0; j <= a; j++) s.emit[1 + j] = s.out[j];
    for (int j = 0; j <= k; j++) s.mtp_tok[j] = s.out[j];
    *s.acc = a;
    *s.mtp_pos = n;
    *s.hrow = 0;
}

// [q27-sib] tree-step acceptance (sib[0] = 1, k = 7): the chain is rows 0..4 (4 drafts); at the first
// reject a (< 3) the leaf at position a (row 5 + a, the selector's runner-up) is accepted when it is
// the target's token out[a]; its row's output out[5 + a] then follows as the bonus (moved to out[a + 1];
// sib_fix moves the row's buffers). sib[1] = the hit leaf or -1. Not a tree step (sib[0] = 0): as accept.
QE_SPEC_HD void accept_tree(const SpecState& s, int k, int* sib) {
    const int n = *s.pos;
    int a = 0;
    if (!sib[0]) {
        while (a < k && s.tokens[a + 1] == s.out[a] && s.out[a] != s.eos0 && s.out[a] != s.eos1) a++;
    } else {
        while (a < 4 && s.tokens[a + 1] == s.out[a] && s.out[a] != s.eos0 && s.out[a] != s.eos1) a++;
        if (a < 3 && s.tokens[5 + a] == s.out[a] && s.out[a] != s.eos0 && s.out[a] != s.eos1) {
            sib[1] = a;
            s.out[a + 1] = s.out[5 + a];
            a++;
        }
    }
    s.emit[0] = a + 1;
    for (int j = 0; j <= a; j++) s.emit[1 + j] = s.out[j];
    for (int j = 0; j <= k; j++) s.mtp_tok[j] = s.out[j];
    *s.acc = a;
    *s.mtp_pos = n;
    *s.hrow = 0;
}

}  // namespace qe_spec
#undef QE_SPEC_HD
