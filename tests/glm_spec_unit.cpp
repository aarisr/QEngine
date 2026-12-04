// GLM spec-decode decisions (src/glm/glm_spec.h), no GPU: the greedy acceptance of a verify step, the reply-end cuts
// (first EOS, the server's cap), the draft-chain confidence gate (GLM_CONF_TAU), the pick of a gathered MTP pass
// (best card, softmax confidence), the constrained-step row stop and the watched-stop trim. Characterization: the
// expectations are the behaviour of the call sites in glm_step.cu (spec_step, spec_step2, spec_draft, spec_step_pick,
// spec_trim, mtp_pass, the chain check of chain_run) as it stood before the extraction into the header; the "old"
// lambdas below are those loops verbatim.
#include "glm/glm_spec.h"
#include <cmath>
#include <cstdio>
#include <random>

#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static int fails = 0;
using namespace qe_glsp;

static unsigned long long rng_state = 88172645463325252ull;
static double rnd() {  // xorshift64, [0, 1)
    rng_state ^= rng_state << 13, rng_state ^= rng_state >> 7, rng_state ^= rng_state << 17;
    return (double)(rng_state >> 11) / 9007199254740992.0;
}

// the old spec_step loop, verbatim (greedy branch)
static int old_greedy(const int* o, const int* rows, int m) {
    int a = 1;
    while (a < m && o[a - 1] == rows[a]) a++;
    return a;
}
// the old reply-end cuts, verbatim (spec_step after the greedy / sampled a)
static int old_cuts(int a, const int* o, bool eos_stop, int cap, const std::function<bool(int)>& is_eos) {
    if (eos_stop)
        for (int j = 0; j + 1 < a; j++)
            if (is_eos(o[j])) { a = j + 1; break; }
    if (cap > 0 && a > cap) a = cap;
    return a;
}
// the old confidence gate of spec_draft, verbatim
static int old_gate(const float* c, int k, double tau) {
    double q = c[0];
    int kc = tau > 0 && q < tau ? 0 : 1;
    for (int j = 1; j < k && kc == j; j++) {
        q *= c[j];
        if (!(tau > 0 && q < tau)) kc = j + 1;
    }
    return kc;
}
// the old pick of mtp_pass / the chain check, verbatim
static int old_best(const float* lg, int stride, int ngpu) {
    int best = 0;
    for (int r = 1; r < ngpu; r++)
        if (lg[r * stride] > lg[best * stride]) best = r;
    return best;
}
static float old_conf(const float* lg, const float* mse, int stride, int best, int ngpu) {
    const double M = lg[best * stride];
    double Z = 0;
    for (int r = 0; r < ngpu; r++) Z += mse[r * stride] * std::exp(lg[r * stride] - M);
    return (float)(1.0 / std::max(Z, 1.0));
}
// the old spec_step_pick row stop, verbatim
static bool old_pick_stop(const int* rows, int m, int j, int t, bool eos) {
    if (eos) return true;
    if (j + 1 < m && t != rows[j + 1]) return true;
    return false;
}

int main() {
    {  // accept_greedy: a starts at the verified row; one more per verified token equal to the draft that followed it
        const int rows[4] = {10, 11, 12, 13};
        const int o0[1] = {10};
        EXPECT(accept_greedy(o0, rows, 1) == 1);  // no draft to compare
        const int o1[4] = {11, 12, 13, 99};
        EXPECT(accept_greedy(o1, rows, 4) == 4);  // every draft was right
        const int o2[4] = {11, 99, 13, 14};
        EXPECT(accept_greedy(o2, rows, 4) == 2);  // the second draft is wrong
        const int o3[4] = {99, 12, 13, 14};
        EXPECT(accept_greedy(o3, rows, 4) == 1);  // the first draft is wrong
    }
    {  // eos_cut: the first EOS ends the reply there (the EOS itself accepted); the last accepted token is not checked
        const int EOS = 777;
        const auto is_eos = [EOS](int t) { return t == EOS; };
        const int o1[4] = {1, EOS, 3, 4};
        EXPECT(eos_cut(4, o1, is_eos) == 2);
        const int o2[4] = {1, 2, 3, EOS};
        EXPECT(eos_cut(4, o2, is_eos) == 4);  // EOS at the last token: not a reply end inside the step
        const int o3[3] = {1, 2, 3};
        EXPECT(eos_cut(3, o3, is_eos) == 3);
    }
    {  // cap_cut
        EXPECT(cap_cut(5, 0) == 5);
        EXPECT(cap_cut(3, 5) == 3);
        EXPECT(cap_cut(5, 3) == 3);
        EXPECT(cap_cut(3, 3) == 3);
    }
    {  // the confidence gate: characterisation against the old loop, plus the hand-computed cases
        const float c0[4] = {0.9f, 0.9f, 0.9f, 0.9f};
        EXPECT(gate_kc(c0, 4, 0.0) == 4);    // tau = 0: the fixed chain
        EXPECT(gate_kc(c0, 4, 0.95) == 0);   // 0.9 < 0.95: not even the first pass
        EXPECT(gate_kc(c0, 4, 0.85) == 1);   // 0.9 >= 0.85, 0.81 < 0.85
        EXPECT(gate_kc(c0, 4, 0.8) == 2);    // 0.81 >= 0.8, 0.729 < 0.8
        EXPECT(gate_kc(c0, 4, 0.65) == 4);   // 0.9, 0.81, 0.729, 0.6561 all >= 0.65
        const float c1[1] = {0.5f};
        EXPECT(gate_kc(c1, 1, 0.5) == 1);    // 0.5 < 0.5 is false: the gate is >=
        const float c2[1] = {0.4f};
        EXPECT(gate_kc(c2, 1, 0.5) == 0);
        // random grid: the header equals the old loop bit for bit
        for (int t = 0; t < 4000; t++) {
            const int k = 1 + (int)(rnd() * 6);
            float c[6];
            for (int j = 0; j < k; j++) c[j] = (float)(0.05 + rnd() * 0.95);
            const double tau = (double)(int)(rnd() * 950) * 1e-3;  // 0 .. 0.949
            EXPECT(gate_kc(c, k, tau) == old_gate(c, k, tau));
        }
    }
    {  // pick_conf with different logit / mse strides (mtp_pass: logits 2 * MR apart, mse MR apart)
        const float lg[] = {1.f, 9.f, 1.f}, mse[] = {1.f, 1.f};
        EXPECT(pick_conf(lg, 2, mse, 1, 0, 2) == 0.5f);
    }
    {  // best_card + pick_conf: first of the largest; the hand-computed confidences
        const float lg1[3] = {2.0f, 2.0f, 2.0f};
        EXPECT(best_card(lg1, 1, 3) == 0);  // a tie: the first
        const float lg2[3] = {1.0f, 3.0f, 3.0f};
        EXPECT(best_card(lg2, 1, 3) == 1);
        const float lg3[4] = {-1.0f, 2.0f, -1.0f, 2.0f};
        EXPECT(best_card(lg3, 1, 4) == 1);
        // M = 0, Z = 2: conf 0.5 exactly
        const float lg[2] = {0.0f, 0.0f};
        const float mse1[2] = {1.0f, 1.0f};
        EXPECT(pick_conf(lg, 1, mse1, 1, 0, 2) == 0.5f);
        // Z = 0.75 < 1: the floor max(Z, 1) gives conf 1
        const float mse2[2] = {0.25f, 0.5f};
        EXPECT(pick_conf(lg, 1, mse2, 1, 0, 2) == 1.0f);
        // random grid: the header equals the old pick bit for bit
        for (int t = 0; t < 4000; t++) {
            const int ng = 1 + (int)(rnd() * 3);
            float lgx[3], msx[3];
            for (int r = 0; r < ng; r++) {
                lgx[r] = (float)(rnd() * 6.0 - 2.0);
                msx[r] = (float)(rnd() * 3.0);
            }
            const int best = old_best(lgx, 1, ng);
            EXPECT(best_card(lgx, 1, ng) == best);
            EXPECT(pick_conf(lgx, 1, msx, 1, best, ng) == old_conf(lgx, msx, 1, best, ng));
            // the gathered-pass layout of the chain (stride 3, mse at offset 2)
            float g[9] = {0};
            for (int r = 0; r < ng; r++) {
                g[r * 3] = lgx[r];
                g[r * 3 + 1] = (int)rnd();
                g[r * 3 + 2] = msx[r];
            }
            EXPECT(best_card(g, 3, ng) == best);
            EXPECT(pick_conf(g, 3, g + 2, 3, best, ng) == old_conf(g, g + 2, 3, best, ng));
        }
    }
    {  // pick_stop: EOS or a next draft that is not the picked token (the last row never stops on the draft)
        const int rows[3] = {10, 11, 12};
        EXPECT(!pick_stop(rows, 3, 0, 11, false));  // the pick matches the next draft
        EXPECT(pick_stop(rows, 3, 0, 12, false));   // the pick is not the next draft
        EXPECT(!pick_stop(rows, 3, 2, 12, false));  // the last row: no next draft
        EXPECT(pick_stop(rows, 3, 2, 12, true));    // but an EOS stops even the last row
    }
    {  // trim_ok / trim_rows: the gate and the re-commit count
        EXPECT(trim_ok(7, 10, 4, 10, true, false));   // 10 - 4 < 7 <= 10: ok
        EXPECT(!trim_ok(10, 10, 4, 10, true, false));  // c == pos: nothing to trim (the call site returns true first)
        EXPECT(!trim_ok(6, 10, 4, 10, true, false));   // c <= pos0 (10 - 4): the trim wants a row outside the step
        EXPECT(!trim_ok(11, 10, 4, 10, true, false));  // c > pos
        EXPECT(!trim_ok(5, 10, 4, 9, true, false));    // the cache does not hold exactly pos rows
        EXPECT(!trim_ok(5, 10, 4, 10, false, false));  // no saved undo
        EXPECT(!trim_ok(5, 10, 4, 10, true, true));    // a verify not yet committed
        EXPECT(!trim_ok(5, 10, 0, 10, true, false));   // no rows accepted by the last step
        EXPECT(trim_rows(7, 10, 4) == 1);  // r = c - pos0 = 7 - 6
    }
    {  // the cuts composed, as spec_step runs them (old vs new on random steps)
        std::mt19937 r(12345);
        std::uniform_int_distribution<int> tok(0, 50), pick(0, 1);
        const auto is_eos = [](int t) { return t == 7 || t == 8; };
        for (int t = 0; t < 4000; t++) {
            const int m = 1 + (int)(rnd() * 5);
            int o[6], rows[6];
            for (int i = 0; i < m; i++) rows[i] = tok(r);
            for (int i = 0; i < m; i++) o[i] = (pick(r) ? rows[i + (i + 1 < m ? 1 : 0)] : tok(r));
            const bool eos_stop = pick(r) != 0;
            const int cap = pick(r) ? 0 : 1 + (int)(rnd() * 4);
            const int a0 = old_greedy(o, rows, m);
            EXPECT(accept_greedy(o, rows, m) == a0);
            int a1 = a0, a2 = a0;
            if (eos_stop) a1 = eos_cut(a1, o, is_eos);
            if (eos_stop) a2 = eos_cut(a2, o, is_eos);
            a1 = cap_cut(a1, cap);
            a2 = cap_cut(a2, cap);
            EXPECT(a1 == old_cuts(a0, o, eos_stop, cap, is_eos));
        }
    }
    if (fails) {
        printf("glm_spec_unit: %d failures\n", fails);
        return 1;
    }
    printf("glm_spec_unit: ok\n");
    return 0;
}
