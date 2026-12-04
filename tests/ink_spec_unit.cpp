// The inkling spec-decode decisions (src/inkling/ink_spec.h, extracted from ink.cu / ink_draft.cuh / ink_rows.cuh):
// the accept length of a verify segment (k_accept), the drafter's confidence stop (mk_skip), the row-count clamps
// (spec_clamp_k) and the drafted verify-row pick (spec_pick_k: confidence trim, tau1 rule, expected-tokens cap).
// Characterised against the behaviour the call sites had before the extraction.
#include "inkling/ink_spec.h"
#include <cstdio>

#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static int fails = 0;
using namespace ink;

int main() {
    // ---- accept_len: acc = the largest m with d_1..d_m == arg[f..f+m-1], ending at the first stop token
    {
        int toks[4] = {5, 10, 20, 30};
        int arg[4] = {10, 20, 30, 40};
        EXPECT(accept_len(toks, arg, 0, 4, 99) == 3);   // full match: acc = end - f - 1
        int toks2[4] = {5, 10, 99, 30};
        EXPECT(accept_len(toks2, arg, 0, 4, 99) == 1);   // a mismatch at draft 2
        int toks3[4] = {5, 7, 20, 30};
        EXPECT(accept_len(toks3, arg, 0, 4, 99) == 0);   // the first draft is wrong
        int toks4[4] = {5, 99, 20, 30};
        int arg4[4] = {99, 20, 30, 40};
        EXPECT(accept_len(toks4, arg4, 0, 4, 99) == 0);  // the target itself emitted the stop token: nothing
        int toks5[4] = {5, 10, 99, 30};
        int arg5[4] = {10, 99, 30, 40};
        EXPECT(accept_len(toks5, arg5, 0, 4, 99) == 1);  // the output ends at the stop token, though the draft matched
        int one[1] = {5};
        EXPECT(accept_len(one, arg, 0, 1, 99) == 0);     // a single row has no drafts
        int toks6[6] = {7, 7, 10, 20, 30, 40};
        int arg6[6] = {8, 8, 20, 30, 40, 50};
        EXPECT(accept_len(toks6, arg6, 2, 6, 99) == 3);   // a segment: the rows [f, end)
    }

    // ---- mk_skip: the running product of prob[1..j] < stop[0] and j + 1 > kmin - 1
    {
        float prob[5] = {1.f, 0.9f, 0.9f, 0.9f, 0.9f};
        float stop3[2] = {0.5f, 3.0f};   // [tau, kmin]
        EXPECT(!mk_skip(nullptr, prob, 5));              // no stop: never
        EXPECT(!mk_skip(stop3, prob, 0));                // inside the kmin window (j + 1 <= kmin - 1)
        EXPECT(!mk_skip(stop3, prob, 1));
        EXPECT(!mk_skip(stop3, prob, 2));                // 0.9^2 >= 0.5
        float prob2[3] = {1.f, 0.9f, 0.5f};
        EXPECT(mk_skip(stop3, prob2, 2));                // 0.9 * 0.5 < 0.5
        float stop1[2] = {0.5f, 1.0f};
        EXPECT(!mk_skip(stop1, prob2, 0));               // kmin 1: the empty product is 1, no stop
        float stop5[2] = {0.5f, 5.0f};
        float prob4[5] = {1.f, 0.8f, 0.8f, 0.8f, 0.8f};
        EXPECT(!mk_skip(stop5, prob4, 3));               // 0.8^3 > 0.5
        EXPECT(mk_skip(stop5, prob4, 4));                // 0.8^4 < 0.5
    }

    // ---- spec_clamp_k: the context room and the attention-form thresholds (a step stays on one side of each)
    {
        EXPECT(spec_clamp_k(8, 3, 0, 0, 0) == 3);        // the room
        EXPECT(spec_clamp_k(-8, 3, 0, 0, 0) == -3);      // the sign is kept (adaptive)
        EXPECT(spec_clamp_k(-1, 5, 0, 0, 0) == 1);       // one row is a plain step
        EXPECT(spec_clamp_k(5, 0, 0, 0, 0) == 1);        // no room: at least one row
        EXPECT(spec_clamp_k(0, 10, 0, 0, 0) == 0);
        EXPECT(spec_clamp_k(8, 1000, 505, 512, 0) == 6); // the threshold at 511: 511 - 505 rows to the other side
        EXPECT(spec_clamp_k(-8, 1000, 505, 512, 0) == -6);
        EXPECT(spec_clamp_k(8, 1000, 600, 512, 0) == 8); // past the threshold: no crossing
        EXPECT(spec_clamp_k(8, 1000, 505, 0, 512) == 6); // the second threshold (tbl)
        EXPECT(spec_clamp_k(8, 1, 0, 0, 0) == 1);        // the room clamp: 8 rows to one
        EXPECT(spec_clamp_k(-8, 1, 0, 0, 0) == 1);       // -min(8, 1) = -1 -> 1
        EXPECT(spec_clamp_k(8, 1000, 505, 512, 1024) == 6);   // the first threshold cuts, the second is untouched
    }

    // ---- spec_pick_k: the drafted branch of spec_step_raw (k < 0)
    {
        double tv0[VR + 1] = {};
        bool kcap, plain;
        float hdp[8] = {0.f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
        int k = spec_pick_k(hdp, 8, 2, 0.8f, 0.6f, false, 0, 0, 0.0, tv0, 0.9, &kcap, &plain);
        EXPECT(k == 8 && !kcap && !plain);              // confident drafts: all the rows

        float hdp2[8] = {0.f, 0.9f, 0.5f, 1.f, 1.f, 1.f, 1.f, 1.f};
        k = spec_pick_k(hdp2, 8, 2, 0.8f, 0.6f, false, 0, 0, 0.0, tv0, 0.9, &kcap, &plain);
        EXPECT(k == 2 && !kcap && !plain);              // the confidence trim: 0.9 * 0.5 < 0.8

        float hdp3[8] = {0.f, 0.5f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
        k = spec_pick_k(hdp3, 8, 2, 0.8f, 0.6f, false, 0, 0, 0.0, tv0, 0.9, &kcap, &plain);
        EXPECT(k == 1 && !kcap && !plain);              // the tau1 rule: one-row verify (not a plain step)
        k = spec_pick_k(hdp3, 8, 2, 0.8f, 0.f, false, 0, 0, 0.0, tv0, 0.9, &kcap, &plain);
        EXPECT(k == 2 && !kcap && !plain);              // tau1 off: the trim alone gives the kmin floor

        k = spec_pick_k(hdp, 3, 5, 0.8f, 0.6f, false, 0, 0, 0.0, tv0, 0.9, &kcap, &plain);
        EXPECT(k == 3 && !kcap && !plain);              // kmax below kmin

        // the expected-tokens cap: E[j] / e_tv[j] vs the plain rate pol_m / e_tp = 0.9
        float hd[8] = {0.f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
        double tv1[VR + 1];
        for (int j = 1; j <= VR; j++) tv1[j] = 1.0;
        k = spec_pick_k(hd, 8, 2, 0.0f, 0.f, true, 100, 0, 1.0, tv1, 0.9, &kcap, &plain);
        EXPECT(k == 8 && !kcap && !plain);              // the rate beats the plain rate: no cap

        tv1[8] = 10.0;   // the 8-row verify is slow
        k = spec_pick_k(hd, 8, 2, 0.0f, 0.f, true, 100, 0, 1.0, tv1, 0.9, &kcap, &plain);
        EXPECT(k == 7 && kcap && !plain);               // capped to the best row count below 8

        double tv2[VR + 1];
        {   // every capped ratio at 0.8 < 0.9: the cap takes k to 1 (a plain step)
            double E = 1.0, c = 1.0;
            tv2[1] = E / 0.8;
            for (int j = 2; j <= VR; j++) { c *= hd[j - 1]; E += c; tv2[j] = E / 0.8; }
        }
        k = spec_pick_k(hd, 8, 2, 0.0f, 0.f, true, 100, 0, 1.0, tv2, 0.9, &kcap, &plain);
        EXPECT(k == 1 && kcap && plain);

        double tv3[VR + 1];
        for (int j = 1; j <= VR; j++) tv3[j] = 1.0;
        tv3[8] = 0.0;   // unmeasured 8-row verify: the cap needs e_tv[k]
        k = spec_pick_k(hd, 8, 2, 0.0f, 0.f, true, 100, 0, 1.0, tv3, 0.9, &kcap, &plain);
        EXPECT(k == 8 && !kcap && !plain);

        k = spec_pick_k(hd, 8, 2, 0.0f, 0.f, true, 5, 10, 1.0, tv1, 0.9, &kcap, &plain);
        EXPECT(k == 8 && !kcap && !plain);              // the policy is below its min depth
        k = spec_pick_k(hd, 8, 2, 0.0f, 0.f, true, 100, 0, 0.0, tv1, 0.9, &kcap, &plain);
        EXPECT(k == 8 && !kcap && !plain);              // the plain rate unmeasured: no cap

        // tau1 took k to 1 first: the cap branch still applies to the one-row verify (and makes it a plain step)
        double tv4[VR + 1];
        for (int j = 1; j <= VR; j++) tv4[j] = 1.0;
        tv4[1] = 2.0;   // one row is slow: E[1] / e_tv[1] = 0.5 < 0.9
        k = spec_pick_k(hdp3, 8, 2, 0.0f, 1.0f, true, 100, 0, 1.0, tv4, 0.9, &kcap, &plain);
        EXPECT(k == 1 && !kcap && plain);
    }

    if (fails) {
        printf("ink_spec_unit: %d failure(s)\n", fails);
        return 1;
    }
    printf("ink_spec_unit: ok\n");
    return 0;
}
