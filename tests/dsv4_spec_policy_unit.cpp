// The dsv4 spec-decode decisions (src/dsv4/dsv4_spec_policy.h, extracted from src/dsv4/dsv4.cu): the
// confidence-gated block length (conf_len), the lookup pick (use_lookup), the block cap (cap_len), the greedy
// acceptance (accept_greedy), the EOS cut (eos_cut), the draft-block clamp (block_cap), the per-source rollback
// decision (rollback_plan) and the context room guard (spec_room).
// Characterised against the behaviour the call sites had before the extraction.
#include "dsv4/dsv4_spec_policy.h"
#include <cstdio>

#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static int fails = 0;
using namespace dsv4spec;

int main() {
    // ---- conf_len: the leading drafts while the running product of the sigmoid confidences stays >= tau
    {
        float c[4] = {3.f, 3.f, 3.f, 3.f};
        EXPECT(conf_len(c, 0, 0.5f) == 0);          // n = 0: nothing to verify
        EXPECT(conf_len(c, 4, 0.f) == 4);           // tau = 0: all the drafts
        EXPECT(conf_len(c, 4, -0.5f) == 4);         // tau < 0: all the drafts
        float z[4] = {0.f, 0.f, 0.f, 0.f};          // every confidence sigmoid is exactly 0.5
        EXPECT(conf_len(z, 4, 0.25f) == 2);         // the product exactly equal to tau is included (>=)
        EXPECT(conf_len(z, 4, 0.26f) == 1);         // just above: 0.5 >= tau, 0.25 < tau
        EXPECT(conf_len(z, 4, 0.125f) == 3);        // 0.125 == tau is included, 0.0625 stops
        EXPECT(conf_len(z, 4, 0.126f) == 2);
        float m[4] = {-3.f, -3.f, -3.f, -3.f};      // the sigmoid is ~= 0.047
        EXPECT(conf_len(m, 4, 0.05f) == 0);         // the first sigmoid ~= 0.047 < tau: nothing
        EXPECT(conf_len(m, 4, 0.01f) == 1);         // the second product ~= 0.002 < 0.01
        float h[4] = {10.f, 10.f, 10.f, 10.f};      // the sigmoid is ~= 0.99995
        EXPECT(conf_len(h, 4, 0.9f) == 4);          // all four rows accepted
        EXPECT(conf_len(h, 4, 0.999f) == 4);        // the full product ~= 0.9998 >= 0.999
    }

    // ---- use_lookup: the lookup's drafts when they are longer and agree on the first token
    {
        EXPECT(use_lookup(2, 1, 7, 7) == true);    // longer, the first token agrees
        EXPECT(use_lookup(2, 1, 7, 8) == false);   // longer, the first token differs
        EXPECT(use_lookup(2, 2, 7, 7) == false);   // not longer (nlk == nd)
        EXPECT(use_lookup(1, 2, 7, 7) == false);   // shorter
        EXPECT(use_lookup(2, 0, 9, 3) == true);    // nd = 0: the first-token clause is moot
        EXPECT(use_lookup(0, 1, 7, 7) == false);   // no lookup drafts
    }

    // ---- cap_len: the shorter block when a cap is set
    {
        EXPECT(cap_len(3, 0) == 3);    // no cap
        EXPECT(cap_len(3, 1) == 0);    // the cap takes the block to nothing
        EXPECT(cap_len(3, 2) == 1);    // the cap below the block
        EXPECT(cap_len(3, 3) == 2);
        EXPECT(cap_len(3, 5) == 3);    // the cap above the block: unchanged
    }

    // ---- accept_greedy: the leading drafts that match the verify head row by row
    {
        int d[3] = {1, 2, 3}, v[3] = {1, 2, 3};
        EXPECT(accept_greedy(d, v, 3) == 3);        // all match
        int d2[3] = {1, 2, 3}, v2[3] = {9, 2, 3};
        EXPECT(accept_greedy(d2, v2, 3) == 0);      // the first draft is wrong
        int d3[3] = {1, 2, 3}, v3[3] = {1, 9, 3};
        EXPECT(accept_greedy(d3, v3, 3) == 1);      // a prefix
        EXPECT(accept_greedy(d, v, 0) == 0);        // nd = 0
    }

    // ---- eos_cut: stop at the first EOS (nothing after it is output or kept)
    {
        int g[4] = {1, 2, 3, 4};
        EXPECT(eos_cut(g, 4, 0) == 4);              // no EOS
        int e0[4] = {0, 2, 3, 4};
        EXPECT(eos_cut(e0, 4, 0) == 0);             // EOS on row 0
        int e2[4] = {1, 2, 0, 4};
        EXPECT(eos_cut(e2, 4, 0) == 2);             // EOS after an accepted prefix
        EXPECT(eos_cut(g, 0, 0) == 0);              // nothing accepted
    }

    // ---- block_cap: the draft-block clamp
    {
        EXPECT(block_cap(0) == 1);
        EXPECT(block_cap(1) == 1);
        EXPECT(block_cap(3) == 3);
        EXPECT(block_cap(5) == 5);
        EXPECT(block_cap(9) == 5);
    }

    // ---- rollback_plan: the per-source decision (the tc clamp, the tail rows, the sv row to copy)
    {
        RollbackPlan p;
        p = rollback_plan(10, 1, 8, 3, 0, 4);      // ratio 1: the tc clamp to L, the tail untouched
        EXPECT(p.tc == 8 && p.tail_n == 3 && p.copy_row == -1 && p.copy == false);
        p = rollback_plan(10, 2, 8, 0, 2, 4);      // ratio 2, even L: the tc clamp to L / 2, no tail, no copy
        EXPECT(p.tc == 5 && p.tail_n == 0 && p.copy_row == -1 && p.copy == false);
        p = rollback_plan(9, 2, 8, 0, 2, 6);       // ratio 2, odd L, the tail empty: copy row L - 1 - sv_base
        EXPECT(p.tc == 4 && p.tail_n == 1 && p.copy_row == 6 && p.copy == true);
        p = rollback_plan(9, 2, 8, 1, 3, 6);       // odd L, the tail already holds L - 1: no copy
        EXPECT(p.tc == 4 && p.tail_n == 1 && p.copy_row == -1 && p.copy == false);
        p = rollback_plan(10, 2, 3, 0, 2, 4);      // tc already below the clamp
        EXPECT(p.tc == 3 && p.tail_n == 0 && p.copy_row == -1 && p.copy == false);
        p = rollback_plan(10, 1, 4, 2, 0, 4);      // ratio 1 below L: unchanged
        EXPECT(p.tc == 4 && p.tail_n == 2 && p.copy_row == -1 && p.copy == false);
        p = rollback_plan(9, 2, 8, 0, 9, 2);       // odd L, the sv window past L (invariant violation): the copy branch is still taken
        EXPECT(p.tc == 4 && p.tail_n == 1 && p.copy_row == -1 && p.copy == true);
    }

    // ---- spec_room: room for a block of `rows` drafts at position `pos` (the guards in decode_spec)
    {
        EXPECT(spec_room(10, 4, 20) == true);    // 10 + 4 + 1 + 5 = 20, exactly the limit
        EXPECT(spec_room(10, 5, 20) == false);   // 21 > 20: no room
        EXPECT(spec_room(0, 5, 11) == true);     // exactly the limit
        EXPECT(spec_room(0, 5, 10) == false);
    }

    if (fails) {
        printf("dsv4_spec_policy_unit: %d failure(s)\n", fails);
        return 1;
    }
    printf("dsv4_spec_policy_unit: ok\n");
    return 0;
}
