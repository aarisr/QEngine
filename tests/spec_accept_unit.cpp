// The pure acceptance arithmetic the speculative kernels run (src/spec_accept.h, qe_spec::accept /
// qe_spec::accept_tree): greedy acceptance of a draft chain and the [q27-sib] tree-step leaf fallback,
// pinned on host ints — the one-thread kernels (spec.cu accept_kernel / accept_tree_kernel, sample.cu
// accept_greedy_dev) are one-line calls into these, so this pins their behaviour. No GPU.
#include "spec_accept.h"
#include <cstdio>

#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static int fails = 0;

// SpecState on host arrays: k drafts (k + 1 verify rows), initial main-model position p.
struct Mock {
    int tokens[8], out[8], emit[9], mtp_tok[8];
    int pos, acc, mtp_pos, hrow;
    int sib[2] = {0, -1};
    SpecState s;
    explicit Mock(int p, int eos0 = -1, int eos1 = -1) : pos(p), acc(-999), mtp_pos(-999), hrow(-999) {
        s.tokens = tokens;
        s.pos = &pos;
        s.out = out;
        s.emit = emit;
        s.acc = &acc;
        s.mtp_tok = mtp_tok;
        s.mtp_pos = &mtp_pos;
        s.hrow = &hrow;
        s.eos0 = eos0;
        s.eos1 = eos1;
    }
};

int main() {
    {   // greedy, full match (k = 4): a = 4, every row emitted, mtp_tok = out[0..k]
        Mock m(37);
        const int t[5] = {10, 20, 30, 40, 50};
        const int o[5] = {20, 30, 40, 50, 61};
        for (int i = 0; i < 5; i++) m.tokens[i] = t[i], m.out[i] = o[i];
        qe_spec::accept(m.s, 4);
        EXPECT(m.acc == 4);
        EXPECT(m.emit[0] == 5);
        for (int j = 0; j <= 4; j++) EXPECT(m.emit[1 + j] == o[j]);
        for (int j = 0; j <= 4; j++) EXPECT(m.mtp_tok[j] == o[j]);
        EXPECT(m.mtp_pos == 37);
        EXPECT(m.hrow == 0);
    }
    {   // greedy, mismatch at draft 3: a = 2, emit stops there, mtp_tok keeps the full out[0..k]
        Mock m(5);
        const int t[5] = {10, 20, 30, 40, 50};
        const int o[5] = {20, 30, 99, 40, 61};
        for (int i = 0; i < 5; i++) m.tokens[i] = t[i], m.out[i] = o[i];
        qe_spec::accept(m.s, 4);
        EXPECT(m.acc == 2);
        EXPECT(m.emit[0] == 3);
        for (int j = 0; j <= 2; j++) EXPECT(m.emit[1 + j] == o[j]);
        for (int j = 0; j <= 4; j++) EXPECT(m.mtp_tok[j] == o[j]);
        EXPECT(m.mtp_pos == 5);
        EXPECT(m.hrow == 0);
    }
    {   // greedy, draft 1 already wrong: a = 0, emit is [1, out[0]]
        Mock m(0);
        const int t[5] = {10, 20, 30, 40, 50};
        const int o[5] = {99, 30, 40, 50, 61};
        for (int i = 0; i < 5; i++) m.tokens[i] = t[i], m.out[i] = o[i];
        qe_spec::accept(m.s, 4);
        EXPECT(m.acc == 0);
        EXPECT(m.emit[0] == 1);
        EXPECT(m.emit[1] == 99);
        EXPECT(m.mtp_tok[0] == 99);
        EXPECT(m.mtp_pos == 0);
        EXPECT(m.hrow == 0);
    }
    {   // greedy, eos0 mid-chain: stops after two, the eos token itself is emitted
        Mock m(7, 999, -1);
        const int t[5] = {10, 20, 30, 40, 50};
        const int o[5] = {20, 30, 999, 40, 50};
        for (int i = 0; i < 5; i++) m.tokens[i] = t[i], m.out[i] = o[i];
        qe_spec::accept(m.s, 4);
        EXPECT(m.acc == 2);
        EXPECT(m.emit[0] == 3);
        EXPECT(m.emit[3] == 999);
        EXPECT(m.mtp_tok[2] == 999);
    }
    {   // greedy, eos1 at the first row: a = 0
        Mock m(1, -1, 999);
        const int t[5] = {10, 20, 30, 40, 50};
        const int o[5] = {999, 30, 40, 50, 61};
        for (int i = 0; i < 5; i++) m.tokens[i] = t[i], m.out[i] = o[i];
        qe_spec::accept(m.s, 4);
        EXPECT(m.acc == 0);
        EXPECT(m.emit[0] == 1);
        EXPECT(m.emit[1] == 999);
    }
    {   // greedy, eos1 after one match: a = 1
        Mock m(1, -1, 999);
        const int t[5] = {10, 20, 30, 40, 50};
        const int o[5] = {20, 999, 40, 50, 61};
        for (int i = 0; i < 5; i++) m.tokens[i] = t[i], m.out[i] = o[i];
        qe_spec::accept(m.s, 4);
        EXPECT(m.acc == 1);
        EXPECT(m.emit[0] == 2);
        EXPECT(m.emit[2] == 999);
    }
    {   // greedy, the draft past the eos matches the eos token: the eos check (not a mismatch) stops at a = 1
        Mock m(2, 999, -1);
        const int t[5] = {10, 20, 999, 999, 50};
        const int o[5] = {20, 999, 30, 40, 50};
        for (int i = 0; i < 5; i++) m.tokens[i] = t[i], m.out[i] = o[i];
        qe_spec::accept(m.s, 4);
        EXPECT(m.acc == 1);
        EXPECT(m.emit[0] == 2);
        EXPECT(m.emit[2] == 999);
    }
    {   // tree (k = 7, sib[0] = 1), chain a = 2, leaf at row 7 matches out[2]: leaf accepted,
        // its output out[7] becomes the bonus at out[3]
        Mock m(11);
        m.sib[0] = 1;
        const int t[8] = {10, 20, 30, 40, 50, 60, 70, 99};
        const int o[8] = {20, 30, 99, 88, 50, 60, 70, 99};
        for (int i = 0; i < 8; i++) m.tokens[i] = t[i], m.out[i] = o[i];
        qe_spec::accept_tree(m.s, 7, m.sib);
        EXPECT(m.sib[1] == 2);
        EXPECT(m.acc == 3);
        EXPECT(m.emit[0] == 4);
        EXPECT(m.emit[1] == 20);
        EXPECT(m.emit[2] == 30);
        EXPECT(m.emit[3] == 99);
        EXPECT(m.emit[4] == 99);  // the bonus: out[3] moved from out[7]
        for (int j = 0; j <= 7; j++) EXPECT(m.mtp_tok[j] == (j == 3 ? 99 : o[j]));
        EXPECT(m.mtp_pos == 11);
        EXPECT(m.hrow == 0);
    }
    {   // tree, full chain (a = 4): no leaf is tried, sib[1] untouched
        Mock m(12);
        m.sib[0] = 1;
        const int t[8] = {10, 20, 30, 40, 50, 60, 70, 80};
        const int o[8] = {20, 30, 40, 50, 61, 60, 70, 80};
        for (int i = 0; i < 8; i++) m.tokens[i] = t[i], m.out[i] = o[i];
        qe_spec::accept_tree(m.s, 7, m.sib);
        EXPECT(m.sib[1] == -1);
        EXPECT(m.acc == 4);
        EXPECT(m.emit[0] == 5);
        EXPECT(m.emit[5] == 61);
        EXPECT(m.mtp_tok[4] == 61);
    }
    {   // tree, chain a = 3: the leaf is not checked even if it would match
        Mock m(13);
        m.sib[0] = 1;
        const int t[8] = {10, 20, 30, 40, 50, 60, 70, 80};
        const int o[8] = {20, 30, 40, 99, 50, 60, 70, 99};
        for (int i = 0; i < 8; i++) m.tokens[i] = t[i], m.out[i] = o[i];
        qe_spec::accept_tree(m.s, 7, m.sib);
        EXPECT(m.sib[1] == -1);
        EXPECT(m.acc == 3);
        EXPECT(m.emit[0] == 4);
        EXPECT(m.emit[4] == 99);
    }
    {   // tree, leaf token does not match out[a]: a = 2, no bonus
        Mock m(14);
        m.sib[0] = 1;
        const int t[8] = {10, 20, 30, 40, 50, 60, 70, 77};
        const int o[8] = {20, 30, 99, 88, 50, 60, 70, 99};
        for (int i = 0; i < 8; i++) m.tokens[i] = t[i], m.out[i] = o[i];
        qe_spec::accept_tree(m.s, 7, m.sib);
        EXPECT(m.sib[1] == -1);
        EXPECT(m.acc == 2);
        EXPECT(m.emit[0] == 3);
        EXPECT(m.emit[3] == 99);
        EXPECT(m.mtp_tok[3] == 88);  // out[3] untouched (no move)
    }
    {   // tree, leaf would match but out[a] is eos0: the leaf is refused
        Mock m(15, 999, -1);
        m.sib[0] = 1;
        const int t[8] = {10, 20, 30, 40, 50, 60, 70, 999};
        const int o[8] = {20, 30, 999, 88, 50, 60, 70, 999};
        for (int i = 0; i < 8; i++) m.tokens[i] = t[i], m.out[i] = o[i];
        qe_spec::accept_tree(m.s, 7, m.sib);
        EXPECT(m.sib[1] == -1);
        EXPECT(m.acc == 2);
        EXPECT(m.emit[0] == 3);
    }
    {   // tree kernel with sib[0] = 0 (a non-tree step): behaves as the greedy accept with limit k
        Mock m(16);
        m.sib[0] = 0;
        const int t[5] = {10, 20, 30, 40, 50};
        const int o[5] = {20, 30, 99, 40, 61};
        for (int i = 0; i < 5; i++) m.tokens[i] = t[i], m.out[i] = o[i];
        qe_spec::accept_tree(m.s, 4, m.sib);
        EXPECT(m.sib[1] == -1);
        EXPECT(m.acc == 2);
        EXPECT(m.emit[0] == 3);
        EXPECT(m.emit[3] == 99);
        EXPECT(m.mtp_pos == 16);
        EXPECT(m.hrow == 0);
    }
    if (fails) {
        printf("spec_accept_unit: %d failure(s)\n", fails);
        return 1;
    }
    printf("spec_accept_unit: ok\n");
    return 0;
}
