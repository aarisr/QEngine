// GLM spec-decode decisions (spec-decode acceptance of a verify step, the reply-end cuts, the draft-chain confidence
// gate, the pick of a gathered MTP pass, the constrained-step row stop, the watched-stop trim), header-only so that
// tests/glm_spec_unit.cpp checks them on the CPU. The call sites in glm_step.cu (spec_step, spec_step2, spec_draft,
// spec_step_pick, spec_trim, mtp_pass, the chain check of chain_run) use these functions directly; behaviour is
// unchanged (each function is the call site's loop as it stood before the extraction).
#pragma once
#include <algorithm>
#include <cmath>
#include <functional>

namespace qe_glsp {

// spec_step / spec_step2 (greedy): the verified rows [t, d1..d(m-1)]; a starts at the verified row and grows while a
// verified token equals the draft that followed it
inline int accept_greedy(const int* o, const int* rows, int m) {
    int a = 1;
    while (a < m && o[a - 1] == rows[a]) a++;
    return a;
}

// round 25 ([glm-p3-turnend]): the reply ends inside a step at the first EOS of the accepted tokens; only the first
// a - 1 are checked (the last accepted token is the next input, not a reply token)
inline int eos_cut(int a, const int* o, const std::function<bool(int)>& eos) {
    for (int j = 0; j + 1 < a; j++)
        if (eos(o[j])) return j + 1;
    return a;
}

// the server's reply limit: no more than cap rows accepted by one step (0 = no limit)
inline int cap_cut(int a, int cap) { return cap > 0 && a > cap ? cap : a; }

// the draft-chain confidence gate (GLM_CONF_TAU) as the passes run: the product of the draft confidences so far,
// kc = the passes accepted (a pass that dropped the product below tau is the last). pass() is the recurrence of
// gate_kc() one pass at a time, for the call sites that compute the confidences as their passes run
struct Gate {
    double q = 0;
    int kc = 0;
    void pass(int j, float conf, double tau) {
        if (j == 0) {
            q = conf;
            kc = tau > 0 && q < tau ? 0 : 1;
        } else {
            q *= conf;
            if (!(tau > 0 && q < tau)) kc = j + 1;
        }
    }
};

// the gate over the k draft confidences up front (the passes that run while kc == j read the rest of the array, the
// confidences of the passes the gate stops never made may be stale)
inline int gate_kc(const float* c, int k, double tau) {
    Gate g;
    for (int j = 0; j < k && (j == 0 || g.kc == j); j++) g.pass(j, c[j], tau);
    return g.kc;
}

// the pick of a gathered MTP pass: the best card (first of the largest max logit) of the ngpu exchanged rows
inline int best_card(const float* lg, int stride, int ngpu) {
    int b = 0;
    for (int r = 1; r < ngpu; r++)
        if (lg[r * stride] > lg[b * stride]) b = r;
    return b;
}

// the MTP softmax probability of the drafted token from the gathered (max logit, normaliser) rows of the ngpu cards:
// 1 / max(1, sum of mse * exp(logit - M)), M = the best card's max logit. Plain host arithmetic (the device chain
// kernel k_chain_pick rounds the same way, __dmul_rn / __dadd_rn, so the two picks agree bit for bit)
inline float pick_conf(const float* lg, int lg_stride, const float* mse, int mse_stride, int best, int ngpu) {
    const double M = lg[best * lg_stride];
    double Z = 0;
    for (int r = 0; r < ngpu; r++) Z += mse[r * mse_stride] * std::exp(lg[r * lg_stride] - M);
    return (float)(1.0 / std::max(Z, 1.0));
}

// spec_step_pick: the row's picked token stops the step (at a = j + 1) when it ends the reply or the next draft is
// not the token just picked
inline bool pick_stop(const int* rows, int m, int j, int t, bool eos) { return eos || (j + 1 < m && t != rows[j + 1]); }

// [glm-rel-stops] the watched-stop trim: the cache ends at c rows inside the last watched step (pos - a < c <= pos);
// the step must be undoable (its conv history saved, not committed into an MTP graph yet) and the step's rows held in
// the cache exactly (c == pos is nothing to trim: the call site returns before asking)
inline bool trim_ok(int c, int pos, int a, int hist, bool undo, bool ver_pending) {
    return c != pos && undo && !ver_pending && a > 0 && c > pos - a && c <= pos && hist == pos;
}
// the rows to re-commit after the trim (the commit runs again with r = c - pos0)
inline int trim_rows(int c, int pos, int a) { return c - (pos - a); }

}  // namespace qe_glsp
