// [q27-dfa] Property tests for the DFlash2 block-draft count rule (src/df_adapt.h): invariants over generated
// acceptance histories and an independent spec oracle for pick. Complements df_adapt_unit.cpp; no scenario overlap.
#include "df_adapt.h"
#include <cmath>
#include <cstdio>

#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static int fails = 0;
using namespace qe_dfa;

static unsigned long long rng_state = 1;
static double rnd() {  // xorshift64, [0, 1)
    rng_state ^= rng_state << 13, rng_state ^= rng_state >> 7, rng_state ^= rng_state >> 17;
    return (double)(rng_state >> 11) / 9007199254740992.0;
}

// the spec straight from the header, as a separate code path from rate()/tokens(): the oracle for pick
static double ref_rate(const Rates& s, const Rates& a, int i) {
    const double prior = 0.9 * std::pow(0.97, i - 1);
    const double g = (a.num[i] + 3.0 * prior) / (a.den[i] + 3.0);
    return (s.num[i] + 4.0 * g) / (s.den[i] + 4.0);
}
static double ref_tokens(const Rates& s, const Rates& a, int k) {
    double e = 1.0, prod = 1.0;
    for (int i = 1; i <= k; i++) { prod *= ref_rate(s, a, i); e += prod; }
    return e;
}

int main() {
    // deterministic acceptance tables: empty, three patterns (decay 1: exact counts), two random with fixed seeds
    Rates tab[6];
    const int low[6][2] = {{7, 1}, {7, 2}, {5, 0}, {6, 3}, {7, 2}, {7, 0}};
    const int high[5][2] = {{7, 7}, {7, 6}, {7, 7}, {5, 5}, {7, 7}};
    const int alt[4][2] = {{7, 7}, {7, 1}, {7, 7}, {7, 1}};
    for (const auto& h : low) tab[1].observe(h[0], h[1]);
    for (const auto& h : high) tab[2].observe(h[0], h[1]);
    for (const auto& h : alt) tab[3].observe(h[0], h[1]);
    rng_state = 5;
    for (int i = 0; i < 40; i++) { const int kv = 1 + (int)(rnd() * kDepth); tab[4].observe(kv, (int)(rnd() * (kv + 1)), 0.9); }
    rng_state = 6;
    for (int i = 0; i < 40; i++) { const int kv = 1 + (int)(rnd() * kDepth); tab[5].observe(kv, (int)(rnd() * (kv + 1)), 0.99); }

    {   // observe on valid accepted<=kv sequences and decays in (0,1): sound counts; untried depths stay untouched
        for (unsigned long long seed : {11ull, 77ull, 424242ull, 31337ull, 271828ull}) {
            rng_state = seed;
            Rates r;
            for (int step = 0; step < 300; step++) {
                const double decay = 0.5 + rnd() * 0.499;   // (0, 1)
                const int kv = 1 + (int)(rnd() * kDepth);   // 1..7
                const int acc = (int)(rnd() * (kv + 1));    // 0..kv
                double kn[8] = {}, kd[8] = {};
                for (int i = kv + 1; i <= kDepth; i++) kn[i] = r.num[i], kd[i] = r.den[i];
                r.observe(kv, acc, decay);
                for (int i = 1; i <= kDepth; i++) {
                    EXPECT(r.den[i] >= 0 && r.num[i] >= 0 && r.num[i] <= r.den[i] + 1e-12);
                    if (i > kv) EXPECT(r.num[i] == kn[i] && r.den[i] == kd[i]);
                }
            }
        }
    }
    {   // rate in (0,1); expected tokens bounded by 1..k+1 and non-decreasing in k, on every table pair
        for (int a = 0; a < 6; a++)
            for (int b = 0; b < 6; b++) {
                const Rates& s = tab[a], & al = tab[b];
                for (int i = 1; i <= kDepth; i++) {
                    const double x = rate(s, al, i);
                    EXPECT(x > 0.0 && x < 1.0);
                }
                double prev_t = 0;
                for (int k = 0; k <= kDepth; k++) {
                    const double t = tokens(s, al, k);
                    EXPECT(t >= 1.0 - 1e-12 && t <= k + 1.0 + 1e-12);
                    if (k > 0) EXPECT(t >= prev_t - 1e-12);
                    prev_t = t;
                }
            }
    }
    {   // exhaustive pick: the best tokens/ms in [kmin,kmax], ties to the smallest k, the hysteresis band keeps the last pick
        for (int a = 0; a < 6; a++)
            for (int b = 0; b < 6; b++)
                for (double c0 : {0.05, 8.0, 12.0})
                    for (double c1 : {0.005, 0.65, 1.5})
                        for (int kmin : {1, 2, 4})
                            for (int kmax : {3, 7, 12}) {
                                const Rates& s = tab[a], & al = tab[b];
                                const int kmx = std::max(1, std::min(kmax, kDepth)), kmn = std::max(1, std::min(kmin, kmx));
                                const double C0 = std::max(c0, 0.1), C1 = std::max(c1, 0.01);
                                double sc[kDepth + 1] = {}, best = 0;
                                int bk = kmn;
                                for (int k = kmn; k <= kmx; k++) {
                                    sc[k] = ref_tokens(s, al, k) / (C0 + C1 * k);
                                    if (sc[k] > best) best = sc[k], bk = k;  // strict >: a tie keeps the smallest k
                                }
                                for (int prev : {-1, 0, kmx + 1, (int)kDepth, kmn, kmn + 1, kmx}) {
                                    int expect = bk;
                                    if (prev >= kmn && prev <= kmx && best <= sc[prev] * (1.0 + 0.03)) expect = prev;
                                    EXPECT(pick(s, al, c0, c1, kmin, kmax, prev) == expect);
                                }
                            }
    }
    {   // probe_due: one probe per period, exactly at the last tick of it; a nonpositive period never probes
        for (int period : {0, -1, -5})
            for (unsigned long long t = 0; t <= 60; t++) EXPECT(!probe_due(t, period));
        for (int period : {1, 2, 3, 5, 16, 64}) {
            int n = 0;
            for (unsigned long long t = 0; t < (unsigned long long)period * 40; t++)
                if (probe_due(t, period)) { n++; EXPECT(t % (unsigned)period == (unsigned)period - 1); }
            EXPECT(n == 40);  // one per period, in position
        }
    }
    {   // StepTime: nonpositive times rejected, outliers ignored, a sample only from a known base
        StepTime t;
        EXPECT(!t.add(4, 0.0, false, nullptr) && !t.add(4, -2.5, false, nullptr) && !t.add(5, 0.0, true, nullptr));
        EXPECT(t.k == -1 && t.n == 0 && t.base == 0.0);
        for (int i = 0; i < 5; i++) EXPECT(!t.add(4, 5.0, false, nullptr));
        EXPECT(t.known() && t.base == 5.0);
        for (double x : {12.5, 50.0, 600.0}) EXPECT(!t.add(4, x, false, nullptr) && t.base == 5.0);  // outlier: base stays
        double smp = -1;
        EXPECT(t.add(5, 7.0, true, &smp) && smp > 1.99 && smp < 2.01 && t.k == 4 && t.n == 5);  // probe: sample, base stays
        EXPECT(t.add(5, 600.0, false, &smp) == false && t.k == 5 && t.n == 1 && t.base == 600.0);  // outlier at a new count: no sample
        StepTime t3;
        for (int i = 0; i < 5; i++) t3.add(5, 6.0, false, nullptr);
        EXPECT(t3.add(3, t3.base - 2.0, false, &smp) && smp > 0.999 && smp < 1.001);  // a new count in band: a sample
    }
    {   // RowCost: samples outside (-2,6) are ignored, the estimate stays clamped to [0.2,3], the default until enough weight
        RowCost rc;
        rc.add(100.0); rc.add(-5.0); rc.add(-2.0); rc.add(6.0);
        EXPECT(rc.w == 0.0 && rc.get(99.0) == 99.0);  // none accepted (the bounds are exclusive)
        rc.add(-1.999);
        EXPECT(rc.w == 1.0 && rc.get(99.0) == 99.0);  // too little weight: the default
        for (unsigned long long seed : {3ull, 17ull}) {
            rng_state = seed;
            RowCost r;
            for (int i = 0; i < 4; i++) r.add(-1.9 + rnd() * 7.8);  // inside (-2, 6)
            const double g = r.get(0.65);
            EXPECT(g >= 0.2 && g <= 3.0);  // bounded no matter what the samples are
        }
        RowCost hi, lo, mid;
        for (int i = 0; i < 30; i++) hi.add(5.9);
        for (int i = 0; i < 30; i++) lo.add(-1.9);
        EXPECT(hi.get(0.65) == 3.0 && lo.get(0.65) == 0.2);
        for (int i = 0; i < 5; i++) mid.add(1.0);
        EXPECT(mid.get(0.65) > 0.99 && mid.get(0.65) < 1.01);
        mid.add(100.0); mid.add(-5.0);  // rejected: the estimate is unchanged
        EXPECT(mid.get(0.65) > 0.99 && mid.get(0.65) < 1.01);
        RowCost none, own;
        EXPECT(none.get_over(0.65) == 0.65 && none.get_over(9.0) == 3.0 && none.get_over(-1.0) == 0.2);
        for (int i = 0; i < 20; i++) own.add(2.0);
        EXPECT(own.get_over(0.2) > 1.5 && own.get_over(0.2) < 2.0);  // own samples outweigh the engine's value
    }
    {   // a deterministic known acceptance history: the counts and the rates from an independent reference (a broken update detected)
        const int hist[10][2] = {{7, 2}, {5, 5}, {7, 0}, {3, 3}, {6, 4}, {7, 7}, {2, 1}, {4, 4}, {7, 3}, {5, 0}};
        Rates r;
        for (const auto& h : hist) r.observe(h[0], h[1], 1.0);  // no decay: the counts are exact
        double ref_num[kDepth + 1] = {}, ref_den[kDepth + 1] = {};
        for (const auto& h : hist)
            for (int i = 1; i <= kDepth; i++) {
                if (i <= std::min(h[0], h[1] + 1)) ref_den[i] += 1;  // tried: up to and including the first rejection
                if (i <= h[1]) ref_num[i] += 1;                       // accepted
            }
        for (int i = 1; i <= kDepth; i++) EXPECT(r.num[i] == ref_num[i] && r.den[i] == ref_den[i]);
        for (int i = 1; i <= kDepth; i++) {
            const double prior = 0.9 * std::pow(0.97, i - 1);
            const double g = (ref_num[i] + 3.0 * prior) / (ref_den[i] + 3.0);
            EXPECT(std::fabs(rate(r, r, i) - (ref_num[i] + 4.0 * g) / (ref_den[i] + 4.0)) < 1e-12);
        }
        for (int k = 0; k <= kDepth; k++) {  // expected tokens from the reference counts, independent of tokens()
            double prod = 1.0, e = 1.0;
            for (int i = 1; i <= k; i++) {
                const double prior = 0.9 * std::pow(0.97, i - 1);
                const double g = (ref_num[i] + 3.0 * prior) / (ref_den[i] + 3.0);
                const double rr = (ref_num[i] + 4.0 * g) / (ref_den[i] + 4.0);
                prod *= rr;
                e += prod;
            }
            EXPECT(std::fabs(tokens(r, r, k) - e) < 1e-12);
        }
    }
    if (fails) {
        printf("df_adapt_properties: %d FAILED\n", fails);
        return 1;
    }
    printf("df_adapt_properties: ok\n");
    return 0;
}
