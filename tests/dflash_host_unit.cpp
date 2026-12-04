// L3 dflash-host: the host-side (no CUDA) decision logic of the DFlash2 drafter and of the flash n-gram ahead row
// building, pinned as of this commit (tests/dflash_host_unit.cpp + tests/run_cpu.sh). The checked values are the
// engine's today: a mutation of src/dflash_host.h (or of src/gptoss/gptoss_dfpolicy.h, which the policy section
// exercises) must fail one of the EXPECTs below.
//
// - qe_dfl (src/dflash_host.h, from Worker::dfl_weight_bytes / dfl_schema / dfl_ring_bytes in src/dflash.cpp): the
//   drafter's VRAM estimate, the checkpoint schema check, the ring size.
// - flash_ng (src/dflash_host.h, moved from src/flash/ngram_ahead.h): the NgPool worker pool, the rows_par
//   partitioning (8 parts from 256 rows; cancel checked every 64 rows), and the RowsKey window equality that
//   decides a prepared row buffer can be reused.
// - gptoss::DfPolicy (src/gptoss/gptoss_dfpolicy.h): the drafter block-size policy on a seeded process-wide cost
//   table: shadow schedule, block start / switch / probe / stop.
#include "dflash_host.h"
#include "gptoss/gptoss_dfpolicy.h"
#include "safetensors.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <set>

#define EXPECT(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); fails++; } } while (0)
static int fails = 0;

// a drafter checkpoint with the right tensor names; `skip` leaves one tensor absent (a schema error case)
static SafeTensors mk_schema_set(int vocab, const std::string& skip = "") {
    SafeTensors st;
    auto put = [&st, skip](const std::string& n, const char* dt, std::vector<long long> shape) {
        if (n == skip) return;
        TensorInfo t;
        t.dtype = dt;
        t.shape = std::move(shape);
        st.put(n, t);
    };
    const long long H = 5120;
    auto w4 = [&](const std::string& n, long long rows, long long k) {
        put(n + ".weight_packed", "I32", {rows, k / 8});
        put(n + ".weight_scale", "F16", {rows, k / 128});
    };
    w4("fc", H, 5 * H);
    put("hidden_norm.weight", "BF16", {H});
    put("norm.weight", "BF16", {H});
    put("candidate_selector.hidden_projection.weight", "BF16", {256, H});
    put("candidate_selector.predecessor_codebook", "BF16", {vocab, 256});
    put("candidate_selector.successor_codebook", "BF16", {vocab, 256});
    for (int l = 0; l < 5; l++) {
        const std::string p = "layers." + std::to_string(l) + ".";
        put(p + "input_layernorm.weight", "BF16", {H});
        put(p + "post_attention_layernorm.weight", "BF16", {H});
        put(p + "self_attn.q_norm.weight", "BF16", {128});
        put(p + "self_attn.k_norm.weight", "BF16", {128});
        put(p + "attention_conv.base_kernel", "BF16", {2, 2, H});
        put(p + "mlp_conv.base_kernel", "BF16", {2, 2, H});
        put(p + "attention_conv.kernel_projection.weight", "BF16", {1280, H});
        put(p + "mlp_conv.kernel_projection.weight", "BF16", {1280, H});
        w4(p + "self_attn.q_proj", 32 * 128, H);
        w4(p + "self_attn.k_proj", 8 * 128, H);
        w4(p + "self_attn.v_proj", 8 * 128, H);
        w4(p + "self_attn.o_proj", H, 32 * 128);
        w4(p + "mlp.gate_proj", 17408, H);
        w4(p + "mlp.up_proj", 17408, H);
        w4(p + "mlp.down_proj", H, 17408);
    }
    return st;
}

// a drafter weight index with the byte counts the weight estimate sums (weight_bytes reads nbytes only)
static SafeTensors mk_weight_set() {
    SafeTensors st;
    auto put = [&st](const std::string& n, size_t nbytes) {
        TensorInfo t;
        t.dtype = "I32";
        t.nbytes = nbytes;
        st.put(n, t);
    };
    const size_t P = 4096, S = 512, K = 8192;  // packed, scale, kernel projection
    for (int l = 0; l < 5; l++) {
        const std::string p = "layers." + std::to_string(l) + ".";
        for (const char* n : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"}) {
            put(p + n + ".weight_packed", P);
            put(p + n + ".weight_scale", S);
        }
        for (const char* n : {"mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}) {
            put(p + n + ".weight_packed", P);
            put(p + n + ".weight_scale", S);
        }
        put(p + "attention_conv.kernel_projection.weight", K);
        put(p + "mlp_conv.kernel_projection.weight", K);
    }
    put("fc.weight_packed", P);
    put("fc.weight_scale", S);
    put("candidate_selector.hidden_projection.weight", 3072);
    return st;
}

int main() {
    // -- qe_dfl: the ring size (5 layers x 2 x 2112 rows x 8 kv heads x 128 x 2 bytes + the tag ring)
    EXPECT(qe_dfl::ring_bytes() == 43262208);

    // -- qe_dfl: the weight estimate (QE_DF_TP=1 splits the MLP over the cards: the largest card's share; QE_DF_KP8
    // switches the conv kernel projections to INT8 + group scales)
    {
        const SafeTensors st = mk_weight_set();
        unsetenv("QE_DF_TP");
        unsetenv("QE_DF_KP8");
        EXPECT(qe_dfl::weight_bytes(st, 1) == 205731456);
        setenv("QE_DF_TP", "1", 1);
        EXPECT(qe_dfl::weight_bytes(st, 2) == 205696896);  // (mlp factor (136 + 1) / 2 * 128 / 17408 = 0.5)
        setenv("QE_DF_TP", "0", 1);
        EXPECT(qe_dfl::weight_bytes(st, 2) == 205731456);  // (no split)
        EXPECT(qe_dfl::weight_bytes(st, 1) == 205731456);  // (QE_DF_TP is ignored with one card)
        setenv("QE_DF_KP8", "0", 1);
        EXPECT(qe_dfl::weight_bytes(st, 1) == 205771776);  // (the projections stay bf16)
        unsetenv("QE_DF_TP");
        unsetenv("QE_DF_KP8");
    }

    // -- qe_dfl: the schema check ("" when the tensors are there, the first error otherwise)
    {
        EXPECT(qe_dfl::schema(mk_schema_set(50000), 50000) == "");
        EXPECT(qe_dfl::schema(mk_schema_set(60000), 50000) == "");  // a codebook may hold more tokens than the vocab
        EXPECT(qe_dfl::schema(mk_schema_set(40000), 50000) == "candidate_selector.predecessor_codebook: shape dim 0 = 40000");
        EXPECT(qe_dfl::schema(mk_schema_set(50000, "norm.weight"), 50000) == "missing tensor norm.weight");
        EXPECT(qe_dfl::schema(mk_schema_set(50000, "fc.weight_scale"), 50000) == "missing tensor fc.weight_scale");
        {
            SafeTensors st = mk_schema_set(50000);
            TensorInfo t;
            t.dtype = "I32";
            t.shape = {5120};
            st.put("norm.weight", t);
            EXPECT(qe_dfl::schema(st, 50000) == "norm.weight: dtype I32");
        }
        {
            SafeTensors st = mk_schema_set(50000);
            TensorInfo t;
            t.dtype = "BF16";
            t.shape = {5120, 1};
            st.put("hidden_norm.weight", t);
            EXPECT(qe_dfl::schema(st, 50000) == "hidden_norm.weight: rank 2");
        }
        {
            SafeTensors st = mk_schema_set(50000);
            TensorInfo t;
            t.dtype = "BF16";
            t.shape = {5121};
            st.put("norm.weight", t);
            EXPECT(qe_dfl::schema(st, 50000) == "norm.weight: shape dim 0 = 5121");
        }
        {
            SafeTensors st = mk_schema_set(50000);
            TensorInfo t;
            t.dtype = "BF16";
            t.shape = {5120};
            st.put("layers.5.input_layernorm.weight", t);
            EXPECT(qe_dfl::schema(st, 50000) == "more than 5 layers");
        }
    }

    // -- flash_ng: RowsKey::same (a prepared buffer is reusable only for the same token window)
    {
        std::vector<int> h(14);
        for (int i = 0; i < 14; i++) h[i] = 100 + i;
        flash_ng::RowsKey k;
        k.t0 = 10, k.m = 4, k.s0 = 8;  // (window h[8 .. 14))
        k.win.assign(h.begin() + 8, h.begin() + 14);
        EXPECT(k.same(10, 4, h));
        EXPECT(!k.same(11, 4, h));
        EXPECT(!k.same(10, 5, h));
        std::vector<int> short_h(h.begin(), h.begin() + 13);
        EXPECT(!k.same(10, 4, short_h));  // (the history is too short for t0 + m)
        k.win[0] = 42;
        EXPECT(!k.same(10, 4, h));  // (a different window)
        k.win[0] = 108;
        EXPECT(k.same(10, 4, h));
        flash_ng::RowsKey k2;
        k2.t0 = 1, k2.m = 4, k2.s0 = 0;  // (the window clamps at the start of the history)
        k2.win.assign(h.begin(), h.begin() + 5);
        EXPECT(k2.same(1, 4, h));
        k2.win.pop_back();
        EXPECT(!k2.same(1, 4, h));  // (a window of the wrong size)
    }

    // -- flash_ng: rows_par (every row built exactly once, 8 parts from 256 rows, cancel checked every 64 rows)
    {
        std::vector<int> h(300);
        for (int i = 0; i < 300; i++) h[i] = i;
        std::vector<int> rec(300, 0);
        flash_ng::rows_par(h, 0, 300, nullptr, 0,
                           [&rec](const std::vector<int>&, int t, unsigned short*) { rec[t]++; });
        for (int j = 0; j < 300; j++) EXPECT(rec[j] == 1);
        std::vector<int> small(128);
        for (int i = 0; i < 128; i++) small[i] = i;
        std::vector<int> rec1(128, 0);
        flash_ng::rows_par(small, 5, 128, nullptr, 0,
                           [&rec1](const std::vector<int>&, int t, unsigned short*) { rec1[t - 5]++; });
        for (int j = 0; j < 128; j++) EXPECT(rec1[j] == 1);
        // cancelled before the build: a part stops at the next 64-row boundary, so the rows in the second half of
        // every 64-row block are the only ones built
        std::vector<int> h2(256);
        for (int i = 0; i < 256; i++) h2[i] = i;
        std::vector<int> filled(256, 0);
        std::atomic<bool> cancel{true};
        flash_ng::rows_par(h2, 0, 256, nullptr, 0,
                           [&filled](const std::vector<int>&, int t, unsigned short*) { filled[t]++; }, &cancel);
        for (int j = 0; j < 256; j++) EXPECT(filled[j] == ((j & 63) >= 32));
    }

    // -- flash_ng: NgPool (part 0 on the caller, the rest on the workers, run() waits for all)
    {
        std::mutex m;
        std::set<int> got;
        flash_ng::NgPool::get().run(4,
                                    [&got, &m](int k) {
                                        std::lock_guard<std::mutex> l(m);
                                        got.insert(k);
                                    });
        EXPECT(got.size() == 4 && got.count(0) && got.count(1) && got.count(2) && got.count(3));
        got.clear();
        flash_ng::NgPool::get().run(1,
                                    [&got, &m](int k) {
                                        std::lock_guard<std::mutex> l(m);
                                        got.insert(k);
                                    });
        EXPECT(got.size() == 1 && got.count(0));
        got.clear();
        flash_ng::NgPool::get().run(3,
                                    [&got, &m](int k) {
                                        std::lock_guard<std::mutex> l(m);
                                        got.insert(k);
                                    });
        EXPECT(got.size() == 3);
    }

    // -- gptoss::DfCosts: the context bucket and the cost update (a stall moves the mean little, a lower time at once)
    {
        EXPECT(gptoss::DfCosts::bucket(0) == 0);
        EXPECT(gptoss::DfCosts::bucket(1023) == 0);
        EXPECT(gptoss::DfCosts::bucket(2048) == 1);
        EXPECT(gptoss::DfCosts::bucket(4095) == 1);
        EXPECT(gptoss::DfCosts::bucket(4096) == 2);
        EXPECT(gptoss::DfCosts::bucket(262144) == 8);
        EXPECT(gptoss::DfCosts::bucket(524288) == 9);
        EXPECT(gptoss::DfCosts::bucket(1 << 30) == 9);
        double t = 4.0;
        bool h = true;
        gptoss::DfCosts::upd(t, h, 7.0);
        EXPECT(std::fabs(t - 4.06) < 1e-12);  // (a 75 % jump is a stall: 2 % of it)
        gptoss::DfCosts::upd(t, h, 2.0);
        EXPECT(std::fabs(t - 3.03) < 1e-12);  // (a lower time is believed at once: half the gap)
        gptoss::DfCosts::upd(t, h, 2.2);
        EXPECT(std::fabs(t - 2.615) < 1e-12);  // (a lower time again: half the gap)
        gptoss::DfCosts::upd(t, h, 3.0);
        EXPECT(std::fabs(t - 2.663125) < 1e-12);  // (in between: 12.5 % of it)
        double t2 = 0.0;
        bool h2 = false;
        gptoss::DfCosts::upd(t2, h2, 9.0);
        EXPECT(t2 == 9.0 && h2);  // (the first sample is taken as is)
    }

    // -- gptoss::DfPolicy: the cost estimate (measured, on the line through the nearest, then a prior) and
    // near_b (the nearest measured size, one below before one above)
    {
        double t[9] = {}, u[9] = {2, 2, 2, 2, 2, 2, 2, 2, 2};
        bool h[9] = {};
        t[4] = 5;
        h[4] = true;
        EXPECT(gptoss::DfPolicy::est(t, h, 4, 1) == 5.0);  // (measured)
        double ti[9] = {};
        bool hi[9] = {};
        ti[2] = 5, hi[2] = true, ti[6] = 13, hi[6] = true;
        EXPECT(gptoss::DfPolicy::est(ti, hi, 4, 1) == 9.0);  // (5 + (13 - 5) * 2 / 4)
        double t2[9] = {};
        bool h2[9] = {};
        t2[3] = 8;
        h2[3] = true;
        EXPECT(gptoss::DfPolicy::est(t2, h2, 5, 1) == 12.0);  // (8 * (1 + 0.25 * 2))
        double t3[9] = {};
        bool h3[9] = {};
        t3[2] = 4, h3[2] = true, t3[4] = 10, h3[4] = true;
        EXPECT(gptoss::DfPolicy::est(t3, h3, 6, 1) == 16.0);  // (10 + (10 - 4) * 2 / 2)
        double t4[9] = {};
        bool h4[9] = {};
        t4[5] = 6;
        h4[5] = true;
        EXPECT(gptoss::DfPolicy::est(t4, h4, 3, 1) == 4.0);  // (6 / (1 + 0.25 * 2))
        double t5[9] = {};
        bool h5[9] = {};
        t5[6] = 4, h5[6] = true, t5[8] = 10, h5[8] = true;
        EXPECT(gptoss::DfPolicy::est(t5, h5, 5, 1) == 1.0);  // (max(0.2 * 4, 4 - (10 - 4) * 1 / 2))
        double t6[9] = {};
        bool h6[9] = {};
        EXPECT(gptoss::DfPolicy::est(t6, h6, 3, 1) == -1.0);  // (nothing measured: the caller's prior)
        bool hu[9] = {};
        hu[4] = true;
        u[4] = 7;
        EXPECT(gptoss::DfPolicy::near_b(u, hu, 4) == 7.0);  // (this size)
        hu[2] = true;
        u[2] = 9;
        EXPECT(gptoss::DfPolicy::near_b(u, hu, 3) == 9.0);  // (one below before one above)
        bool hn[9] = {};
        EXPECT(gptoss::DfPolicy::near_b(u, hn, 4) == -1.0);  // (nothing)
    }

    // -- gptoss::DfPolicy: the block-size state machine on a seeded process-wide cost table. One-row verify 3 ms,
    // drafter pass 1.6 ms (bucket 0): a block pays, so 3 shadows (16 steps apart, the step is counted after the
    // shadow's own step) start a block of 4, which switches to 5 (the 2 % margin), probes a neighbour (the gap
    // doubling), and stops back to plain when the acceptance dies (12 tested drafts and a 3 % margin), the next
    // shadow 300 steps away (a shadow costs <= 0.2 % of the time between shadows)
    {
        gptoss::DfCosts& C = gptoss::DfCosts::get();
        std::memset(C.tv, 0, sizeof C.tv);
        std::memset(C.td, 0, sizeof C.td);
        std::memset(C.hv, 0, sizeof C.hv);
        std::memset(C.hd, 0, sizeof C.hd);
        C.hv[0][1] = true;
        C.tv[0][1] = 3.0;
        for (int B = 2; B <= 8; B++) {
            C.hd[0][B] = true;
            C.td[0][B] = 1.6;
        }
        gptoss::DfPolicy p;
        p.at(1000);
        EXPECT(std::fabs(p.tv1() - 3.0) < 1e-12);
        EXPECT(std::fabs(p.verify_ms(1) - 3.0) < 1e-12);
        EXPECT(std::fabs(p.verify_ms(4) - 5.25) < 1e-12);  // (3 * (1 + 0.25 * 3))
        EXPECT(std::fabs(p.draft_ms(4) - 1.6) < 1e-12);
        EXPECT(!p.hopeless());
        std::vector<int> shadow_steps, probe_steps;
        int cur_after_third = -1;
        int stop_at = -1;
        for (int s = 0; s <= 130; s++) {
            const int b = p.choose(1000);
            if (p.want_shadow) {
                shadow_steps.push_back(s);
                p.shadow_started();
                p.seen(1, 0, 3.0, 0, false, 1000);
                p.shadow_seen(4, 2, 1.6);
                if (s == 50) {
                    cur_after_third = p.cur;
                    EXPECT(p.want_context());  // (a block runs: the drafter's context is fed)
                }
            } else if (b > 1) {
                if (p.probing) probe_steps.push_back(s);
                const int ok = (s < 120) ? 3 : 0;  // (good acceptance until 120, then none: the block stops paying)
                p.seen(b, 1.6, 3.0 * (1.0 + 0.25 * (b - 1)), ok, true, 1000);
                if (s == 53) EXPECT(p.cur == 5);  // (the switch to the better size, 2 % margin)
                if (s == 85) EXPECT(p.cur == 5);  // (the probe changes the size for one step only)
                if (s == 129) EXPECT(p.cur == 4);
            } else {
                p.seen(1, 0, 3.0, 0, false, 1000);
            }
            if (p.cur == 1 && s > 50 && stop_at < 0) stop_at = s;
        }
        EXPECT(shadow_steps.size() == 3 && shadow_steps[0] == 16 && shadow_steps[1] == 33 && shadow_steps[2] == 50);
        EXPECT(cur_after_third == 4 && p.nshadow == 3 && p.tries == 3 && p.fails == 2);
        EXPECT(probe_steps.size() == 1 && probe_steps[0] == 85);
        EXPECT(stop_at == 130);  // (the stop: 12 tested drafts and plain 3 % ahead of the best block)
        EXPECT(p.cur == 1 && p.next_try == 431 && p.try_gap == 300);
        EXPECT(p.step == 131 && !p.want_context());
        bool again = false;
        for (int s = 131; s < 431; s++) {
            p.choose(1000);
            if (p.want_shadow) {
                again = true;
                break;
            }
            p.seen(1, 0, 3.0, 0, false, 1000);
        }
        EXPECT(!again);  // (no shadow before the next_try)
    }

    // -- gptoss::DfPolicy: tv1 over buckets (the nearest bucket with a one-row time, then the 3 ms prior) and the
    // hopeless case (no block pays even with every draft accepted: never a shadow)
    {
        gptoss::DfCosts& C = gptoss::DfCosts::get();
        std::memset(C.tv, 0, sizeof C.tv);
        std::memset(C.td, 0, sizeof C.td);
        std::memset(C.hv, 0, sizeof C.hv);
        std::memset(C.hd, 0, sizeof C.hd);
        gptoss::DfPolicy r;
        r.at(1000);
        EXPECT(std::fabs(r.tv1() - 3.0) < 1e-12);  // (the prior)
        C.hv[3][1] = true;
        C.tv[3][1] = 5.0;
        EXPECT(std::fabs(r.tv1() - 5.0) < 1e-12);  // (bucket 3, nearest to 0)
        std::memset(C.tv, 0, sizeof C.tv);
        std::memset(C.hv, 0, sizeof C.hv);
        C.hv[0][1] = true;
        C.tv[0][1] = 3.0;
        for (int B = 2; B <= 8; B++) {
            C.hd[0][B] = true;
            C.td[0][B] = 100.0;
        }
        gptoss::DfPolicy q;
        int shadows = 0;
        for (int s = 0; s < 61; s++) {
            q.choose(1000);
            if (q.want_shadow) {
                shadows++;
                q.shadow_started();
                q.seen(1, 0, 3.0, 0, false, 1000);
                q.shadow_seen(4, 2, 100.0);
            } else {
                q.seen(1, 0, 3.0, 0, false, 1000);
            }
        }
        EXPECT(shadows == 0 && q.cur == 1 && q.hopeless());
    }

    if (fails) {
        printf("dflash_host_unit: %d failures\n", fails);
        return 1;
    }
    printf("dflash_host_unit: ok\n");
    return 0;
}
