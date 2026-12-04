// Host-only (no CUDA) decision logic of the DFlash2 block drafter and of the flash n-gram ahead row building,
// so tests/dflash_host_unit.cpp can pin it on the CPU. The GPU side (dflash.cpp, kernels/dflash.cuh,
// ngram_ahead.h) keeps calling the same logic; the call sites are behaviour-identical.
//
// - qe_dfl: the weight / schema / ring byte counts dflash.cpp computes around a load (Worker::dfl_weight_bytes,
//   Worker::dfl_schema, Worker::dfl_ring_bytes). The drafter shape constants come from dflash_dims.h, where they
//   are single-sourced for kernels/dflash.cuh, common.h, dflash.cpp and df_adapt.h alike.
// - flash_ng: NgPool / rows_par / RowsKey, moved out of ngram_ahead.h (which keeps the CUDA-touching RowsAhead).
#pragma once
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#include "dflash_dims.h"
#include "env.h"
#include "safetensors.h"

namespace qe_dfl {


// Worker::dfl_weight_bytes: the VRAM of the drafter per card (estimate before loading). The MLP is split over the
// cards (QE_DF_TP=1, dfl_load): the largest card's share (review L9); QE_DF_KP8: the conv kernel projections as
// INT8 + group scales
inline size_t weight_bytes(const SafeTensors& st, int ngpu) {
    const bool tp = ngpu > 1 && env_int("QE_DF_TP", 1) != 0;
    const double mlp = tp ? (double)((kInter / 128 + ngpu - 1) / ngpu) * 128 / kInter : 1.0;
    size_t b = 0;
    for (int l = 0; l < kDflLayers; l++) {
        const std::string p = "layers." + std::to_string(l) + ".";
        for (const char* n : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"})
            b += st.get(p + n + ".weight_packed").nbytes + st.get(p + n + ".weight_scale").nbytes;
        for (const char* n : {"mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"})
            b += (size_t)(mlp * (st.get(p + n + ".weight_packed").nbytes + st.get(p + n + ".weight_scale").nbytes));
        const size_t kp = st.get(p + "attention_conv.kernel_projection.weight").nbytes + st.get(p + "mlp_conv.kernel_projection.weight").nbytes;
        b += env_int("QE_DF_KP8", 1) ? kp / 2 + kp / 128 : kp;  // INT8 + group scales
    }
    b += st.get("fc.weight_packed").nbytes + st.get("fc.weight_scale").nbytes;
    b += st.get("candidate_selector.hidden_projection.weight").nbytes;
    return b + ((size_t)kChunk * kDflTaps * kDflHid * 2) + ((size_t)96 << 20);  // tap buffer + small buffers
}

// Worker::dfl_schema: the drafter tensors a checkpoint must carry (the first error, "" when they do)
inline std::string schema(const SafeTensors& st, int vocab) {
    auto chk = [&](const std::string& n, std::vector<long long> shape, std::initializer_list<const char*> dt) -> std::string {
        if (!st.has(n)) return "missing tensor " + n;
        const TensorInfo& t = st.get(n);
        bool ok = false;
        for (const char* x : dt) ok |= t.dtype == x;
        if (!ok) return n + ": dtype " + t.dtype;
        if (shape.size() != t.shape.size()) return n + ": rank " + std::to_string(t.shape.size());
        for (size_t i = 0; i < shape.size(); i++)
            if (shape[i] >= 0 ? t.shape[i] != shape[i] : t.shape[i] < -shape[i]) return n + ": shape dim " + std::to_string(i) + " = " + std::to_string(t.shape[i]);
        return "";
    };
    auto w4 = [&](const std::string& n, long long rows, long long k) {
        std::string e = chk(n + ".weight_packed", {rows, k / 8}, {"I32"});
        return e.empty() ? chk(n + ".weight_scale", {rows, k / 128}, {"F16", "BF16"}) : e;
    };
    const long long H = kDflHid;
    std::vector<std::string> errs = {
        w4("fc", H, kDflTaps * H), chk("hidden_norm.weight", {H}, {"BF16"}), chk("norm.weight", {H}, {"BF16"}),
        chk("candidate_selector.hidden_projection.weight", {kDflRank, H}, {"BF16"}),
        chk("candidate_selector.predecessor_codebook", {-(long long)vocab, kDflRank}, {"BF16"}),
        chk("candidate_selector.successor_codebook", {-(long long)vocab, kDflRank}, {"BF16"})};
    for (int l = 0; l < kDflLayers; l++) {
        const std::string p = "layers." + std::to_string(l) + ".";
        for (const char* n : {"input_layernorm.weight", "post_attention_layernorm.weight"}) errs.push_back(chk(p + n, {H}, {"BF16"}));
        for (const char* n : {"self_attn.q_norm.weight", "self_attn.k_norm.weight"}) errs.push_back(chk(p + n, {kDflHd}, {"BF16"}));
        for (const char* n : {"attention_conv.base_kernel", "mlp_conv.base_kernel"}) errs.push_back(chk(p + n, {2, 2, H}, {"BF16"}));
        for (const char* n : {"attention_conv.kernel_projection.weight", "mlp_conv.kernel_projection.weight"})
            errs.push_back(chk(p + n, {kDflKp, H}, {"BF16"}));
        errs.push_back(w4(p + "self_attn.q_proj", kDflNq * kDflHd, H));
        errs.push_back(w4(p + "self_attn.k_proj", kDflNkv * kDflHd, H));
        errs.push_back(w4(p + "self_attn.v_proj", kDflNkv * kDflHd, H));
        errs.push_back(w4(p + "self_attn.o_proj", H, kDflNq * kDflHd));
        errs.push_back(w4(p + "mlp.gate_proj", kInter, H));
        errs.push_back(w4(p + "mlp.up_proj", kInter, H));
        errs.push_back(w4(p + "mlp.down_proj", H, kInter));
    }
    if (st.has("layers." + std::to_string(kDflLayers) + ".input_layernorm.weight")) errs.push_back("more than 5 layers");
    for (auto& e : errs)
        if (!e.empty()) return e;
    return "";
}

// Worker::dfl_ring_bytes: one drafter context ring
inline size_t ring_bytes() { return (size_t)kDflLayers * 2 * kDflRing * kDflNkv * kDflHd * 2 + kDflRing * 4; }

}  // namespace qe_dfl

namespace flash_ng {

// persistent workers: run(nt, part) calls part(0..nt-1), part(0) on the caller, and returns when all are done.
// Callers are serialized (one batch of parts at a time).
class NgPool {
public:
    static NgPool& get() {  // (never destroyed: a helper still building at process exit finds it alive)
        static NgPool* p = new NgPool;
        return *p;
    }
    void run(int nt, const std::function<void(int)>& part) {
        if (nt <= 1) { part(0); return; }
        std::lock_guard<std::mutex> call_mu(call_mu_);
        {
            std::unique_lock<std::mutex> l(mu_);
            while ((int)th_.size() < nt - 1) {
                const int id = (int)th_.size();
                th_.emplace_back([this, id] { loop(id + 1); });
            }
            fn_ = &part;
            nt_ = nt;
            left_ = nt - 1;
            gen_++;
        }
        cv_.notify_all();
        part(0);
        std::unique_lock<std::mutex> l(mu_);
        done_cv_.wait(l, [&] { return left_ == 0; });
        fn_ = nullptr;
    }
    ~NgPool() {
        {
            std::lock_guard<std::mutex> l(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : th_) t.join();
    }

private:
    void loop(int k) {
        unsigned long long seen = 0;
        for (;;) {
            const std::function<void(int)>* f = nullptr;
            {
                std::unique_lock<std::mutex> l(mu_);
                cv_.wait(l, [&] { return stop_ || gen_ != seen; });
                if (gen_ != seen) {  // (a pending part runs before stop_ is honoured: run() waits for it)
                    seen = gen_;
                    if (k < nt_) f = fn_;
                }
                if (!f) {
                    if (stop_) return;
                    continue;
                }
            }
            (*f)(k);
            std::lock_guard<std::mutex> l(mu_);
            if (--left_ == 0) done_cv_.notify_all();
        }
    }
    std::mutex call_mu_, mu_;
    std::condition_variable cv_, done_cv_;
    std::vector<std::thread> th_;
    const std::function<void(int)>* fn_ = nullptr;
    int nt_ = 0, left_ = 0;
    unsigned long long gen_ = 0;
    bool stop_ = false;
};

// rows t0 .. t0 + m - 1 of h, `row(h, t, out)` per row, over the persistent pool (8 parts from 256 rows, as before).
// cancel (optional): checked every 64 rows; a cancelled build leaves the rows incomplete (the caller drops them).
template <class RowFn>
inline void rows_par(const std::vector<int>& h, int t0, int m, unsigned short* out, size_t row_elems, RowFn row,
                     const std::atomic<bool>* cancel = nullptr) {
    const int nt = m >= 256 ? 8 : 1;
    auto part = [&](int k) {
        const int j1 = (int)((long)m * (k + 1) / nt);
        for (int j = (int)((long)m * k / nt); j < j1; j++) {
            if (cancel && (j & 63) == 0 && cancel->load(std::memory_order_relaxed)) return;
            row(h, t0 + j, out + (size_t)j * row_elems);
        }
    };
    if (nt == 1) { part(0); return; }
    NgPool::get().run(nt, part);
}

// The token window a batch's rows depend on: positions [s0, t0 + m) of the history (ngram_row reads h[t], h[t - 1],
// h[t - 2]; s0 = max(0, t0 - 2)).
struct RowsKey {
    int t0 = -1, m = 0, s0 = 0;
    std::vector<int> win;  // h[s0 .. t0 + m)
    bool same(int t0_, int m_, const std::vector<int>& h) const {
        if (t0_ != t0 || m_ != m || (int)h.size() < t0 + m) return false;
        const int s = std::max(0, t0 - 2);
        if (s != s0 || (int)win.size() != t0 + m - s0) return false;
        return std::equal(win.begin(), win.end(), h.begin() + s0);
    }
};

}  // namespace flash_ng
