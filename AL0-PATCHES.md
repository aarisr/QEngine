# al0 patch series on QEngine

This branch is upstream [bpx03/QEngine](https://github.com/bpx03/QEngine) **v1.6.2** plus our patches, one commit per patch, in numeric order, plus docs and follow-up commits. We run this exact series in production: Qwen3.8-27B INT4 on RTX 3090s, two TP2 instances behind a scheduler.

Upstream is the reference. We send a patch upstream only when it is proven:
- it applies on its own;
- it has its own test or reproduction;
- a performance change has before/after numbers.
Everything else stays here.

| Patch | What it does | Status |
|---|---|---|
| 0001 | flash: shared, read-only prefix objects across engine instances | fork-only (multi-instance) |
| 0011 | flash: publish shared prefixes asynchronously | fork-only (multi-instance) |
| 0012 | server: request classes (interactive / background); background cannot pause interactive | cooking (tied to our request header; needs a generic interface first) |
| 0013 | tools: parity and qtrace replay tooling | fork-only (internal tooling) |
| 0014 | cuda: report the first failing CUDA operation | cooking (debug aid; could become an opt-in flag) |
| 0015 | flash: widen KV capacity and row-block arithmetic to 64 bit | in al0/main (production); not sendable as-is: the CMake hunk anchors to 0001/0011 context, so it does not apply alone on 1.6.2; overflow only near INT_MAX, not seen in practice |
| 0016 | build: host build flags (parallelism cap, spill diagnostics) | fork-only (host-specific) |
| 0017 | flash: slot-state ownership window unit test | fork-only (tests 0018) |
| 0018 | flash: share a live prefix between instances | fork-only (multi-instance) |
| 0019 | flash: live-prefix compile fixes | empty on 1.6.2 (folded into 0011 and 0018) |
| 0023 | 27b: lift the register cap on the default i8v prefill tile (40-byte spill -> 0 on sm_86) | deployed 2026-11-27; no regression in the full-series 60-min arm comparison (per-active decode D +5.8% vs A); patch-specific prefill effect not isolated, so no upstream PR yet |
| 0025 | server: log the x-session-hash request header | fork-only (our gateway header) |
| 0026 | 27b: verify only as many DFlash2 drafts as pay (`QE_DF_ADAPT`) | deployed 2026-11-27; full-series arm rollout passed production comparison; `QE_DF_BATCH=0` in both arms (single-sequence DFlash2 only), adaptation effect not isolated, so no upstream PR yet |
| 0027 | 27b: batched MTP steps share rows by each conversation's acceptance | cooking (needs its own A/B) |
| 0028 | metrics: Prometheus series for speculative decoding, prompt-cache source, thinking tokens | cooking (better as an issue first; upstream has its own stats path) |
| 0029 | server: reserve N slots for background requests (`QE_BG_RESERVED_SEQS`, default 0 = off); a waiting background request may park the newest interactive seq | fork-only for now (tied to our request-class header; candidate for a generic proposal later) |
| 0030 | GEMM: reuse tables across builds keyed by model, GPU/card count, kernel-set hash and runtime setup; migrate only matching 1.6.2 legacy tables | QEngine build + CPU key/header/device-set tests passed; live no-retune confirmation awaits planned arm restart |
| 0031 | 27b: idle VRAM poll gate (`QE_IDLE_POLL_S`, default 30, 0 = old behaviour): the server's 1/s `mem_guard` skips `vram_tick` (cudaMemGetInfo per card, NVML) while no sequence or prefill is active and the pool is not shrunk; steps and prefills still tick | cooking, unproven on production, ships as a bet (hypothesis: idle driver traffic holds the TP3 cards at P2; mechanism not measured); also gates the metrics NVML 1/s poll while no job is open; CPU test `idle_poll_unit`; revert with `QE_IDLE_POLL_S=0` |
| 0032 | event-driven GPU polling with rate gates: `mem_guard`/`vram_tick` makes no GPU call while idle (admission in `start_begin`, KV growth in `ensure_cap`, every step and prefill chunk tick, `vram_tick` keeps its 200 ms gate, a shrunk pool keeps its cadence); `QE_IDLE_POLL_S` is now an optional idle heartbeat, default 0 = none (0031 default was 30); metrics NVML is read on scrape only, cached `QE_NVML_CACHE_S` (5 s) while busy, never while no job is open; CPU tests `idle_poll_unit`, `tests/test_metrics_nvml_gate.py` | cooking, unproven on production, ships as a bet (revert: `QE_IDLE_POLL_S=30` and `QE_NVML_CACHE_S=0`, or drop the patch) |
| 0033 | 27b: persistent KV store: on-demand flush (no continuous writes), two writable tiers (RAM /dev/shm + NVMe) with hard caps, start-up GC, QKVA0004 with steering key, session identity (x-session-hash, x-cache-ttl), DELETE /api/cache/session/{hash}, latest-checkpoint-only, TTL expiry, per-tier metrics | cooking (CPU tier/policy/archive-map tests pass; no GPU restore proof yet: needs an arm restart) |
| 0034 | 27b: save a kind-1 DeltaNet snapshot at each completed reply end (`QE_REPLY_END_SNAPSHOT`, default 1; 0 = old behavior); expose snapshot count and scheduling time in metrics | cooking; QEngine build with `nice -n 10` / `-j 8`, CPU CTest 3/3 and Python ordering/metrics tests passed; production effect unmeasured |
| 0037 | 27b: export archive restores from the RAM/NVMe store as Prometheus counters `qengine_archive_restore_hits_total` and `qengine_archive_restore_tokens_total`, labelled `source="own"` / `source="sibling"`; retain aggregate `Engine::restore_stats` / `qe_restore_stats` for compatibility, and omit source series when the source API is absent | cooking; CPU test `tests/test_metrics_restore_stats.py` (source-swap mutation-checked); build/CTest and production restore proof recorded |
| 0038 | 27b: a sibling arm's read-only archive (`QE_DISK_CACHE_READ_DIRS`) is never unlinked after a failed read-back: the superseded scan in `Engine::archive` reused its sub-states and unlinked the file on a checksum mismatch; now `may_unlink_unreadable(disk_readonly)` gates it (the other unlink paths were already guarded). Required before the cross-arm read is enabled | cooking; `tests/archive_tiers_unit.cpp` `test_read_only_sibling_never_targeted` (delete, expiry, older-in-session, superseded and the unlink rule; 3 mutations caught); engine build in the next image |
| 0039 | 27b: a sibling arm's newly flushed archives are picked up without a restart: `Engine::rescan_sibling_dirs()` re-lists the `QE_DISK_CACHE_READ_DIRS` directories, verifies only NEW `.qkv` names with the start-up code (`read_archive_file`, split out of `disk_init`: header, fingerprint, size; open for reading only), indexes them as `disk_readonly`, and forgets index entries whose file vanished (`disk_forget`/`drop_archive` never touch a read-only file; a copy already restored to RAM stays as a RAM archive; a held or pinned one is retried). No write, unlink, rename or utimensat in a sibling dir, sibling bytes never count against a tier cap, files that failed verification are not re-read until their mtime/size change. Runs from `mem_guard` (the server calls it about once a second, so the once-a-minute check there is the gate) only while idle (no active sequence, no prefill), every `QE_SIBLING_RESCAN_S` seconds (default 60, 0 = off = old behaviour). Metrics `qengine_archive_sibling_indexed` (gauge) and `qengine_archive_sibling_rescans_total` (counter) via `Engine::sibling_stats`, C API `qe_sibling_stats`, absent with an older library | cooking; `tests/archive_tiers_unit.cpp` `test_sibling_rescan_delta` (pure decision in `archive_tiers.h`, mutation-checked) and `tests/test_metrics_sibling_rescan.py`; no GPU proof: needs an arm restart with `QE_DISK_CACHE_READ_DIRS` set, then a flush on the other arm and a rise of the gauge |
| 0040 | server: x-request-class priority - ahead of interactive work, pauses after 0.5 s | in al0/main (production); tied to our x-request-class header (with 0012/0029); does not apply alone on 1.6.2 (server/app.py, tests/test_class_qos.py) |
| 0041 | server: paused and bulk work never block interactive requests | in al0/main (production); does not apply alone on 1.6.2 (server/app.py, src/engine.cpp, src/pool_order.h, tests/pool_order_unit.cpp, tests/test_class_qos.py) |
| 0042 | metrics: qengine_queue_wait_seconds{class} histogram | in al0/main (production); does not apply alone on 1.6.2 (server/metrics.py) |
| 0043 | archive: deadline-aware close flush | in al0/main (production); does not apply alone on 1.6.2 (server/app.py, server/engine.py, src/archive_tiers.h, src/capi.cpp, src/engine.cpp, src/engine.h, tests/archive_tiers_unit.cpp) |
| 0044 | metrics: qengine_requests_by_class_total{class} counter | al0/r7 only (not yet in al0/main); does not apply alone on 1.6.2 (server/metrics.py, tests/test_class_qos.py) |

Dropped: 0024 (pinned/split archives to disk). Upstream fixed the same problem in 1.6.0 (#47) without a new file format.

Already upstream from our reports: #40 and #41 (1.5.1), #47 (1.6.0).
