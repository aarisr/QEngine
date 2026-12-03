"""Characterization test: pins line by line the full text Metrics.prometheus() returns for a
filled-in fake state: session counters, per-class request and queue-wait histograms, adapt
counters, engine/KV/archive info, GPUs. The clock is frozen before the Metrics object exists,
so the background bucketing loop sees the frozen time too: every value in the expected text
below is deterministic, and the output must not change across refactorings.
Run: python3 tests/test_char_prometheus.py"""
import collections
import json
import os
import sys
import tempfile
import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
_nv = types.ModuleType("pynvml")


def _no_nvml():
    raise RuntimeError("NVML disabled in the mock test")


_nv.nvmlInit = _no_nvml
sys.modules["pynvml"] = _nv

import metrics  # noqa: E402

T = 1_700_000_000.0  # frozen clock; patched before Metrics exists, so the loop thread is deterministic too
metrics.time.time = lambda: T

_d = tempfile.mkdtemp(prefix="qe_char_")
with open(os.path.join(_d, "stats.json"), "w") as _f:
    json.dump({  # global totals from before this run: never printed by /metrics, only a trap for refactors
        "requests": 5, "errors": 1, "prompt_tokens": 20, "cached_tokens": 8,
        "gen_tokens": 100, "decode_s": 4, "energy_j": 10.5, "spec_steps": 3,
        "spec_drafted": 4, "spec_accepted": 2, "think_tokens": 6,
        "reply_end_snapshots": 2, "reply_end_snapshot_s": 0.1, "uptime_s": 1000,
        "steps": 50, "seq_steps": 48, "images": 1, "image_tokens": 3,
        "prefill_tokens": 15, "prefill_s": 2.5,
        "cache_src": {"live": 2, "archive": 5},
        "records": {"peak_tok_s": 55.5, "max_agents": 9, "longest_context": 8000},
        "runs": 7, "first_start": 1690000000,
    }, _f)

m = metrics.Metrics(os.path.join(_d, "stats.json"))
m.bg_reserved_seqs = 2

with m.lock:
    s = m.session
    s["requests"] = 11
    s["errors"] = 2
    s["prompt_tokens"] = 130
    s["cached_tokens"] = 40
    s["prefill_tokens"] = 90
    s["prefill_s"] = 3.5
    s["gen_tokens"] = 250
    s["decode_s"] = 12
    s["steps"] = 100
    s["seq_steps"] = 95
    s["images"] = 1
    s["image_tokens"] = 7
    s["energy_j"] = 42.7
    s["spec_steps"] = 33
    s["spec_drafted"] = 41
    s["spec_accepted"] = 27
    s["think_tokens"] = 19
    s["reply_end_snapshots"] = 4
    s["reply_end_snapshot_s"] = 0.24
    s["cache_src"] = {"live": 3, "archive": 2, "other slot": 1}  # "none" absent: the .get default path
    m.requests_by_class = {"interactive": 8, "background": 3}
    # 11 bucket counts + one over-300 count + the sum, as the constructor builds them
    m.qwait = {
        "interactive": [1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 3.57],
        "background": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 400.0],
    }
    m.decode_ev.append((T - 5, 120))  # tok_s_10 = 120 / 10 = 12.0
    m.jobs[1] = {"label": "d", "state": "decode", "class": "interactive", "t_q": T, "t_d": T - 2,
                 "gen": 50, "cached": 0, "slot": 0, "ev": collections.deque()}
    m.jobs[2] = {"label": "q1", "state": "queued", "class": "interactive", "prompt": 10,
                 "t_q": T - 1, "gen": 0, "cached": 0, "slot": -1, "ev": collections.deque()}
    m.jobs[3] = {"label": "q2", "state": "queued", "class": "background", "prompt": 20,
                 "t_q": T - 3, "gen": 0, "cached": 0, "slot": -1, "ev": collections.deque()}
    m.jobs[4] = {"label": "d2", "state": "decode", "class": "background", "t_q": T - 5, "t_d": T - 1,
                 "gen": 7, "cached": 0, "slot": 1, "ev": collections.deque()}
    m.gpus = [{"i": 0, "mem": 123456789, "power": 88.2, "temp": 61, "util": 97},
              {"i": 1, "mem": 111111111, "power": 42.0, "temp": 55, "util": 3}]

m.engine_snapshot({
    "pool_tokens": 100000,
    "slots": [{"pos": 1200}, {"pos": 800}],
    "parked_interactive_total": 3,
    "parked_seconds_total": 15.5,
    "archives": {
        "restore_hits_own": 4, "restore_hits_sibling": 2,
        "restore_tokens_own": 900, "restore_tokens_sibling": 300,
        "sibling_indexed": 6, "sibling_rescans": 2,
        "tiers": [
            {"tier": "hot", "bytes": 1000, "objects": 5, "evictions": 1, "cap": 5000},
            {"tier": "warm", "bytes": 2000, "objects": 7, "evictions": 0, "cap": 20000},
        ],
    },
})


class _Adapt:
    def read(self):
        return (7, 9, 5, 4, 6, 3, 2, 1)


m.adapt = _Adapt()

EXPECTED = """# HELP qengine_generated_tokens_total tokens generated since start
# TYPE qengine_generated_tokens_total counter
qengine_generated_tokens_total 250
# HELP qengine_prompt_tokens_total prompt tokens since start
# TYPE qengine_prompt_tokens_total counter
qengine_prompt_tokens_total 130
# HELP qengine_cached_tokens_total prompt tokens served from the cache
# TYPE qengine_cached_tokens_total counter
qengine_cached_tokens_total 40
# HELP qengine_prefill_tokens_total prompt tokens computed
# TYPE qengine_prefill_tokens_total counter
qengine_prefill_tokens_total 90
# HELP qengine_requests_total requests since start
# TYPE qengine_requests_total counter
qengine_requests_total 11
# HELP qengine_requests_by_class_total requests by request class since this process started
# TYPE qengine_requests_by_class_total counter
qengine_requests_by_class_total{class="interactive"} 8
qengine_requests_by_class_total{class="background"} 3
# HELP qengine_thinking_tokens_total reasoning tokens generated (requests under the think-budget controller)
# TYPE qengine_thinking_tokens_total counter
qengine_thinking_tokens_total 19
# HELP qengine_reply_end_snapshots_total Qwen3.8-27B reply-end DeltaNet snapshots saved
# TYPE qengine_reply_end_snapshots_total counter
qengine_reply_end_snapshots_total 4
# HELP qengine_reply_end_snapshot_seconds_total Cumulative synchronous time spent scheduling reply-end snapshots
# TYPE qengine_reply_end_snapshot_seconds_total counter
qengine_reply_end_snapshot_seconds_total 0.24
# HELP qengine_reply_end_snapshot_seconds_per_snapshot Mean synchronous time to schedule one reply-end snapshot
# TYPE qengine_reply_end_snapshot_seconds_per_snapshot gauge
qengine_reply_end_snapshot_seconds_per_snapshot 0.06
# HELP qengine_spec_verify_steps_total speculative verify steps (accepted + steps = tokens emitted)
# TYPE qengine_spec_verify_steps_total counter
qengine_spec_verify_steps_total 33
# HELP qengine_spec_drafted_tokens_total draft tokens verified (MTP and lookup)
# TYPE qengine_spec_drafted_tokens_total counter
qengine_spec_drafted_tokens_total 41
# HELP qengine_spec_accepted_tokens_total draft tokens the model accepted (MTP and lookup)
# TYPE qengine_spec_accepted_tokens_total counter
qengine_spec_accepted_tokens_total 27
# HELP qengine_queue_wait_seconds time a request waited in the queue before its prefill started
# TYPE qengine_queue_wait_seconds histogram
qengine_queue_wait_seconds_bucket{class="background",le="0.05"} 0
qengine_queue_wait_seconds_bucket{class="background",le="0.1"} 0
qengine_queue_wait_seconds_bucket{class="background",le="0.25"} 0
qengine_queue_wait_seconds_bucket{class="background",le="0.5"} 0
qengine_queue_wait_seconds_bucket{class="background",le="1"} 0
qengine_queue_wait_seconds_bucket{class="background",le="2"} 0
qengine_queue_wait_seconds_bucket{class="background",le="5"} 0
qengine_queue_wait_seconds_bucket{class="background",le="10"} 0
qengine_queue_wait_seconds_bucket{class="background",le="30"} 0
qengine_queue_wait_seconds_bucket{class="background",le="60"} 0
qengine_queue_wait_seconds_bucket{class="background",le="300"} 0
qengine_queue_wait_seconds_bucket{class="background",le="+Inf"} 1
qengine_queue_wait_seconds_sum{class="background"} 400.0
qengine_queue_wait_seconds_count{class="background"} 1
qengine_queue_wait_seconds_bucket{class="interactive",le="0.05"} 1
qengine_queue_wait_seconds_bucket{class="interactive",le="0.1"} 1
qengine_queue_wait_seconds_bucket{class="interactive",le="0.25"} 2
qengine_queue_wait_seconds_bucket{class="interactive",le="0.5"} 2
qengine_queue_wait_seconds_bucket{class="interactive",le="1"} 2
qengine_queue_wait_seconds_bucket{class="interactive",le="2"} 3
qengine_queue_wait_seconds_bucket{class="interactive",le="5"} 3
qengine_queue_wait_seconds_bucket{class="interactive",le="10"} 3
qengine_queue_wait_seconds_bucket{class="interactive",le="30"} 3
qengine_queue_wait_seconds_bucket{class="interactive",le="60"} 3
qengine_queue_wait_seconds_bucket{class="interactive",le="300"} 3
qengine_queue_wait_seconds_bucket{class="interactive",le="+Inf"} 3
qengine_queue_wait_seconds_sum{class="interactive"} 3.57
qengine_queue_wait_seconds_count{class="interactive"} 3
# HELP qengine_prompt_cache_requests_total requests by where their cached prompt prefix came from
# TYPE qengine_prompt_cache_requests_total counter
qengine_prompt_cache_requests_total{source="live"} 3
qengine_prompt_cache_requests_total{source="archive"} 2
qengine_prompt_cache_requests_total{source="other_slot"} 1
qengine_prompt_cache_requests_total{source="none"} 0
# HELP qengine_dfa_verifications_total adaptive DFlash2 block verifications (engine lifetime)
# TYPE qengine_dfa_verifications_total counter
qengine_dfa_verifications_total 7
# HELP qengine_dfa_drafts_verified_total block drafts those verifications verified (engine lifetime)
# TYPE qengine_dfa_drafts_verified_total counter
qengine_dfa_drafts_verified_total 9
# HELP qengine_dfa_drafts_accepted_total block drafts the model accepted (engine lifetime)
# TYPE qengine_dfa_drafts_accepted_total counter
qengine_dfa_drafts_accepted_total 5
# HELP qengine_mba_verifications_total shared batched MTP verifications (sequence-steps) (engine lifetime)
# TYPE qengine_mba_verifications_total counter
qengine_mba_verifications_total 4
# HELP qengine_mba_drafts_verified_total MTP drafts they verified (engine lifetime)
# TYPE qengine_mba_drafts_verified_total counter
qengine_mba_drafts_verified_total 6
# HELP qengine_mba_drafts_accepted_total MTP drafts the model accepted (engine lifetime)
# TYPE qengine_mba_drafts_accepted_total counter
qengine_mba_drafts_accepted_total 3
# HELP qengine_mba_even_split_drafts_total MTP drafts an even split would have verified (engine lifetime)
# TYPE qengine_mba_even_split_drafts_total counter
qengine_mba_even_split_drafts_total 2
# HELP qengine_mba_plans_total batched MTP share plans made (engine lifetime)
# TYPE qengine_mba_plans_total counter
qengine_mba_plans_total 1
# HELP qengine_energy_joules_total GPU energy since start
# TYPE qengine_energy_joules_total counter
qengine_energy_joules_total 42.7
# HELP qengine_decode_tokens_per_second decode rate (10 s)
# TYPE qengine_decode_tokens_per_second gauge
qengine_decode_tokens_per_second 12.0
# HELP qengine_active_sequences sequences running
# TYPE qengine_active_sequences gauge
qengine_active_sequences 2
# HELP qengine_bg_reserved_seqs sequence slots reserved for background requests
# TYPE qengine_bg_reserved_seqs gauge
qengine_bg_reserved_seqs 2
# HELP qengine_background_active_sequences active background sequences
# TYPE qengine_background_active_sequences gauge
qengine_background_active_sequences 1
# HELP qengine_parked_interactive_total interactive sequences parked for background admissions
# TYPE qengine_parked_interactive_total counter
qengine_parked_interactive_total 3
# HELP qengine_parked_seconds_total interactive sequence seconds parked for background admissions
# TYPE qengine_parked_seconds_total counter
qengine_parked_seconds_total 15.5
# HELP qengine_archive_restore_hits_total archives restored from writable or sibling read-only stores
# TYPE qengine_archive_restore_hits_total counter
qengine_archive_restore_hits_total{source="own"} 4
qengine_archive_restore_hits_total{source="sibling"} 2
# HELP qengine_archive_restore_tokens_total tokens carried by restored archives from each source
# TYPE qengine_archive_restore_tokens_total counter
qengine_archive_restore_tokens_total{source="own"} 900
qengine_archive_restore_tokens_total{source="sibling"} 300
# HELP qengine_archive_sibling_indexed sibling arms' read-only archive files currently indexed (QE_DISK_CACHE_READ_DIRS)
# TYPE qengine_archive_sibling_indexed gauge
qengine_archive_sibling_indexed 6
# HELP qengine_archive_sibling_rescans_total idle rescans of the sibling store directories (engine lifetime)
# TYPE qengine_archive_sibling_rescans_total counter
qengine_archive_sibling_rescans_total 2
# HELP qengine_archive_tier_bytes bytes held by the persistent archive tier
# TYPE qengine_archive_tier_bytes gauge
qengine_archive_tier_bytes{tier="hot"} 1000
qengine_archive_tier_bytes{tier="warm"} 2000
# HELP qengine_archive_tier_objects archive files held by the persistent tier
# TYPE qengine_archive_tier_objects gauge
qengine_archive_tier_objects{tier="hot"} 5
qengine_archive_tier_objects{tier="warm"} 7
# HELP qengine_archive_tier_evictions_total archive files the tier dropped (LRU, TTL, latest-only, cap)
# TYPE qengine_archive_tier_evictions_total counter
qengine_archive_tier_evictions_total{tier="hot"} 1
qengine_archive_tier_evictions_total{tier="warm"} 0
# HELP qengine_archive_tier_cap_bytes hard byte cap of the persistent archive tier
# TYPE qengine_archive_tier_cap_bytes gauge
qengine_archive_tier_cap_bytes{tier="hot"} 5000
qengine_archive_tier_cap_bytes{tier="warm"} 20000
# HELP qengine_queued_requests requests waiting
# TYPE qengine_queued_requests gauge
qengine_queued_requests 2
# HELP qengine_queued_by_class requests waiting (class interactive)
# TYPE qengine_queued_by_class gauge
qengine_queued_by_class{class="interactive"} 1
# HELP qengine_queued_by_class requests waiting (class background)
# TYPE qengine_queued_by_class gauge
qengine_queued_by_class{class="background"} 1
# HELP qengine_kv_pool_tokens KV pool capacity (tokens)
# TYPE qengine_kv_pool_tokens gauge
qengine_kv_pool_tokens 100000
# HELP qengine_kv_used_tokens tokens held in the KV pool
# TYPE qengine_kv_used_tokens gauge
qengine_kv_used_tokens 2000
qengine_gpu_memory_used_bytes{gpu="0"} 123456789
qengine_gpu_power_watts{gpu="0"} 88.2
qengine_gpu_temperature_celsius{gpu="0"} 61
qengine_gpu_utilization_percent{gpu="0"} 97
qengine_gpu_memory_used_bytes{gpu="1"} 111111111
qengine_gpu_power_watts{gpu="1"} 42.0
qengine_gpu_temperature_celsius{gpu="1"} 55
qengine_gpu_utilization_percent{gpu="1"} 3
"""


def check():
    got = m.prometheus()
    g, e = got.splitlines(), EXPECTED.splitlines()
    for i in range(max(len(g), len(e))):
        a = g[i] if i < len(g) else "<missing>"
        b = e[i] if i < len(e) else "<missing>"
        if a != b:
            raise AssertionError(f"line {i + 1} differs:\n got: {a!r}\n exp: {b!r}")
    if len(g) != len(e):
        raise AssertionError(f"line count differs: got {len(g)}, expected {len(e)}")


check()
print("test_char_prometheus ok", flush=True)


def test_char_prometheus():  # pytest: the checks above ran at import
    pass
