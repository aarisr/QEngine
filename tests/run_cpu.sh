#!/usr/bin/env bash
set -euo pipefail

ROOT=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
# fail fast when the interpreter lacks the python dependencies: a bare ModuleNotFoundError mid-run is otherwise
python3 - <<'PY' || exit 2
import importlib.util, sys
need = ("jinja2", "fastapi", "uvicorn", "numpy", "tokenizers", "pytest")
missing = [m for m in need if importlib.util.find_spec(m) is None]
if missing:
    for m in missing:
        print(f"missing python dependency: {m}", file=sys.stderr)
    print("install the requirements (requirements.txt, e.g. a venv with them) and put that python first in PATH", file=sys.stderr)
    sys.exit(1)
print("python dependencies: ok")
PY

python3 tests/test_assets.py
python3 tests/test_loop_guard.py
python3 tests/test_metrics_nvml_gate.py
python3 tests/test_metrics_queue_wait.py
python3 tests/test_metrics_restore_stats.py
python3 tests/test_metrics_sibling_rescan.py
python3 tests/test_protect_ids.py
python3 -m pytest -q tests/test_env.py::test_env_writes tests/test_env.py::test_python
python3 tests/test_qtrace_engine_replay.py
python3 tests/test_char_prometheus.py
python3 tests/test_char_pool_info.py
python3 tests/test_char_cache_admin.py
python3 -m pytest -q tests/test_probe_timer.py tests/test_script_start.py tests/test_harmony_chunks.py

docker run --rm -i --network=none --cpus=8 --memory=16g -v "$ROOT":/r:ro nvidia/cuda:13.1.1-devel-ubuntu24.04 bash -s <<'CONTAINER'
set -euo pipefail
mkdir -p /tmp/qe-cpu
cd /r

build_run() {
    local name=$1
    shift
    echo "BUILD $name"
    g++ -O1 -std=c++20 -pthread -I/r/src "/r/tests/$name.cpp" "$@" -o "/tmp/qe-cpu/$name"
    echo "RUN $name"
    (cd /tmp/qe-cpu && "./$name")
}

for name in \
    comm_rule_unit drv_gate_unit xchg_seq_unit sample_rng_unit archive_order_unit pool_order_unit \
    kv_disk_unit disk_eager_unit shared_prefix_unit df_adapt_unit mtp_share_unit \
    host_pressure_unit slot_state_window_unit live_prefix_unit live_prefix_layout_unit \
    live_prefix_driver_unit gemm_tune_key_unit idle_poll_unit archive_map_unit \
    archive_store_policy_unit archive_tiers_unit restore_counters_unit kv_arith_unit q8_layout_unit env_unit graph_oom_unit \
    guard_rule_unit host_budget_unit kv_evict_unit archive_tiers_properties df_adapt_properties; do
    build_run "$name"
done
build_run load_drop_unit /r/src/safetensors.cpp
g++ -O1 -std=c++20 -pthread -I/r/src /r/tests/page_out_unit.cpp /r/src/safetensors.cpp -o /tmp/qe-cpu/page_out_unit
echo "RUN page_out_unit"
(cd /tmp/qe-cpu && ./page_out_unit /tmp/qe-cpu)
g++ -O1 -std=c++20 -pthread -I/r/src -DQE_FUZZ_STANDALONE /r/tests/kv_header_fuzz.cpp -o /tmp/qe-cpu/kv_header_fuzz
echo "RUN kv_header_fuzz"
(cd /tmp/qe-cpu && ./kv_header_fuzz)
build_run gptoss_cache_cpu /r/src/gptoss/capi_cache.cpp
build_run inkling_cache_cpu /r/src/inkling/ink_capi_cache.cpp
g++ -O1 -std=c++20 -pthread -I/r/src -I/r/src/gptoss /r/tests/gptoss_capi_unit.cpp \
    /r/src/gptoss/gptoss_capi.cpp /r/src/gptoss/capi_srv.cpp /r/src/gptoss/capi_cache.cpp \
    -o /tmp/qe-cpu/gptoss_capi_unit
echo "RUN gptoss_capi_unit"
(cd /tmp/qe-cpu && ./gptoss_capi_unit)
CONTAINER
