#!/usr/bin/env bash
set -euo pipefail

ROOT=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
# python interpreter for the tests: the uv-managed .venv at the repo root (created below, gitignored), so the
# devcontainer (deps only in the venv) and this host run the same code; without uv: system python3
if command -v uv >/dev/null 2>&1; then
    # --frozen, not --locked: uv refuses --locked when UV_FROZEN is set in the environment (e.g. the lanes)
    uv sync --frozen --group runtime --group dev
    py() { uv run --frozen --group runtime --group dev python "$@"; }
else
    py() { python3 "$@"; }
fi
# fail fast when the interpreter lacks the python dependencies: a bare ModuleNotFoundError mid-run is otherwise
py - <<'PY' || exit 2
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

py tests/test_assets.py
py tests/test_loop_guard.py
py tests/test_metrics_nvml_gate.py
py tests/test_metrics_queue_wait.py
py tests/test_metrics_restore_stats.py
py tests/test_metrics_sibling_rescan.py
py tests/test_protect_ids.py
py -m pytest -q tests/test_env.py::test_env_writes tests/test_env.py::test_python
py tests/test_qtrace_engine_replay.py
py tests/test_char_prometheus.py
py tests/test_char_pool_info.py
py tests/test_char_cache_admin.py
py tests/test_class_qos.py
py -m pytest -q tests/test_probe_timer.py tests/test_script_start.py tests/test_harmony_chunks.py
# testkit: C API drift check (header vs bindings vs implementation vs mocks) and the virtual-clock
# scheduler simulation (gcc-built sim engine; the serial policy must fail on purpose, the script asserts the split)
py tools/testkit/capi_drift.py
py tools/testkit/test_sim_sched.py --policy both


# ASan + UBSan for the C++ unit tests (opt-in; the python part runs as-is): QE_SANITIZE=1 bash tests/run_cpu.sh
san_flags=""
if [ "${QE_SANITIZE:-}" = "1" ]; then
    san_flags="-fsanitize=address,undefined -fno-sanitize-recover=all"
fi
docker run --rm -i --network=none --cpus=8 --memory=16g -v "$ROOT":/r:ro -e QE_SAN_FLAGS="$san_flags" nvidia/cuda:13.1.1-devel-ubuntu24.04 bash -s <<'CONTAINER'
set -euo pipefail
mkdir -p /tmp/qe-cpu
cd /r
SANFLAGS="${QE_SAN_FLAGS:-}"

build_run() {
    local name=$1
    shift
    echo "BUILD $name"
    g++ -O1 -std=c++20 -pthread -I/r/src $SANFLAGS "/r/tests/$name.cpp" "$@" -o "/tmp/qe-cpu/$name"
    echo "RUN $name"
    (cd /tmp/qe-cpu && "./$name")
}
build_run snap_policy_unit

for name in \
    comm_rule_unit drv_gate_unit xchg_seq_unit sample_rng_unit archive_order_unit pool_order_unit pool_budget_unit \
    kv_disk_unit disk_eager_unit shared_prefix_unit df_adapt_unit mtp_share_unit spec_accept_unit \
    host_pressure_unit slot_state_window_unit live_prefix_unit live_prefix_layout_unit \
    live_prefix_driver_unit gemm_tune_key_unit idle_poll_unit archive_map_unit \
    archive_store_policy_unit archive_tiers_unit archive_tier_budget_unit restore_counters_unit kv_arith_unit q8_layout_unit env_unit graph_oom_unit \
    guard_rule_unit host_budget_unit kv_evict_unit archive_tiers_properties df_adapt_properties steer_unit \
    ink_spec_unit glm_spec_unit gptoss_sample_unit archive_header_unit dsv4_spec_policy_unit; do
    build_run "$name"
done
build_run dflash_host_unit /r/src/safetensors.cpp
build_run load_drop_unit /r/src/safetensors.cpp
g++ -O1 -std=c++20 -pthread -I/r/src $SANFLAGS /r/tests/page_out_unit.cpp /r/src/safetensors.cpp -o /tmp/qe-cpu/page_out_unit
echo "RUN page_out_unit"
(cd /tmp/qe-cpu && ./page_out_unit /tmp/qe-cpu)
g++ -O1 -std=c++20 -pthread -I/r/src $SANFLAGS -DQE_FUZZ_STANDALONE /r/tests/kv_header_fuzz.cpp -o /tmp/qe-cpu/kv_header_fuzz
echo "RUN kv_header_fuzz"
(cd /tmp/qe-cpu && ./kv_header_fuzz)
build_run gptoss_cache_cpu /r/src/gptoss/capi_cache.cpp
build_run inkling_cache_cpu /r/src/inkling/ink_capi_cache.cpp
g++ -O1 -std=c++20 -pthread -I/r/src -I/r/src/gptoss /r/tests/gptoss_capi_unit.cpp \
    /r/src/gptoss/gptoss_capi.cpp /r/src/gptoss/capi_srv.cpp /r/src/gptoss/capi_cache.cpp \
    $SANFLAGS -o /tmp/qe-cpu/gptoss_capi_unit
echo "RUN gptoss_capi_unit"
(cd /tmp/qe-cpu && ./gptoss_capi_unit)
CONTAINER

fixture=$(mktemp -d)
trap 'rm -rf "$fixture"' EXIT
flash_model="$fixture/flash"
logprobs_model="$fixture/logprobs"
mkdir -p "$flash_model" "$logprobs_model"
py tests/model_fixture.py "$flash_model"
logprobs_think_end=$(py tests/model_fixture.py --model-type qwen3 "$logprobs_model")
QE_MOCK_MODEL="$flash_model" py -m pytest -q tests/test_dependency_pins.py
py -m pytest -q tests/test_model_fixture.py
QE_MOCK_MODEL="$flash_model" QE_MOCK_LOGPROBS_MODEL="$logprobs_model" QE_MOCK_THINK_END="$logprobs_think_end" py tests/test_server_mock.py
