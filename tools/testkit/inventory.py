"""Build the behaviour inventory of the QEngine fork as a TSV (script-built, regenerated, not hand-edited).

Three sections:
  api     one row per C API symbol: tier, return/args, where implemented (src/), bound by engine.py,
          exported by the mock (with gate), exported by the simulator, and the test files that reference it
  tests   one row per test file under tests/ and tools/: what it extracts (functions / case labels) and
          whether a GPU / model / the real engine binary is needed
  domain  one row per behaviour domain: unit vs e2e vs both vs GPU-only, what covers it today, and the gap

  python3 tools/testkit/inventory.py            # print to stdout
  python3 tools/testkit/inventory.py -o FILE    # write the TSV
"""
import argparse
import ast
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import capi_drift as cd  # noqa: E402

# domains: (name, kind, description, covered-by heuristic: symbol substrings / test files, gap)
DOMAINS = [
    ("scheduler admission (queue order, backfill, starvation)", "unit",
     "app.Admission: admit ordering by size+age, backfill past a request that does not fit, starvation guard",
     ["tests/test_sched.py"], "none (extensive)"),
    ("scheduler pause/park order (pool order, cut-ins)", "both",
     "qe_pause_for semantics + server side: who pauses whom, pause_wait, paused-slot room, park/resume state",
     ["tests/test_sched.py", "tests/mock_engine.c"], "real-memory effect of a pause is GPU-only; logic is unit-covered"),
    ("prefill batching / cut-in share / credit rule", "unit",
     "qe_prefill_multi row picker, --long-share credit, full passes, QaSplit time split (27B profile)",
     ["tests/test_sched.py"], "none for the logic; batch timing is GPU-only"),
    ("KV pool accounting", "both",
     "pool admission (qe_can_admit/qe_pool_tokens), admission order, pool exhaustion",
     ["tests/test_sched.py", "tests/mock_engine.c"], "none for accounting; GPU memory pressure is GPU-only"),
    ("C API contract (the qe_* ABI)", "both",
     "header vs engine.py SIGS vs the real implementation vs the mocks: symbols, signatures, gates",
     ["tools/testkit/capi_drift.py"], "21 symbols bound by engine.py are undocumented in the header (drift check D5)"),
    ("server request handling (sessions, streaming, limits)", "e2e",
     "server/app.py over the HTTP surface with a mock engine: request lifecycle, set_limit, release",
     ["tests/test_server_mock.py"], "real-model token flow is e2e/GPU"),
    ("server over the real engine (inference correctness)", "e2e",
     "end-to-end inference against a real model build (CPU or GPU)",
     ["tests/run_cpu.sh"], "run_cpu.sh needs a built engine + model weights; not in CI here"),
    ("engine-decision logic (spec decode, steering, archiving, sampling policy)", "unit",
     "pure logic units that decide behaviour: spec-decode acceptance, steering policy, archive order, sampling parameters",
     ["tests/test_sched.py (partial)"], "most units have no dedicated unit test: the fork gap (out/purelogic.md inventory)"),
    ("kernel numerics (attention, gemm, sampling kernels, MTP)", "GPU-only",
     "CUDA kernel correctness and numerics",
     [], "none: GPU-only, needs a GPU + a reference"),
    ("driver/driver-selection behaviour", "GPU-only",
     "GPU detection, VRAM sizing, driver fallback (qe_drv_gate)",
     ["tests/run_cpu.sh (smoke)"], "none dedicated"),
    ("performance (step time, throughput, latency)", "both",
     "step-time model + scheduler policy comparison: unit (virtual-clock simulator) and GPU-only (real timing)",
     ["tools/testkit/test_sim_sched.py", "tools/qtrace/score.sh"], "simulator model uncalibrated against a real device (perf triage: record shapes+timings, replay, calibrate, state error)"),
    ("trace replay / scoring", "e2e",
     "record a trace, replay it through the engine (mock or real), score the difference",
     ["tools/qtrace/engine_replay.py", "tools/qtrace/engine_mock.py", "tests/test_qtrace_engine_replay.py"], "real-device traces are e2e/GPU; mock replay is e2e-CPU"),
]


def scan_refs(symbol):
    """Test files under tests/ and tools/ that reference the symbol."""
    refs = []
    for root in (os.path.join(REPO, "tests"), os.path.join(REPO, "tools")):
        for r, _d, names in os.walk(root):
            for n in sorted(names):
                if not n.endswith((".py", ".c", ".cpp", ".sh", ".h")):
                    continue
                p = os.path.join(r, n)
                try:
                    txt = open(p).read()
                except OSError:
                    continue
                if re.search(r"\b" + re.escape(symbol) + r"\b", txt):
                    refs.append(os.path.relpath(p, REPO))
    return refs


def py_test_items(path):
    """Top-level defs and check( case labels of a python test file."""
    tree = ast.parse(open(path).read())
    fns = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    checks = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call):
            f = n.value.func
            fname = f.id if isinstance(f, ast.Name) else getattr(f, "attr", "")
            if fname == "check" and n.value.args and isinstance(n.value.args[0], ast.Constant):
                checks.append(n.value.args[0].value)
        if isinstance(n, ast.FunctionDef) and n.name.startswith("test_"):
            for sub in ast.walk(n):
                if isinstance(sub, ast.Expr) and isinstance(sub.value, ast.Call) and \
                   isinstance(sub.value.func, ast.Name) and sub.value.func.id == "check" and \
                   sub.value.args and isinstance(sub.value.args[0], ast.Constant):
                    checks.append(sub.value.args[0].value)
    return fns, sorted(set(checks))


def sh_test_items(path):
    """Case labels of a shell test script (quoted strings after a verb) and the commands it runs."""
    txt = open(path).read()
    labels = re.findall(r'^\s*(?:echo|printf)[^\n]*', txt, re.M)
    cmds = [l.strip() for l in txt.splitlines() if l.strip() and not l.strip().startswith("#")]
    return cmds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out")
    args = ap.parse_args()

    hdr = cd.parse_header(cd.HDR)
    sigs = cd.parse_sigs(cd.SIGS_PY)
    real = cd.parse_real()
    mock = cd.parse_mock(cd.MOCK)
    sim = cd.parse_mock(os.path.join(HERE, "sim_engine.c"))

    rows = []

    def w(*cells):
        rows.append("\t".join(str(c).replace("\t", " ").replace("\n", " ") for c in cells))

    w("section", "item", "kind", "evidence", "notes")
    for name in sorted(hdr):
        tier, hret, hargs = hdr[name]
        rel = real.get(name, ("-",))[0] if name in real else "-"
        bound = "yes" if name in sigs else "no"
        mgate = mock.get(name, (None,))[0]
        mstr = "/".join(mgate) if mgate else ("yes" if name in mock else "no")
        simstr = "yes" if name in sim else "no"
        refs = scan_refs(name)
        w("api", name, "both" if bound else "unit", f"tier {tier} | ret {hret} | args {hargs} | impl {rel} | sigs {bound} | mock {mstr} | sim {simstr}",
          "refs: " + (", ".join(refs) if refs else "-"))
    for name in sorted(set(mock) | set(sim)):
        if name not in hdr:
            w("api", name, "n/a", "not in the header (D3)", "invented symbol")

    for r, _d, names in os.walk(os.path.join(REPO, "tests")):
        for n in sorted(names):
            p = os.path.join(r, n)
            rel = os.path.relpath(p, REPO)
            if n.endswith(".py"):
                fns, checks = py_test_items(p)
                needs = []
                txt = open(p).read()
                if "QE_MOCK_MODEL" in txt or "models" in txt:
                    needs.append("model-path(optional)")
                if "run_cpu" in txt:
                    needs.append("real-engine")
                w("tests", rel, "unit" if "mock" in txt or "Fake" in txt else "e2e",
                  f"defs {fns} | {len(checks)} check-labels", "needs: " + (", ".join(needs) or "none"))
            elif n.endswith(".c"):
                txt = open(p).read()
                fns = re.findall(r"^(?:static\s+)?(?:void|int|long long|double|const char\*|unsigned\*|int\*|void\*)\s+([a-z_][a-z0-9_]*)\s*\(", txt, re.M)
                w("tests", rel, "unit", f"{len(fns)} functions | {fns[:12]}", "a mock/sim engine behind the C API")
            elif n.endswith(".sh"):
                cmds = sh_test_items(p)[0]
                w("tests", rel, "e2e", f"{len(cmds)} commands", "needs a built engine + model (real run)")
    for sub in ("qtrace", "testkit"):
        d = os.path.join(REPO, "tools", sub)
        if not os.path.isdir(d):
            continue
        for n in sorted(os.listdir(d)):
            p = os.path.join(d, n)
            if not os.path.isfile(p) or not n.endswith((".py", ".c", ".sh")):
                continue
            rel = os.path.relpath(p, REPO)
            if n.endswith(".py"):
                fns, _c = py_test_items(p)
                w("tests", rel, "tool", f"defs {fns}", "replay/sim tooling (see domain:trace replay)")
            elif n.endswith(".c"):
                txt = open(p).read()
                fns = re.findall(r"^(?:static\s+)?(?:void|int|long long|double|const char\*|unsigned\*|int\*|void\*)\s+(qe_[a-z0-9_]*)\s*\(", txt, re.M)
                w("tests", rel, "unit", f"{len(fns)} qe_* exports | {fns[:12]}", "simulator behind the C API")

    for name, kind, desc, covered, gap in DOMAINS:
        w("domain", name, kind, "covered: " + (", ".join(covered) if covered else "-"), f"{desc} | gap: {gap}")

    out = "\n".join(rows) + "\n"
    if args.out:
        with open(args.out, "w") as f:
            f.write(out)
        print(f"wrote {args.out}: {len(rows) - 1} rows")
    else:
        print(out, end="")


if __name__ == "__main__":
    main()
