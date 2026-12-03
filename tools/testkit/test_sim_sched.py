"""Scheduler test on the CPU simulator (tools/testkit/sim_engine.c), no GPU.

The simulator exports the qe_* C API (a subset of server/qe_capi.h) with a virtual-clock
step-time model: one decode step over a set of slots costs C0 + C1 * sum(kv) of the stepped
slots (C0 = the fixed per-step cost: device sync / output staging); a prefill of n rows costs
CP * n. The wall clock is never read, so a run is bit-reproducible.

The test binds the .so through server/engine.py's production binding table (SIGS/bind) and
serves a fixed 12-sequence burst (prompt 512, replies as below). The deadline is virtual time
after a sequence's own start: 40 s by default.

  good policy ("batch"): every round, one qe_step_batch over all active slots -> one C0 per round
  bad policy  ("serial"): one slot per round (first-started first), single qe_spec_step calls ->
                          one C0 per emitted token

The assertion is the same for both: every sequence finishes within its deadline. It holds for
the batched scheduler and is violated by the deliberately bad one (the scheduler test fails on
a deliberately bad policy):

  python3 tools/testkit/test_sim_sched.py --policy batch    # exit 0
  python3 tools/testkit/test_sim_sched.py --policy serial   # exit 1 (the test detects it)
  python3 tools/testkit/test_sim_sched.py --policy both     # self-test: batch passes, serial fails; exit 0
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
REPLIES = [160, 40, 120, 60, 150, 50, 130, 45, 110, 70, 140, 55]
PROMPT = 512


def build_sim(so_path):
    import subprocess as sp

    r = sp.run(
        ["gcc", "-O2", "-Wall", "-Wextra", "-shared", "-fPIC", "-o", so_path, os.path.join(HERE, "sim_engine.c")],
        capture_output=True,
        text=True,
    )
    if r.returncode:
        raise SystemExit("sim build failed:\n" + r.stdout + r.stderr)
    return so_path


def run_policy(policy, deadline, so_path, log_path, env_extra):
    """One workload under one policy; returns (summary dict, engine exit-code semantics)."""
    code = r"""
import json, os, sys
sys.path.insert(0, os.path.join(os.getcwd(), "..", "..", "server"))  # cwd is tools/testkit
os.environ.setdefault("QE_LIB", "")
from engine import Engine

policy, deadline, so, log = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
REPLIES = %r
PROMPT = 512
eng = Engine("/nonexistent", devices="0", max_t=8192, lib_path=so)
if not (eng.caps["batch"] and eng.caps["chunked"]):
    raise SystemExit(f"simulator lacks the batch/chunked C API groups: {eng.caps}")

slots, limit = [], {}
for i, r in enumerate(REPLIES):
    if not eng.can_admit(PROMPT):
        raise SystemExit(f"admission refused for request {i}")
    tok, reused, slot = eng.start([7] * PROMPT)
    eng.set_limit(slot, r)
    slots.append(slot)
    limit[slot] = r

done = {s: 0 for s in slots}
steps = 0
if policy == "batch":
    live = list(slots)
    while any(done[s] < limit[s] for s in live):
        active = [s for s in live if done[s] < limit[s]]
        res = eng.step_batch(active)  # per-slot token lists
        steps += 1
        for s, toks in zip(active, res):
            done[s] += len(toks)
            if done[s] == limit[s]:
                eng.release(s)
                live.remove(s)
else:  # serial: first-started first, one single-slot step per round
    for s in list(slots):
        while done[s] < limit[s]:
            eng.resume(s)
            toks = eng.step()
            if not toks:
                break  # the slot's limit was reached (the engine emits nothing)
            done[s] += len(toks)
            steps += 1
        eng.release(s)
lines = [l.split() for l in open(log).read().splitlines()]
t_start, t_done, completions, misses = {}, {}, [], 0
for p in lines:
    if p[0] == "A":
        t_start[int(p[2])] = float(p[1])
    if p[0] == "L":
        t_done[int(p[2])] = float(p[1])
for s in slots:
    t0, t1 = t_start[s] / 1000.0, t_done[s] / 1000.0
    completions.append([round(t0, 3), round(t1, 3), round(t1 - t0, 3)])
    if t1 - t0 > deadline:
        misses += 1
total = max(t_done.values())
print(json.dumps({"policy": policy, "steps": steps, "t_total_s": round(total / 1000.0, 3),
                  "misses": misses, "completions": completions}))
sys.exit(0 if misses == 0 else 1)
""" % (REPLIES,)
    env = dict(os.environ)
    env.update(env_extra)
    r = subprocess.run([sys.executable, "-c", code, policy, str(deadline), so_path, log_path],
                       capture_output=True, text=True, env=env, cwd=HERE)
    if not r.stdout.strip():
        raise SystemExit(f"policy run crashed:\n{r.stderr[-4000:]}")
    summary = json.loads(r.stdout.strip().splitlines()[-1])
    return summary, r.returncode, r.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["batch", "serial", "both"], default="both")
    ap.add_argument("--deadline", type=float, default=40.0, help="virtual seconds per sequence (default 40)")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="qesim_") as td:
        so = os.path.join(td, "sim_engine.so")
        build_sim(so)
        env_extra = {"QE_SIM_SLOTS": "16", "QE_SIM_POOL": "65536"}
        runs = [args.policy] if args.policy in ("batch", "serial") else ["batch", "serial"]
        results = {}
        for p in runs:
            log = os.path.join(td, f"sim-{p}.log")
            s, rc, err = run_policy(p, args.deadline, so, log, {"QE_SIM_LOG": log, **env_extra})
            results[p] = (s, rc, err)
            print(f"policy {p:6s}  steps={s['steps']:4d}  t_total={s['t_total_s']:8.3f} s  "
                  f"misses={s['misses']}/{len(s['completions'])}  (exit {rc})")
        if args.policy in ("batch", "serial"):
            # the test's own verdict under one policy: 0 = every deadline met, 1 = a miss
            sys.exit(results[args.policy][1])
        # both: the test must discriminate the policies
        ok = results["batch"][1] == 0
        if not ok:
            print("FAIL: the batched scheduler missed a deadline")
        if results["serial"][1] != 1:
            print("FAIL: the serial scheduler unexpectedly met every deadline "
                  "(the test cannot see the bad policy)")
            ok = False
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
