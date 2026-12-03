#!/usr/bin/env python3
"""GPU smoke test for a QEngine fork image, to run before any arm rollout.

Starts the candidate image on GPUs that are verified free, runs a fixed greedy
prompt suite (plain, streaming, tool call, one long prompt, on both the OpenAI
and Anthropic APIs), runs the same suite against the current production image,
compares reply text and token counts, checks the /metrics series names, and
stops both containers, removing only the containers this run started.

It refuses to start (exit 2) unless every GPU it will use is free:
  * no compute process on it (nvidia-smi compute apps),
  * under 1 GiB of memory in use,
  * no pod of the cluster requests the GPUs of this node (kubectl; fail closed
    when the check cannot run, --pod-check none on a bare Docker node).

It never stops, scales or restarts any pod or process it did not start, and
removes only containers carrying this run's label (qengine.gpu-smoke=<runid>).

Output: one pass/fail line on stdout; a diff file and the per-image result
JSONs and raw /metrics dumps in the output directory (default ./gpu-smoke-<runid>).
Exit codes: 0 pass, 1 fail, 2 refused to start, 3 harness error.

usage:
  tools/gpu_smoke.py --production-image IMG --candidate-image IMG --models-dir DIR
                     [--gpus 0,1] [--out DIR] [--pod-check kubectl|none]
                     [--health-timeout 900] [--request-timeout 300]
"""
import argparse
import difflib
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request

MIN_FREE_MEM_MB = 1024  # a GPU with >= 1 GiB used is not free
METRICS_CONTAINER_PORT = 9393
API_CONTAINER_PORT = 8080

# Fixed greedy prompts. Greedy = temperature 0; thinking off so the reply is
# short and the run finishes in seconds of decode, not minutes of reasoning.
PLAIN_TEXT = "Reply with exactly: pong"
TOOL_WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather in a city",
    "parameters": {"type": "object", "required": ["city"],
                   "properties": {"city": {"type": "string"}}}}}
TOOL_ASK = "What is the weather in Berlin right now? Use the tool to find out."
LONG_PARAGRAPH = ("The smoke prompt is fixed so that two servers of the same build answer byte for "
                  "byte: a greedy decoder with the same weights, the same quantization and the same "
                  "prompt token sequence emits the same token sequence. This paragraph is repeated "
                  "until the prompt is long enough that the prefill takes a visible fraction of a "
                  "second on a 27B model, which exercises the long-prompt path without a network "
                  "fetch. ")
LONG_TEXT = (LONG_PARAGRAPH * 60) + " Question: repeat the single word sentinel and stop."

# name: (api, kind) -- kind in plain | stream | tool | long
CASES = {
    "oai_plain": ("openai", "plain"), "oai_stream": ("openai", "stream"),
    "oai_tool": ("openai", "tool"), "oai_long": ("openai", "long"),
    "ant_plain": ("anthropic", "plain"), "ant_stream": ("anthropic", "stream"),
    "ant_tool": ("anthropic", "tool"), "ant_long": ("anthropic", "long"),
}


class SmokeError(RuntimeError):
    """Harness problem (docker, network, harness of the test itself): exit 3."""


def say(msg):
    print(msg, file=sys.stderr, flush=True)


def http_json(url, payload=None, timeout=60):
    data = None
    if payload is not None:
        data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, method="POST" if data else "GET")
    if data:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read()
        code = r.status
    try:
        return code, json.loads(body)
    except json.JSONDecodeError:
        return code, None


def http_text(url, timeout=60):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.read().decode("utf-8", "replace")


# ------------------------------------------------------------------ pre-flight

def nvidia_query(kind, query, fmt="csv,noheader,nounits"):
    r = subprocess.run(["nvidia-smi", f"--query-{kind}={query}", "--format=" + fmt],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SmokeError(f"nvidia-smi failed: {r.stdout.strip()} {r.stderr.strip()}")
    return r.stdout


def check_gpus(gpus):
    """Free-GPU gate. Returns a list of violation strings (empty: all free)."""
    problems = []
    out = nvidia_query("gpu", "index,uuid,memory.used,memory.total")
    gpus_seen = {}
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        idx, uuid, used, total = [x.strip() for x in line.split(",")]
        gpus_seen[int(idx)] = (uuid, int(used), int(total))
    apps_out = nvidia_query("compute-apps", "pid,gpu_uuid", fmt="csv,noheader")
    apps = {}
    for line in apps_out.splitlines():
        line = line.strip()
        if not line:
            continue
        pid, uuid = [x.strip() for x in line.split(",")]
        apps.setdefault(uuid, []).append(pid)
    for g in gpus:
        if g not in gpus_seen:
            problems.append(f"GPU {g}: not present (nvidia-smi sees {sorted(gpus_seen)})")
            continue
        uuid, used, total = gpus_seen[g]
        if used >= MIN_FREE_MEM_MB:
            problems.append(f"GPU {g}: {used} MiB in use (limit {MIN_FREE_MEM_MB} MiB, {total} MiB total)")
        holding = apps.get(uuid)
        if holding:
            problems.append(f"GPU {g}: compute process(es) on it: pid {', '.join(holding)}")
    return problems


def check_pods():
    """Pod gate: no pod may request the GPUs of this node. Fail closed."""
    node = socket.gethostname()
    try:
        r = subprocess.run(
            ["kubectl", "get", "pods", "-A", "--field-selector", f"spec.nodeName={node}", "-o", "json"],
            capture_output=True, text=True, timeout=60)
    except FileNotFoundError:
        return [f"pod check: kubectl not found; cannot verify that no pod is assigned to the node "
                f"(fail closed; --pod-check none on a bare Docker node)"]
    except subprocess.TimeoutExpired:
        return ["pod check: kubectl timed out; cannot verify that no pod is assigned (fail closed)"]
    if r.returncode != 0:
        return [f"pod check: kubectl failed ({r.returncode}); cannot verify that no pod is assigned "
                f"(fail closed): {r.stderr.strip()[:200]}"]
    try:
        items = json.loads(r.stdout).get("items", [])
    except json.JSONDecodeError as e:
        return [f"pod check: kubectl output is not JSON ({e}); fail closed"]
    problems = []
    for pod in items:
        spec = pod.get("spec", {})
        if spec.get("nodeName") != node:
            continue
        name = f"{pod.get('metadata', {}).get('namespace', '?')}/{pod.get('metadata', {}).get('name', '?')}"
        for c in list(spec.get("containers", [])) + list(spec.get("initContainers", [])):
            limits = (c.get("resources") or {}).get("limits") or {}
            if int(limits.get("nvidia.com/gpu", 0) or 0) > 0:
                problems.append(f"pod check: {name} requests nvidia.com/gpu on this node")
    return problems


# ------------------------------------------------------------------ containers

def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def docker(args, timeout=300):
    r = subprocess.run(["docker"] + args, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


def docker_start(image, name, runid, gpus, models_dir):
    api_port, met_port = free_port(), free_port()
    rc, out, err = docker([
        "run", "-d", "--name", name,
        "--label", f"qengine.gpu-smoke={runid}",
        "--gpus", f'"device={gpus}"',
        "--ipc", "host", "--ulimit", "memlock=-1",
        "-e", "QE_PORT=" + str(API_CONTAINER_PORT),
        "-v", f"{models_dir}:/app/models:ro",
        "-p", f"{api_port}:{API_CONTAINER_PORT}",
        "-p", f"{met_port}:{METRICS_CONTAINER_PORT}",
        image])
    if rc != 0:
        raise SmokeError(f"docker run {image} failed: {err[:400] or out[:400]}")
    return api_port, met_port, out


def docker_stop_own(runid):
    """Remove only the containers this run started (by its label); touch nothing else."""
    try:
        rc, out, _ = docker(["ps", "-a", "--filter", f"label=qengine.gpu-smoke={runid}",
                             "--format", "{{.ID}} {{.Names}}"])
        for line in out.splitlines():
            parts = line.split()
            if len(parts) != 2:
                continue
            cid, name = parts
            rc, out2, err2 = docker(["rm", "-f", cid])
            say(f"  removed own container {name} ({cid}) rc={rc}")
    except (subprocess.TimeoutExpired, FileNotFoundError) as e:
        say(f"  warning: could not list/remove own containers: {e}")


def wait_health(api_port, timeout):
    url = f"http://127.0.0.1:{api_port}/health"
    deadline = time.monotonic() + timeout
    last = "not polled"
    while time.monotonic() < deadline:
        try:
            code, _ = http_text(url, timeout=10)
            if code == 200:
                return True
            last = f"HTTP {code}"
        except Exception as e:
            last = str(e)
        time.sleep(5)
    say(f"  health never came up (last: {last})")
    return False


# ------------------------------------------------------------------ the suite

def openai_body(model, kind):
    if kind == "tool":
        msgs = [{"role": "user", "content": TOOL_ASK}]
        return {"model": model, "messages": msgs, "temperature": 0, "max_tokens": 256,
                "enable_thinking": False, "tools": [TOOL_WEATHER]}
    text = LONG_TEXT if kind == "long" else PLAIN_TEXT
    body = {"model": model, "messages": [{"role": "user", "content": text}],
            "temperature": 0, "max_tokens": 128 if kind == "long" else 256, "enable_thinking": False}
    return body


def parse_openai(data):
    choice = data["choices"][0]
    msg = choice.get("message") or {}
    text = msg.get("content") or ""
    tool = None
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        if fn.get("name"):
            tool = {"name": fn["name"], "arguments": fn.get("arguments") or "{}"}
            break
    usage = data.get("usage") or {}
    return {"text": text, "tool": tool,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "finish": choice.get("finish_reason")}


def parse_openai_stream(r):
    """r: an open HTTP response in SSE form; returns the joined reply text."""
    text = []
    for raw in r:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        try:
            chunk = json.loads(payload)
        except json.JSONDecodeError:
            continue
        for choice in chunk.get("choices") or []:
            delta = (choice or {}).get("delta") or {}
            if delta.get("content"):
                text.append(delta["content"])
    return "".join(text)


def anthropic_body(model, kind):
    if kind == "tool":
        msgs = [{"role": "user", "content": TOOL_ASK}]
        tools = [{"name": "get_weather", "description": "Get the current weather in a city",
                  "input_schema": TOOL_WEATHER["function"]["parameters"]}]
    else:
        msgs = [{"role": "user", "content": LONG_TEXT if kind == "long" else PLAIN_TEXT}]
        tools = None
    body = {"model": model, "max_tokens": 128 if kind == "long" else 256, "temperature": 0,
            "thinking": {"type": "disabled"}, "messages": msgs}
    if tools:
        body["tools"] = tools
    return body


def parse_anthropic(data):
    text_parts, tool = [], None
    for block in data.get("content") or []:
        if block.get("type") == "text":
            text_parts.append(block.get("text") or "")
        elif block.get("type") == "tool_use":
            tool = {"name": block.get("name"), "arguments": json.dumps(block.get("input") or {},
                                                                        sort_keys=True)}
    usage = data.get("usage") or {}
    return {"text": "".join(text_parts), "tool": tool,
            "prompt_tokens": usage.get("input_tokens"),
            "completion_tokens": usage.get("output_tokens"),
            "finish": data.get("stop_reason")}


def parse_anthropic_stream(r):
    text, tool_json, tool_name = [], [], None
    for raw in r:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        try:
            ev = json.loads(line[5:].strip())
        except json.JSONDecodeError:
            continue
        delta = ev.get("delta") or {}
        if delta.get("type") == "text_delta":
            text.append(delta.get("text") or "")
        elif delta.get("type") == "input_json_delta":
            tool_json.append(delta.get("partial_json") or "")
        if ev.get("type") == "content_block_start":
            blk = ev.get("content_block") or {}
            if blk.get("type") == "tool_use":
                tool_name = blk.get("name")
    tool = None
    if tool_name is not None or tool_json:
        tool = {"name": tool_name, "arguments": "".join(tool_json)}
    return "".join(text), tool


def run_case(api, kind, model, api_port, timeout):
    """One request; returns the result record (errors recorded, not raised)."""
    base = f"http://127.0.0.1:{api_port}"
    rec = {"api": api, "kind": kind, "ok": False, "http_status": None, "error": None}
    try:
        if api == "openai":
            body = openai_body(model, kind)
            if kind == "stream":
                body["stream"] = True
                data = json.dumps(body).encode()
                req = urllib.request.Request(base + "/v1/chat/completions", data=data, method="POST")
                req.add_header("Content-Type", "application/json")
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    rec["http_status"] = r.status
                    rec["text"] = parse_openai_stream(r)
                rec["tool"] = None
                rec["ok"] = True
            else:
                code, data = http_json(base + "/v1/chat/completions", body, timeout=timeout)
                rec["http_status"] = code
                if code != 200:
                    rec["error"] = f"HTTP {code}: {json.dumps(data)[:300]}"
                    return rec
                rec.update(parse_openai(data))
                rec["ok"] = True
        else:
            body = anthropic_body(model, kind)
            if kind == "stream":
                body["stream"] = True
                data = json.dumps(body).encode()
                req = urllib.request.Request(base + "/v1/messages", data=data, method="POST")
                req.add_header("Content-Type", "application/json")
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    rec["http_status"] = r.status
                    text, tool = parse_anthropic_stream(r)
                    rec.update({"text": text, "tool": tool})
                rec["ok"] = True
            else:
                code, data = http_json(base + "/v1/messages", body, timeout=timeout)
                rec["http_status"] = code
                if code != 200:
                    rec["error"] = f"HTTP {code}: {json.dumps(data)[:300]}"
                    return rec
                rec.update(parse_anthropic(data))
                rec["ok"] = True
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
    return rec


def fetch_metrics(met_port, timeout=30):
    code, text = http_text(f"http://127.0.0.1:{met_port}/metrics", timeout=timeout)
    if code != 200:
        raise SmokeError(f"metrics endpoint returned HTTP {code}")
    return text


def parse_series(text):
    """series name -> TYPE, from the Prometheus text format."""
    types, series = {}, set()
    for line in text.splitlines():
        m = re.match(r"# TYPE ([a-zA-Z_:][a-zA-Z0-9_:]*) ([a-z]+)", line)
        if m:
            types[m.group(1)] = m.group(2)
            continue
        if line.startswith("#") or not line.strip():
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0].strip()
        if name:
            series.add((name, types.get(name, "untyped")))
    return series


def run_image(label, image, gpus, models_dir, runid, out_dir, a):
    name = f"qengine-smoke-{runid}-{label}"
    say(f"[{label}] starting {image} on GPU(s) {gpus} (container {name})")
    api_port, met_port, cid = docker_start(image, name, runid, gpus, models_dir)
    say(f"[{label}] container {cid[:12]} up; API host port {api_port}, metrics {met_port}")
    if not wait_health(api_port, a.health_timeout):
        rc, out, err = docker(["logs", "--tail", "40", name], timeout=60)
        say(f"[{label}] health timeout; server log:\n  {(out or err)[:3000]}")
        raise SmokeError(f"{label} image did not become healthy within {a.health_timeout}s")
    code, models = http_json(f"http://127.0.0.1:{api_port}/v1/models", timeout=30)
    if code != 200 or not models:
        raise SmokeError(f"/v1/models failed: {code} {models}")
    if isinstance(models, dict):
        models = models.get("data", [])
    model = models[0]["id"]
    say(f"[{label}] model {model}")
    results = {}
    for case, (api, kind) in CASES.items():
        say(f"[{label}] {case}")
        results[case] = run_case(api, kind, model, api_port, a.request_timeout)
    metrics_text = fetch_metrics(met_port)
    with open(os.path.join(out_dir, f"metrics-{label}.txt"), "w") as f:
        f.write(metrics_text)
    with open(os.path.join(out_dir, f"{label}.json"), "w") as f:
        json.dump({"image": image, "model": model, "results": results}, f, indent=1)
    return results, parse_series(metrics_text)


# ------------------------------------------------------------------ compare

def norm_tool(tool):
    if tool is None:
        return None
    try:
        args = json.loads(tool["arguments"])
    except (ValueError, TypeError):
        args = tool["arguments"]
    return (tool.get("name"), args)


def compare(prod, cand):
    """prod/cand: case -> record. Returns (problems, warnings)."""
    problems, warnings = [], []
    for case in sorted(CASES):
        p, c = prod.get(case), cand.get(case)
        if p is None or c is None:
            problems.append(f"{case}: missing result on one side")
            continue
        if p["error"] or c["error"]:
            problems.append(f"{case}: request error "
                            f"(production: {p['error'] or 'ok'}; candidate: {c['error'] or 'ok'})")
            continue
        if p["text"] != c["text"]:
            problems.append(f"{case}: reply text differs")
        if p["kind"] != "stream":
            if p.get("prompt_tokens") != c.get("prompt_tokens"):
                problems.append(f"{case}: prompt tokens {p.get('prompt_tokens')} != {c.get('prompt_tokens')}")
            if p.get("completion_tokens") != c.get("completion_tokens"):
                problems.append(f"{case}: completion tokens {p.get('completion_tokens')} != {c.get('completion_tokens')}")
        if norm_tool(p.get("tool")) != norm_tool(c.get("tool")):
            problems.append(f"{case}: tool call differs "
                            f"({p.get('tool')} vs {c.get('tool')})")
    # a streamed reply must equal the non-streamed one on the same image
    for pref in ("oai_", "ant_"):
        for label, res in (("production", prod), ("candidate", cand)):
            s = res.get(pref + "stream")
            n = res.get(pref + "plain")
            if s and n and s.get("ok") and n.get("ok") and s["text"] != n["text"]:
                problems.append(f"{label}/{pref}stream: streamed text differs from non-streamed")
    return problems, warnings


def compare_series(prod_series, cand_series):
    """The candidate must serve every series the production server serves."""
    problems, warnings = [], []
    for name, typ in sorted(prod_series - cand_series):
        problems.append(f"metrics: series {name}{{...}} (type {typ}) present in production, missing in candidate")
    for name, typ in sorted(cand_series - prod_series):
        warnings.append(f"metrics: series {name} (type {typ}) new in candidate (not in production)")
    return problems, warnings


def write_diff(out_dir, prod_res, cand_res, prod_series, cand_series, problems, warnings):
    lines = ["# GPU smoke diff: production vs candidate", ""]
    for case in sorted(CASES):
        p, c = prod_res.get(case, {}), cand_res.get(case, {})
        lines.append(f"== {case} ==")
        if p == c:
            lines.append("  identical")
            continue
        for k in ("http_status", "error", "text", "prompt_tokens", "completion_tokens", "finish"):
            pv, cv = p.get(k), c.get(k)
            if pv != cv:
                pv = (pv[:200] + "...") if isinstance(pv, str) and len(pv) > 200 else pv
                cv = (cv[:200] + "...") if isinstance(cv, str) and len(cv) > 200 else cv
                lines.append(f"  {k}: production={pv!r}  candidate={cv!r}")
        if norm_tool(p.get("tool")) != norm_tool(c.get("tool")):
            lines.append(f"  tool: production={p.get('tool')!r}  candidate={c.get('tool')!r}")
        lines.append("")
    lines.append("== metrics series ==")
    for name, typ in sorted(prod_series - cand_series):
        lines.append(f"  missing in candidate: {name} ({typ})")
    for name, typ in sorted(cand_series - prod_series):
        lines.append(f"  new in candidate (warning): {name} ({typ})")
    if not (prod_series ^ cand_series):
        lines.append("  series sets identical")
    lines += ["", "== raw result diff (production.json vs candidate.json, case by case) =="]
    a = [json.dumps({"case": k, "result": v}, sort_keys=True) for k, v in sorted(prod_res.items())]
    b = [json.dumps({"case": k, "result": v}, sort_keys=True) for k, v in sorted(cand_res.items())]
    lines += list(difflib.unified_diff(a, b, lineterm="",
                                       fromfile="production", tofile="candidate"))
    if problems:
        lines += ["", "== problems =="] + [f"  - {p}" for p in problems]
    if warnings:
        lines += ["", "== warnings =="] + [f"  - {w}" for w in warnings]
    path = os.path.join(out_dir, "diff.txt")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--production-image", required=True)
    ap.add_argument("--candidate-image", required=True)
    ap.add_argument("--gpus", default="0", help="physical GPU ids, e.g. 0,1 (default 0)")
    ap.add_argument("--models-dir", required=True,
                    help="host directory that contains the model directory (mounted at /app/models)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--pod-check", choices=("kubectl", "none"), default="kubectl",
                    help="none: skip the pod gate (bare Docker node, operator attests)")
    ap.add_argument("--health-timeout", type=int, default=900, help="seconds to wait for /health (default 900)")
    ap.add_argument("--request-timeout", type=int, default=300, help="seconds per request (default 300)")
    a = ap.parse_args()

    gpus = ",".join(str(int(x)) for x in a.gpus.split(","))
    runid = time.strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"
    out_dir = a.out or os.path.join(".", f"gpu-smoke-{runid}")
    os.makedirs(out_dir, exist_ok=True)
    say(f"run {runid}; output in {out_dir}")

    # pre-flight: refuse before any container is started
    say(f"preflight: GPUs {gpus}")
    violations = check_gpus([int(x) for x in gpus.split(",")])
    if a.pod_check == "kubectl":
        violations += check_pods()
    else:
        say("preflight: pod check skipped (--pod-check none)")
    if violations:
        for v in violations:
            print(f"  {v}", file=sys.stderr)
        print(f"REFUSED: {len(violations)} pre-flight problem(s); no container was started")
        with open(os.path.join(out_dir, "refused.txt"), "w") as f:
            f.write("\n".join(violations) + "\n")
        sys.exit(2)

    try:
        prod_res, prod_series = run_image("production", a.production_image, gpus, a.models_dir,
                                          runid, out_dir, a)
        docker_stop_own(runid)  # remove the production container before the candidate starts
        cand_res, cand_series = run_image("candidate", a.candidate_image, gpus, a.models_dir,
                                          runid, out_dir, a)
    finally:
        docker_stop_own(runid)

    problems, warnings = compare(prod_res, cand_res)
    p2, w2 = compare_series(prod_series, cand_series)
    problems += p2
    warnings += w2
    diff_path = write_diff(out_dir, prod_res, cand_res, prod_series, cand_series, problems, warnings)

    n_ok = sum(1 for r in prod_res.values() if r["ok"]) + sum(1 for r in cand_res.values() if r["ok"])
    if problems:
        print(f"FAIL: {len(problems)} problem(s); {n_ok}/{2 * len(CASES)} requests ok; "
              f"{len(warnings)} warning(s); diff: {diff_path}")
        sys.exit(1)
    print(f"PASS: all {len(CASES)} cases identical on both APIs (text, tokens, tool calls), "
          f"metrics series complete ({len(cand_series)} series); {len(warnings)} warning(s); "
          f"diff: {diff_path}")


if __name__ == "__main__":
    main()
