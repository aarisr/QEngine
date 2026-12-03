"""CPU-only test of tools/gpu_smoke.py: the whole logic without a GPU.

The smoke script is run unmodified (as a subprocess) with a controlled PATH whose
`nvidia-smi`, `kubectl` and `docker` are fakes:

  nvidia-smi  answers the two --query-gpu / --query-compute-apps shapes the script uses,
              with rows from the FAKE_GPU_ROWS / FAKE_APPS env vars;
  kubectl     prints the FAKE_PODS_JSON pod list (with @NODE@ replaced by the field-selector
              node) for `get pods -A --field-selector ... -o json`;
  docker      records containers in a JSON file and answers run/ps/rm/logs; `docker run`
              starts a mock QEngine server (this file with --mock-server) on the mapped
              host ports instead of a real container.

Scenarios: the free-GPU gate (busy memory, compute process, pod on the node, kubectl
absent: all must refuse before any container starts), a full pass (identical images,
foreign containers untouched, own containers removed), a fail where one reply differs,
and a fail where the candidate misses a /metrics series.
"""
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
SMOKE = os.path.join(HERE, "..", "tools", "gpu_smoke.py")
PY = sys.executable

PLAIN_REPLY = "pong"
LONG_REPLY = "sentinel"
# tokens per (api-agnostic) kind; identical for both variants so only injected diffs show
TOKENS = {"plain": (14, 2), "tool": (21, 6), "long": (3300, 1)}
BASE_METRICS = """# HELP qengine_requests requests served since start
# TYPE qengine_requests counter
qengine_requests 9
# HELP qengine_errors request errors since start
# TYPE qengine_errors counter
qengine_errors 0
# HELP qengine_prompt_tokens prompt tokens processed
# TYPE qengine_prompt_tokens counter
qengine_prompt_tokens 6712
# HELP qengine_gen_tokens tokens generated
# TYPE qengine_gen_tokens counter
qengine_gen_tokens 16
# HELP qengine_queue_wait_seconds time a request waited in the queue before its prefill
# TYPE qengine_queue_wait_seconds histogram
qengine_queue_wait_seconds_bucket{class="chat",le="0.05"} 9
qengine_queue_wait_seconds_bucket{class="chat",le="+Inf"} 9
qengine_queue_wait_seconds_sum{class="chat"} 0.031
qengine_queue_wait_seconds_count{class="chat"} 9
# HELP qengine_requests_by_class_total requests by request class
# TYPE qengine_requests_by_class_total counter
qengine_requests_by_class_total{class="chat"} 9
# HELP qengine_gpu_memory_used_bytes GPU memory in use
# TYPE qengine_gpu_memory_used_bytes gauge
qengine_gpu_memory_used_bytes{gpu="0"} 1073741824
qengine_gpu_memory_used_bytes{gpu="1"} 1073741824
# HELP qengine_gpu_utilization_percent GPU utilization
# TYPE qengine_gpu_utilization_percent gauge
qengine_gpu_utilization_percent{gpu="0"} 2
qengine_gpu_utilization_percent{gpu="1"} 3
"""
# the plain candidate gets one new series (must warn, not fail); cand-nomem drops qengine_errors
METRICS = {
    "prod": BASE_METRICS,
    "cand": BASE_METRICS + "# HELP qengine_smoke_extra extra series\n# TYPE qengine_smoke_extra gauge\nqengine_smoke_extra 1\n",
    "cand-diff": BASE_METRICS,
    "cand-nomem": "".join(
        l for l in BASE_METRICS.splitlines(keepends=True)
        if not l.startswith("# HELP qengine_errors") and not l.startswith("# TYPE qengine_errors")
        and l.strip() != "qengine_errors 0"),
}

def pick_kind(body):
    if body.get("stream"):
        return "stream"
    if body.get("tools"):
        return "tool"
    msgs = body.get("messages") or []
    text = msgs[-1].get("content") if msgs else ""
    return "long" if len(text) > 5000 else "plain"


def reply_for(variant, api, kind):
    """(text, tool, prompt_tokens, completion_tokens) for one case."""
    if kind == "stream":
        kind = "plain"  # stream cases carry the plain reply in chunks
    text, tool = PLAIN_REPLY, None
    if kind == "tool":
        text, tool = "", {"name": "get_weather", "arguments": json.dumps({"city": "Berlin"})}
    elif kind == "long":
        text = LONG_REPLY
    if kind == "plain" and variant == "cand-diff" and api == "openai":
        text = PLAIN_REPLY + "g"  # the one injected reply difference
    pt, ct = TOKENS[kind]
    return text, tool, pt, ct


def sse(events):
    out = []
    for ev in events:
        out.append(("data: " + json.dumps(ev) + "\n\n").encode())
    out.append(b"data: [DONE]\n\n")
    return b"".join(out)


def anthropic_sse(events):
    out = []
    for name, ev in events:
        out.append(("event: " + name + "\ndata: " + json.dumps(ev) + "\n\n").encode())
    return b"".join(out)


def openai_payload(variant, model, kind):
    text, tool, pt, ct = reply_for(variant, "openai", kind)
    msg = {"role": "assistant", "content": text or None}
    if tool:
        msg["tool_calls"] = [{"id": "call_1", "type": "function",
                              "function": {"name": tool["name"], "arguments": tool["arguments"]}}]
    return json.dumps({"id": "chatcmpl-1", "object": "chat.completion", "model": model,
                       "choices": [{"index": 0, "message": msg,
                                    "finish_reason": "tool_calls" if tool else "stop"}],
                       "usage": {"prompt_tokens": pt, "completion_tokens": ct,
                                 "total_tokens": pt + ct}}).encode()


def openai_stream(variant, model, kind):
    text, tool, pt, ct = reply_for(variant, "openai", kind)
    events = [{"choices": [{"index": 0, "delta": {"role": "assistant", "content": text[:3]}}]}]
    if len(text) > 3:
        events.append({"choices": [{"index": 0, "delta": {"content": text[3:]}}]})
    events.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": pt, "completion_tokens": ct}})
    return sse(events)


def anthropic_payload(variant, model, kind):
    text, tool, pt, ct = reply_for(variant, "anthropic", kind)
    if tool:
        content = [{"type": "tool_use", "id": "toolu_1", "name": tool["name"],
                    "input": json.loads(tool["arguments"])}]
        stop = "tool_use"
    else:
        content = [{"type": "text", "text": text}]
        stop = "end_message"
    return json.dumps({"id": "msg_1", "type": "message", "role": "assistant", "model": model,
                       "content": content, "stop_reason": stop,
                       "usage": {"input_tokens": pt, "output_tokens": ct}}).encode()


def anthropic_stream(variant, model, kind):
    text, tool, pt, ct = reply_for(variant, "anthropic", kind)
    events = [("message_start", {"type": "message_start",
                                 "message": {"usage": {"input_tokens": pt, "output_tokens": 0}}})]
    if tool:
        events.append(("content_block_start",
                       {"type": "content_block_start", "index": 0,
                        "content_block": {"type": "tool_use", "id": "toolu_1", "name": tool["name"],
                                          "input": {}}}))
        events.append(("content_block_delta",
                       {"type": "content_block_delta", "index": 0,
                        "delta": {"type": "input_json_delta", "partial_json": tool["arguments"]}}))
    else:
        events.append(("content_block_start",
                       {"type": "content_block_start", "index": 0,
                        "content_block": {"type": "text", "text": ""}}))
        for i in range(0, len(text), 3):
            events.append(("content_block_delta",
                           {"type": "content_block_delta", "index": 0,
                            "delta": {"type": "text_delta", "text": text[i:i + 3]}}))
    events.append(("message_delta",
                   {"type": "message_delta",
                    "delta": {"stop_reason": "tool_use" if tool else "end_message"},
                    "usage": {"output_tokens": ct}}))
    events.append(("message_stop", {"type": "message_stop"}))
    return anthropic_sse(events)


class MockHandler(BaseHTTPRequestHandler):
    variant = "prod"

    def log_message(self, *a):
        pass

    def _send(self, body, code=200):
        self.send_response(code)
        self.send_header("Content-Type", "application/json" if isinstance(body, bytes) and
                         not body.startswith(b"data:") and not body.startswith(b"event:")
                         else "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(b'{"status": "ok"}')
        elif self.path == "/v1/models":
            self._send(json.dumps({"data": [{"id": "qwen38-27b"}]}).encode())
        elif self.path == "/metrics":
            self._send(METRICS[self.variant].encode(), 200)
        else:
            self._send(b'{"error": "not found"}', 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        kind = pick_kind(body)
        model = body.get("model", "qwen38-27b")
        if self.path == "/v1/chat/completions":
            self._send(openai_stream(self.variant, model, kind) if body.get("stream")
                       else openai_payload(self.variant, model, kind))
        elif self.path == "/v1/messages":
            self._send(anthropic_stream(self.variant, model, kind) if body.get("stream")
                       else anthropic_payload(self.variant, model, kind))
        else:
            self._send(b'{"error": "not found"}', 404)


def run_mock_server(api_port, met_port, variant, log):
    MockHandler.variant = variant
    srv = ThreadingHTTPServer(("127.0.0.1", api_port), MockHandler)
    tsrv = ThreadingHTTPServer(("127.0.0.1", met_port), MockHandler)
    with open(log, "w") as f:
        f.write(f"mock server variant={variant} api={api_port} metrics={met_port}\n")
        f.flush()
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        threading.Thread(target=tsrv.serve_forever, daemon=True).start()
        while True:
            time.sleep(3600)


# ------------------------------------------------------------------ the fakes

FAKE_NVIDIA_SMI = """#!/__PY__
import os, sys
for a in sys.argv[1:]:
    if a.startswith("--query-gpu="):
        if os.environ.get("FAKE_GPU_ROWS"):
            print(os.environ["FAKE_GPU_ROWS"])
        sys.exit(0)
    if a.startswith("--query-compute-apps="):
        if os.environ.get("FAKE_APPS"):
            print(os.environ["FAKE_APPS"])
        sys.exit(0)
sys.stderr.write("fake nvidia-smi: unhandled args: %r\\n" % sys.argv[1:])
sys.exit(1)
"""

FAKE_KUBECTL = """#!/__PY__
import json, os, sys
if sys.argv[1:3] != ["get", "pods"]:
    sys.stderr.write("fake kubectl: unhandled: %r\\n" % sys.argv[1:])
    sys.exit(1)
node = ""
for a in sys.argv[1:]:
    if a.startswith("spec.nodeName="):
        node = a.split("=", 1)[1]
out = os.environ.get("FAKE_PODS_JSON", "[]")
if node:
    out = out.replace("@NODE@", node)
import json as _j
print(_j.dumps({"items": _j.loads(out)}))
"""

FAKE_DOCKER = """#!/__PY__
import json, os, signal, subprocess, sys, time, uuid
d = os.environ["FAKE_DOCKER_DIR"]
state = os.path.join(d, "containers.json")

def load():
    return json.load(open(state)) if os.path.exists(state) else {}

def save(c):
    json.dump(c, open(state, "w"), indent=1)

def alive(c):
    try:
        os.kill(c["pid"], 0)
        return True
    except OSError:
        return False

args = sys.argv[1:]
c = load()
if args[0] == "run":
    name = label = image = None
    ports = {}
    i = 1
    while i < len(args):
        a = args[i]
        if a == "--name":
            name = args[i + 1]; i += 2
        elif a == "--label":
            label = args[i + 1]; i += 2
        elif a == "-p":
            ports[args[i + 1]] = 1; i += 2
        elif a in ("-e", "-v", "--gpus", "--ipc", "--ulimit"):
            i += 2
        elif a == "-d":
            i += 1
        else:
            image = a; i += 1
    variant = "cand-diff" if "cand-diff" in image else (
        "cand-nomem" if "cand-nomem" in image else (
            "cand" if "cand" in image else "prod"))
    runid = label.split("=", 1)[1] if label else ""
    api_port = [k.split(":")[0] for k in ports if k.endswith(":8080")][0]
    met_port = [k.split(":")[0] for k in ports if k.endswith(":9393")][0]
    log = os.path.join(d, "log-" + name + ".txt")
    p = subprocess.Popen([sys.executable, os.environ["FAKE_MOCK_SERVER"], "--mock-server",
                          "--api-port", api_port, "--metrics-port", met_port,
                          "--variant", variant, "--log", log],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cid = "fake" + uuid.uuid4().hex[:12]
    c[cid] = {"name": name, "runid": runid, "label": label or "", "variant": variant, "pid": p.pid, "log": log}
    save(c)
    print(cid)
elif args[0] == "rm":
    cid = args[-1]
    rec = c.pop(cid, None)
    if rec:
        try:
            os.kill(rec["pid"], signal.SIGTERM)
        except OSError:
            pass
        for _ in range(20):
            if not alive(rec):
                break
            time.sleep(0.1)
        else:
            try:
                os.kill(rec["pid"], signal.SIGKILL)
            except OSError:
                pass
    save(c)
    print(cid)
elif args[0] == "ps":
    want = ""
    for j, a in enumerate(args):
        if a == "--filter" and args[j + 1].startswith("label="):
            want = args[j + 1].split("=", 1)[1]
    for cid, rec in c.items():
        if rec.get("label") == want and alive(rec):
            print(cid, rec["name"])
elif args[0] == "logs":
    cid = args[-1]
    rec = c.get(cid)
    if rec and os.path.exists(rec["log"]):
        lines = open(rec["log"]).read().splitlines()
        print("\\n".join(lines[-20:]))
else:
    sys.stderr.write("fake docker: unhandled: %r\\n" % args)
    sys.exit(1)
"""


def write_fake(name, body):
    p = os.path.join(tmp, "fakebin", name)
    with open(p, "w") as f:
        f.write(body.replace("__PY__", PY))
    os.chmod(p, 0o755)
    return p


def build_env(with_kubectl=True):
    fb = os.path.join(tmp, "fakebin")
    if os.path.isdir(fb):
        shutil.rmtree(fb)
    fd = os.path.join(tmp, "fd")
    if os.path.isdir(fd):
        shutil.rmtree(fd)
    os.makedirs(fb)
    e = {k: v for k, v in os.environ.items() if k not in ("FAKE_GPU_ROWS", "FAKE_APPS",
                                                            "FAKE_PODS_JSON")}
    e.update({
        "FAKE_DOCKER_DIR": fd,
        "FAKE_GPU_ROWS": "0,GPU-aaa,120,24564\n1,GPU-bbb,150,24564",
        "FAKE_APPS": "",
        "FAKE_PODS_JSON": "[]",
        "FAKE_MOCK_SERVER": os.path.abspath(__file__),
        "PATH": fb,
    })
    os.makedirs(fd)
    write_fake("nvidia-smi", FAKE_NVIDIA_SMI)
    write_fake("docker", FAKE_DOCKER)
    if with_kubectl:
        write_fake("kubectl", FAKE_KUBECTL)
    return e


def run_smoke(image_cand, env, out):
    cmd = [PY, SMOKE,
           "--production-image", "qengine:prod-1.3.6",
           "--candidate-image", image_cand,
           "--gpus", "0,1",
           "--models-dir", tmp,
           "--out", out,
           "--health-timeout", "60", "--request-timeout", "120"]
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)


def containers():
    p = os.path.join(tmp, "fd", "containers.json")
    return json.load(open(p)) if os.path.exists(p) else {}


# ------------------------------------------------------------------ scenarios

def test_busy_gpu_refuses():
    env = build_env()
    env["FAKE_GPU_ROWS"] = "0,GPU-aaa,4096,24564\n1,GPU-bbb,150,24564"
    r = run_smoke("qengine:cand-1.3.7", env, os.path.join(tmp, "out-busy"))
    assert r.returncode == 2, f"expected refuse(2), got {r.returncode}\n{r.stdout}\n{r.stderr}"
    assert "REFUSED" in r.stdout
    assert "GPU 0: 4096 MiB in use" in r.stderr
    assert containers() == {}, "no container may be started on a refused run"


def test_compute_process_refuses():
    env = build_env()
    env["FAKE_APPS"] = "999,GPU-aaa"
    r = run_smoke("qengine:cand-1.3.7", env, os.path.join(tmp, "out-app"))
    assert r.returncode == 2, f"expected refuse(2), got {r.returncode}\n{r.stderr}"
    assert "compute process" in r.stderr and "999" in r.stderr
    assert containers() == {}


def test_pod_on_node_refuses():
    pods = [
        {"metadata": {"name": "qengine-a", "namespace": "inference"},
         "spec": {"nodeName": "@NODE@",
                  "containers": [{"name": "qe", "resources": {"limits": {"nvidia.com/gpu": "2"}}}]}},
        # a GPU pod on another node must not trip the gate
        {"metadata": {"name": "qengine-b", "namespace": "inference"},
         "spec": {"nodeName": "other-node",
                  "containers": [{"name": "qe", "resources": {"limits": {"nvidia.com/gpu": "2"}}}]}}]
    env = build_env()
    env["FAKE_PODS_JSON"] = json.dumps(pods)
    r = run_smoke("qengine:cand-1.3.7", env, os.path.join(tmp, "out-pod"))
    assert r.returncode == 2, f"expected refuse(2), got {r.returncode}\n{r.stderr}"
    assert "requests nvidia.com/gpu on this node" in r.stderr
    assert "qengine-a" in r.stderr
    assert containers() == {}


def test_missing_kubectl_refuses():
    env = build_env(with_kubectl=False)
    r = run_smoke("qengine:cand-1.3.7", env, os.path.join(tmp, "out-nokubectl"))
    assert r.returncode == 2, f"expected refuse(2), got {r.returncode}\n{r.stderr}"
    assert "kubectl not found" in r.stderr and "fail closed" in r.stderr
    assert containers() == {}


def _seed_foreign():
    """A container this run did not start: the smoke must leave it alone."""
    p = subprocess.Popen([PY, "-c", "import time; time.sleep(300)"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    c = containers()
    c["foreign1"] = {"name": "foreign-ctr", "runid": "someone-else", "variant": "prod",
                     "pid": p.pid, "log": os.path.join(tmp, "fd", "foreign.log")}
    json.dump(c, open(os.path.join(tmp, "fd", "containers.json"), "w"), indent=1)
    return p


def test_pass_identical():
    foreign = _seed_foreign()
    env = build_env()
    r = run_smoke("qengine:cand-1.3.7", env, os.path.join(tmp, "out-pass"))
    assert r.returncode == 0, f"expected pass(0), got {r.returncode}\n{r.stdout}\n{r.stderr}"
    assert r.stdout.startswith("PASS"), r.stdout
    diff = open(os.path.join(tmp, "out-pass", "diff.txt")).read()
    assert "new in candidate (warning)" in diff, "candidate's extra series must warn"
    assert "series sets identical" not in diff
    assert "missing in candidate" not in diff
    prod = json.load(open(os.path.join(tmp, "out-pass", "production.json")))
    cand = json.load(open(os.path.join(tmp, "out-pass", "candidate.json")))
    for side, res in (("production", prod), ("candidate", cand)):
        assert len(res["results"]) == 8, side
        assert all(v["ok"] and not v["error"] for v in res["results"].values()), (side, res)
        assert res["results"]["oai_plain"]["text"] == PLAIN_REPLY
        assert res["results"]["oai_long"]["text"] == LONG_REPLY
        assert res["results"]["oai_tool"]["tool"]["name"] == "get_weather"
        assert res["results"]["ant_tool"]["tool"]["name"] == "get_weather"
    c = containers()
    own = [v for v in c.values() if v["runid"] != "someone-else"]
    assert own == [], f"own containers must be removed: {own}"
    try:
        os.kill(foreign.pid, 0)
        alive = True
    except OSError:
        alive = False
    assert alive, "the foreign container must still be running"


def test_fail_reply_differs():
    env = build_env()
    r = run_smoke("qengine:cand-diff-1.3.7", env, os.path.join(tmp, "out-diff"))
    assert r.returncode == 1, f"expected fail(1), got {r.returncode}\n{r.stdout}\n{r.stderr}"
    assert r.stdout.startswith("FAIL"), r.stdout
    diff = open(os.path.join(tmp, "out-diff", "diff.txt")).read()
    assert "oai_plain: reply text differs" in diff
    assert repr(PLAIN_REPLY + "g") in diff and repr(PLAIN_REPLY) in diff
    # the anthropic plain reply is unchanged by the injected diff
    assert "ant_plain: reply text differs" not in diff


def test_fail_missing_metric_series():
    env = build_env()
    r = run_smoke("qengine:cand-nomem-1.3.7", env, os.path.join(tmp, "out-nomem"))
    assert r.returncode == 1, f"expected fail(1), got {r.returncode}\n{r.stdout}\n{r.stderr}"
    assert r.stdout.startswith("FAIL"), r.stdout
    diff = open(os.path.join(tmp, "out-nomem", "diff.txt")).read()
    assert "missing in candidate: qengine_errors" in diff
    # the missing series is the only problem (this variant adds no series of its own)
    problems = [l for l in diff.splitlines() if l.startswith("  - ")]
    assert len(problems) == 1 and "qengine_errors" in problems[0], problems


def main():
    tests = [test_busy_gpu_refuses, test_compute_process_refuses, test_pod_on_node_refuses,
             test_missing_kubectl_refuses, test_pass_identical, test_fail_reply_differs,
             test_fail_missing_metric_series]
    for t in tests:
        print(f"  {t.__name__}", flush=True)
        t()
        print("    ok")
    print("ok (7 scenarios: 4 refusals, 1 pass, 2 fails, on the CPU mock)")


if __name__ == "__main__":
    if "--mock-server" in sys.argv:
        a = iter(sys.argv[1:])
        kw = {}
        for x in a:
            if x == "--api-port":
                kw["api_port"] = int(next(a))
            elif x == "--metrics-port":
                kw["met_port"] = int(next(a))
            elif x == "--variant":
                kw["variant"] = next(a)
            elif x == "--log":
                kw["log"] = next(a)
        run_mock_server(**kw)
    else:
        tmp = tempfile.mkdtemp(prefix="gpu_smoke_test_")
        os.makedirs(os.path.join(tmp, "fakebin"))
        try:
            main()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
