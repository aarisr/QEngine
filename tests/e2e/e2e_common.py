"""Shared parts of the devcontainer e2e tests (the mock-server and Prometheus sidecars of
.devcontainer/docker-compose.yml): the base URLs (env vars, so a local stand-in without compose runs
the same test files), the metrics source (the Prometheus sidecar, with the app's own /metrics as the
fallback when no sidecar exists), and calibration onto the mock's round-robin reply lines
(tests/mock_engine.c: the k-th start serves line k of QE_MOCK_SCRIPT, cyclically)."""

import json
import os
import re
import time

import requests

# Base URLs: in the devcontainer the service DNS names; a local stand-in sets QE_E2E_SERVER (and the
# QE_E2E_HOST / QE_E2E_PORT / QE_E2E_METRICS_PORT env vars of tests/e2e/mock_server.py) to 127.0.0.1.
SERVER = os.environ.get("QE_E2E_SERVER", "http://mock-server:8080")
# The app's own metrics endpoint (server/metrics.py): a port separate from the API's, default 9393
# (compose exposes mock-server:9393 to the dev container).
METRICS = os.environ.get("QE_E2E_METRICS") or SERVER.rsplit(":", 1)[0] + ":9393"
# The Prometheus sidecar; when it is unreachable (the local stand-in) counter_wait falls back to the
# app's own /metrics, which serves the same metric names without the scrape delay.
PROMETHEUS = os.environ.get("QE_E2E_PROM", "http://prometheus:9090")

MODEL = "qwen3.8-flash-next-qengine"  # the model id the requests send (the server serves one model)
# The mock script has this many lines (LINES in tests/e2e/mock_server.py); start k serves line k % NLINES.
NLINES = 3
# The same marked tool call as R_TOOL in tests/test_server_mock.py. Calibration requests carry it so a
# calibration that lands on the tool-call line parses the call instead of an "empty reply" (a hidden
# empty-reply retry would consume an extra line and break the calibration).
TOOLS = [{"type": "function", "function": {"name": "Bash", "description": "Run a shell command",
          "parameters": {"type": "object", "required": ["command"],
                         "properties": {"command": {"type": "string"}, "timeout": {"type": "number"}}}}}]


# A plain (non-tool) reply has no </think> marker: with the model's thinking default on, the server reads
# it as reasoning-only and resamples it (empty-reply retry: 2 extra starts), which would consume extra
# script lines. enable_thinking: false + tools therefore keeps every request on exactly one line.
THINK_OFF = {"chat_template_kwargs": {"enable_thinking": False}}

def wait_healthy(deadline_s=90):
    """Poll the mock server's /health until it answers (compose starts the sidecar before the tests)."""
    deadline = time.monotonic() + deadline_s

    while time.monotonic() < deadline:
        try:
            if requests.get(f"{SERVER}/health", timeout=2).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(1)
    raise AssertionError("mock server did not become healthy")


_SERIES = re.compile(r"^(qengine_[a-z_]+)(\{([^}]*)\})? ([0-9.eE+-]+)$")


def _labels(s):
    out = {}
    for part in s.split(","):
        if part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip().strip('"')
    return out


def _selector(selector):
    m = re.match(r"^(qengine_[a-z_]+)(?:\{([^}]*)\})?$", selector)
    assert m, f"not a qengine metric selector: {selector}"
    return m.group(1), _labels(m.group(2) or "")


def app_metrics():
    """All qengine_* series from the app's own /metrics (immediate: no scrape delay)."""
    r = requests.get(f"{METRICS}/metrics", timeout=5)
    r.raise_for_status()
    out = []
    for line in r.text.splitlines():
        m = _SERIES.match(line)
        if m:
            out.append((m.group(1), _labels(m.group(3) or ""), float(m.group(4))))
    return out


def app_value(selector):
    """A metric value (with an optional {name="value"} label) from the app's own /metrics; None if absent."""
    name, want = _selector(selector)
    for n, lb, v in app_metrics():
        if n == name and lb == want:
            return v
    return None


def prom_value(selector):
    """The first sample of a Prometheus query; None when the sidecar is unreachable or has no sample yet."""
    try:
        r = requests.get(f"{PROMETHEUS}/api/v1/query", params={"query": selector}, timeout=5)
        r.raise_for_status()
        samples = r.json()["data"]["result"]
        return float(samples[0]["value"][1]) if samples else None
    except (requests.RequestException, ValueError, KeyError, IndexError):
        return None


def counter_wait(selector, want, deadline_s=30):
    """Poll a counter until it reaches >= want. The Prometheus sidecar is primary (the e2e target; the
    scrape interval is 2 s); when no sidecar exists (local stand-in) the app's own /metrics is used.
    Returns (value, source) for the report."""
    deadline = time.monotonic() + deadline_s
    last = None
    while time.monotonic() < deadline:
        last, src = prom_value(selector), "prometheus"
        if last is None:
            last, src = app_value(selector), "app /metrics"
        if last is not None and last >= want:
            return last, src
        time.sleep(1)
    raise AssertionError(f"{selector} never reached >= {want} (last seen: {last})")


class Lines:
    """The mock's round-robin reply lines (tests/mock_engine.c): start k serves line k % NLINES, cyclic.
    Every completion request consumes exactly one line (a calibration request never gets an empty
    reply: TOOLS above), so the line the next request gets is requests_total % NLINES.

    total / gen_total are the exact values of the app's /metrics at the start of the test (no scrape
    delay) - the baseline of the >= assertions; sent is the number of requests this test sent."""

    def __init__(self):
        m = app_value("qengine_requests_total")
        g = app_value("qengine_generated_tokens_total")
        assert m is not None and g is not None, "the app's /metrics endpoint is not reachable"
        self.total, self.gen_total = int(m), int(g)
        self.sent = 0

    @property
    def offset(self):
        return (self.total + self.sent) % NLINES

    def seek(self, idx, timeout=120):
        """Send plain (tool-enabled) padding requests until the next request serves line idx (0-based).
        Returns the number of padding requests sent."""
        cal = (idx - self.offset) % NLINES
        for _ in range(cal):
            r = requests.post(f"{SERVER}/v1/chat/completions",
                              json={"model": MODEL, "tools": TOOLS, **THINK_OFF,
                                    "messages": [{"role": "user", "content": "x"}]}, timeout=timeout)
            assert r.status_code == 200, r.text
        self.sent += cal
        return cal


def sse_events(text):
    """(event name, data) pairs of an 'event: NAME / data: {...}' stream (Anthropic's /v1/messages)."""
    out = []
    for block in text.split("\n\n"):
        name = data = None
        for line in block.splitlines():
            if line.startswith("event: "):
                name = line[7:].strip()
            elif line.startswith("data: ") and data is None:
                data = json.loads(line[6:])
        if data is not None:
            out.append((name, data))
    return out
