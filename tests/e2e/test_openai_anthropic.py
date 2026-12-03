"""Anthropic API on the devcontainer mock: non-streamed and streamed /v1/messages, an OpenAI
tool call, and the request-class metrics (x-request-class). Requests are calibrated onto the mock's
reply lines (e2e_common.Lines: tests/mock_engine.c serves line k to the k-th start, cyclically), so
the test is green regardless of which test files ran before it in the same mock-server session."""

import json

import e2e_common as E
import requests

# The plain reply on the mock's line 3 (tests/e2e/mock_server.py: R_LONG).
R_LONG_TEXT = "It is raining in Berlin and the temperature is 14 degrees. It should clear up soon"


def test_anthropic_api_and_request_classes():
    E.wait_healthy()
    lines = E.Lines()

    # (a) non-streamed /v1/messages on line 1
    lines.seek(0)
    response = requests.post(f"{E.SERVER}/v1/messages", json={
        "model": E.MODEL, "max_tokens": 200, **E.THINK_OFF,
        "messages": [{"role": "user", "content": "Hi"}]}, timeout=60)
    assert response.status_code == 200, response.text
    body = response.json()
    assert [b["type"] for b in body["content"]] == ["text"], body
    assert body["content"][0]["text"] == "Hello there."
    assert body["stop_reason"] == "end_turn"
    lines.sent += 1

    # (b) streamed /v1/messages on line 3 (the long reply): the SSE parses, the content assembles to
    # the scripted text, and message_stop comes last
    lines.seek(2)
    response = requests.post(f"{E.SERVER}/v1/messages", json={
        "model": E.MODEL, "max_tokens": 400, "stream": True, **E.THINK_OFF,
        "messages": [{"role": "user", "content": "weather in Berlin?"}]}, timeout=120)
    assert response.status_code == 200, response.text
    events = E.sse_events(response.text)
    names = [n for n, _ in events]
    assert "message_start" in names and "message_stop" in names, names
    assert [n for n in names if n != "ping"][-1] == "message_stop", names
    text = "".join(d["delta"].get("text", "") for n, d in events if n == "content_block_delta")
    assert text == R_LONG_TEXT, text
    stop = [d for n, d in events if n == "message_delta"]
    assert stop and stop[-1]["delta"]["stop_reason"] == "end_turn", stop
    lines.sent += 1

    # (c) /v1/chat/completions with tools on line 2 (the tool-call reply)
    lines.seek(1)
    response = requests.post(f"{E.SERVER}/v1/chat/completions", json={
        "model": E.MODEL, "tools": E.TOOLS,
        "messages": [{"role": "user", "content": "list the files"}]}, timeout=60)
    assert response.status_code == 200, response.text
    choice = response.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    fn = choice["message"]["tool_calls"][0]["function"]
    assert fn["name"] == "Bash"
    assert json.loads(fn["arguments"]) == {"command": "ls -la ~/größe", "timeout": 30}, fn
    lines.sent += 1

    # (d) request-class metrics: one priority request (x-request-class: priority counts as
    # interactive - server/metrics.py emits only class="interactive"/"background") and one background
    bg0 = E.app_value('qengine_requests_by_class_total{class="background"}') or 0
    int0 = E.app_value('qengine_requests_by_class_total{class="interactive"}') or 0
    for cls in ("priority", "background"):
        response = requests.post(f"{E.SERVER}/v1/chat/completions",
                                 headers={"x-request-class": cls},
                                 json={"model": E.MODEL, "tools": E.TOOLS, **E.THINK_OFF,
                                       "messages": [{"role": "user", "content": "x"}]}, timeout=120)
        assert response.status_code == 200, response.text
        lines.sent += 1
    value, src = E.counter_wait("qengine_requests_total", lines.total + lines.sent)
    print(f"  qengine_requests_total {value} >= {lines.total + lines.sent} (this test sent {lines.sent}) via {src}")
    value, src = E.counter_wait('qengine_requests_by_class_total{class="background"}', bg0 + 1)
    print(f'  qengine_requests_by_class_total{{class="background"}} {value} >= {bg0 + 1} via {src}')
    # the priority request counts here (x-request-class: priority is class interactive)
    value, src = E.counter_wait('qengine_requests_by_class_total{class="interactive"}', int0 + 1)
    print(f'  qengine_requests_by_class_total{{class="interactive"}} {value} >= {int0 + 1} via {src}')
