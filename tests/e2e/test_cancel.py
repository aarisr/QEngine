"""A streamed reply whose client disconnects mid-stream (the mock's line 3: more than 1 s of
streaming at QE_MOCK_STEP_MS=120, tests/e2e/mock_server.py). The mock's log lives in the mock-server
container and is unreachable from here, so the cancel is asserted through the server's own /api/stats
(the scheduler's 'cancelled' count, server/metrics.py) and through the server's ability to keep
answering."""

import http.client
import json
import socket
import struct
import time

import e2e_common as E
import requests


def _drop_mid_stream():
    """Start the streamed reply, read one chunk, then close the socket abruptly (SO_LINGER 0: a RST,
    no orderly close). Returns the number of bytes read before the drop."""
    host, port = E.SERVER.split("://", 1)[1].rsplit(":", 1)
    conn = http.client.HTTPConnection(host, int(port), timeout=60)
    conn.request("POST", "/v1/chat/completions",
                 body=json.dumps({"model": E.MODEL, "stream": True,
                                  "messages": [{"role": "user", "content": "weather in Berlin?"}]}),
                 headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    assert resp.status == 200, resp.read()
    chunk = resp.read(256)
    assert chunk, "no streamed data before the disconnect"
    sock = conn.sock
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    sock.close()
    return len(chunk)


def test_cancelled_stream_keeps_server_serving():
    E.wait_healthy()
    lines = E.Lines()
    # (a) the long reply (line 3), the client reads slowly and leaves
    lines.seek(2)
    n = _drop_mid_stream()
    lines.sent += 1
    print(f"  client read {n} bytes of the streamed reply, then closed the socket abruptly")
    # (b)
    time.sleep(2)
    # (c) the server still answers a fresh request: line 1 follows line 3 in the round-robin
    # (enable_thinking false: line 1 has no </think> marker, see e2e_common.THINK_OFF)
    response = requests.post(f"{E.SERVER}/v1/chat/completions",
                             json={"model": E.MODEL, **E.THINK_OFF,
                                   "messages": [{"role": "user", "content": "Hi"}]}, timeout=60)
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "Hello there."
    lines.sent += 1
    # (d) the cancel is externally observable: the scheduler counts the cancelled request (/api/stats)
    cancelled = None
    stats = {}
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        stats = requests.get(f"{E.METRICS}/api/stats", timeout=5).json()
        cancelled = stats.get("sched", {}).get("cancelled", 0)
        if cancelled >= 1:
            break
        time.sleep(1)
    assert cancelled is not None and cancelled >= 1, f"sched.cancelled never grew: {stats.get('sched')}"
    print(f"  sched.cancelled {cancelled} >= 1 (the request was cancelled while decoding)")
