"""Exercise the OpenAI API and verify the corresponding scrape in Prometheus.

The request is calibrated onto the mock's line 1 ('Hello there.<|im_end|>', tests/e2e/mock_server.py):
tests/mock_engine.c serves line k to the k-th start, cyclically, so the test stays green no matter how
many requests the sidecar already saw. The counters are asserted with >= against the values this test
tracks, never ==."""

import e2e_common as E
import requests

# Line 1 in the synthetic model (tests/model_fixture.py, deterministic BPE, tokenizers 0.22.2):
# 'Hello there.' + '<|im_end|>' is 4 tokens, of which the first comes from the prefill: the
# generated-tokens counter (the decode steps) therefore gains 3 per request on line 1.
LINE1_GENERATED = 3


def test_openai_request_is_visible_in_prometheus():
    E.wait_healthy()
    lines = E.Lines()
    lines.seek(0)
    response = requests.post(
        f"{E.SERVER}/v1/chat/completions",
        json={"model": E.MODEL, "messages": [{"role": "user", "content": "Hi"}],
              "chat_template_kwargs": {"enable_thinking": False}},
        timeout=60,
    )
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "Hello there."
    lines.sent += 1

    query = "qengine_requests_total"
    value, src = E.counter_wait(query, lines.total + lines.sent)
    print(f"  {query} {value} >= {lines.total + lines.sent} (this test sent {lines.sent}) via {src}")
    value, src = E.counter_wait("qengine_generated_tokens_total", lines.gen_total + LINE1_GENERATED)
    print(f"  qengine_generated_tokens_total {value} >= {lines.gen_total + LINE1_GENERATED} via {src}")
