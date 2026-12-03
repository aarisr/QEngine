"""Exercise the OpenAI API and verify the corresponding scrape in Prometheus."""

import time

import requests

SERVER = "http://mock-server:8080"
PROMETHEUS = "http://prometheus:9090"


def test_openai_request_is_visible_in_prometheus():
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        try:
            if requests.get(f"{SERVER}/health", timeout=2).status_code == 200:
                break
        except requests.RequestException:
            time.sleep(1)
    else:
        raise AssertionError("mock server did not become healthy")

    response = requests.post(
        f"{SERVER}/v1/chat/completions",
        json={"model": "qwen3.8-flash-next-qengine", "messages": [{"role": "user", "content": "Hi"}],
              "chat_template_kwargs": {"enable_thinking": False}},
        timeout=30,
    )
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "Hello there."

    query = "qengine_requests_total"
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        result = requests.get(f"{PROMETHEUS}/api/v1/query", params={"query": query}, timeout=5).json()
        samples = result["data"]["result"]
        if samples and float(samples[0]["value"][1]) >= 1:
            return
        time.sleep(1)
    raise AssertionError(f"Prometheus did not report {query} after the API request")
