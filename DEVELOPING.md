# Developing

From the repository root:

1. `devcontainer up --workspace-folder .`
2. `devcontainer exec --workspace-folder . bash tests/run_cpu.sh`
3. `devcontainer exec --workspace-folder . uv run --locked --group runtime --group dev python -m pytest -q tests/e2e/test_openai_metrics.py`

The mock-server sidecar runs the production server against `tests/mock_engine.c`, the same CPU C mock used by `tests/test_server_mock.py`. Prometheus is the only other sidecar because the end-to-end check queries scraped server metrics. Neither service publishes a host port.
