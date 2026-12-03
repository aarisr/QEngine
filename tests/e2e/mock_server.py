"""Run the production HTTP server on the C mock used by the CPU server tests.

The reply script (tests/mock_engine.c: the k-th start serves line k, cyclically):
  1  'Hello there.<|im_end|>'       plain text (test_openai_metrics, the fresh request of test_cancel)
  2  a tool call (R_TOOL, the same marked tokens as tests/test_server_mock.py)  (test_openai_anthropic)
  3  a long plain reply (the streamed reply of test_openai_anthropic; the slow client of
     test_cancel disconnects mid-stream)
QE_MOCK_STEP_MS=120: every engine step takes 120 ms, so line 3 (71 tokens in the synthetic tokenizer)
streams for well over 1 s."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "server"))
sys.path.insert(0, str(ROOT / "tests"))

import app  # noqa: E402
import uvicorn  # noqa: E402
from model_fixture import create_model  # noqa: E402

# The same marked tool call as R_TOOL in tests/test_server_mock.py (the tokenizer here encodes the
# same text as the one there: both use the synthetic model of tests/model_fixture.py in CI).
R_TOOL = ("Run ls.\n</think>\n\n<tool_call>\n<function=Bash>\n<parameter=command>\nls -la ~/größe\n"
          "</parameter>\n<parameter=timeout>\n30\n</parameter>\n</function>\n</tool_call><|im_end|>")
# Long plain reply: more than 1 s of streaming at QE_MOCK_STEP_MS (71 tokens in the synthetic tokenizer).
R_LONG = "It is raining in Berlin and the temperature is 14 degrees. It should clear up soon<|im_end|>"
LINES = ("Hello there.<|im_end|>", R_TOOL, R_LONG)


def main():
    runtime = tempfile.TemporaryDirectory(prefix="qengine-e2e-")
    work = Path(runtime.name)
    model = work / "model"
    think_end = create_model(model)
    os.environ["QE_MOCK_THINK_END"] = str(think_end)
    library = work / "mock_engine.so"
    subprocess.run(
        ["gcc", "-O2", "-shared", "-fPIC", "-o", str(library), str(ROOT / "tests" / "mock_engine.c")],
        check=True,
    )
    tokenizer = app.Profile(str(model)).tokenizer()[0]
    script = work / "replies.txt"
    enc = lambda line: ",".join(map(str, tokenizer.encode(line, add_special_tokens=False).ids))  # noqa: E731
    script.write_text("\n".join(enc(line) for line in LINES) + "\n")
    os.environ["QE_MOCK_SCRIPT"] = str(script)
    os.environ["QE_MOCK_LOG"] = str(work / "mock.log")
    os.environ["QE_MOCK_STEP_MS"] = "120"  # each step takes 120 ms: line 3 streams for well over 1 s
    # Host/port env indirection: a local stand-in (no compose) runs this file on 127.0.0.1.

    host = os.environ.get("QE_E2E_HOST", "0.0.0.0")
    port = int(os.environ.get("QE_E2E_PORT", "8080"))
    metrics_port = int(os.environ.get("QE_E2E_METRICS_PORT", "9393"))
    args = app.parse_args([
        "--model", str(model), "--engine-lib", str(library), "--vision", "0",
        "--metrics-host", host, "--metrics-port", str(metrics_port),
        "--stats-file", str(work / "stats.json"),
    ])
    generator = app.Generator(args)
    web_app = app.build_app(generator, args)
    uvicorn.run(web_app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
