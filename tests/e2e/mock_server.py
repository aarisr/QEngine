"""Run the production HTTP server on the C mock used by the CPU server tests."""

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
    reply = tokenizer.encode("Hello there.<|im_end|>", add_special_tokens=False).ids
    script.write_text(",".join(map(str, reply)) + "\n")
    os.environ["QE_MOCK_SCRIPT"] = str(script)
    os.environ["QE_MOCK_LOG"] = str(work / "mock.log")
    args = app.parse_args([
        "--model", str(model), "--engine-lib", str(library), "--vision", "0",
        "--metrics-host", "0.0.0.0", "--metrics-port", "9393",
        "--stats-file", str(work / "stats.json"),
    ])
    generator = app.Generator(args)
    web_app = app.build_app(generator, args)
    uvicorn.run(web_app, host="0.0.0.0", port=8080, log_level="warning")


if __name__ == "__main__":
    main()
