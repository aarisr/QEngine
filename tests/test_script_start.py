"""Start the production script with an offline tokenizer and the CPU C-API mock."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from tokenizers import Tokenizer, models, pre_tokenizers

ROOT = Path(__file__).resolve().parents[1]


def test_script_start(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    special = ["<|start|>", "<|end|>", "<|channel|>", "<|message|>",
               "<|return|>", "<|call|>", "<|constrain|>", "<|endoftext|>",
               "<|im_start|>", "<|im_end|>"]
    vocab = {t: i for i, t in enumerate(["[UNK]", "assistant", "user", "final", "hello"] + special)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens(special)
    tok.save(str(model / "tokenizer.json"))
    (model / "config.json").write_text(json.dumps({
        "model_type": "gpt_oss", "vocab_size": tok.get_vocab_size(),
        "eos_token_id": vocab["<|return|>"],
    }))
    (model / "chat_template.jinja").write_text(
        "{% for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|end|>{% endfor %}"
        "<|start|>assistant<|channel|>final<|message|>"
    )
    lib = tmp_path / "mock.so"
    subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-DMOCK_TIER0",
                    str(ROOT / "tests/mock_engine.c"), "-o", str(lib)], check=True)
    # Even a /metrics scrape must not query a real driver.
    (tmp_path / "pynvml.py").write_text(
        'def nvmlInit():\n    raise RuntimeError("NVML disabled in CPU test")\n'
    )
    # Importing app from another module would execute the entry point a second time.
    (tmp_path / "sitecustomize.py").write_text(
        "import sys\nfrom importlib.abc import MetaPathFinder\n"
        "class NoAppImport(MetaPathFinder):\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname == 'app':\n"
        "            raise ImportError('server script must not be re-imported as app')\n"
        "sys.meta_path.insert(0, NoAppImport())\n"
    )
    script = tmp_path / "replies.txt"
    script.write_text(f'{vocab["hello"]},{vocab["<|return|>"]}\n')
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("QE_", "FLASH_", "GPTOSS_"))}
    env.update(PYTHONPATH=str(tmp_path), CUDA_VISIBLE_DEVICES="", QE_WARMUP="0",
               QE_DIAG_LOG=str(tmp_path / "diag.log"), QE_PROBE_TIMER="0", QE_MOCK_SCRIPT=str(script))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [sys.executable, str(ROOT / "server/app.py"), "--model", str(model),
               "--engine-lib", str(lib), "--devices", "0", "--max-ctx", "256",
               "--host", "127.0.0.1", "--port", str(port), "--metrics-port", "0",
               "--stats-file", str(tmp_path / "stats.json"), "--log-file", "0"]
    with (tmp_path / "server.log").open("w+") as log:
        proc = subprocess.Popen(command, cwd=tmp_path, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 10
            while True:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=0.3) as response:
                        listing = json.load(response)
                    break
                except (urllib.error.URLError, TimeoutError):
                    if proc.poll() is not None or time.monotonic() >= deadline:
                        log.seek(0)
                        raise AssertionError("script did not start:\n" + log.read())
                    time.sleep(0.05)
            assert listing["data"][0]["id"] == "gpt-oss-120b-qengine"
            req = urllib.request.Request(f"http://127.0.0.1:{port}/api/cache/session/a", method="DELETE")
            try:
                urllib.request.urlopen(req, timeout=1)
            except urllib.error.HTTPError as error:
                assert error.code == 403
                assert "QE_ADMIN_TOKEN is not set" in json.load(error)["error"]
            else:
                raise AssertionError("cache-admin route accepted an unauthenticated delete")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
