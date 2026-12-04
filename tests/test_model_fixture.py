"""Behavioral checks for the tiny CPU-only tokenizer fixture."""

import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).parent))
from model_fixture import create_model  # noqa: E402


def test_create_model_builds_a_usable_tokenizer_without_weights(tmp_path):
    think_end_id = create_model(tmp_path)

    tokenizer = Tokenizer.from_file(str(tmp_path / "tokenizer.json"))
    config = json.loads((tmp_path / "config.json").read_text())
    generation_config = json.loads((tmp_path / "generation_config.json").read_text())

    im_start_id = tokenizer.token_to_id("<|im_start|>")
    assert im_start_id is not None
    assert tokenizer.encode("<|im_start|>", add_special_tokens=False).ids == [im_start_id]
    assert tokenizer.token_to_id("</think>") == think_end_id
    assert config["eos_token_id"] == generation_config["eos_token_id"]
    assert config["eos_token_id"] == tokenizer.token_to_id("<|im_end|>")

    text = "Cześć नमस्ते ฉันสบายดี"
    assert tokenizer.decode(tokenizer.encode(text).ids) == text
    assert {path.name for path in tmp_path.iterdir()} == {"tokenizer.json", "config.json", "generation_config.json"}
