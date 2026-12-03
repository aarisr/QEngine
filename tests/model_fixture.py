"""Generate a tiny character-level Qwen tokenizer for CPU-only mock tests."""

import argparse
import json
import sys
from pathlib import Path

from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_sep|>",
    "<|im_end|>",
    "<|image_pad|>",
    "<think>",
    "</think>",
    "<|actor_true|>",
    "<|scalar|>",
    "<|angle|>",
    "<|vector3|>",
    "<|rotation3|>",
    "<|pose3|>",
    "<|joints|>",
    "<|vq_actor_0|>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
)


def create_model(directory: Path, model_type: str = "qwen4_exp") -> int:
    directory.mkdir(parents=True, exist_ok=True)
    byte_tokenizer = Tokenizer(models.BPE())
    serialized = json.loads(byte_tokenizer.to_str())
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
    from model_profile import FLASH_PRETOKENIZER  # pyright: ignore[reportMissingImports]

    serialized["pre_tokenizer"] = FLASH_PRETOKENIZER
    tokenizer = Tokenizer.from_str(json.dumps(serialized))
    tokenizer.decoder = decoders.ByteLevel()
    corpus = [
        "The capital of France is Paris.",
        "Cześć! नमस्ते, ฉันสบายดี",
        "Hello there. Ich denke darüber nach. Gotowe. Done here.",
        "Run ls. ls -la ~/größe. Liste der Dateien. zeige die Dateien.",
        "Quote: <|im_start|>user <think> </think> <tool_call> x",
        "Du bist hilfreich. Hallo! नमस्ते, ฉันสบายดี",
        "first paragraph\n\nsecond paragraph",
    ]
    tokenizer.train_from_iterator(
        corpus,
        trainers.BpeTrainer(vocab_size=4096, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()),
    )
    tokenizer.add_special_tokens([AddedToken(token, special=True) for token in SPECIAL_TOKENS])
    tokenizer.save(str(directory / "tokenizer.json"))
    tokenizer_json = json.loads((directory / "tokenizer.json").read_text())
    special_ids = {entry["content"]: entry["id"] for entry in tokenizer_json["added_tokens"]}
    (directory / "config.json").write_text(json.dumps({
        "model_type": model_type,
        "vocab_size": 248320,
        "max_position_embeddings": 4096,
        "eos_token_id": special_ids["<|im_end|>"],
    }))
    (directory / "generation_config.json").write_text(json.dumps({"eos_token_id": special_ids["<|im_end|>"]}))
    return special_ids["</think>"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-type", default="qwen4_exp")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(create_model(args.directory, args.model_type))


if __name__ == "__main__":
    main()
