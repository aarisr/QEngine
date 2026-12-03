"""Harmony's public streaming output is invariant to decoder feed boundaries."""
from pathlib import Path
import random

import pytest


@pytest.fixture
def harmony(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "server"))
    import harmony
    return harmony


def marked(harmony, text):
    for tag in harmony.TAGS:
        text = text.replace(tag, harmony.mark(tag))
    return text


def outcome(harmony, chunks):
    parser = harmony.HarmonyParser()
    runs = []
    for chunk in [*chunks, ""]:
        # Finalization is separate, so an empty intermediate feed is exercised too.
        for kind, text in parser.feed(chunk):
            if runs and runs[-1][0] == kind:
                runs[-1][1] += text
            else:
                runs.append([kind, text])
    for kind, text in parser.feed("", final=True, promote=True):
        if runs and runs[-1][0] == kind:
            runs[-1][1] += text
        else:
            runs.append([kind, text])
    return tuple(map(tuple, runs)), parser.tool_text, parser.bad


def test_split_start_marker_is_not_content(harmony):
    outside = "x" * 70
    text = marked(harmony, "<|channel|>final<|message|>answer<|end|>" + outside + "<|start|>")
    expected = ((("content", "answer" + outside),), "", 0)
    assert outcome(harmony, [text]) == expected
    for cut in range(len(text) + 1):
        assert outcome(harmony, [text[:cut], text[cut:]]) == expected, cut


@pytest.mark.parametrize("tail", [
    "x" * 70 + "<|channel|>analysis<|message|>tail<|return|>",
    " " * 70 + "<|channel|>final<|message|>tail<|return|>",
    "<|return|>final<|end|><|message|>\n<|message|><|constrain|>to=functions.f<|start|>",
])
def test_wait_header_chunking(harmony, tail):
    text = marked(harmony, "<|channel|>final<|message|>answer<|end|>" + tail)
    expected = outcome(harmony, [text])
    for cut in range(len(text) + 1):
        assert outcome(harmony, [text[:cut], "", text[cut:]]) == expected, cut
    assert outcome(harmony, list(text)) == expected


def test_seeded_malformed_streams(harmony):
    rng = random.Random(20261203)
    parts = [*harmony.TAGS, "x" * 70, " " * 70, "hello", "final", "analysis", "é", "{}"]
    for _ in range(500):
        text = marked(harmony, "".join(rng.choices(parts, k=rng.randrange(1, 16))))
        expected = outcome(harmony, [text])
        cut = rng.randrange(len(text) + 1)
        assert outcome(harmony, [text[:cut], text[cut:]]) == expected
        assert outcome(harmony, list(text)) == expected
