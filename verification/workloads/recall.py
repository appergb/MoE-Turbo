"""A deterministic three-location retrieval case, measured on all requested positions."""

from __future__ import annotations

import hashlib
import json
import random

STATIONS = ("Glacier", "Lagoon", "Summit")
MARKER = "archive_body_marker"


def expected(trial: int) -> list[str]:
    return [
        hashlib.sha256(f"qwen4/recall/v1/{trial}/{name}".encode()).hexdigest()[:8]
        for name in ("glacier", "lagoon", "summit")
    ]


def check(text: str, trial: int) -> dict:
    reference = expected(trial)
    matches = [code in text for code in reference]
    try:
        strict = json.loads(text.strip()) == reference
    except (ValueError, RecursionError):
        strict = False
    return {"at_5_50_95": matches, "ordered_json": strict}


def make(codec, length: int, trial: int, effort: str) -> list[int]:
    instruction = (
        "Return only the three verification codes for stations Glacier, Lagoon and Summit in that order "
        "as a JSON array of three strings. Copy each code exactly, with its original case."
    )
    return _fill(codec, length, trial, effort, _messages(trial, instruction))


def _messages(trial: int, instruction: str) -> list[dict]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"Read the complete station archive, run {trial}.\n"},
                {"type": "text", "text": MARKER},
                {"type": "text", "text": "\n" + instruction},
            ],
        }
    ]


def structured(codec, formats, length: int, trial: int) -> tuple[list[int], tuple]:
    """Use the service's JSON object grammar. The schema never contains the answers."""
    messages = _messages(
        trial,
        "Return the verification codes for Glacier, Lagoon and Summit as one JSON object. "
        "Use each station name as its key and copy the corresponding code exactly.",
    )
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "station_codes",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {name: {"type": "string"} for name in STATIONS},
                "required": list(STATIONS),
                "additionalProperties": False,
            },
        },
    }
    prepared = formats.request(messages, response_format=response_format, effort="off").request
    if not prepared.grammar:
        raise ValueError("The structured retrieval benchmark requires native JSON grammar")
    return _fill(codec, length, trial, "off", prepared.messages), prepared.grammar


def check_object(text: str, trial: int) -> dict:
    codes = expected(trial)
    strict = False
    try:
        pairs = json.loads(text, object_pairs_hook=lambda items: items)
        strict = (
            isinstance(pairs, list)
            and len(pairs) == len(STATIONS)
            and all(isinstance(item, tuple) for item in pairs)
            and dict(pairs) == dict(zip(STATIONS, codes, strict=True))
        )
    except (ValueError, RecursionError):
        pass
    return {"at_5_50_95": [code in text for code in codes], "exact_object": strict}


def _fill(codec, length, trial, effort, messages) -> list[int]:
    if length < 1024:
        raise ValueError("Recall cases require at least 1024 input tokens")
    ids = codec.render(messages, None, effort)
    target = codec.tokenize_segment(MARKER)
    pos = next(i for i in range(len(ids)) if ids[i : i + len(target)] == target)
    prefix = ids[:pos]
    suffix = ids[pos + len(target) :]
    size = length - len(prefix) - len(suffix)
    randomizer = random.Random(72492 + trial)
    corpus = []
    while len(corpus) < size:
        sentences = []
        for _ in range(min(256, 1 + (size - len(corpus)) // 32)):
            task = randomizer.choice(
                [
                    "scheduled a pump inspection",
                    "requested a weather balloon",
                    "adjusted a pressure gauge",
                    "reported an overnight outage",
                    "recorded a battery replacement",
                    "noted the monthly rainfall",
                ]
            )
            sentences.append(
                f"Station {randomizer.randrange(10000, 99999)} {task} in sector {randomizer.randrange(10, 99)}. "
                f"Verification code {randomizer.getrandbits(32):08x}.\n"
            )
        corpus.extend(codec.tokenize_segment("".join(sentences)))
    corpus = corpus[:size]
    for where, name, code in zip((5, 50, 95), STATIONS, expected(trial), strict=True):
        record = codec.tokenize_segment(
            f"\nStation {name} completed a maintenance check. Verification code {code}.\n"
        )
        offset = length * where // 100 - len(prefix)
        if not 0 <= offset <= size - len(record):
            raise ValueError("Recall input cannot hold all markers")
        corpus[offset : offset + len(record)] = record
    return prefix + corpus + suffix
