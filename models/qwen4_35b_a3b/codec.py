"""Adapter for Qwen's own segmented chat encoder and unmodified BPE vocabulary."""

from __future__ import annotations

import base64
import hashlib
import importlib.abc
import importlib.util
import json
import sys
import types
from functools import lru_cache
from pathlib import Path

import tiktoken

from serving.generation.ports import Encoded, Projection

from .assets import group_assets
from .decode import AssistantDecoder


class _EncoderLoader(importlib.abc.InspectLoader):
    def __init__(self, source: bytes):
        self._source = source

    def get_source(self, fullname: str) -> str:
        return self._source.decode("utf-8")


def _official_encoder(root: Path) -> types.ModuleType:
    entry = next(a for a in group_assets("encoder") if a.name == "encoding_qwen4.py")
    source = entry.path(root).read_bytes()
    if hashlib.sha256(source).hexdigest() != entry.sha256:
        raise ValueError("Unverified Qwen4 encoder")
    name = "_moe_turbo_qwen4_" + entry.sha256
    if name not in sys.modules:
        loader = _EncoderLoader(source)
        spec = importlib.util.spec_from_loader(name, loader, is_package=False)
        if spec is None:
            raise ImportError("Could not construct the Qwen4 encoder")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            loader.exec_module(module)
        except BaseException:
            del sys.modules[name]
            raise
    return sys.modules[name]


def _local_ranks(path: Path, expected_hash: str) -> dict[bytes, int]:
    """Decode the verified local vocabulary without invoking a download cache."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"SHA-256 mismatch: {path}")
    ranks = {}
    for row in data.splitlines():
        if row:
            token, rank = row.split()
            ranks[base64.b64decode(token, validate=True)] = int(rank)
    return ranks


class Qwen4Codec:
    def __init__(self, root: Path, decode_call=None):
        self._decode_call = decode_call
        for file in group_assets("encoder"):
            file.check(file.path(root))
        base = root / "encoder"
        config = json.loads((base / "tokenizer_config.json").read_text(encoding="utf-8"))
        text = json.loads((base / "config.json").read_text(encoding="utf-8"))["text_config"]
        self.limit = text["max_position_embeddings"]
        bpe = next(a for a in group_assets("encoder") if a.name == "tiktoken.model")
        ranks = _local_ranks(bpe.path(root), bpe.sha256)
        known = {int(k): v["content"] for k, v in config["added_tokens_decoder"].items()}
        self.special = {
            known.get(i, f"<|reserved_token_{i}|>"): i
            for i in range(len(ranks), text["vocab_size"])
        }
        self.bpe = tiktoken.Encoding(
            name="qwen4",
            pat_str=config["pretokenize_regex"],
            mergeable_ranks=ranks,
            special_tokens=self.special,
            explicit_n_vocab=text["vocab_size"],
        )
        self._official = _official_encoder(root)
        self._chat = self._official.Qwen4ChatEncoder(self)

        self._control = lru_cache(maxsize=256)(self._encode_control)

    def _encode_control(self, text: str) -> tuple[int, ...]:
        return tuple(self.bpe.encode(text, allowed_special="all"))

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if allow_special:
            return list(self._control(text))
        return self.bpe.encode_ordinary(text)

    def decode(self, ids: int | list[int]) -> str:
        return self.bpe.decode([ids] if isinstance(ids, int) else ids)

    def render(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        effort: str = "high",
        preserve_thinking: bool = True,
    ) -> list[int]:
        return self._chat.render_tokens(
            messages,
            tools,
            reasoning_effort=effort,
            preserve_thinking=preserve_thinking,
            add_generation_prompt=True,
        )

    def parse(self, body_ids: list[int]) -> dict:
        return self._official.parse_assistant_response_ids(body_ids, self)

    def decoder(self, thinking: bool, tools: list[dict]) -> AssistantDecoder:
        return AssistantDecoder(self, thinking, tools, self._decode_call)

    def encode_chat(
        self, projection: Projection, tools: list[dict], effort: str, preserve: bool
    ) -> Encoded:
        segments = self._chat.encode(
            projection.messages,
            tools,
            reasoning_effort=effort,
            preserve_thinking=preserve,
            add_generation_prompt=True,
        )
        ids = []
        prefix = None
        pad = self.special["<|image_pad|>"]
        video = self.special["<|video_pad|>"]
        media_ids = set()
        counts = iter(projection.counts)
        for segment in segments:
            if prefix is None and not segment.tag.startswith(("sys/", "tools/")):
                prefix = len(ids)
            piece = self.tokenize_segment(segment.text, allow_special=segment.allow_special)
            if segment.tag.endswith(("/image", "/video")):
                placeholder = video if segment.tag.endswith("/video") else pad
                media_ids.add(placeholder)
                count = next(counts, 0)
                if count <= 0 or piece.count(placeholder) != 1:
                    raise ValueError("Missing vision projection")
                if len(ids) + count > self.limit:
                    raise ValueError("Vision projection exceeds the native window")
                pos = piece.index(placeholder)
                piece[pos : pos + 1] = [placeholder] * count
            ids.extend(piece)
        if next(counts, None) is not None:
            raise ValueError("Unexpected vision projection")
        marker = video if media_ids == {video} else (pad if media_ids else None)
        return Encoded(ids, prefix or 0, marker)
