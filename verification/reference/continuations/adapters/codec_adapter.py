"""Adapter bridging models.qwen4_35b_a3b.codec.Qwen4Codec to SuiteCodecPort."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from models.qwen4_35b_a3b.assets import group_assets


class Qwen4SuiteCodecAdapter:
    """Wraps the verified Qwen4Codec created by Application.codec()."""

    def __init__(self, codec: Any) -> None:
        self._codec = codec
        encoder_assets = group_assets("encoder")
        encoder_map = {asset.name: asset.sha256 for asset in encoder_assets}
        self._encoder_sha256 = hashlib.sha256(
            json.dumps(encoder_map, sort_keys=True).encode("utf-8")
        ).hexdigest()
        self._vocab_sha256 = next(
            asset.sha256 for asset in encoder_assets if asset.name == "tiktoken.model"
        )
        self._template_encoder_sha256 = next(
            asset.sha256 for asset in encoder_assets if asset.name == "encoding_qwen4.py"
        )

    @property
    def vocab_size(self) -> int:
        return int(self._codec.bpe.n_vocab)

    @property
    def vocab_sha256(self) -> str:
        return self._vocab_sha256

    @property
    def encoder_sha256(self) -> str:
        return self._encoder_sha256

    @property
    def template_encoder_sha256(self) -> str:
        return self._template_encoder_sha256

    def special_token_id(self, name: str) -> int:
        return int(self._codec.special[name])

    def render_prompt(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        effort: str = "off",
    ) -> list[int]:
        return list(self._codec.render(messages, tools=tools, effort=effort))

    def render_tokens_and_labels(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        effort: str = "off",
    ) -> tuple[list[int], list[int], int]:
        ids, labels = self._codec._chat.render_tokens_and_labels(
            messages,
            tools=tools,
            reasoning_effort=effort,
            add_generation_prompt=False,
        )
        return list(ids), list(labels), int(self._codec._official.IGNORE_INDEX)

    def parse_assistant(self, body_ids: list[int]) -> dict[str, Any]:
        return dict(self._codec.parse(body_ids))

    def decode(self, ids: int | list[int]) -> str:
        return str(self._codec.decode(ids))
