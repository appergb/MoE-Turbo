"""Synthetic capture and session fixtures shared by the state-probe tests."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

from verification.state_probe.session import (
    MAGIC,
    SessionHasher,
)

DEFAULT_LAYOUT: dict[str, Any] = {
    "arch": "qwen4",
    "n_layer": 2,
    "n_embd": 32,
    "n_vocab": 100,
    "state_n_floats": 28,
    "rec_n_floats": 28,
    "draft_h_floats": 0,
    "extra_bytes": 20,
    "n_gdn_slots": 1,
    "idx_dim": 4,
    "conv_dim": 2,
    "v_heads": 2,
    "s_dim": 2,
    "gdn_state_bf16": False,
    "compact_idx_save": False,
    "sections": [
        {"kind": "ple_hist", "layer": 1, "pass": 0, "offset_floats": 0, "floats": 8},
        {"kind": "conv", "layer": 0, "pass": 0, "offset_floats": 8, "floats": 4},
        {"kind": "gdn_recurrent", "layer": 0, "pass": 0, "offset_floats": 12, "floats": 16},
    ],
    "extra_sections": [
        {"kind": "ple_prev_tokens", "offset_bytes": 0, "bytes": 8},
        {"kind": "qsa_index_tail", "layer": 1, "pass": 0, "offset_bytes": 8, "bytes": 12},
    ],
}


def f32_hex(value: float) -> str:
    return f"{struct.unpack('<I', struct.pack('<f', value))[0]:08x}"


def default_events(*, position: int = 5) -> list[dict[str, Any]]:
    weights = [0.5, 0.25, 0.125]
    bits = [f32_hex(v) for v in weights]
    events: list[dict[str, Any]] = []
    for pos in range(max(0, position - 2), position):
        for layer in (0, 1):
            events.append(
                {
                    "type": "router",
                    "layer": layer,
                    "position": pos,
                    "ids": [3 + layer, 17, 200],
                    "weight_bits": bits,
                }
            )
            if layer == 1:
                events.append(
                    {
                        "type": "qsa",
                        "layer": layer,
                        "position": pos,
                        "count": 3,
                        "blocks": [0, 2, 5],
                    }
                )
    return events


def event_line(event: dict[str, Any]) -> str:
    if event["type"] == "router":
        bits = ",".join(f'"{b}"' for b in event["weight_bits"])
        ids = ",".join(str(v) for v in event["ids"])
        return (
            f'{{"type":"router","layer":{event["layer"]},"position":{event["position"]},'
            f'"ids":[{ids}],"weight_bits":[{bits}]}}'
        )
    blocks = ",".join(str(v) for v in event["blocks"])
    return (
        f'{{"type":"qsa","layer":{event["layer"]},"position":{event["position"]},'
        f'"count":{event["count"]},"blocks":[{blocks}]}}'
    )


def write_capture(
    directory: Path,
    *,
    position: int = 5,
    row_bytes: int = 8,
    row_piece_rows: int = 256,
    kv_format: int = 2,
    row_format_tag: str = "cidx1:q8_0",
    layout: dict[str, Any] | None = None,
    events: list[dict[str, Any]] | None = None,
    events_enabled: bool = True,
    state_floats: list[float] | None = None,
    extra_bytes: bytes | None = None,
    rows_bytes: bytes | None = None,
    meta_overrides: dict[str, Any] | None = None,
    write_meta: bool = True,
    write_state: bool = True,
    write_rows: bool = True,
    events_text: str | None = None,
    event_overflow: bool = False,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    layout = json.loads(json.dumps(DEFAULT_LAYOUT if layout is None else layout))
    state_n = int(layout["state_n_floats"])
    extra_n = int(layout["extra_bytes"])
    if state_floats is None:
        state_floats = [i * 0.25 for i in range(state_n)]
    if len(state_floats) != state_n:
        raise ValueError("state_floats length mismatch")
    if extra_bytes is None:
        extra_bytes = bytes((i * 7 + 3) & 0xFF for i in range(extra_n))
    if len(extra_bytes) != extra_n:
        raise ValueError("extra_bytes length mismatch")
    if rows_bytes is None:
        rows_bytes = bytes((i * 11 + 1) & 0xFF for i in range(position * row_bytes))
    if len(rows_bytes) != position * row_bytes:
        raise ValueError("rows_bytes length mismatch")
    if events is None:
        events = default_events(position=position) if events_enabled else []
    if events_text is None:
        events_text = "".join(event_line(e) + "\n" for e in events)
    meta: dict[str, Any] = {
        "format": "moe-turbo-state-probe",
        "version": 1,
        "emission": 1,
        "position": position,
        "state_bytes": len(state_floats) * 4 + len(extra_bytes),
        "rows_bytes": len(rows_bytes),
        "row_bytes": row_bytes,
        "row_piece_rows": row_piece_rows,
        "kv_format": kv_format,
        "row_format_tag": row_format_tag,
        "checkpoint_dtype": "f32",
        "checkpoint_packed": False,
        "events_enabled": events_enabled,
        "event_count": 0 if not events_enabled else (len(events_text.splitlines()) if events_text else 0),
        "event_overflow": event_overflow,
        "layout": layout,
    }
    if meta_overrides:
        meta.update(meta_overrides)
    if write_state:
        state = struct.pack(f"<{state_n}f", *state_floats) + extra_bytes
        (directory / "state.bin").write_bytes(state)
    if write_rows:
        (directory / "rows.bin").write_bytes(rows_bytes)
    if events_enabled and events_text is not None:
        (directory / "events.jsonl").write_text(events_text, encoding="utf-8")
    if write_meta:
        (directory / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return directory


def mutate_state(directory: Path, *, byte_offset: int, xor: int = 0x01) -> None:
    path = directory / "state.bin"
    data = bytearray(path.read_bytes())
    data[byte_offset] ^= xor
    path.write_bytes(bytes(data))


def mutate_rows(directory: Path, *, byte_offset: int, xor: int = 0x01) -> None:
    path = directory / "rows.bin"
    data = bytearray(path.read_bytes())
    data[byte_offset] ^= xor
    path.write_bytes(bytes(data))


def write_session_file(
    path: Path,
    *,
    binds: int = 0x1122334455667788,
    row_bytes: int = 8,
    state_bytes: int = 12,
    tokens: list[int] | None = None,
    prompt: int | None = None,
    marks: list[tuple[int, bytes]] | None = None,
    piece_rows: int = 256,
    rows: bytes | None = None,
    corrupt_hash: bool = False,
    corrupt_magic: bool = False,
) -> Path:
    tokens = [10, 11, 12, 13] if tokens is None else tokens
    prompt = len(tokens) - 1 if prompt is None else prompt
    if marks is None:
        marks = [
            (len(tokens) - 1, bytes(range(state_bytes))),
            (len(tokens), bytes((i * 3) & 0xFF for i in range(state_bytes))),
        ]
    if rows is None:
        rows = bytes((i * 5 + 2) & 0xFF for i in range(len(tokens) * row_bytes))
    if len(rows) != len(tokens) * row_bytes:
        raise ValueError("wrong rows length")
    body = bytearray()
    body += struct.pack("<6Q", row_bytes, state_bytes, len(tokens), prompt, len(marks), piece_rows)
    body += struct.pack(f"<{len(tokens)}i", *tokens)
    for pos, state in marks:
        if len(state) != state_bytes:
            raise ValueError("wrong state length")
        body += struct.pack("<q", pos)
        body += state
    body += rows
    prefix = bytearray()
    prefix += (b"BADMAGIC" if corrupt_magic else MAGIC)
    prefix += struct.pack("<Q", binds)
    hash_value = SessionHasher(0)
    hash_value.update(prefix)
    hash_value.update(body)
    digest = hash_value.digest() ^ (1 if corrupt_hash else 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(prefix) + bytes(body) + struct.pack("<Q", digest))
    return path
