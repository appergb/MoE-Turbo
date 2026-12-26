"""Artifact loading, validation and exact digesting for the MoE-Turbo state probe.

A capture directory contains the deterministic files written by the opt-in
engine probe (``MOE_TURBO_STATE_PROBE_DIR``):

* ``meta.json`` (or ``meta.<emission>.json``): the probe manifest;
* ``state.bin``: bytes from the engine's existing ``save_state()`` path;
* ``rows.bin``: bytes from the engine's existing ``save_rows()`` path;
* ``events.jsonl`` (only in events mode): routing and QSA selection journal.

Only declared, bounded regions are digested.  For the default FP32 checkpoint
state the manifest must exactly tile both the state float area and the extra
byte area with no gaps or overlaps, so uninitialized padding or pointer fields
can never silently enter a comparison.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROBE_FORMAT = "moe-turbo-state-probe"
PROBE_VERSION = 1
STATE_SECTION_KINDS = frozenset({"ple_hist", "conv", "gdn_recurrent", "draft_hidden"})
EXTRA_SECTION_KINDS = frozenset({"ple_prev_tokens", "qsa_index_tail"})
EVENT_TYPES = frozenset({"router", "qsa"})
WEIGHT_BITS_RE = re.compile(r"^[0-9a-f]{8}$")


class CaptureError(ValueError):
    """Artifact cannot be read or fails manifest validation."""


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON constant {value!r}")


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def strict_json_loads(text: str) -> Any:
    try:
        return json.loads(
            text,
            parse_constant=_reject_constant,
            object_pairs_hook=_unique_pairs,
        )
    except (TypeError, ValueError) as exc:
        raise CaptureError(f"invalid JSON: {exc}") from exc


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _int_field(obj: Mapping[str, Any], key: str, *, minimum: int = 0) -> int:
    if key not in obj:
        raise CaptureError(f"meta missing field {key!r}")
    value = obj[key]
    if not _is_int(value) or value < minimum:
        raise CaptureError(f"meta field {key!r} must be an integer >= {minimum}")
    return value


def _bool_field(obj: Mapping[str, Any], key: str) -> bool:
    if key not in obj:
        raise CaptureError(f"meta missing field {key!r}")
    value = obj[key]
    if not isinstance(value, bool):
        raise CaptureError(f"meta field {key!r} must be a JSON boolean")
    return value


def _str_field(obj: Mapping[str, Any], key: str) -> str:
    if key not in obj:
        raise CaptureError(f"meta missing field {key!r}")
    value = obj[key]
    if not isinstance(value, str):
        raise CaptureError(f"meta field {key!r} must be a string")
    return value


@dataclass(frozen=True)
class Section:
    kind: str
    offset: int
    length: int
    layer: int | None
    pass_: int | None

    @property
    def key(self) -> str:
        assert self.layer is not None and self.pass_ is not None
        return f"L{self.layer}P{self.pass_}"


@dataclass(frozen=True)
class Event:
    type: str
    layer: int
    position: int
    ids: tuple[int, ...] = ()
    weight_bits: tuple[str, ...] = ()
    blocks: tuple[int, ...] = ()
    count: int = 0

    def key(self) -> tuple[int, int, str]:
        return (self.position, self.layer, self.type)

    def canonical_text(self) -> str:
        return json.dumps(self.canonical(), sort_keys=True, separators=(",", ":"))

    def canonical(self) -> dict[str, Any]:
        if self.type == "router":
            return {
                "layer": self.layer,
                "position": self.position,
                "ids": list(self.ids),
                "weight_bits": list(self.weight_bits),
            }
        return {
            "layer": self.layer,
            "position": self.position,
            "count": self.count,
            "blocks": list(self.blocks),
        }


@dataclass
class Capture:
    directory: Path
    emission: int
    meta_path: Path
    state_path: Path
    rows_path: Path
    events_path: Path | None
    meta: dict[str, Any]
    layout: dict[str, Any]
    position: int
    state_bytes: int
    rows_bytes: int
    row_bytes: int
    row_piece_rows: int
    kv_format: int
    row_format_tag: str
    checkpoint_dtype: str
    checkpoint_packed: bool
    events_enabled: bool
    event_count: int
    event_overflow: bool
    sections: tuple[Section, ...]
    extra_sections: tuple[Section, ...]
    events: tuple[Event, ...]
    problems: tuple[str, ...] = field(default_factory=tuple)

    @property
    def state_n_floats(self) -> int | None:
        value = self.layout.get("state_n_floats")
        return value if _is_int(value) else None

    @property
    def storage_compatible_labels(self) -> dict[str, Any]:
        return {
            "checkpoint_dtype": self.checkpoint_dtype,
            "checkpoint_packed": self.checkpoint_packed,
            "gdn_state_bf16": bool(self.layout.get("gdn_state_bf16", False)),
            "row_bytes": self.row_bytes,
            "row_piece_rows": self.row_piece_rows,
            "kv_format": self.kv_format,
            "row_format_tag": self.row_format_tag,
        }


def _event_record(line: str, line_no: int) -> Event:
    obj = strict_json_loads(line)
    if not isinstance(obj, dict):
        raise CaptureError(f"events line {line_no} is not an object")
    kind = obj.get("type")
    if kind not in EVENT_TYPES:
        raise CaptureError(f"events line {line_no} has unknown type {kind!r}")
    allowed = (
        {"type", "layer", "position", "ids", "weight_bits"}
        if kind == "router"
        else {"type", "layer", "position", "count", "blocks"}
    )
    if set(obj) != allowed:
        raise CaptureError(f"events line {line_no} has unexpected fields {sorted(set(obj) ^ allowed)}")
    layer = obj["layer"]
    position = obj["position"]
    if not _is_int(layer) or layer < 0 or not _is_int(position) or position < 0:
        raise CaptureError(f"events line {line_no} has invalid layer/position")
    if kind == "router":
        ids = obj["ids"]
        bits = obj["weight_bits"]
        if not isinstance(ids, list) or not ids or len(ids) > 4096:
            raise CaptureError(f"events line {line_no} has invalid ids")
        if not all(_is_int(v) and -(1 << 31) <= v < (1 << 31) for v in ids):
            raise CaptureError(f"events line {line_no} has non-int32 expert id")
        if not isinstance(bits, list) or len(bits) != len(ids):
            raise CaptureError(f"events line {line_no} weight_bits length differs from ids")
        if not all(isinstance(v, str) and WEIGHT_BITS_RE.fullmatch(v) for v in bits):
            raise CaptureError(f"events line {line_no} has invalid float32 weight bits")
        return Event("router", layer, position, ids=tuple(ids), weight_bits=tuple(bits))
    count = obj["count"]
    blocks = obj["blocks"]
    if not _is_int(count) or count < 0 or count > 65536:
        raise CaptureError(f"events line {line_no} has invalid count")
    if not isinstance(blocks, list) or len(blocks) != count:
        raise CaptureError(f"events line {line_no} blocks length differs from count")
    if not all(_is_int(v) and -(1 << 31) <= v < (1 << 31) for v in blocks):
        raise CaptureError(f"events line {line_no} has non-int32 block id")
    return Event("qsa", layer, position, blocks=tuple(blocks), count=count)


def _parse_events(path: Path, expected_count: int) -> tuple[Event, ...]:
    try:
        raw = path.read_text("utf-8")
    except OSError as exc:
        raise CaptureError(f"cannot read {path}: {exc}") from exc
    events: list[Event] = []
    for line_no, line in enumerate(raw.splitlines(), 1):
        if not line:
            raise CaptureError(f"events line {line_no} is empty")
        events.append(_event_record(line, line_no))
    if len(events) != expected_count:
        raise CaptureError(
            f"events line count {len(events)} differs from meta event_count {expected_count}"
        )
    events.sort(key=lambda event: (event.key(), event.canonical_text()))
    return tuple(events)


def _parse_sections(
    raw_sections: Any,
    *,
    byte_length: int,
    allowed: frozenset[str],
    base_offset_key: str,
    extra: bool,
) -> tuple[Section, ...]:
    if not isinstance(raw_sections, list):
        raise CaptureError("layout sections must be a list")
    sections: list[Section] = []
    for index, item in enumerate(raw_sections):
        if not isinstance(item, dict):
            raise CaptureError(f"layout section {index} is not an object")
        kind = item.get("kind")
        if kind not in allowed:
            raise CaptureError(f"layout section {index} has unknown kind {kind!r}")
        offset_key = "offset_bytes" if extra else "offset_floats"
        length_key = "bytes" if extra else "floats"
        offset = item.get(offset_key)
        length = item.get(length_key)
        if not _is_int(offset) or offset < 0 or not _is_int(length) or length < 0:
            raise CaptureError(f"layout section {index} has invalid bounds")
        offset_bytes = offset if extra else offset * 4
        length_bytes = length if extra else length * 4
        if offset_bytes + length_bytes > byte_length:
            raise CaptureError(f"layout section {index} ({kind}) exceeds its area")
        layer: int | None = None
        pass_: int | None = None
        if kind in ("conv", "gdn_recurrent", "qsa_index_tail", "ple_hist"):
            layer = item.get("layer")
            pass_ = item.get("pass")
            if not _is_int(layer) or layer < 0 or not _is_int(pass_) or pass_ < 0:
                raise CaptureError(f"layout section {index} ({kind}) needs valid layer/pass")
        else:
            allowed_keys = {"kind", "offset_floats", "floats"} if not extra else {"kind", "offset_bytes", "bytes"}
            if set(item) - allowed_keys:
                raise CaptureError(f"layout section {index} ({kind}) has unexpected fields")
        sections.append(Section(kind, offset_bytes, length_bytes, layer, pass_))
    sections.sort(key=lambda section: (section.offset, section.length))
    cursor = 0
    seen_keys: set[tuple[str, int | None, int | None]] = set()
    for section in sections:
        if section.offset != cursor:
            raise CaptureError(
                f"layout {('extra ' if extra else '')}sections leave a gap or overlap at byte {cursor}"
            )
        cursor += section.length
        key = (section.kind, section.layer, section.pass_)
        if key in seen_keys:
            raise CaptureError(f"duplicate layout section {key}")
        seen_keys.add(key)
    if cursor != byte_length:
        raise CaptureError(
            f"layout {('extra ' if extra else '')}sections cover {cursor} of {byte_length} bytes"
        )
    return tuple(sections)


def _validate_layout(
    layout: dict[str, Any], state_bytes: int
) -> tuple[tuple[Section, ...], tuple[Section, ...], bool]:
    if layout.get("arch") != "qwen4":
        raise CaptureError(f"unsupported probe layout arch {layout.get('arch')!r}")
    state_n = layout.get("state_n_floats")
    extra_bytes = layout.get("extra_bytes")
    rec_n = layout.get("rec_n_floats")
    draft_h = layout.get("draft_h_floats")
    if not all(_is_int(v) and v >= 0 for v in (state_n, extra_bytes, rec_n, draft_h)):
        raise CaptureError("layout size fields must be non-negative integers")
    if rec_n + draft_h != state_n:
        raise CaptureError("layout rec_n_floats + draft_h_floats != state_n_floats")
    if _is_int(draft_h) and draft_h > 0:
        pass
    # Extra sections only make sense when the checkpoint is not packed, because
    # packed state layouts put extra bytes after a variable-width state block.
    if not isinstance(layout.get("gdn_state_bf16"), bool):
        raise CaptureError("layout gdn_state_bf16 must be a boolean")
    if "compact_idx_save" in layout and not isinstance(layout.get("compact_idx_save"), bool):
        raise CaptureError("layout compact_idx_save must be a boolean")
    sections = _parse_sections(
        layout.get("sections"),
        byte_length=state_n * 4,
        allowed=STATE_SECTION_KINDS,
        base_offset_key="offset_floats",
        extra=False,
    )
    extra_sections = _parse_sections(
        layout.get("extra_sections"),
        byte_length=extra_bytes,
        allowed=EXTRA_SECTION_KINDS,
        base_offset_key="offset_bytes",
        extra=True,
    )
    return (
        sections,
        tuple(
            Section(s.kind, (state_n * 4) + s.offset, s.length, s.layer, s.pass_)
            for s in extra_sections
        ),
        True,
    )


def _paths_for(directory_or_meta: Path, emission: int) -> tuple[Path, Path, Path, Path, Path]:
    if directory_or_meta.is_file():
        meta_path = directory_or_meta
        directory = meta_path.parent
    else:
        directory = directory_or_meta
        meta_path = directory / ("meta.json" if emission == 1 else f"meta.{emission}.json")
    suffix = "" if emission == 1 else f".{emission}"
    events_path = directory / f"events{suffix}.jsonl"
    return (
        directory,
        meta_path,
        directory / f"state{suffix}.bin",
        directory / f"rows{suffix}.bin",
        events_path,
    )


def load_capture(directory_or_meta: str | Path, *, emission: int = 1) -> Capture:
    directory_or_meta = Path(directory_or_meta)
    directory, meta_path, state_path, rows_path, events_path = _paths_for(directory_or_meta, emission)
    if emission < 1:
        raise CaptureError("emission must be >= 1")
    try:
        meta_text = meta_path.read_text("utf-8")
    except OSError as exc:
        raise CaptureError(f"cannot read {meta_path}: {exc}") from exc
    meta = strict_json_loads(meta_text)
    if not isinstance(meta, dict):
        raise CaptureError("meta.json is not a JSON object")
    if meta.get("format") != PROBE_FORMAT or meta.get("version") != PROBE_VERSION:
        raise CaptureError("meta.json is not a version 1 moe-turbo-state-probe manifest")
    _int_field(meta, "emission", minimum=1)
    position = _int_field(meta, "position", minimum=0)
    state_bytes = _int_field(meta, "state_bytes", minimum=0)
    rows_bytes = _int_field(meta, "rows_bytes", minimum=0)
    row_bytes = _int_field(meta, "row_bytes", minimum=0)
    row_piece_rows = _int_field(meta, "row_piece_rows", minimum=1)
    kv_format = _int_field(meta, "kv_format", minimum=-1000)
    row_format_tag = _str_field(meta, "row_format_tag")
    checkpoint_dtype = _str_field(meta, "checkpoint_dtype")
    if checkpoint_dtype not in ("f32", "bf16", "q8_0"):
        raise CaptureError(f"unknown checkpoint_dtype {checkpoint_dtype!r}")
    checkpoint_packed = _bool_field(meta, "checkpoint_packed")
    if checkpoint_packed != (checkpoint_dtype != "f32"):
        raise CaptureError("checkpoint_packed disagrees with checkpoint_dtype")
    events_enabled = _bool_field(meta, "events_enabled")
    event_count = _int_field(meta, "event_count", minimum=0)
    event_overflow = _bool_field(meta, "event_overflow")
    if not events_enabled and event_count:
        raise CaptureError("event_count is non-zero while events_enabled is false")
    if rows_bytes != position * row_bytes:
        raise CaptureError("rows_bytes != position * row_bytes")
    layout = meta.get("layout")
    if not isinstance(layout, dict):
        raise CaptureError("meta.layout must be an object")
    if not state_path.is_file():
        raise CaptureError(f"missing state file {state_path}")
    if not rows_path.is_file():
        raise CaptureError(f"missing rows file {rows_path}")
    state_size = state_path.stat().st_size
    rows_size = rows_path.stat().st_size
    if state_size != state_bytes:
        raise CaptureError(f"state file is {state_size} bytes, manifest says {state_bytes}")
    if rows_size != rows_bytes:
        raise CaptureError(f"rows file is {rows_size} bytes, manifest says {rows_bytes}")
    problems: list[str] = []
    sections: tuple[Section, ...] = ()
    extra_sections: tuple[Section, ...] = ()
    if checkpoint_dtype == "f32":
        sections, extra_sections, _ = _validate_layout(layout, state_bytes)
    else:
        # Non-FP32 storage is not a valid strict GDN-FP32 probe; keep the capture
        # loadable for inspection but do not expose declared slice offsets.
        problems.append("checkpoint state is packed (requires --checkpoint-dtype f32)")
    if event_overflow:
        problems.append("probe event journal overflowed (increase MOE_TURBO_STATE_PROBE_MAX_EVENTS)")
    events: tuple[Event, ...] = ()
    if events_enabled:
        if not events_path.is_file():
            raise CaptureError(f"missing events file {events_path}")
        events = _parse_events(events_path, event_count)
    else:
        events_path = None
    if events_enabled and layout.get("gdn_state_bf16") is True:
        problems.append("GDN recurrent state was stored in BF16 (requires FP32 state)")
    return Capture(
        directory=directory,
        emission=meta["emission"],
        meta_path=meta_path,
        state_path=state_path,
        rows_path=rows_path,
        events_path=events_path,
        meta=meta,
        layout=layout,
        position=position,
        state_bytes=state_bytes,
        rows_bytes=rows_bytes,
        row_bytes=row_bytes,
        row_piece_rows=row_piece_rows,
        kv_format=kv_format,
        row_format_tag=row_format_tag,
        checkpoint_dtype=checkpoint_dtype,
        checkpoint_packed=checkpoint_packed,
        events_enabled=events_enabled,
        event_count=event_count,
        event_overflow=event_overflow,
        sections=sections,
        extra_sections=extra_sections,
        events=events,
        problems=tuple(problems),
    )


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while data := handle.read(chunk):
            digest.update(data)
    return digest.hexdigest()


def _hash_slices(path: Path, slices: list[tuple[Section, str]]) -> dict[str, tuple[str, int]]:
    out: dict[str, tuple[str, int]] = {}
    with path.open("rb") as handle:
        for section, label in slices:
            digest = hashlib.sha256()
            handle.seek(section.offset)
            remaining = section.length
            while remaining:
                data = handle.read(min(1 << 20, remaining))
                if not data:
                    raise CaptureError(f"short read in {path} at {label}")
                digest.update(data)
                remaining -= len(data)
            out[label] = (digest.hexdigest(), section.length)
    return out


def _aggregate(items: Mapping[str, Mapping[str, Any]], *, dtype: str) -> str:
    digest = hashlib.sha256()
    digest.update(f"dtype={dtype}\n".encode("ascii"))
    for key in sorted(items):
        entry = items[key]
        digest.update(f"{key}:{entry['sha256']}:{entry.get('floats', entry.get('bytes'))}\n".encode("ascii"))
    return digest.hexdigest()


def capture_categories(capture: Capture) -> dict[str, Any]:
    """Return the canonical state categories for ``capture``.

    Raises CaptureError when slicing is unavailable (packed checkpoint).
    """
    categories: dict[str, Any] = {}
    state_sha = sha256_file(capture.state_path)
    rows_sha = sha256_file(capture.rows_path)
    categories["state_raw"] = {"sha256": state_sha, "state_bytes": capture.state_bytes}
    categories["kv"] = {
        "sha256": rows_sha,
        "rows_bytes": capture.rows_bytes,
        "row_bytes": capture.row_bytes,
        "row_piece_rows": capture.row_piece_rows,
        "position": capture.position,
        "kv_format": capture.kv_format,
        "row_format_tag": capture.row_format_tag,
    }
    if capture.checkpoint_dtype == "f32":
        state_sections = list(capture.sections)
        gdn = [s for s in state_sections if s.kind == "gdn_recurrent"]
        conv = [s for s in state_sections if s.kind == "conv"]
        ple_hist = [s for s in state_sections if s.kind == "ple_hist"]
        draft = [s for s in state_sections if s.kind == "draft_hidden"]
        ple_prev = [s for s in capture.extra_sections if s.kind == "ple_prev_tokens"]
        qsa_idx = [s for s in capture.extra_sections if s.kind == "qsa_index_tail"]

        def group_sections(sections: list[Section], label: str, dtype: str) -> dict[str, Any] | None:
            if not sections:
                return None
            hashed = _hash_slices(capture.state_path, [(section, section.key) for section in sections])
            unit_name = "floats" if dtype == "f32" else "bytes"
            layers = {
                key: {"sha256": h, unit_name: (length // 4 if dtype == "f32" else length)}
                for key, (h, length) in sorted(hashed.items())
            }
            units = sum(item[unit_name] for item in layers.values())
            return {
                "dtype": dtype,
                "sha256": _aggregate(layers, dtype=dtype),
                unit_name: units,
                "layers": layers,
            }

        for name, sections in (("gdn", gdn), ("conv", conv)):
            value = group_sections(sections, name, "f32")
            if value is not None:
                categories[name] = value
        if ple_hist or ple_prev:
            ple_value: dict[str, Any] = {}
            hist_value = group_sections(ple_hist, "ple_hist", "f32")
            if hist_value is not None:
                ple_value["hist"] = hist_value
            if ple_prev:
                prev_hashed = _hash_slices(capture.state_path, [(s, "all") for s in ple_prev])
                h, length = next(iter(prev_hashed.values()))
                ple_value["prev_tokens"] = {"sha256": h, "bytes": length}
            if ple_value:
                categories["ple"] = ple_value
        if draft:
            draft_value = group_sections(draft, "draft_hidden", "f32")
            if draft_value is not None:
                categories["draft_hidden"] = draft_value
        qsa_value = group_sections(qsa_idx, "qsa_index_tail", "raw")
        if qsa_value is not None:
            categories["qsa_index_tail"] = qsa_value
    if capture.events_enabled:
        router = [
            event.canonical() for event in capture.events if event.type == "router"
        ]
        qsa_events = [event.canonical() for event in capture.events if event.type == "qsa"]
        # An enabled-but-empty journal is not a verified routing/QSA sequence:
        # leave the category absent so --require treats it as missing rather
        # than silently passing empty lists.
        if router:
            categories["router"] = router
        if qsa_events:
            categories["qsa"] = qsa_events
    return categories


def category_names(capture: Capture) -> tuple[str, ...]:
    """Names that ``capture_categories`` will provide without reading files."""
    names: list[str] = ["state_raw", "kv"]
    if capture.checkpoint_dtype == "f32":
        kinds = {s.kind for s in capture.sections}
        extra_kinds = {s.kind for s in capture.extra_sections}
        if "gdn_recurrent" in kinds:
            names.append("gdn")
        if "conv" in kinds:
            names.append("conv")
        if "ple_hist" in kinds or "ple_prev_tokens" in extra_kinds:
            names.append("ple")
        if "draft_hidden" in kinds:
            names.append("draft_hidden")
        if "qsa_index_tail" in extra_kinds:
            names.append("qsa_index_tail")
    if capture.events_enabled:
        if any(event.type == "router" for event in capture.events):
            names.append("router")
        if any(event.type == "qsa" for event in capture.events):
            names.append("qsa")
    return tuple(names)


def capture_summary(capture: Capture) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "path": str(capture.directory),
        "meta": str(capture.meta_path),
        "emission": capture.emission,
        "position": capture.position,
        "state_bytes": capture.state_bytes,
        "rows_bytes": capture.rows_bytes,
        "row_bytes": capture.row_bytes,
        "row_piece_rows": capture.row_piece_rows,
        "kv_format": capture.kv_format,
        "row_format_tag": capture.row_format_tag,
        "checkpoint_dtype": capture.checkpoint_dtype,
        "checkpoint_packed": capture.checkpoint_packed,
        "gdn_state_bf16": bool(capture.layout.get("gdn_state_bf16", False)),
        "events_enabled": capture.events_enabled,
        "event_count": capture.event_count,
        "events": {
            "router": sum(1 for e in capture.events if e.type == "router"),
            "qsa": sum(1 for e in capture.events if e.type == "qsa"),
        },
        "problems": list(capture.problems),
    }
    if capture.checkpoint_dtype == "f32":
        summary["state_sections"] = [
            {
                "kind": s.kind,
                "layer": s.layer,
                "pass": s.pass_,
                "offset_floats": s.offset // 4,
                "floats": s.length // 4,
            }
            for s in capture.sections
        ]
        extra_base = (capture.state_n_floats or 0) * 4
        summary["extra_sections"] = [
            {
                "kind": s.kind,
                "layer": s.layer,
                "pass": s.pass_,
                "offset_bytes": s.offset - extra_base,
                "bytes": s.length,
            }
            for s in capture.extra_sections
        ]
    return summary
