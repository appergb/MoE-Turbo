"""Identify a byte in a serialized Qwen4-35B-A3B KV snapshot."""

from __future__ import annotations

from .capture import Capture

_ATTENTION = tuple(range(3, 40, 4))
_PLANES = {
    (0, 25600): (("key", 1024), ("value", 1024)),
    (1, 16000): (("key", 512), ("key_scale", 32), ("value", 512), ("value_scale", 32)),
}


def locate(capture: Capture, offset: int) -> dict[str, str | int]:
    """Return the first differing storage location, without assuming causal order."""
    layout = _PLANES.get((capture.kv_format, capture.row_bytes))
    layers = tuple(s.layer for s in capture.extra_sections if s.kind == "qsa_index_tail")
    if (
        not layout
        or layers != _ATTENTION
        or capture.row_format_tag
        or not 0 <= offset < capture.rows_bytes
    ):
        return {}
    piece, cursor = divmod(offset, capture.row_piece_rows * capture.row_bytes)
    start = piece * capture.row_piece_rows
    rows = min(capture.row_piece_rows, capture.position - start)
    if rows < 1:
        return {}
    for layer in _ATTENTION:
        for plane, width in layout:
            if cursor < rows * width:
                row, byte = divmod(cursor, width)
                return {"layer": layer, "position": start + row, "plane": plane, "byte_in_row": byte}
            cursor -= rows * width
    # Index pools follow all KV planes and can have a different packing.
    return {"plane": "index_pool"}
