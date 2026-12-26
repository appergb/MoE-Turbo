"""Strict comparison of two state-probe captures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .capture import (
    Capture,
    CaptureError,
    capture_categories,
    capture_summary,
)
from .differences import section_error
from .identity import compare_runs
from .row_location import locate

SCHEMA_VERSION = 1
CATEGORY_ORDER = (
    "gdn",
    "conv",
    "qsa_index_tail",
    "ple",
    "draft_hidden",
    "kv",
    "router",
    "qsa",
    "state_raw",
)
DEFAULT_REQUIRED = ("gdn", "conv", "kv")


def _section_map(capture: Capture, kind: str) -> dict[str, Any]:
    return {
        s.key: s
        for s in (*capture.sections, *capture.extra_sections)
        if s.kind == kind and s.layer is not None
    }


def _first_byte_diff(path_a: Path, off_a: int, path_b: Path, off_b: int, length: int) -> int | None:
    """Return the first differing offset relative to the compared slice, or None."""
    chunk = 1 << 20
    with path_a.open("rb") as fa, path_b.open("rb") as fb:
        fa.seek(off_a)
        fb.seek(off_b)
        pos = 0
        while pos < length:
            want = min(chunk, length - pos)
            da = fa.read(want)
            db = fb.read(want)
            if len(da) != want or len(db) != want:
                return pos
            if da != db:
                for i, (x, y) in enumerate(zip(da, db)):
                    if x != y:
                        return pos + i
                return pos
            pos += want
    return None


def _first_file_diff(path_a: Path, path_b: Path) -> int | None:
    if not path_a.is_file() or not path_b.is_file():
        return 0
    return _first_byte_diff(path_a, 0, path_b, 0, min(path_a.stat().st_size, path_b.stat().st_size))


def _preview(value: Any, limit: int = 160) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return text if len(text) <= limit else text[:limit] + "..."


def _structured_detail(
    capture_ref: Capture,
    capture_cand: Capture,
    category: str,
    value_ref: dict[str, Any],
    value_cand: dict[str, Any],
) -> dict[str, Any]:
    if category in ("gdn", "conv", "qsa_index_tail"):
        ref_layers = value_ref.get("layers", {})
        cand_layers = value_cand.get("layers", {})
        kind = {
            "gdn": "gdn_recurrent",
            "conv": "conv",
            "qsa_index_tail": "qsa_index_tail",
        }[category]
        sections_ref = _section_map(capture_ref, kind)
        sections_cand = _section_map(capture_cand, kind)
        sections = {**sections_cand, **sections_ref}
        for key in sorted(
            set(ref_layers) | set(cand_layers),
            key=lambda k: (sections[k].layer, sections[k].pass_),
        ):
            if key not in ref_layers or key not in cand_layers:
                return {
                    "kind": "missing_layer",
                    "layer_key": key,
                    "reference": ref_layers.get(key),
                    "candidate": cand_layers.get(key),
                }
            if ref_layers[key] != cand_layers[key]:
                detail: dict[str, Any] = {
                    "kind": "value",
                    "layer_key": key,
                    "reference": ref_layers[key],
                    "candidate": cand_layers[key],
                }
                if key in sections_ref and key in sections_cand:
                    sref = sections_ref[key]
                    scand = sections_cand[key]
                    offset = _first_byte_diff(
                        capture_ref.state_path,
                        sref.offset,
                        capture_cand.state_path,
                        scand.offset,
                        min(sref.length, scand.length),
                    )
                    detail["byte_offset"] = offset
                    detail["offset_unit"] = "bytes into the layer's serialized state slice"
                    if (
                        sref.length == scand.length
                        and sref.length > 0
                        and sref.length % 4 == 0
                        and capture_ref.checkpoint_dtype == capture_cand.checkpoint_dtype == "f32"
                    ):
                        detail["first_section_error"] = section_error(
                            capture_ref.state_path,
                            capture_cand.state_path,
                            sref.offset,
                            scand.offset,
                            sref.length,
                            dtype="f32",
                        )
                return detail
        return {
            "kind": "aggregate",
            "reference": _preview(value_ref.get("sha256")),
            "candidate": _preview(value_cand.get("sha256")),
        }
    if category == "ple":
        for sub in ("hist", "prev_tokens"):
            if value_ref.get(sub) != value_cand.get(sub):
                return {
                    "kind": "value",
                    "field": sub,
                    "reference": _preview(value_ref.get(sub)),
                    "candidate": _preview(value_cand.get(sub)),
                }
        return {
            "kind": "value",
            "reference": _preview(value_ref),
            "candidate": _preview(value_cand),
        }
    if category == "draft_hidden":
        return {
            "kind": "value",
            "reference": _preview(value_ref.get("sha256")),
            "candidate": _preview(value_cand.get("sha256")),
        }
    if category == "kv":
        offset = _first_file_diff(capture_ref.rows_path, capture_cand.rows_path)
        detail = {
            "kind": "value",
            "byte_offset": offset,
            "reference_sha256": value_ref.get("sha256"),
            "candidate_sha256": value_cand.get("sha256"),
        }
        piece_bytes = capture_ref.row_bytes * capture_ref.row_piece_rows
        if offset is not None and piece_bytes > 0:
            detail["row_piece_index"] = offset // piece_bytes
            detail["byte_in_piece"] = offset % piece_bytes
            location = locate(capture_ref, offset)
            if location and location == locate(capture_cand, offset):
                detail["storage_location"] = location
                if capture_ref.kv_format == capture_cand.kv_format == 0 and location["plane"] in (
                    "key",
                    "value",
                ):
                    start = offset - int(location["byte_in_row"])
                    detail["first_row_error"] = section_error(
                        capture_ref.rows_path,
                        capture_cand.rows_path,
                        start,
                        start,
                        1024,
                        dtype="f16",
                    )
        for field in ("row_bytes", "row_piece_rows", "position", "kv_format", "row_format_tag"):
            if value_ref.get(field) != value_cand.get(field):
                detail.setdefault("field_differences", {})[field] = {
                    "reference": value_ref.get(field),
                    "candidate": value_cand.get(field),
                }
        return detail
    if category == "state_raw":
        offset = _first_file_diff(capture_ref.state_path, capture_cand.state_path)
        return {
            "kind": "value",
            "byte_offset": offset,
            "reference_sha256": value_ref.get("sha256"),
            "candidate_sha256": value_cand.get("sha256"),
        }
    if category in ("router", "qsa"):
        for index in range(max(len(value_ref), len(value_cand))):
            ref_item = value_ref[index] if index < len(value_ref) else None
            cand_item = value_cand[index] if index < len(value_cand) else None
            if ref_item != cand_item:
                key = None
                if isinstance(ref_item, dict):
                    key = {"layer": ref_item.get("layer"), "position": ref_item.get("position")}
                elif isinstance(cand_item, dict):
                    key = {"layer": cand_item.get("layer"), "position": cand_item.get("position")}
                return {
                    "kind": "value",
                    "event_index": index,
                    "event_key": key,
                    "reference": _preview(ref_item),
                    "candidate": _preview(cand_item),
                }
        return {
            "kind": "aggregate",
            "reference": _preview(value_ref),
            "candidate": _preview(value_cand),
        }
    return {"kind": "value", "reference": _preview(value_ref), "candidate": _preview(value_cand)}


def compare_captures(
    reference: Capture,
    candidate: Capture,
    *,
    required: tuple[str, ...] = (),
    issue_limit: int = 20,
) -> dict[str, Any]:
    required_list: list[str] = []
    for name in (*DEFAULT_REQUIRED, *required):
        if name not in CATEGORY_ORDER:
            raise ValueError(
                f"unknown state category {name!r}; expected one of {', '.join(CATEGORY_ORDER)}"
            )
        if name not in required_list:
            required_list.append(name)
    required_set = set(required_list)
    issues: list[str] = []

    def issue(message: str) -> None:
        if len(issues) < issue_limit:
            issues.append(message)

    compatibility_mismatches: list[dict[str, Any]] = []
    workload = None
    try:
        workload, differences = compare_runs(reference.directory, candidate.directory)
        compatibility_mismatches.extend(differences)
    except (CaptureError, OSError, UnicodeError) as exc:
        issue(f"unverified token streams: {exc}")
    ref_labels = {**reference.storage_compatible_labels, "position": reference.position}
    cand_labels = {**candidate.storage_compatible_labels, "position": candidate.position}
    for key in sorted(set(ref_labels) | set(cand_labels)):
        if ref_labels.get(key) != cand_labels.get(key):
            compatibility_mismatches.append(
                {"field": key, "reference": ref_labels.get(key), "candidate": cand_labels.get(key)}
            )
    if reference.events_enabled != candidate.events_enabled:
        compatibility_mismatches.append(
            {
                "field": "events_enabled",
                "reference": reference.events_enabled,
                "candidate": candidate.events_enabled,
            }
        )
    if reference.state_n_floats != candidate.state_n_floats:
        compatibility_mismatches.append(
            {
                "field": "state_n_floats",
                "reference": reference.state_n_floats,
                "candidate": candidate.state_n_floats,
            }
        )
    if reference.meta.get("layout", {}).get("extra_bytes") != candidate.meta.get("layout", {}).get(
        "extra_bytes"
    ):
        compatibility_mismatches.append(
            {
                "field": "extra_bytes",
                "reference": reference.meta.get("layout", {}).get("extra_bytes"),
                "candidate": candidate.meta.get("layout", {}).get("extra_bytes"),
            }
        )

    for label, capture in (("reference", reference), ("candidate", candidate)):
        for problem in capture.problems:
            issue(f"{label}: {problem}")

    ref_categories: dict[str, Any] | None = None
    cand_categories: dict[str, Any] | None = None
    try:
        ref_categories = capture_categories(reference)
    except CaptureError as exc:
        issue(f"reference: {exc}")
    try:
        cand_categories = capture_categories(candidate)
    except CaptureError as exc:
        issue(f"candidate: {exc}")

    categories_report: list[dict[str, Any]] = []
    failures: list[str] = []
    first_mismatch: dict[str, Any] | None = None
    incomplete = False

    if compatibility_mismatches:
        failures.append("capture configuration or position differs; bytes are not comparable")
        first_mismatch = {"category": "compatibility", **compatibility_mismatches[0]}

    names = [
        name
        for name in CATEGORY_ORDER
        if name in required_set
        or (ref_categories is not None and name in ref_categories)
        or (cand_categories is not None and name in cand_categories)
    ]
    for name in names:
        entry: dict[str, Any] = {"name": name, "required": name in required_set}
        ref_has = ref_categories is not None and name in ref_categories
        cand_has = cand_categories is not None and name in cand_categories
        if not ref_has and not cand_has:
            entry["status"] = "missing"
            categories_report.append(entry)
            if name in required_set:
                incomplete = True
                issue(f"required category {name!r} is unavailable in both captures")
            else:
                failures.append(f"category {name!r} is unavailable")
            continue
        if not ref_has or not cand_has:
            entry["status"] = "missing"
            entry["missing_in"] = "reference" if not ref_has else "candidate"
            categories_report.append(entry)
            if name in required_set:
                incomplete = True
                issue(f"required category {name!r} missing from {entry['missing_in']}")
            else:
                failures.append(
                    f"category {name!r} present in only one capture ({entry['missing_in']} missing)"
                )
                if first_mismatch is None:
                    first_mismatch = {
                        "category": name,
                        "kind": "missing",
                        "missing_in": entry["missing_in"],
                    }
            continue
        assert ref_categories is not None and cand_categories is not None
        ref_value = ref_categories[name]
        cand_value = cand_categories[name]
        if name in ("gdn", "conv", "qsa_index_tail", "draft_hidden", "state_raw", "kv"):
            entry["reference_sha256"] = ref_value.get("sha256")
            entry["candidate_sha256"] = cand_value.get("sha256")
        if ref_value == cand_value:
            entry["status"] = "equal"
            categories_report.append(entry)
            continue
        entry["status"] = "different"
        detail = _structured_detail(reference, candidate, name, ref_value, cand_value)
        entry["first_mismatch"] = detail
        entry["failures"] = [f"{name} differs"]
        categories_report.append(entry)
        failures.append(f"category {name!r} differs")
        if first_mismatch is None:
            first_mismatch = {"category": name, **detail}

    if ref_categories is not None and cand_categories is not None:
        if not ref_categories and not cand_categories:
            incomplete = True
            issue("neither capture produced any comparable state category")
        if not required_list:
            incomplete = True

    if failures:
        verdict = "fail"
    elif incomplete or issues or reference.problems or candidate.problems:
        verdict = "incomplete"
    else:
        verdict = "pass"
    exit_code = {"pass": 0, "fail": 1, "incomplete": 2}[verdict]
    return {
        "schema_version": SCHEMA_VERSION,
        "command": "compare",
        "workload": workload,
        "verdict": verdict,
        "exit_code": exit_code,
        "reference": capture_summary(reference),
        "candidate": capture_summary(candidate),
        "compatibility": {
            "ok": not compatibility_mismatches,
            "mismatches": compatibility_mismatches,
        },
        "thresholds": {"exact_bytes": True, "exact_events": True, "required": required_list},
        "categories": categories_report,
        "first_mismatch": first_mismatch,
        "failures": failures,
        "issues": issues,
        "issue_total": len(issues),
    }


def validate_capture_report(capture: Capture) -> dict[str, Any]:
    """Return a JSON-safe validation/digest report for one capture."""
    issues = list(capture.problems)
    categories: dict[str, Any] = {}
    try:
        categories = capture_categories(capture)
    except CaptureError as exc:
        issues.append(str(exc))
    verdict = "pass" if not issues else "incomplete"
    return {
        "schema_version": SCHEMA_VERSION,
        "command": "inspect",
        "verdict": verdict,
        "exit_code": {"pass": 0, "incomplete": 2}[verdict],
        "capture": capture_summary(capture),
        "categories": categories,
        "issues": issues,
    }


def compare_directories(
    reference_dir: str | Path,
    candidate_dir: str | Path,
    *,
    emission: int = 1,
    required: tuple[str, ...] = (),
    issue_limit: int = 20,
) -> dict[str, Any]:
    from .capture import load_capture

    try:
        reference = load_capture(reference_dir, emission=emission)
        candidate = load_capture(candidate_dir, emission=emission)
    except CaptureError as exc:
        return {
            "schema_version": SCHEMA_VERSION,
            "command": "compare",
            "verdict": "incomplete",
            "exit_code": 2,
            "reference": {"path": str(reference_dir)},
            "candidate": {"path": str(candidate_dir)},
            "compatibility": {"ok": False, "mismatches": []},
            "thresholds": {"exact_bytes": True, "exact_events": True, "required": list(required)},
            "categories": [],
            "first_mismatch": None,
            "failures": [],
            "issues": [str(exc)],
            "issue_total": 1,
        }
    return compare_captures(reference, candidate, required=required, issue_limit=issue_limit)
