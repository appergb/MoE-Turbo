"""Per-node layer digest, routing, and pick validation for divergence comparison."""

from __future__ import annotations

import math
from typing import Any

DEFAULT_EXPECTED_LAYERS = 40


def parse_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def parse_bool_flag(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    return None


def parse_nonempty_str(value: Any) -> str | None:
    if isinstance(value, str):
        text = value.strip()
        if text:
            return text.lower()
    return None


def _parse_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        val = float(value)
        if not math.isnan(val):
            return val
    return None


def _norm_u32_hex(value: Any) -> str | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:08x}" if 0 <= value <= 0xFFFFFFFF else None
    if isinstance(value, str):
        text = value.strip().lower().removeprefix("0x")
        if text and len(text) <= 8:
            try:
                return f"{int(text, 16):08x}"
            except ValueError:
                return None
    return None


def parse_top1_bits(rec: dict[str, Any]) -> tuple[str, str | None]:
    has_primary, has_alias = "top1_logit_bits" in rec, "top1_bits" in rec
    if has_primary and has_alias:
        p, a = _norm_u32_hex(rec["top1_logit_bits"]), _norm_u32_hex(rec["top1_bits"])
        return ("ok", p) if (p is not None and p == a) else ("malformed", None)
    if has_primary:
        p = _norm_u32_hex(rec["top1_logit_bits"])
        return ("ok", p) if p is not None else ("invalid", None)
    if has_alias:
        a = _norm_u32_hex(rec["top1_bits"])
        return ("ok", a) if a is not None else ("invalid", None)
    return ("missing", None)


def _parse_vec(vec: Any) -> tuple[int, str, int, float, float, float] | None:
    if not isinstance(vec, dict):
        return None
    n = parse_int(vec.get("n"))
    h = parse_nonempty_str(vec.get("h"))
    nf = parse_int(vec.get("nf", 0))
    l2 = _parse_float(vec.get("l2", 0.0))
    total = _parse_float(vec.get("sum", 0.0))
    mx = _parse_float(vec.get("max", 0.0))
    if (
        n is None
        or n <= 0
        or h is None
        or nf is None
        or nf < 0
        or l2 is None
        or total is None
        or mx is None
    ):
        return None
    return (n, h, nf, l2, total, mx)


def _parse_kvk(kvk: Any) -> tuple[int, str] | None:
    if not isinstance(kvk, dict):
        return None
    n, h = parse_int(kvk.get("n")), parse_nonempty_str(kvk.get("h"))
    return (n, h) if (n is not None and n > 0 and h is not None) else None


def _parse_qsa(qsa: Any) -> tuple[int, str, int] | None:
    if not isinstance(qsa, dict):
        return None
    n = parse_int(qsa.get("n"))
    h = parse_nonempty_str(qsa.get("h"))
    bad = parse_int(qsa.get("bad", 0))
    if n is None or n < 0 or h is None or bad is None or bad < 0:
        return None
    return (n, h, bad)


def _parse_route(route: Any) -> tuple[int, str, str, list[int]] | None:
    if not isinstance(route, dict):
        return None
    k = parse_int(route.get("k"))
    ih = parse_nonempty_str(route.get("ih"))
    wh = parse_nonempty_str(route.get("wh"))
    raw_ids = route.get("ids")
    if (
        k is None
        or k <= 0
        or ih is None
        or wh is None
        or not isinstance(raw_ids, list)
        or len(raw_ids) != k
    ):
        return None
    ids = [parse_int(item) for item in raw_ids]
    if any(val is None for val in ids):
        return None
    return (k, ih, wh, [int(val) for val in ids if val is not None])


def _route_id_diffs(a: list[int], b: list[int]) -> int:
    k = min(len(a), len(b))
    return abs(len(a) - len(b)) + sum(1 for i in range(k) if a[i] != b[i])


def _inc(base: dict[str, Any], kind: str, detail: str, **extra: Any) -> dict[str, Any]:
    return {**base, "verdict": "INCONCLUSIVE", "kind": kind, "detail": detail, **extra}


def _div(base: dict[str, Any], kind: str, **extra: Any) -> dict[str, Any]:
    return {**base, "verdict": "DIVERGENCE", "kind": kind, **extra}


def _vec_deltas(
    a: tuple[int, str, int, float, float, float],
    b: tuple[int, str, int, float, float, float],
) -> dict[str, float]:
    return {
        "delta_l2": abs(a[3] - b[3]),
        "delta_sum": abs(a[4] - b[4]),
        "delta_abs_max": abs(a[5] - b[5]),
    }


def _layer_canonical(layer: Any) -> tuple[Any, ...] | None:
    if not isinstance(layer, dict):
        return None
    lid, gdn = parse_int(layer.get("l")), parse_bool_flag(layer.get("gdn"))
    if lid is None or lid < 0 or gdn is None:
        return None
    kvk = _parse_kvk(layer["kvk"]) if layer.get("kvk") is not None else None
    qsa = _parse_qsa(layer["qsa"]) if layer.get("qsa") is not None else None
    attn = _parse_vec(layer["attn"]) if layer.get("attn") is not None else None
    ffn = _parse_vec(layer["ffn_in"]) if layer.get("ffn_in") is not None else None
    route = _parse_route(layer["route"]) if layer.get("route") is not None else None
    out = _parse_vec(layer["out"]) if layer.get("out") is not None else None
    return (
        lid,
        gdn,
        kvk,
        qsa,
        attn[:3] if attn else None,
        ffn[:3] if ffn else None,
        (route[0], route[1], route[2], tuple(route[3])) if route else None,
        out[:3] if out else None,
    )


def node_semantics_equal(a: dict[str, Any], b: dict[str, Any]) -> bool:
    keys = (
        "run",
        "logical_pos",
        "token",
        "prefix_hash",
        "prefix_synced",
        "has_pick",
        "argmax_tok",
        "top1_bits",
    )
    if any(a[k] != b[k] for k in keys) or len(a["layers"]) != len(b["layers"]):
        return False
    parsed: list[dict[int, tuple[Any, ...]]] = []
    for node in (a, b):
        mapping: dict[int, tuple[Any, ...]] = {}
        for item in node["layers"]:
            canon = _layer_canonical(item)
            if canon is None or canon[0] in mapping:
                return False
            mapping[canon[0]] = canon
        parsed.append(mapping)
    return parsed[0] == parsed[1]


def pair_meta(lin: dict[str, Any], tr: dict[str, Any]) -> dict[str, Any]:
    return {
        "run": lin["run"],
        "logical_pos": lin["logical_pos"],
        "prefix_hash": lin["prefix_hash"],
        "linear_win_n": lin["win_n"],
        "tree_win_n": tr["win_n"],
        "linear_row": lin["win_row"],
        "tree_row": tr["win_row"],
        "tree_branched": tr["branched"],
        "main_path_pair": bool(lin["committed"] and tr["committed"]),
    }


def _index_layers(
    raw_layers: list[Any], side: str, expected_layers: int
) -> tuple[dict[int, dict[str, Any]] | None, tuple[str, int, str] | None]:
    indexed: dict[int, dict[str, Any]] = {}
    for item in raw_layers:
        if not isinstance(item, dict):
            return None, ("malformed_record", -1, f"non-object layer entry on {side}")
        lid, gdn = parse_int(item.get("l")), parse_bool_flag(item.get("gdn"))
        if lid is None or gdn is None:
            return None, ("malformed_record", -1, f"invalid layer id or gdn flag on {side}")
        if lid < 0 or lid >= expected_layers:
            return None, ("malformed_record", lid, f"out-of-range layer index {lid} on {side}")
        if lid in indexed:
            return None, ("duplicate_conflict", lid, f"duplicate layer index {lid} on {side}")
        indexed[lid] = item
    return indexed, None


def _compare_layer(
    meta: dict[str, Any],
    layer_id: int,
    dl: dict[str, Any],
    dt: dict[str, Any],
    *,
    require_route: bool,
) -> dict[str, Any] | None:
    gdn_l, gdn_t = bool(parse_bool_flag(dl.get("gdn"))), bool(parse_bool_flag(dt.get("gdn")))
    if gdn_l != gdn_t:
        return _inc(meta, "missing_layers", "layer gdn flag mismatch", layer=layer_id)
    base = {**meta, "layer": layer_id, "is_gdn": gdn_l}

    # Stage 1: KV key digest (optional symmetric).
    has_kvk_l, has_kvk_t = dl.get("kvk") is not None, dt.get("kvk") is not None
    if has_kvk_l != has_kvk_t:
        return _inc(
            base, "missing_field", "kvk missing on tree" if has_kvk_l else "kvk missing on linear"
        )
    if has_kvk_l:
        kvk_l, kvk_t = _parse_kvk(dl["kvk"]), _parse_kvk(dt["kvk"])
        if kvk_l is None or kvk_t is None:
            return _inc(base, "missing_field", "malformed kvk digest")
        if kvk_l != kvk_t:
            return _div(base, "kv_key_numeric")

    # Stage 2: QSA selection digest (optional symmetric).
    has_qsa_l, has_qsa_t = dl.get("qsa") is not None, dt.get("qsa") is not None
    if has_qsa_l != has_qsa_t:
        return _inc(
            base, "missing_field", "qsa missing on tree" if has_qsa_l else "qsa missing on linear"
        )
    if has_qsa_l:
        qsa_l, qsa_t = _parse_qsa(dl["qsa"]), _parse_qsa(dt["qsa"])
        if qsa_l is None or qsa_t is None:
            return _inc(base, "missing_field", "malformed qsa digest")
        if qsa_l[2] > 0 or qsa_t[2] > 0:
            detail = (
                "invalid qsa remap on both linear and tree"
                if (qsa_l[2] > 0 and qsa_t[2] > 0)
                else (
                    "invalid qsa remap on linear" if qsa_l[2] > 0 else "invalid qsa remap on tree"
                )
            )
            return _inc(base, "invalid_qsa_remap", detail)
        if qsa_l != qsa_t:
            return _div(base, "qsa_sel_routing")

    # Stage 3: Attention / GDN output (required).
    attn_l, attn_t = _parse_vec(dl.get("attn")), _parse_vec(dt.get("attn"))
    if attn_l is None or attn_t is None:
        return _inc(base, "missing_field", "missing or malformed attn digest")
    if attn_l[:3] != attn_t[:3]:
        return _div(base, "attn_out_numeric", **_vec_deltas(attn_l, attn_t))

    # Stage 4: FFN / router input (required).
    ffn_l, ffn_t = _parse_vec(dl.get("ffn_in")), _parse_vec(dt.get("ffn_in"))
    if ffn_l is None or ffn_t is None:
        return _inc(base, "missing_field", "missing or malformed ffn_in digest")
    if ffn_l[:3] != ffn_t[:3]:
        rl = _parse_route(dl["route"]) if dl.get("route") is not None else None
        rt = _parse_route(dt["route"]) if dt.get("route") is not None else None
        l_ids, t_ids = (rl[3] if rl else []), (rt[3] if rt else [])
        return _div(
            base,
            "ffn_in_numeric",
            upstream_ffn_in_equal=False,
            route_id_mismatches=_route_id_diffs(l_ids, t_ids) if (rl and rt) else 0,
            linear_ids=l_ids,
            tree_ids=t_ids,
            **_vec_deltas(ffn_l, ffn_t),
        )

    # Stage 5: MoE route snapshot (required by default for Qwen4; symmetric if require_route=False).
    has_rl, has_rt = dl.get("route") is not None, dt.get("route") is not None
    if has_rl != has_rt or (require_route and (not has_rl or not has_rt)):
        detail = (
            "route missing on both linear and tree"
            if (not has_rl and not has_rt)
            else ("route missing on tree" if has_rl else "route missing on linear")
        )
        return _inc(base, "missing_field", detail)
    if has_rl:
        rl, rt = _parse_route(dl["route"]), _parse_route(dt["route"])
        if rl is None or rt is None:
            return _inc(base, "missing_field", "malformed route digest")
        id_mm = _route_id_diffs(rl[3], rt[3])
        if rl[0] != rt[0] or rl[1] != rt[1] or id_mm != 0:
            return _div(
                base,
                "moe_route_ids",
                upstream_ffn_in_equal=True,
                route_id_mismatches=id_mm,
                linear_ids=rl[3],
                tree_ids=rt[3],
            )
        if rl[2] != rt[2]:
            return _div(
                base,
                "moe_route_weights",
                upstream_ffn_in_equal=True,
                linear_ids=rl[3],
                tree_ids=rt[3],
            )

    # Stage 6: Layer residual output (required).
    out_l, out_t = _parse_vec(dl.get("out")), _parse_vec(dt.get("out"))
    if out_l is None or out_t is None:
        return _inc(base, "missing_field", "missing or malformed out digest")
    if out_l[:3] != out_t[:3]:
        return _div(
            base, "layer_out_numeric", upstream_ffn_in_equal=True, **_vec_deltas(out_l, out_t)
        )
    return None


def compare_node_pair(
    lin: dict[str, Any],
    tr: dict[str, Any],
    *,
    expected_layers: int = DEFAULT_EXPECTED_LAYERS,
    require_route: bool = True,
) -> dict[str, Any] | None:
    meta = pair_meta(lin, tr)
    if expected_layers <= 0:
        return _inc(meta, "malformed_record", "expected_layers must be positive")
    if lin["run"] != tr["run"]:
        return _inc(meta, "run_mismatch", "run mismatch")
    if not lin["prefix_synced"] or not tr["prefix_synced"]:
        return _inc(meta, "unsynced_prefix", "prefix_synced=0")
    if (
        lin["logical_pos"] != tr["logical_pos"]
        or lin["prefix_hash"] != tr["prefix_hash"]
        or lin["token"] != tr["token"]
    ):
        return _inc(meta, "prefix_mismatch", "logical_pos, prefix_hash, or token mismatch")

    lin_layers, lin_err = _index_layers(lin["layers"], "linear", expected_layers)
    if lin_err is not None or lin_layers is None:
        ekind, elayer, edetail = lin_err or ("malformed_record", -1, "invalid layers on linear")
        return _inc(meta, ekind, edetail, layer=elayer)

    tr_layers, tr_err = _index_layers(tr["layers"], "tree", expected_layers)
    if tr_err is not None or tr_layers is None:
        ekind, elayer, edetail = tr_err or ("malformed_record", -1, "invalid layers on tree")
        return _inc(meta, ekind, edetail, layer=elayer)

    if not lin_layers or not tr_layers:
        return _inc(meta, "missing_layers", "empty layers list on linear or tree")

    for layer_id in range(expected_layers):
        dl, dt = lin_layers.get(layer_id), tr_layers.get(layer_id)
        if dl is None or dt is None:
            detail = (
                "layer missing on both linear and tree"
                if (dl is None and dt is None)
                else ("layer missing on linear" if dl is None else "layer missing on tree")
            )
            return _inc(meta, "missing_layers", detail, layer=layer_id)
        diff = _compare_layer(meta, layer_id, dl, dt, require_route=require_route)
        if diff is not None:
            return diff

    # Stage 7: Output token & top-1 logit bits pick (required on both sides).
    if not lin["has_pick"] or not tr["has_pick"]:
        detail = (
            "has_pick=0 on both linear and tree"
            if (not lin["has_pick"] and not tr["has_pick"])
            else ("has_pick=0 on linear" if not lin["has_pick"] else "has_pick=0 on tree")
        )
        return _inc(meta, "missing_pick", detail)
    if (
        lin["argmax_tok"] is None
        or lin["argmax_tok"] < 0
        or tr["argmax_tok"] is None
        or tr["argmax_tok"] < 0
        or lin["top1_status"] != "ok"
        or tr["top1_status"] != "ok"
        or lin["top1_bits"] is None
        or tr["top1_bits"] is None
    ):
        return _inc(meta, "missing_pick", "missing or invalid argmax_tok or top1_logit_bits")

    pick_extra = {
        "linear_argmax": lin["argmax_tok"],
        "tree_argmax": tr["argmax_tok"],
        "linear_top1_logit_bits": lin["top1_bits"],
        "tree_top1_logit_bits": tr["top1_bits"],
    }
    if lin["argmax_tok"] != tr["argmax_tok"]:
        return _div(meta, "logit_argmax", **pick_extra)
    if lin["top1_bits"] != tr["top1_bits"]:
        return _div(meta, "logit_top1_bits", **pick_extra)
    return None
