"""Principled repetition and degeneration detector for real code, JSON, and Chinese prose.

Calibrated to avoid false positives on legitimate structured code/JSON while catching:
- Consecutive suffix / tail cycles (character-level and token-ID-level)
- Consecutive repeated non-trivial lines or multi-line blocks
- High-order (8-gram) word/CJK-token redundancy
- Degenerate character runaways (excluding normal whitespace and markdown rules)
- Identical tool-call loops and thinking-only budget exhaustion
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .models import RepetitionReport, ToolCallRecord

# Tokenize into ASCII words/identifiers, numbers, or individual CJK characters.
_UNIT_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")
_CHAR_RUN_RE = re.compile(r"(.)\1{39,}")
_DECORATIVE_CHARS = frozenset({" ", "\t", "\n", "\r", "-", "=", "*", "#", "_", "~"})
_COMMENT_RULE = re.compile(r"\s*(?:#|//|--)\s*([─━═])\1*\s*")


@dataclass(frozen=True)
class RepetitionThresholds:
    min_tail_unit_chars: int = 16
    min_tail_repeats: int = 4
    min_tail_total_chars: int = 64
    min_line_chars: int = 16
    max_consecutive_line_repeats: int = 3
    max_consecutive_block_repeats: int = 2
    min_block_nonspace_chars: int = 40
    min_nontrivial_lines_for_ratio: int = 12
    max_dominant_line_ratio: float = 0.45
    ngram_size: int = 8
    min_units_for_ngram: int = 64
    max_ngram_duplicate_ratio: float = 0.35
    max_single_ngram_count: int = 4
    min_single_ngram_chars: int = 20
    max_char_run: int = 40
    max_decorative_run: int = 120
    max_consecutive_tool_calls: int = 2
    min_token_tail_repeats: int = 4
    min_token_tail_cover: int = 32
    max_token_tail_period: int = 64


DEFAULT_THRESHOLDS = RepetitionThresholds()


def _detect_tail_substring_cycle(
    text: str, cfg: RepetitionThresholds
) -> tuple[int, int] | None:
    """Detect a repeated contiguous suffix pattern of length L >= min_tail_unit_chars."""
    normalized = re.sub(r"[ \t]+", " ", text.strip())
    n = len(normalized)
    if n < cfg.min_tail_total_chars:
        return None
    max_unit = min(240, n // cfg.min_tail_repeats)
    for unit_len in range(cfg.min_tail_unit_chars, max_unit + 1):
        unit = normalized[n - unit_len :]
        if not unit.strip() or len(set(unit.strip())) <= 2:
            continue
        repeats = 1
        pos = n - 2 * unit_len
        while pos >= 0 and normalized[pos : pos + unit_len] == unit:
            repeats += 1
            pos -= unit_len
        if repeats >= cfg.min_tail_repeats and repeats * unit_len >= cfg.min_tail_total_chars:
            return unit_len, repeats
    return None


def _detect_token_tail_cycle(
    token_ids: Sequence[int], cfg: RepetitionThresholds
) -> tuple[int, int] | None:
    """Detect exact periodic token repetition at the tail of raw token IDs."""
    n = len(token_ids)
    if n < cfg.min_token_tail_cover:
        return None
    max_period = min(cfg.max_token_tail_period, n // cfg.min_token_tail_repeats)
    for period in range(1, max_period + 1):
        unit = token_ids[n - period :]
        repeats = 1
        pos = n - 2 * period
        while pos >= 0 and token_ids[pos : pos + period] == unit:
            repeats += 1
            pos -= period
        if repeats >= cfg.min_token_tail_repeats and repeats * period >= cfg.min_token_tail_cover:
            return period, repeats
    return None


def _detect_line_and_block_loops(
    text: str, cfg: RepetitionThresholds
) -> tuple[int, int, float]:
    """Return (max_consecutive_line_run, max_consecutive_block_run, dominant_line_ratio)."""
    raw_lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    lines = [line for line in raw_lines if len(line) >= cfg.min_line_chars]
    if not lines:
        return 0, 0, 0.0

    max_run = 1
    current_run = 1
    for idx in range(1, len(lines)):
        if lines[idx] == lines[idx - 1]:
            current_run += 1
            max_run = max(max_run, current_run)
        else:
            current_run = 1

    dominant_ratio = 0.0
    if len(lines) >= cfg.min_nontrivial_lines_for_ratio:
        top_count = Counter(lines).most_common(1)[0][1]
        dominant_ratio = top_count / len(lines)

    # Check consecutive repeated multi-line blocks (2..8 lines) on non-empty lines.
    nonempty = [line for line in raw_lines if line]
    max_block_run = 1
    m = len(nonempty)
    for block_size in range(2, min(9, m // 2 + 1)):
        i = 0
        while i + 2 * block_size <= m:
            block = nonempty[i : i + block_size]
            nonspace = sum(len(s.replace(" ", "")) for s in block)
            if nonspace < cfg.min_block_nonspace_chars:
                i += 1
                continue
            repeats = 1
            pos = i + block_size
            while pos + block_size <= m and nonempty[pos : pos + block_size] == block:
                repeats += 1
                pos += block_size
            max_block_run = max(max_block_run, repeats)
            i += block_size if repeats > 1 else 1

    return max_run, max_block_run, dominant_ratio


def _detect_ngram_redundancy(text: str, cfg: RepetitionThresholds) -> tuple[int, float, int, int]:
    """Return (total_units, duplicate_ratio, max_ngram_count, max_ngram_char_len)."""
    units = _UNIT_RE.findall(text.lower())
    n_units = len(units)
    if n_units < cfg.min_units_for_ngram or n_units < cfg.ngram_size:
        return n_units, 0.0, 0, 0
    grams = [
        tuple(units[i : i + cfg.ngram_size]) for i in range(n_units - cfg.ngram_size + 1)
    ]
    total = len(grams)
    counts = Counter(grams)
    duplicate_ratio = 1.0 - (len(counts) / total)
    top_gram, top_count = counts.most_common(1)[0]
    top_chars = sum(len(part) for part in top_gram)
    return n_units, duplicate_ratio, top_count, top_chars


def _detect_char_runaway(text: str, cfg: RepetitionThresholds) -> tuple[str, int] | None:
    worst: tuple[str, int] | None = None
    for match in _CHAR_RUN_RE.finditer(text):
        ch = match.group(1)
        length = len(match.group(0))
        decorative = ch in _DECORATIVE_CHARS
        if ch in "─━═":
            start = text.rfind("\n", 0, match.start()) + 1
            end = text.find("\n", match.end())
            line = text[start : end if end >= 0 else len(text)]
            decorative = _COMMENT_RULE.fullmatch(line) is not None
        limit = cfg.max_decorative_run if decorative else cfg.max_char_run
        if length >= limit and (worst is None or length > worst[1]):
            worst = (ch, length)
    return worst


def _detect_tool_loop(
    tool_calls: Sequence[ToolCallRecord], cfg: RepetitionThresholds
) -> int:
    if not tool_calls:
        return 0
    sigs = [
        (
            call.name,
            json.dumps(call.arguments, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        )
        for call in tool_calls
    ]
    max_run = 1
    cur = 1
    for i in range(1, len(sigs)):
        if sigs[i] == sigs[i - 1]:
            cur += 1
            max_run = max(max_run, cur)
        else:
            cur = 1
    return max_run


def _analyze_segment(
    label: str,
    text: str,
    cfg: RepetitionThresholds,
) -> tuple[list[str], dict[str, Any]]:
    reasons: list[str] = []
    tail = _detect_tail_substring_cycle(text, cfg)
    line_run, block_run, dominant_ratio = _detect_line_and_block_loops(text, cfg)
    n_units, ngram_dup_ratio, max_ngram_count, top_ngram_chars = _detect_ngram_redundancy(
        text, cfg
    )
    char_run = _detect_char_runaway(text, cfg)

    if tail is not None:
        reasons.append(f"{label}:tail_cycle(unit_chars={tail[0]},repeats={tail[1]})")
    if line_run > cfg.max_consecutive_line_repeats:
        reasons.append(f"{label}:consecutive_line_loop(repeats={line_run})")
    if block_run > cfg.max_consecutive_block_repeats:
        reasons.append(f"{label}:consecutive_block_loop(repeats={block_run})")
    if dominant_ratio > cfg.max_dominant_line_ratio:
        reasons.append(f"{label}:dominant_repeated_line(ratio={dominant_ratio:.3f})")
    if n_units >= cfg.min_units_for_ngram and ngram_dup_ratio > cfg.max_ngram_duplicate_ratio:
        reasons.append(f"{label}:ngram_redundancy(ratio={ngram_dup_ratio:.3f})")
    if (
        n_units >= cfg.min_units_for_ngram
        and max_ngram_count > cfg.max_single_ngram_count
        and top_ngram_chars >= cfg.min_single_ngram_chars
    ):
        reasons.append(f"{label}:repeated_8gram(count={max_ngram_count})")
    if char_run is not None:
        reasons.append(f"{label}:char_runaway(char={char_run[0]!r},length={char_run[1]})")

    metrics = {
        "chars": len(text),
        "units": n_units,
        "tail_cycle": {"unit_chars": tail[0], "repeats": tail[1]} if tail else None,
        "max_consecutive_line_repeats": line_run,
        "max_consecutive_block_repeats": block_run,
        "dominant_line_ratio": round(dominant_ratio, 4),
        "ngram_duplicate_ratio": round(ngram_dup_ratio, 4),
        "max_ngram_count": max_ngram_count,
        "char_runaway": {"char": char_run[0], "length": char_run[1]} if char_run else None,
    }
    return reasons, metrics


def detect_repetition(
    text: str,
    *,
    reasoning: str = "",
    finish: str = "stop",
    tool_calls: Sequence[ToolCallRecord] = (),
    token_ids: Sequence[int] = (),
    thresholds: RepetitionThresholds = DEFAULT_THRESHOLDS,
) -> RepetitionReport:
    """Analyze one turn's visible text, reasoning, tool calls, and optional raw token IDs."""
    reasons: list[str] = []
    text_reasons, text_metrics = _analyze_segment("text", text, thresholds)
    reasons.extend(text_reasons)

    reasoning_metrics: dict[str, Any] | None = None
    if reasoning:
        r_reasons, reasoning_metrics = _analyze_segment("reasoning", reasoning, thresholds)
        reasons.extend(r_reasons)

    if finish == "length" and not text.strip() and not tool_calls and reasoning.strip():
        reasons.append("reasoning:budget_exhausted_without_visible_output")

    tool_run = _detect_tool_loop(tool_calls, thresholds)
    if tool_run > thresholds.max_consecutive_tool_calls:
        reasons.append(f"tool_calls:identical_loop(repeats={tool_run})")

    token_tail = _detect_token_tail_cycle(token_ids, thresholds) if token_ids else None
    if token_tail is not None:
        reasons.append(f"tokens:tail_cycle(period={token_tail[0]},repeats={token_tail[1]})")

    return RepetitionReport(
        flagged=bool(reasons),
        reasons=tuple(reasons),
        metrics={
            "text": text_metrics,
            "reasoning": reasoning_metrics,
            "max_consecutive_identical_tool_calls": tool_run,
            "token_tail_cycle": (
                {"period": token_tail[0], "repeats": token_tail[1]} if token_tail else None
            ),
        },
    )
