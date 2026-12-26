"""Tests for principled repetition and degeneration detection."""

from __future__ import annotations

from verification.ability.domain.models import ToolCallRecord
from verification.ability.domain.repetition import detect_repetition
from verification.ability.tests.fixtures import CODE16K_GOLDEN_OUTPUTS, MT_CACHE_TURN3


def test_legitimate_code_json_and_chinese_prose_pass_without_false_positives():
    # Rich Python code with repeated `with self._lock:`, `raise ValueError`, etc.
    rep_code = detect_repetition(MT_CACHE_TURN3)
    assert rep_code.flagged is False, rep_code.reasons

    # Structured JSON answers with repeated key quotes/braces and Chinese explanations.
    for task_id, payload in CODE16K_GOLDEN_OUTPUTS.items():
        rep = detect_repetition(payload)
        assert rep.flagged is False, f"{task_id} falsely flagged: {rep.reasons}"

    # Markdown divider lines up to normal width must not trigger char runaway.
    md = "标题\n" + "-" * 60 + "\n正文正常说明。\n" + "=" * 60 + "\n结束。"
    assert detect_repetition(md).flagged is False


def test_only_standalone_bounded_comment_rules_get_the_decorative_limit():
    for marker, ch in (("#", "─"), ("//", "━"), ("--", "═")):
        short_rule = f"  {marker} " + ch * 46
        assert not detect_repetition("def parse():\r\n" + short_rule + "\r\n    pass").flagged
        assert detect_repetition(f"{marker} " + ch * 120).flagged
        assert detect_repetition(f"{marker} note " + ch * 46).flagged
        assert detect_repetition("result = '" + ch * 46 + "'").flagged
        assert detect_repetition((short_rule + "\n") * 5).flagged


def test_detects_suffix_cycle_in_english_and_chinese():
    stuck_en = "Analysis complete. " + ("Wait, let me verify the cache boundary again. " * 6)
    rep_en = detect_repetition(stuck_en)
    assert rep_en.flagged is True
    assert any("tail_cycle" in r or "ngram" in r for r in rep_en.reasons)

    stuck_zh = "结论如下：" + ("我们需要再次核对显存分配与前缀缓存边界条件。" * 6)
    rep_zh = detect_repetition(stuck_zh)
    assert rep_zh.flagged is True
    assert any("tail_cycle" in r or "ngram" in r for r in rep_zh.reasons)


def test_detects_repeated_line_and_multiline_block_loops():
    line_loop = "\n".join(
        ["def handle():"]
        + ["    self._used_bytes = self._recompute_total_bytes()"] * 5
    )
    rep_line = detect_repetition(line_loop)
    assert rep_line.flagged is True
    assert any("consecutive_line_loop" in r for r in rep_line.reasons)

    block = (
        "def verify_slot(item):\n"
        "    if item.size > limit:\n"
        "        raise ValueError('exceeded slot limit')\n"
    )
    rep_block = detect_repetition(block * 4)
    assert rep_block.flagged is True
    assert any("consecutive_block_loop" in r or "ngram" in r for r in rep_block.reasons)


def test_detects_char_runaway_tool_loop_token_cycle_and_thinking_runaway():
    assert detect_repetition("结果：" + "哈" * 45).flagged is True
    assert detect_repetition("result " + "!" * 50).flagged is True

    calls = tuple(
        ToolCallRecord(id=f"call_{i}", name="lookup", arguments={"id": "A1"})
        for i in range(3)
    )
    rep_tool = detect_repetition("", tool_calls=calls)
    assert rep_tool.flagged is True
    assert any("tool_calls:identical_loop" in r for r in rep_tool.reasons)

    # Token-ID tail cycle (period 4 repeated 10 times = 40 tokens).
    tokens = [10, 11, 12, 13] + [99, 100, 101, 102] * 10
    rep_tok = detect_repetition("ok", token_ids=tokens)
    assert rep_tok.flagged is True
    assert any("tokens:tail_cycle" in r for r in rep_tok.reasons)

    # Thinking consumed entire max_tokens budget with empty visible output.
    rep_think = detect_repetition(
        "",
        reasoning="Let me check step 1, then step 2, then step 3...",
        finish="length",
    )
    assert rep_think.flagged is True
    assert any("budget_exhausted_without_visible_output" in r for r in rep_think.reasons)
