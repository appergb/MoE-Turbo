"""Tests for pure static AST verification (proves ZERO execution of model code)."""

from __future__ import annotations

from pathlib import Path

from verification.ability.domain.models import StaticCodeCheck
from verification.ability.domain.static_verify import verify_python_static
from verification.ability.tasks.multi_turn_code import (
    MT_CODE_JSONL_GATE_REFACTOR,
    MT_CODE_LRU_TTL_CACHE,
)
from verification.ability.tests.fixtures import (
    MT_CACHE_TURN1,
    MT_CACHE_TURN2,
    MT_CACHE_TURN3,
    MT_GATE_TURN1,
    MT_GATE_TURN2,
    MT_GATE_TURN3,
)


def test_static_verifier_never_executes_model_code_and_rejects_dangerous_constructs(tmp_path: Path):
    sentinel = tmp_path / "must_not_be_created.txt"
    malicious = f"""\
```python
import subprocess
from pathlib import Path
Path({str(sentinel)!r}).write_text("pwned")
eval("1 + 1")
subprocess.run(["echo", "bad"])
raise SystemExit("MUST NEVER EXECUTE")
```
"""
    outcome = verify_python_static(malicious, StaticCodeCheck())
    assert not sentinel.exists(), "Static verifier must NEVER execute model code!"
    assert outcome.passed is False
    assert any("forbidden_import:subprocess" in f for f in outcome.failures)
    assert any("forbidden_call:eval" in f for f in outcome.failures)

    # Legitimate re.compile() must be allowed, whereas bare/builtins compile() is forbidden.
    ok_re = verify_python_static("```python\nimport re\nPAT = re.compile(r'^[a-z]+$')\n```", StaticCodeCheck())
    assert ok_re.passed is True
    bad_compile = verify_python_static("```python\ncompile('1+1', '<x>', 'eval')\n```", StaticCodeCheck())
    assert bad_compile.passed is False
    assert "forbidden_call:compile" in bad_compile.failures


def test_static_verifier_accepts_all_canonical_multi_turn_code_solutions():
    prev_sha = None
    for turn, text in zip(
        MT_CODE_LRU_TTL_CACHE.turns,
        (MT_CACHE_TURN1, MT_CACHE_TURN2, MT_CACHE_TURN3),
        strict=True,
    ):
        assert turn.static_code is not None
        res = verify_python_static(text, turn.static_code, previous_code_sha256=prev_sha)
        assert res.passed is True, f"{turn.turn_id} failed: {res.failures}"
        prev_sha = res.code_sha256

    prev_sha = None
    for turn, text in zip(
        MT_CODE_JSONL_GATE_REFACTOR.turns,
        (MT_GATE_TURN1, MT_GATE_TURN2, MT_GATE_TURN3),
        strict=True,
    ):
        assert turn.static_code is not None
        res = verify_python_static(text, turn.static_code, previous_code_sha256=prev_sha)
        assert res.passed is True, f"{turn.turn_id} failed: {res.failures}"
        prev_sha = res.code_sha256


def test_static_verifier_catches_missing_invariants_syntax_errors_and_no_op_turns():
    t2_spec = MT_CODE_LRU_TTL_CACHE.turns[1].static_code
    assert t2_spec is not None
    # Passing Turn 1 unchanged fails both missing symbols AND unchanged-code check.
    t1_res = verify_python_static(MT_CACHE_TURN1, MT_CODE_LRU_TTL_CACHE.turns[0].static_code)
    t2_same = verify_python_static(MT_CACHE_TURN1, t2_spec, previous_code_sha256=t1_res.code_sha256)
    assert t2_same.passed is False
    assert "code_unchanged_from_previous_turn" in t2_same.failures
    assert "missing_class:CacheFullError" in t2_same.failures

    # Syntax error fails cleanly.
    bad_syntax = verify_python_static("```python\ndef broken(:\n    pass\n```", StaticCodeCheck())
    assert bad_syntax.passed is False
    assert any(f.startswith("syntax_error:") for f in bad_syntax.failures)

    # Missing `yield` fails generator check.
    non_gen = """\
```python
def validate_stream(lines, *, max_bytes=65536):
    return []
```
"""
    gen_res = verify_python_static(non_gen, StaticCodeCheck(required_generators=("validate_stream",)))
    assert gen_res.passed is False
    assert "not_a_generator:validate_stream" in gen_res.failures
