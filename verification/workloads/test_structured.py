import gzip
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from verification.workloads.recall import STATIONS, check, check_object, expected, structured
from verification.workloads.run import token_digest
from verification.workloads.session import run_suite
from windows.launch.composition import Application


def test_retrieval_score_requires_all_named_answers_with_no_repair():
    codes = expected(3)
    raw = json.dumps(dict(zip(STATIONS, codes, strict=True)))
    assert check_object(raw, 3) == {"at_5_50_95": [True] * 3, "exact_object": True}
    bad = [
        "~~~json\n" + raw + "\n~~~",
        raw.replace('"Glacier"', '"Summit"'),
        raw.replace("{", '{"Summit":"x",', 1),
        raw.replace("}", ',"additional":1}'),
        json.dumps(codes),
        json.dumps(list(zip(STATIONS, codes, strict=True))),
    ]
    for answer in bad:
        assert check_object(answer, 3) == {"at_5_50_95": [True] * 3, "exact_object": False}
    assert not check(raw, 3)["ordered_json"]
    assert check(json.dumps(codes), 3)["ordered_json"]


def test_grammar_required_and_never_inferred_from_text():
    opts = SimpleNamespace(
        warmup=0, repeat=1, lengths=[8192], tasks=["recall-object"], effort="off", replay=False
    )
    with pytest.raises(ValueError, match="requires native grammar"):
        run_suite(SimpleNamespace(slots=1), None, opts, lambda _: None, False, formats=object())


@pytest.fixture(scope="module")
def local_app():
    root = Path(__file__).resolve().parents[2]
    app = Application(root)
    if not app.source.is_dir():
        app.source = root / ".work/polystrata"
    if not app.source.is_dir() or not (app.model / "encoder/tiktoken.model").is_file():
        pytest.skip("Requires the local Qwen tokenizer and the pinned upstream formatter")
    return app


def test_structured_prompt_uses_verified_tokenizer_and_contains_no_grammar_oracle(local_app):
    codec = local_app.codec()
    length = 16384
    ids, grammar = structured(codec, local_app.formats(codec), length, 11)
    assert len(ids) == length and grammar[0][1:3] == ("json_schema", True)
    assert grammar[1:] == (None, None)
    for where, name, code in zip((5, 50, 95), STATIONS, expected(11), strict=True):
        start = length * where // 100
        record = codec.decode(ids[start : start + 48])
        assert name in record and code in record
        assert code not in grammar[0][3]


@pytest.mark.parametrize("name", ["recall-obj-32k-v8b", "recall-obj-1m-v12", "tier14-recall-1m"])
def test_archived_exact_answers_and_reconstructed_cold_input(local_app, name):
    path = local_app.root / "verification" / "evidence" / "rtx4070-laptop" / f"{name}.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as source:
        rows = list(map(json.loads, source))
    (sample,) = [row for row in rows if row["phase"] == "measured"]
    (reply,) = [row for row in rows if row["phase"] == "tokens" and row["stage"] == "measured"]
    assert sample["index"] == reply["index"]
    codec = local_app.codec()
    trial, length = sample["index"], sample["input"]
    ids, grammar = structured(codec, local_app.formats(codec), length, trial)
    assert token_digest(ids) == sample["input_sha256"] and len(ids) == length
    assert grammar[0][0] == sample["grammar_id"]
    for pct, key in zip((5, 50, 95), expected(trial), strict=True):
        start = length * pct // 100
        assert key in codec.decode(ids[start : start + 48])
        assert key not in str(grammar)
    assert token_digest(reply["token_ids"]) == sample["output_sha256"]
    answer = (
        codec.decode(reply["token_ids"]).removesuffix("<|im_end|>").removesuffix("<|endoftext|>")
    )
    assert check_object(answer, trial) == sample["recall"]
    assert sample["recall"]["exact_object"]


def test_native_probe_reconstructs_the_same_constraint_and_rejects_drift(local_app):
    from verification.state_probe.live import capture_input

    codec = local_app.codec()
    ids, grammar = structured(codec, local_app.formats(codec), 4096, 3)
    sample = {
        "case": "recall-object",
        "input": len(ids),
        "index": 3,
        "input_sha256": token_digest(ids),
        "grammar_id": grammar[0][0],
    }
    config = {"effort": "off"}
    rebuilt, digest, schema = capture_input(local_app, codec, config, sample)
    assert rebuilt == ids and digest == token_digest(ids) and schema == grammar[0][3]
    assert all(code not in schema for code in expected(3))
    with pytest.raises(ValueError, match="Original grammar"):
        capture_input(local_app, codec, config, dict(sample, grammar_id="wrong"))
    with pytest.raises(ValueError, match="Input could not"):
        capture_input(local_app, codec, config, dict(sample, input_sha256="0" * 64))
    with pytest.raises(ValueError, match="Unsupported diagnostic"):
        capture_input(local_app, codec, config, dict(sample, case="code"))
