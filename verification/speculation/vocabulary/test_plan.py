from dataclasses import replace
from pathlib import Path

import pytest

from inference.execute.polystrata import EngineFiles, arguments, environment
from inference.placement.plan import Plan
from inference.placement.settings import configure

DYNAMIC = Plan(draft="dflash2", draft_screen=True, draft_vocabulary="dynamic")


def test_dynamic_screen_never_limits_target_or_takes_a_static_subset(tmp_path: Path):
    files = EngineFiles(
        tmp_path / "strata-poly.exe",
        tmp_path / "weights.gguf",
        tmp_path / "draft.gguf",
        tmp_path,
        tmp_path / "run.log",
        tmp_path / "encoder/tiktoken.model",
    )
    flags = arguments(DYNAMIC, files)
    assert "--draft-vocab-file" not in flags and "--draft-screen" in flags
    env = environment(DYNAMIC, {"MOE_TURBO_DRAFT_VOCAB_SOURCE": "invalid"}, files)
    assert env["MOE_TURBO_DRAFT_VOCAB_SOURCE"] == str(files.proposal_ids)
    assert env["MOE_TURBO_DRAFT_VOCAB"] == "dynamic,greedy_only=1"
    assert not any(
        k.startswith("MOE_TURBO_DRAFT_VOCAB")
        for k in environment(replace(DYNAMIC, draft_vocabulary="full"), env)
    )
    with pytest.raises(ValueError, match="verified tokenizer"):
        environment(DYNAMIC, {}, replace(files, proposal_ids=None))


def test_dynamic_screen_requires_an_active_2bit_dflash_head():
    for change in ({"draft": "mtp"}, {"draft_screen": False}):
        with pytest.raises(ValueError, match="Dynamic vocabulary"):
            replace(DYNAMIC, **change)
    for draft in ("mtp", "off"):
        assert configure(DYNAMIC, {"draft": draft}).draft_vocabulary == "full"
