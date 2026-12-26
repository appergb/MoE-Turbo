import json

import pytest

from .trace import compare_traces, read_trace

TRACE = [
    "MTRES kind=init mode=gated cached=2 set_fnv=123456789abcdef0 slot_fnv=ab3456789abcdef0",
    (
        "MTRES kind=loan_begin seq=0 req=1 entries=8 batches=1 loan_fnv=3333333333333333 "
        "cached=2 coming=8 set_fnv=123456789abcdef0"
    ),
    (
        "MTRES kind=epoch seq=1 req=1 step=1 pos=33 rows=4 cached=10 coming=0 loan=8/8 "
        "swap_land=0 swap_disp=0 swap_held=0 rank_hit=1 set_fnv=0000000000000001 "
        "slot_fnv=0000000000000002 coming_fnv=0000000000000003"
    ),
    "MTRES kind=summary mode=gated epochs=1 final_cached=10 final_set_fnv=0000000000000001",
]


def test_work_observations_are_separate_from_the_visible_model_inputs():
    alternate = [s.replace("rank_hit=1", "rank_hit=0") for s in TRACE]
    result = compare_traces(TRACE, ["unrelated prompt", *alternate])
    assert result["matching_initial_steps"] == 1 and result["first_mismatch"] is None
    assert "prompt" not in json.dumps(result)


def test_equal_expert_count_does_not_conceal_a_changed_slot():
    changed = [s.replace("0000000000000002", "00000000000000ab") for s in TRACE]
    result = compare_traces(TRACE, changed)
    assert result["matching_initial_steps"] == 0
    assert result["first_mismatch"]["candidate"]["kind"] == "epoch"
    assert result["first_mismatch"]["candidate"]["slot_fnv"] == "00000000000000ab"


@pytest.mark.parametrize(
    "bad",
    [
        [],
        TRACE[:-1],
        TRACE[1:],
        TRACE + TRACE,
        [TRACE[0], TRACE[-1]],
        [s.replace("seq=1", "seq=2") for s in TRACE],
        [s.replace("8/8", "9/8") for s in TRACE],
        [s.replace("0000000000000002", "not-a-hash") for s in TRACE],
        [s.replace("pos=33", "pos=33 pos=45") for s in TRACE],
    ],
)
def test_a_partial_or_invalid_trace_cannot_establish_matching_residency(bad):
    with pytest.raises(ValueError):
        read_trace(bad)
