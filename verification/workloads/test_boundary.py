from types import SimpleNamespace

import pytest

from inference.execute.polystrata import PolyStrata
from verification.workloads.boundary import check_window


def worker(**change):
    last = {
        "finish": "stop",
        "prompt_tokens": 3,
        "generated": 0,
        "prompt_read": 3,
        "reused": 0,
        "prompt_ms": 0.001,
        "decode_ms": 0.0,
        **change,
    }

    def generate(ids, max_new, sampling, cancel, *, prefill_only):
        assert ids == [1, 2, 3] and max_new == 0 and prefill_only
        yield None

    instance = object.__new__(PolyStrata)
    instance.capacity = 3
    instance.slots = 1
    instance.worker = SimpleNamespace(
        generate=generate, progress=(3, 3), progress_ms=0.001, last=last
    )
    return instance


def test_final_position_requires_an_actual_forward():
    marks = []
    row = check_window(worker(), [1, 2, 3], lambda *args: marks.append(args))
    assert row["read"] == 3 and row["output_tokens"] == 0
    assert row["max_plus_one_rejected"] and marks == [(3, 3, 0.001)]


@pytest.mark.parametrize(
    "changes",
    [
        {"generated": 1},
        {"reused": 1, "prompt_read": 2},
        {"prompt_tokens": 2},
        {"prompt_ms": 0},
        {"prompt_read": 2},
    ],
)
def test_partial_or_reused_windows_do_not_pass(changes):
    with pytest.raises(RuntimeError):
        check_window(worker(**changes), [1, 2, 3], lambda *_: None)


def test_reject_capacity_plus_one_before_work():
    with pytest.raises(ValueError):
        worker().prefill([1, 2, 3, 4], lambda *_: None)
