import pytest

from inference.execute.llama.runner import Llama


class TokenFixture:
    capacity = 8
    continuation_logits = Llama.continuation_logits

    def __init__(self):
        self.ingestions = []
        self.prefix = []

    def last_logits(self, ids):
        self.ingestions.append(list(ids))
        self.prefix = list(ids)
        return self._current_logits()

    def _eval(self, chunk, position, last):
        assert position == len(self.prefix)
        assert last and len(chunk) == 1
        self.prefix.extend(chunk)

    def _current_logits(self):
        return tuple(self.prefix)


def test_causal_rows_append_one_token_and_start_each_sample_cold():
    engine = TokenFixture()
    for ids, start in [([2, 4, 5, 7], 1), ([8], 0), ([9, 8, 7], 0)]:
        assert list(engine.continuation_logits(ids, start)) == [
            tuple(ids[: i + 1]) for i in range(start, len(ids))
        ]
    assert engine.ingestions == [[2, 4], [8], [9]]


@pytest.mark.parametrize(("ids", "start"), [([], 0), ([2, 3], 2), ([4], -1), ([4] * 9, 1)])
def test_invalid_interval_rejected_before_processing(ids, start):
    engine = TokenFixture()
    with pytest.raises(ValueError):
        list(engine.continuation_logits(ids, start))
    assert not engine.ingestions
