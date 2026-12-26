"""Map launcher arguments to a quick run or the cold single-request test."""

from __future__ import annotations

from argparse import Namespace

from verification.acceptance.target import INPUT, OUTPUT, REPEATS, WARMUPS


def workload(options: Namespace) -> Namespace:
    formal = options.acceptance
    defaults = {
        "lengths": [INPUT] if formal else [2048],
        "limit": OUTPUT if formal else 256,
        "repeat": REPEATS if formal else 1,
        "warmup": WARMUPS if formal else 0,
    }
    result = Namespace(**vars(options))
    for name, value in defaults.items():
        if getattr(result, name, None) is None:
            setattr(result, name, value)
    if not formal:
        return result

    if result.diagnostic:
        raise ValueError("--acceptance requires diagnostic tracing to be disabled")
    if result.replay or result.prefix_mib or result.concurrency not in (None, 1):
        raise ValueError(
            "--acceptance requires a single request with prefix caching and replay off"
        )
    if result.lengths != [INPUT] or result.limit < OUTPUT:
        raise ValueError(
            f"--acceptance requires {INPUT} input tokens and at least {OUTPUT} output tokens"
        )
    if result.warmup < WARMUPS or result.repeat < REPEATS:
        raise ValueError(
            f"--acceptance requires at least {WARMUPS} warm-ups and {REPEATS} measurements"
        )
    result.prefix_mib = 0
    result.concurrency = 1
    result.save_ids = True
    if result.diagnostic is None:
        result.diagnostic = False
    return result
