"""Publish one validated local calibration without disturbing an earlier file."""

from pathlib import Path
from tempfile import NamedTemporaryFile


def unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate field in calibration")
    return result


def publish(cache: Path, text: str) -> None:
    cache.parent.mkdir(parents=True, exist_ok=True)
    path = None
    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=cache.parent,
            prefix=cache.name + ".",
            suffix=".tmp",
            delete=False,
        ) as temp:
            path = Path(temp.name)
            temp.write(text)
        path.replace(cache)
    finally:
        if path is not None:
            path.unlink(missing_ok=True)
