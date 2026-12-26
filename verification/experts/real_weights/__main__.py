"""Module entrypoint for ``python -m verification.experts.real_weights``."""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
