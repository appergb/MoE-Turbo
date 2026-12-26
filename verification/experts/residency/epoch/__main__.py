"""Compare the MTRES lines of two state-probe engine logs."""

import argparse
import json
from pathlib import Path

from .trace import compare_traces


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    try:
        with (
            args.reference.open(encoding="utf-8", errors="replace") as ref,
            args.candidate.open(encoding="utf-8", errors="replace") as alt,
        ):
            result = compare_traces(ref, alt)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    report = json.dumps(result, indent=2)
    if args.json_out:
        args.json_out.write_text(report + "\n", "utf-8")
    print(report)
    return int(result["first_mismatch"] is not None)


if __name__ == "__main__":
    raise SystemExit(main())
