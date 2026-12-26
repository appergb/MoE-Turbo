"""Rank the largest GPU kernel spans. These measurements include profiler overhead."""

import argparse
import json
from pathlib import Path

from .report import aggregate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--phase", choices=("prefill", "decode"), default="decode")
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    with args.log.open(encoding="utf-8", errors="replace") as reader:
        data = aggregate(reader, skip=args.skip, phase=args.phase)
    if args.json_out:
        args.json_out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", "utf-8")
    print("CUPTI diagnostic timing only", args.phase)
    unit = "us_per_read_token" if args.phase == "prefill" else "us_per_output_token"
    print("kernel_union_ms", data["kernel_union_ms"], "no_kernel_ms", data["no_kernel_ms"])
    print("  calls    ms/sum   us/token    mean_us       kernel")
    for row in data["kernels"][: args.top]:
        print(
            f"{row['calls']:7} {row['kernel_ms']:9.1f} {row[unit]:10.2f} "
            f"{row['mean_us']:10.2f}  {row['name'][:126]}"
        )


if __name__ == "__main__":
    main()
