"""Stage verified BF16 files in a local reference store without touching the source data."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from models.qwen4_35b_a3b.assets import Asset

INDEX = json.loads(Path(__file__).with_name("weights.json").read_text("utf-8"))
ROOT = Path(".runtime/reference")


def assets(variant):
    family = INDEX[variant]
    for info in family["files"]:
        yield Asset(
            variant,
            family["repo"],
            family["revision"],
            info["rfilename"],
            info["size"],
            info["sha256"],
        )


def metadata(path):
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def stage(variant, sources, *, download=False, root=ROOT):
    from models.qwen4_35b_a3b.assets import prepare

    root.mkdir(parents=True, exist_ok=True)
    stamp = root / "verified.json"
    cache = json.loads(stamp.read_text("utf-8")) if stamp.exists() else {}
    for asset in assets(variant):
        path = asset.path(root)
        prior = cache.get(asset.sha256)
        if not path.exists() and prior:
            base = Path(prior["base"])
            if base.exists() and metadata(base) == prior["stat"]:
                path.parent.mkdir(parents=True, exist_ok=True)
                os.link(base, path)
                prior["stat"] = metadata(base)
        if not path.exists() or not prior or metadata(path) != prior["stat"]:
            prepare(root, asset, sources, download)
        cache[asset.sha256] = {"base": str(path.resolve()), "stat": metadata(path)}
        temp = stamp.with_suffix(".tmp")
        temp.write_text(json.dumps(cache), encoding="utf-8")
        os.replace(temp, stamp)
        print("verified", variant, asset.name, flush=True)


def verified(variant, root=ROOT):
    cache = json.loads((root / "verified.json").read_text("utf-8"))
    result = []
    for asset in assets(variant):
        path = asset.path(root)
        if cache.get(asset.sha256, {}).get("stat") != metadata(path):
            raise ValueError(f"Reference weights need verification: {variant}/{path.name}")
        result.append(path)
    return result


def cases(destination: Path):
    from models.qwen4_35b_a3b.codec import Qwen4Codec
    from verification.workloads.run import TOOLS, token_digest

    codec = Qwen4Codec(Path(".runtime/model"))
    vocab_sha256 = hashlib.sha256(
        Path(".runtime/model/encoder/tiktoken.model").read_bytes()
    ).hexdigest()
    samples = {
        "arithmetic": "Compute 6 times 7. Reply only with the number.",
        "code": "Complete the Python return expression for a non-empty sequence.\n\ndef last(values):\n    return",
        "reasoning": "If the first bus is two minutes late and the second bus arrives exactly seven minutes after it, what is the second arrival time relative to the first scheduled time?",
        "tool": "Use inspect_module on the module named csv_reader.",
        "zh": "请只输出北京所在国家的中文名称。",
    }
    destination.mkdir(exist_ok=True, parents=True)
    with (destination / "inputs.jsonl").open("w", encoding="utf-8") as out:
        for sample_id, text in sorted(samples.items()):
            ids = codec.render(
                [{"role": "user", "content": text}],
                tools=TOOLS if sample_id == "tool" else None,
                effort="off",
            )
            row = {
                "sample_id": sample_id,
                "position": len(ids) - 1,
                "token_ids": ids,
                "input_sha256": token_digest(ids),
                "vocab_sha256": vocab_sha256,
                "vocab_size": codec.bpe.n_vocab,
            }
            (destination / (sample_id + ".ids")).write_text(
                " ".join(map(str, ids)), encoding="ascii"
            )
            print(json.dumps(row), file=out)
    (destination / "expected.txt").write_text("\n".join(sorted(samples)) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["samples", *INDEX])
    parser.add_argument("--reuse", action="append", type=Path, default=[])
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.variant == "samples":
        cases(ROOT / "cases")
    else:
        stage(args.variant, args.reuse, download=args.download)


if __name__ == "__main__":
    main()
