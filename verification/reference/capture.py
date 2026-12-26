"""Collect full vocabulary logits for identical final prompt positions."""

from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import time
from contextlib import closing, nullcontext
from pathlib import Path

from .prepare import ROOT, verified


def record(sample, blob):
    if len(blob) != sample["vocab_size"] * 4:
        raise ValueError("A dense float32 vocabulary row is required")
    return {
        **{k: v for k, v in sample.items() if k != "token_ids"},
        "logits": {
            "encoding": "base64",
            "dtype": "float32",
            "data": base64.b64encode(blob).decode("ascii"),
        },
    }


def native(exe, case, kv, group="weights"):
    from models.qwen4_35b_a3b.assets import group_assets

    model = group_assets(group)[0].path(Path(".runtime/model"))
    cases = ROOT / "cases"
    out = ROOT / (f"candidate-{group}-{kv}-" + case["sample_id"])
    out.mkdir(exist_ok=True)
    args = [
        str(exe),
        str(model),
        "--tokens-file",
        str(cases / (case["sample_id"] + ".ids")),
        "--format",
        "raw",
        "--out",
        str(out),
        "--kv",
        kv,
        "--eval-from",
        str(case["position"]),
        "--eval-count",
        "1",
        "--tail-skip",
        "0",
        "--defer-rank",
        "off",
    ]
    env = {
        k: v for k, v in os.environ.items() if not k.upper().startswith(("STRATA_", "MOE_TURBO_"))
    }
    env.update(
        STRATA_FREEZE_EXPERTS="1",
        STRATA_POLY_MIRROR="0",
        STRATA_POLY_IDX_POOL_FP16="0",
        STRATA_POLY_CUDA_GDN_STATE_BF16="0",
    )
    subprocess.run(args, env=env, check=True)
    rows = list(out.glob("*.f32"))
    if len(rows) != 1:
        raise RuntimeError("Native reference adapter returned an unexpected number of rows")
    return rows[0].read_bytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "variant",
        choices=(
            "official_bf16",
            "official_fp16",
            "heretic_bf16",
            "heretic_fp16",
            "candidate",
            "llama-cpu",
            "llama-vulkan",
            "llama-cuda",
        ),
    )
    parser.add_argument("--quantization", choices=("ud-q4-k-xl", "q4-k-pure"), default="ud-q4-k-xl")
    parser.add_argument("--kv", choices=("fp16", "q8_0", "k8v4"), default="q8_0")
    parser.add_argument("--exe", type=Path, default=Path("build/native/poly_logits_dump.exe"))
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = [
        json.loads(line) for line in (ROOT / "cases/inputs.jsonl").read_text("utf-8").splitlines()
    ]
    if args.only and set(args.only) - {r["sample_id"] for r in rows}:
        parser.error("Unknown reference case")
    output = args.out or ROOT / (args.variant + ".jsonl")
    group = "calibration" if args.quantization == "q4-k-pure" else "weights"
    if args.variant == "candidate":
        from windows.launch.composition import Application

        Application(Path.cwd()).verify(group)
        model = nullcontext()
    elif args.variant.startswith("llama-"):
        from inference.placement.plan import Plan
        from windows.launch.composition import Application

        context = max(2048, max(len(row["token_ids"]) for row in rows))
        plan = Plan(
            context=context,
            backend=args.variant,
            quantization=args.quantization,
            draft="off",
            window=1,
            kv=args.kv,
            prompt_batch=256,
            threads=args.threads,
            strategy="baseline",
            expert_swaps=0,
        )
        model = closing(Application(Path.cwd()).executor(plan, args.variant))
    else:
        from .transformers_cpu import FrozenReference

        files = verified("heretic_bf16" if args.variant.startswith("heretic_") else "official_bf16")
        model = FrozenReference(
            Path(".runtime/model/encoder/config.json"),
            files,
            args.variant.endswith("_fp16"),
            args.threads,
        )
    with model as engine, output.open("x", encoding="utf-8") as handle:
        for sample in rows:
            if args.only and sample["sample_id"] not in args.only:
                continue
            start = time.monotonic()
            if args.variant.startswith("llama-"):
                values = engine.last_logits(sample["token_ids"])
            elif engine is None:
                values = native(args.exe, sample, args.kv, group)
            else:
                values = engine.run(sample["token_ids"])
            print(json.dumps(record(sample, values)), file=handle, flush=True)
            print(
                args.variant,
                sample["sample_id"],
                round(time.monotonic() - start, 2),
                "s",
                flush=True,
            )


if __name__ == "__main__":
    main()
