"""Stage a pinned upstream tree and apply isolated source overlays without resetting user edits."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = tomllib.loads((ROOT / "upstream/polystrata.toml").read_text("utf-8"))


def git(directory: Path, *args: str, check=True) -> subprocess.CompletedProcess:
    # Archive builds can live below a parent Git repository. Git must resolve
    # patch paths relative to the supplied tree even when it has no .git folder.
    env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(directory.resolve().parent)}
    return subprocess.run(
        ["git", "-C", str(directory), "-c", "core.autocrlf=input", *args],
        check=check,
        text=True,
        capture_output=True,
        env=env,
    )


def checkout(directory: Path) -> None:
    if not directory.exists():
        directory.mkdir(parents=True)
    if not (directory / ".git").exists():
        if any(directory.iterdir()):
            raise ValueError("Use an empty destination or specify --from-archive")
        git(directory, "init", "--quiet")
        git(directory, "config", "core.autocrlf", "false")
    head = git(directory, "rev-parse", "--verify", "HEAD", check=False)
    if head.returncode != 0:
        git(directory, "fetch", "--no-tags", "--depth=1", LOCK["repository"], LOCK["revision"])
        git(directory, "switch", "--quiet", "--detach", LOCK["revision"])
    if git(directory, "rev-parse", "HEAD").stdout.strip() != LOCK["revision"]:
        raise ValueError("Unexpected upstream revision. Refusing to overwrite an existing tree.")


def patches() -> list[tuple[Path, dict[str, str]]]:
    names = [
        ("expert-pipeline", "inputs"),
        ("expert-compute", "compute_inputs"),
        ("dispatch", "dispatch_inputs"),
        ("residency", "residency_inputs"),
        ("workers", "worker_inputs"),
        ("cold-team", "cold_team_inputs"),
        ("speculation", "speculation_inputs"),
        ("draft-vocabulary", "draft_vocabulary_inputs"),
        ("temporal-video", "vision_inputs"),
        ("kv-prefetch", "kv_inputs"),
        ("kv-read", "kv_read_inputs"),
        ("expert-handoff", "expert_handoff_inputs"),
        ("history-proposals", "history_proposals_inputs"),
        ("q8-projection", "q8_projection_inputs"),
        ("expert-stripes", "expert_stripes_inputs"),
        ("kv-lifecycle", "kv_lifecycle_inputs"),
        ("q4-tiles", "q4_tiles_inputs"),
        ("prefill-weight-pages", "prefill_weight_pages_inputs"),
        ("kv-layer-read", "kv_layer_read_inputs"),
        ("kernel-observation", "kernel_observation_inputs"),
        ("branch-verification", "branch_verification_inputs"),
        ("gdn-prefill", "gdn_prefill_inputs"),
        ("gdn-observation", "gdn_observation_inputs"),
        ("aggregate-transfer", "aggregate_transfer_inputs"),
        ("cold-runahead", "cold_runahead_inputs"),
        ("windows-bigobj", "windows_bigobj_inputs"),
        ("kv-stripe", "kv_stripe_inputs"),
        ("async-memory", "async_memory_inputs"),
        ("gdn-striped", "gdn_striped_inputs"),
        ("striped-observations", "striped_observations_inputs"),
        ("branch-probe", "branch_probe_inputs"),
        ("bell-return", "bell_return_inputs"),
        ("aggregate-fallback", "aggregate_fallback_inputs"),
        ("short-rows", "short_rows_inputs"),
        ("bell-host-cost", "bell_host_cost_inputs"),
        ("prefill-gather", "prefill_gather_inputs"),
        ("cold-wave", "cold_wave_inputs"),
        ("shutdown-join", "shutdown_join_inputs"),
        ("residual-prefill", "residual_prefill_inputs"),
        ("residual-observations", "residual_observations_inputs"),
        ("frozen-headroom", "frozen_headroom_inputs"),
        ("wave-observation", "wave_observation_inputs"),
        ("residency-epoch", "residency_epoch_inputs"),
        ("residual-window", "residual_window_inputs"),
        ("branch-alignment", "branch_alignment_inputs"),
        ("router-lens", "router_lens_inputs"),
        ("verify-q8", "verify_q8_inputs"),
        ("kv-anticipation", "kv_anticipation_inputs"),
        ("residency-bootstrap", "residency_bootstrap_inputs"),
        ("branch-commit", "branch_commit_inputs"),
        ("early-dispatch", "early_dispatch_inputs"),
        ("prefill-streaming", "prefill_streaming_inputs"),
        ("cold-balance", "cold_balance_inputs"),
        ("kv-claim", "kv_claim_inputs"),
        ("kv-body-prefetch", "kv_body_prefetch_inputs"),
        ("active-rows", "active_rows_inputs"),
        ("cold-drain", "cold_drain_inputs"),
        ("residency-reclaim", "residency_reclaim_inputs"),
        ("branch-divergence", "branch_divergence_inputs"),
        ("cold-pairs", "cold_pairs_inputs"),
        ("stream-parity", "stream_parity_inputs"),
        ("branch-logits", "branch_logits_inputs"),
        ("cold-pages", "cold_pages_inputs"),
        ("gr-bell-bridge", "gr_bell_bridge_inputs"),
        ("front-l2-warm", "front_l2_warm_inputs"),
        ("branch-solo", "branch_solo_inputs"),
        ("verify-q8-local", "verify_q8_local_inputs"),
        ("ple-parallel", "ple_parallel_inputs"),
        ("cold-q5k-opt", "cold_q5k_opt_inputs"),
        ("ple-open-order", "ple_open_order_inputs"),
    ]
    result = []
    for feature, key in names:
        inputs = LOCK[key]
        if key == "inputs":
            inputs = {"engine/src/poly/" + name: sha for name, sha in inputs.items()}
        result.append((ROOT / "upstream/patches" / (feature + ".patch"), inputs))
    return result


def stage_sources(directory: Path, layers: list[tuple[Path, dict[str, str]]]) -> None:
    """Validate overlapping patches in a private tree before publishing any changes."""
    files = sorted({name for _, inputs in layers for name in inputs})
    with tempfile.TemporaryDirectory(dir=directory.parent) as work:
        stage = Path(work)
        original = {}
        for name in files:
            raw = (directory / name).read_bytes()
            original[name] = raw
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            (stage / name).write_bytes(raw.replace(b"\r\n", b"\n"))
        # A later patch may replace lines from an earlier one. Unwind an
        # already staged prefix in reverse order, always on the private copy.
        for patch, _ in reversed(layers):
            git(stage, "apply", "--reverse", "--whitespace=nowarn", str(patch), check=False)
        for patch, inputs in layers:
            for name, expected in inputs.items():
                data = (stage / name).read_bytes().replace(b"\r\n", b"\n")
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError(
                        f"{name} diverged before {patch.name}. Preserve edits before upgrading."
                    )
            git(stage, "apply", "--whitespace=error", str(patch))
        changes = [
            name
            for name in files
            if (stage / name).read_bytes() != original[name].replace(b"\r\n", b"\n")
        ]
        if any((directory / name).read_bytes() != raw for name, raw in original.items()):
            raise ValueError("Upstream sources changed during staging, leaving edits untouched")
        for name in changes:
            dest = directory / name
            shutil.copymode(dest, stage / name)
            (stage / name).replace(dest)


def native_bindings():
    """Map feature-owned sources to the pinned engine's include names."""
    experts = ROOT / "inference/experts"
    compute = experts / "compute"
    for src in (
        ROOT / "windows/machine/worker_tail.hpp",
        ROOT / "inference/prefill/standby.hpp",
        experts / "pipeline.hpp",
        experts / "host_tiles.hpp",
        experts / "pinning.hpp",
        experts / "scheduling/reserve.hpp",
        experts / "scheduling/team.hpp",
        experts / "scheduling/wave.hpp",
        experts / "residency/history.hpp",
        experts / "residency/allocation.hpp",
        experts / "dispatch/publish.cuh",
        experts / "dispatch/handoff.hpp",
        experts / "dispatch/returned.hpp",
        experts / "dispatch/returned.cuh",
        experts / "dispatch/cost.hpp",
    ):
        yield src, Path("moe_turbo_" + src.name)
    for src in sorted(compute.rglob("cpu_q*k_compute.*")):
        if src.suffix in (".hpp", ".inc"):
            yield src, Path(src.name)
    for folder, prefix, headers in (
        ("projection", "q8_projection", ("policy.hpp",)),
        ("tiles", "q4_tiles", ("policy.hpp", "layout.hpp")),
        ("short_rows", "short_rows", ("policy.hpp", "codec.hpp")),
    ):
        yield compute / folder / f"{prefix}.cuh", Path(f"moe_turbo_{prefix}.cuh")
        for name in headers:
            yield compute / folder / name, Path(f"moe_turbo_{prefix}_{name}")
    for family in ("gdn", "striped_gdn"):
        for name in ("policy.hpp", "kernels.cuh"):
            yield ROOT / "inference/prefill" / family / name, Path(family) / name
    for name in ("policy.hpp", "launch.hpp", "fill.cuh"):
        yield ROOT / "inference/kv/advance" / name, Path(f"moe_turbo_kv_{name}")
    for package in (
        "speculation",
        "prefill/ple",
        "prefill/aggregate",
        "prefill/streaming",
        "prefill/gather",
        "prefill/residual",
        "experts/runahead",
        "experts/prefetch/pages",
        "experts/lens",
        "experts/early_dispatch",
        "experts/gr_bell_bridge",
        "experts/compute/active_rows",
        "experts/balance",
        "experts/drain",
        "experts/compute/pairs",
        "experts/compute/q5k_opt",
        "kv/anticipation",
        "experts/residency/epoch",
        "experts/residency/bootstrap",
        "experts/residency/reclaim",
    ):
        for src in sorted((ROOT / "inference" / package).rglob("*")):
            if src.suffix in (".hpp", ".cuh", ".inc"):
                yield src, src.relative_to(ROOT)
    for feature in ("cold", "spill"):
        for src in sorted((ROOT / "inference/kv" / feature).iterdir()):
            if src.suffix in (".hpp", ".cpp", ".inc"):
                yield src, src.relative_to(ROOT)


def overlay(directory: Path) -> None:
    poly = directory / "engine/src/poly"
    bindings = {}
    for src, dest in native_bindings():
        key = dest.as_posix().casefold()
        if key in bindings:
            raise ValueError(f"Duplicate Windows engine include path: {dest}")
        if not src.is_file():
            raise FileNotFoundError(src)
        bindings[key] = (src, poly / dest)
    stage_sources(directory, patches())
    for src, dest in bindings.values():
        if not dest.exists() or src.read_bytes() != dest.read_bytes():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / ".work/upstream/polystrata")
    parser.add_argument("--from-archive", action="store_true")
    parser.add_argument("--stock", action="store_true")
    args = parser.parse_args()
    try:
        if not args.from_archive:
            checkout(args.directory)
        if not args.stock:
            overlay(args.directory)
    except subprocess.CalledProcessError as exc:
        raise SystemExit(exc.stderr) from exc
    print(LOCK["revision"], args.directory)


if __name__ == "__main__":
    main()
