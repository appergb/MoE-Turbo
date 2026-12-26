"""Fixed, file-disjoint, natural 16k-token code corpora drawn from whitelisted project files.

Zero repeated sample padding, zero file truncation, zero synthetic needle stuffing.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

from ..domain.models import CorpusManifest, CorpusSpec
from ..domain.ports import SourceReaderPort

CORPUS_SERVING_STACK = CorpusSpec(
    id="code16k_serving_stack",
    description="OpenAI/Anthropic serving boundary, LocalModel turn lifecycle, HTTP transport and bounded resource streams",
    files=(
        "serving/generation/ports.py",
        "serving/generation/turn.py",
        "serving/generation/constraints.py",
        "serving/transport/operation.py",
        "serving/transport/http.py",
        "serving/resources/streams.py",
        "serving/resources/store.py",
        "serving/openai/chat.py",
    ),
    min_tokens=16384,
)

CORPUS_RUNTIME_AND_LAUNCH = CorpusSpec(
    id="code16k_runtime_and_launch",
    description="Placement plan, PolyStrata executor adapter, Qwen4 codec/decoder, direct Python API and single composition root",
    files=(
        "inference/placement/plan.py",
        "inference/execute/polystrata.py",
        "inference/execute/tuning.py",
        "models/qwen4_35b_a3b/assets.py",
        "models/qwen4_35b_a3b/codec.py",
        "models/qwen4_35b_a3b/decode.py",
        "moe_turbo/loading.py",
        "moe_turbo/model.py",
        "moe_turbo/chat.py",
        "windows/launch/composition.py",
        "windows/launch/serve.py",
    ),
    min_tokens=16384,
)

CORPUS_ACCEPTANCE_ENGINE = CorpusSpec(
    id="code16k_acceptance_engine",
    description="Workload measurement runner, deterministic recall helper, acceptance models, statistics, policy invariants and CLI",
    files=(
        "verification/workloads/run.py",
        "verification/workloads/session.py",
        "verification/workloads/recall.py",
        "verification/acceptance/domain/models.py",
        "verification/acceptance/domain/ports.py",
        "verification/acceptance/domain/statistics.py",
        "verification/acceptance/domain/policy.py",
        "verification/acceptance/cli.py",
    ),
    min_tokens=16384,
)

CORPUS_MONITORING_AND_WINDOWS_OPS = CorpusSpec(
    id="code16k_monitoring_and_windows_ops",
    description="Read-only trace/metrics console isolation, local Windows maintenance mailbox, hardware sensors and setup selection",
    files=(
        "monitoring/health/trace.py",
        "monitoring/health/meters.py",
        "monitoring/console/api.py",
        "windows/maintenance/operator.py",
        "windows/machine/topology.py",
        "windows/machine/probe.py",
        "windows/machine/measure.py",
        "windows/machine/observe.py",
        "windows/setup/assets.py",
        "windows/setup/selection.py",
        "windows/setup/service.py",
    ),
    min_tokens=16384,
)

ALL_CORPORA: tuple[CorpusSpec, ...] = (
    CORPUS_SERVING_STACK,
    CORPUS_RUNTIME_AND_LAUNCH,
    CORPUS_ACCEPTANCE_ENGINE,
    CORPUS_MONITORING_AND_WINDOWS_OPS,
)


def build_corpus(spec: CorpusSpec, reader: SourceReaderPort) -> tuple[CorpusManifest, str]:
    """Read every whitelisted file whole, verify uniqueness, and compute manifest SHA-256."""
    if len(set(spec.files)) != len(spec.files):
        raise ValueError(f"Corpus {spec.id!r} contains duplicate file paths")
    snapshots = tuple(reader.read_whitelisted(path) for path in spec.files)
    manifest_payload = [
        {"path": snap.rel_path, "sha256": snap.sha256} for snap in snapshots
    ]
    corpus_sha256 = hashlib.sha256(
        json.dumps(manifest_payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    blocks = [
        f"=== FILE: {snap.rel_path} ===\n{snap.content}"
        for snap in snapshots
    ]
    text = "\n\n".join(blocks)
    return (
        CorpusManifest(
            corpus_id=spec.id,
            corpus_sha256=corpus_sha256,
            files=snapshots,
        ),
        text,
    )


def format_corpus_prompt(
    spec: CorpusSpec,
    reader: SourceReaderPort,
    question: str,
) -> tuple[CorpusManifest, str]:
    """Compose a natural-code corpus prompt with unique header and verbatim source files."""
    manifest, corpus_text = build_corpus(spec, reader)
    prompt = (
        f"[Corpus: {spec.id} | Manifest: {manifest.corpus_sha256[:16]} | "
        f"Files: {len(manifest.files)}]\n"
        f"以下是本仓库真实源码切片（完整文件，未截断、无重复填充）。请基于下列源码回答末尾问题。\n\n"
        f"{corpus_text}\n\n"
        f"=== TASK ===\n{question}"
    )
    return manifest, prompt


def attach_rendered_tokens(
    manifest: CorpusManifest,
    rendered_token_count: int,
    *,
    min_tokens: int,
) -> CorpusManifest:
    """Attach exact rendered token count and enforce minimum natural-context floor."""
    if rendered_token_count < min_tokens:
        raise ValueError(
            f"Corpus {manifest.corpus_id!r} rendered to {rendered_token_count} tokens "
            f"(< required floor {min_tokens}); never pad with repeated filler."
        )
    return replace(manifest, rendered_tokens=rendered_token_count)
