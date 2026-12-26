"""Shared rendering for timings and same-input numerical probes."""

from __future__ import annotations

from typing import Any

from verification.workloads.run import PromptCodec

from ..domain.models import CorpusManifest, TaskSpec
from ..domain.ports import SourceReaderPort
from .builder import attach_rendered_tokens, format_corpus_prompt


def render_benchmark_input(
    task: TaskSpec, reader: SourceReaderPort, codec: PromptCodec, effort: str
) -> tuple[CorpusManifest, list[int]]:
    if not task.benchmark_eligible or task.corpus is None or len(task.turns) != 1:
        raise ValueError(
            f"Task {task.id!r} is not a single-turn benchmark-eligible 16k corpus task"
        )
    turn_spec = task.turns[0]
    if turn_spec.user_prompt is None:
        raise ValueError(f"Task {task.id!r} missing user prompt")
    manifest, prompt_text = format_corpus_prompt(task.corpus, reader, turn_spec.user_prompt)
    messages: list[dict[str, Any]] = []
    if task.system_prompt:
        messages.append({"role": "system", "content": task.system_prompt})
    messages.append({"role": "user", "content": prompt_text})
    ids = codec.render(messages, None, effort)
    manifest = attach_rendered_tokens(manifest, len(ids), min_tokens=task.corpus.min_tokens)
    return manifest, ids
