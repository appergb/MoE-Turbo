"""Central registry and suite selection for capability acceptance tasks."""

from __future__ import annotations

from collections.abc import Sequence

from ..domain.models import TaskSpec
from .multi_turn_code import MULTI_TURN_CODE_TASKS
from .repo_cross_file import REPO_CROSS_FILE_TASKS
from .strict_tools import STRICT_TOOL_TASKS
from .zh_reasoning import ZH_REASONING_TASKS

ALL_TASKS: tuple[TaskSpec, ...] = (
    *MULTI_TURN_CODE_TASKS,
    *REPO_CROSS_FILE_TASKS,
    *ZH_REASONING_TASKS,
    *STRICT_TOOL_TASKS,
)

_BY_ID: dict[str, TaskSpec] = {task.id: task for task in ALL_TASKS}
if len(_BY_ID) != len(ALL_TASKS):  # pragma: no cover - static module invariant
    raise RuntimeError("Duplicate task IDs in verification.ability.tasks.registry")

SUITES: dict[str, tuple[TaskSpec, ...]] = {
    "all": ALL_TASKS,
    "core": ALL_TASKS,
    "code16k": tuple(t for t in ALL_TASKS if t.benchmark_eligible),
    "multi_turn_code": MULTI_TURN_CODE_TASKS,
    "repo_cross_file": REPO_CROSS_FILE_TASKS,
    "zh_reasoning": ZH_REASONING_TASKS,
    "strict_tools": STRICT_TOOL_TASKS,
}


def get_task(task_id: str) -> TaskSpec:
    try:
        return _BY_ID[task_id]
    except KeyError as exc:
        raise ValueError(f"Unknown capability task: {task_id!r}") from exc


def select_tasks(
    *,
    suite: str = "all",
    task_ids: Sequence[str] | None = None,
) -> tuple[TaskSpec, ...]:
    """Resolve an ordered, deduplicated list of TaskSpec instances."""
    if task_ids:
        seen: set[str] = set()
        selected: list[TaskSpec] = []
        for tid in task_ids:
            task = get_task(tid)
            if task.id not in seen:
                seen.add(task.id)
                selected.append(task)
        return tuple(selected)
    if suite not in SUITES:
        raise ValueError(
            f"Unknown suite {suite!r}; valid suites: {', '.join(sorted(SUITES))}"
        )
    return SUITES[suite]
