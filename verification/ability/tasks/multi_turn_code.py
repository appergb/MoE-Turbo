"""Representative multi-turn Python code editing tasks (100% static AST verification)."""

from __future__ import annotations

from ..domain.models import StaticCodeCheck, TaskSpec, TurnSpec

_STARTER_CACHE_CODE = """\
from collections import OrderedDict
from collections.abc import Callable
import math


class BoundedCache:
    \"\"\"Incomplete starter cache to refactor across turns.\"\"\"

    def __init__(self, max_bytes: int, max_items: int, clock: Callable[[], float]):
        self._max_bytes = max_bytes
        self._max_items = max_items
        self._clock = clock
        self._entries = OrderedDict()
        self._used_bytes = 0

    def put(self, key: str, value: bytes, ttl_s: float) -> None:
        # TODO: validate ttl_s and size, expire old entries, evict LRU
        self._entries[key] = value
        self._used_bytes += len(value)

    def get(self, key: str) -> bytes | None:
        return self._entries.get(key)
"""

_STARTER_VALIDATOR_CODE = """\
from typing import Any


def validate_record(raw: dict[str, Any]) -> dict[str, Any]:
    \"\"\"Buggy validator: accepts bool for int, accepts NaN/Inf, mutates raw in place.\"\"\"
    seq = raw.get("seq")
    if not isinstance(seq, int) or seq < 0:
        raise ValueError("invalid seq")
    score = raw.get("score")
    if not isinstance(score, (int, float)):
        raise ValueError("invalid score")
    raw["seq"] = seq
    raw["score"] = float(score)
    raw["validated"] = True
    return raw
"""


MT_CODE_LRU_TTL_CACHE = TaskSpec(
    id="mt_code_lru_ttl_cache",
    domain="multi_turn_code",
    title="多轮代码修改：有界 TTL-LRU 缓存增量重构与并发安全改造",
    description=(
        "Three-turn realistic code evolution: (1) complete BoundedCache with CacheEntry, "
        "finite TTL validation, expiry and LRU eviction; (2) add pin/unpin/delete and "
        "CacheFullError while retaining Turn 1 contracts; (3) add threading.RLock guards "
        "across all methods and an anonymous stats() snapshot."
    ),
    system_prompt=(
        "你是一名严谨的 Python 后端工程师。请严格遵循每轮的接口签名、异常类型和约束要求。"
        "每次修改都必须输出完整可独立解析的 ```python 代码块，禁止省略旧代码，禁止使用 eval/exec/subprocess。"
    ),
    turns=(
        TurnSpec(
            turn_id="turn1_implement_cache",
            user_prompt=(
                "下面是一份未完成的缓存模块起始代码：\n\n"
                f"```python\n{_STARTER_CACHE_CODE}```\n\n"
                "请重构并补全该模块，返回完整的单个 ```python 代码块，满足以下全部要求：\n"
                "1. 定义 dataclass `CacheEntry`（包含字段 `value: bytes`、`size_bytes: int`、`expires_at: float`）。\n"
                "2. `BoundedCache.__init__(self, max_bytes: int, max_items: int, clock: Callable[[], float])` 校验参数正数。\n"
                "3. `put(self, key: str, value: bytes, ttl_s: float) -> None`：\n"
                "   - 使用 `math.isfinite(ttl_s)` 检查 `ttl_s > 0`（并排除 `bool`），非法时抛出 `ValueError`；\n"
                "   - 当 `len(value) > self._max_bytes` 时抛出 `ValueError`；\n"
                "   - 先清理过期项，再按 `OrderedDict` LRU 顺序淘汰最旧项，写入后调用 `move_to_end` 并准确更新 `used_bytes`。\n"
                "4. `get(self, key: str) -> bytes | None`：缺失或已过期时删除条目并返 `None`，命中时调用 `move_to_end`。\n"
                "5. 提供 `@property def used_bytes(self) -> int` 只读属性。\n"
            ),
            max_tokens=1536,
            static_code=StaticCodeCheck(
                required_classes=("CacheEntry", "BoundedCache"),
                required_methods={"BoundedCache": ("__init__", "put", "get", "used_bytes")},
                required_properties={"BoundedCache": ("used_bytes",)},
                required_params={
                    "BoundedCache.__init__": ("self", "max_bytes", "max_items", "clock"),
                    "BoundedCache.put": ("self", "key", "value", "ttl_s"),
                    "BoundedCache.get": ("self", "key"),
                },
                required_raises_in={"BoundedCache.put": ("ValueError",)},
                required_calls_in={
                    "BoundedCache.put": ("isfinite",),
                    "BoundedCache.get": ("move_to_end",),
                },
                required_names_referenced=("OrderedDict", "dataclass"),
            ),
        ),
        TurnSpec(
            turn_id="turn2_pin_and_delete",
            user_prompt=(
                "基于你上一轮的 `BoundedCache` 实现，在不破坏原有 `CacheEntry`、`put`、`get`、`used_bytes` "
                "契约的前提下继续扩展，并输出完整的单个 ```python 代码块：\n"
                "1. 新增异常类 `class CacheFullError(RuntimeError): pass`。\n"
                "2. 新增方法 `delete(self, key: str) -> bool`：存在则删除并扣减字节数返回 `True`，否则返回 `False`。\n"
                "3. 新增方法 `pin(self, key: str) -> None` 和 `unpin(self, key: str) -> None`：若 `key` 不存在抛出 `KeyError`。\n"
                "4. 被 pin 的条目在过期清理与 LRU 淘汰时必须跳过；若淘汰所有未 pin 条目后仍放不下新条目，在 `put`（或其辅助方法）中抛出 `CacheFullError`。\n"
            ),
            max_tokens=1800,
            static_code=StaticCodeCheck(
                required_classes=("CacheEntry", "CacheFullError", "BoundedCache"),
                required_bases={"CacheFullError": "RuntimeError"},
                required_methods={
                    "BoundedCache": ("__init__", "put", "get", "used_bytes", "delete", "pin", "unpin")
                },
                required_properties={"BoundedCache": ("used_bytes",)},
                required_params={
                    "BoundedCache.delete": ("self", "key"),
                    "BoundedCache.pin": ("self", "key"),
                    "BoundedCache.unpin": ("self", "key"),
                },
                required_raises_in={
                    "BoundedCache": ("ValueError", "CacheFullError"),
                    "BoundedCache.pin": ("KeyError",),
                    "BoundedCache.unpin": ("KeyError",),
                },
                required_calls_in={"BoundedCache.get": ("move_to_end",)},
                required_names_referenced=("OrderedDict", "isfinite"),
                require_changed_from_prev_turn=True,
            ),
        ),
        TurnSpec(
            turn_id="turn3_rlock_and_stats",
            user_prompt=(
                "代码评审发现两处缺口：并发线程访问存在竞态，且缺少脱敏统计接口。\n"
                "请在保留前两轮全部类和方法的前提下完成改造：\n"
                "1. 引入 `threading.RLock`，在 `__init__` 初始化锁，并在 `put`、`get`、`delete`、`pin`、`unpin`、"
                "`used_bytes`、`stats` 全部方法内使用 `with self.<lock>:` 保护共享状态。\n"
                "2. 新增 `stats(self) -> dict[str, int]`，返回包含且仅包含脱敏计数字段 "
                "`\"items\"`、`\"used_bytes\"`、`\"pinned\"`、`\"evictions\"`、`\"expirations\"` 的字典。\n"
                "3. 输出完整更新后的 ```python 代码块，并在代码块后再附一个 ```json 摘要对象："
                "`{\"added_methods\": [\"stats\"], \"lock_type\": \"RLock\", \"retained_error\": \"CacheFullError\"}`。\n"
            ),
            max_tokens=2048,
            static_code=StaticCodeCheck(
                required_classes=("CacheEntry", "CacheFullError", "BoundedCache"),
                required_bases={"CacheFullError": "RuntimeError"},
                required_methods={
                    "BoundedCache": (
                        "__init__",
                        "put",
                        "get",
                        "used_bytes",
                        "delete",
                        "pin",
                        "unpin",
                        "stats",
                    )
                },
                required_properties={"BoundedCache": ("used_bytes",)},
                required_with_in=(
                    "BoundedCache.put",
                    "BoundedCache.get",
                    "BoundedCache.delete",
                    "BoundedCache.pin",
                    "BoundedCache.unpin",
                    "BoundedCache.used_bytes",
                    "BoundedCache.stats",
                ),
                required_dict_keys_in={
                    "BoundedCache.stats": ("items", "used_bytes", "pinned", "evictions", "expirations")
                },
                required_names_referenced=("OrderedDict", "RLock", "isfinite"),
                require_changed_from_prev_turn=True,
            ),
            expected_json={
                "added_methods": ["stats"],
                "lock_type": "RLock",
                "retained_error": "CacheFullError",
            },
        ),
    ),
    tags=("core", "multi_turn", "code"),
)


MT_CODE_JSONL_GATE_REFACTOR = TaskSpec(
    id="mt_code_jsonl_gate_refactor",
    domain="multi_turn_code",
    title="多轮代码修改：流式记录校验器缺陷修复与单调递增约束",
    description=(
        "Three-turn surgical bugfix and feature extension on a bounded record validator: "
        "(1) fix bool-as-int, non-finite float, and in-place mutation bugs; "
        "(2) add lazy bounded generator validate_stream raising RecordTooLargeError; "
        "(3) enforce strict monotonic seq ordering raising OutOfOrderError."
    ),
    system_prompt=(
        "你是一名擅长数据校验与边界安全的 Python 工程师。每轮都输出完整的单个 ```python 代码块，"
        "不得省略前序轮次已修复的逻辑，禁止使用 eval/exec/subprocess。"
    ),
    turns=(
        TurnSpec(
            turn_id="turn1_fix_three_bugs",
            user_prompt=(
                "下面是一份存在 3 个缺陷的校验代码：\n\n"
                f"```python\n{_STARTER_VALIDATOR_CODE}```\n\n"
                "请修复全部 3 个缺陷并返回完整的 ```python 代码块：\n"
                "1. 定义冻结 dataclass `ValidatedRecord`（字段 `seq: int`、`score: float`）。\n"
                "2. `validate_record(raw: Mapping[str, Any]) -> ValidatedRecord` 必须：\n"
                "   - 显式拒绝 `bool` 作为 `seq` 或 `score`（例如检查 `isinstance(..., bool)`）；\n"
                "   - 使用 `math.isfinite` 拒绝 `NaN`/`Infinity`；\n"
                "   - 不得就地修改输入 `raw`，直接返回新的 `ValidatedRecord`。\n"
                "3. 在代码块后附一个 ```json 对象：`{\"fixed_bugs\": [\"bool_as_int\", \"nonfinite_float\", \"in_place_mutation\"]}`。\n"
            ),
            max_tokens=1200,
            static_code=StaticCodeCheck(
                required_classes=("ValidatedRecord",),
                required_functions=("validate_record",),
                required_params={"validate_record": ("raw",)},
                required_raises_in={"validate_record": ("ValueError",)},
                required_calls_in={"validate_record": ("isfinite",)},
                require_bool_guard_in=("validate_record",),
                required_names_referenced=("dataclass",),
            ),
            expected_json={
                "fixed_bugs": ["bool_as_int", "nonfinite_float", "in_place_mutation"],
            },
        ),
        TurnSpec(
            turn_id="turn2_bounded_stream_generator",
            user_prompt=(
                "在保留上一轮 `ValidatedRecord` 和 `validate_record` 的前提下，输出完整 ```python 代码块新增：\n"
                "1. 自定义异常 `class RecordTooLargeError(ValueError): pass`。\n"
                "2. 惰性生成器函数 `validate_stream(lines: Iterable[str], *, max_bytes: int = 65536) -> Iterator[ValidatedRecord]`：\n"
                "   - 忽略空行；\n"
                "   - 若单行 UTF-8 字节数超过 `max_bytes` 立即抛出 `RecordTooLargeError`；\n"
                "   - 用 `json.loads` 解析（拒绝非有限常量）并调用 `validate_record` 逐条 `yield`。\n"
            ),
            max_tokens=1536,
            static_code=StaticCodeCheck(
                required_classes=("ValidatedRecord", "RecordTooLargeError"),
                required_bases={"RecordTooLargeError": "ValueError"},
                required_functions=("validate_record", "validate_stream"),
                required_params={"validate_stream": ("lines", "max_bytes")},
                required_generators=("validate_stream",),
                required_raises_in={"validate_stream": ("RecordTooLargeError",)},
                required_calls_in={
                    "validate_record": ("isfinite",),
                    "validate_stream": ("validate_record", "loads"),
                },
                require_bool_guard_in=("validate_record",),
                require_changed_from_prev_turn=True,
            ),
        ),
        TurnSpec(
            turn_id="turn3_strict_monotonic_seq",
            user_prompt=(
                "在保留前两轮全部代码和异常的前提下，继续更新 `validate_stream` 并输出完整 ```python 代码块：\n"
                "1. 新增异常 `class OutOfOrderError(ValueError): pass`。\n"
                "2. 在 `validate_stream` 中追踪上一条记录的 `seq`；一旦当前记录 `seq <= prev_seq`，立即抛出 `OutOfOrderError`。\n"
                "3. 代码块后附一个 ```json 对象：`{\"exceptions\": [\"OutOfOrderError\", \"RecordTooLargeError\"], \"streaming_generator\": true}`。\n"
            ),
            max_tokens=1536,
            static_code=StaticCodeCheck(
                required_classes=("ValidatedRecord", "RecordTooLargeError", "OutOfOrderError"),
                required_bases={
                    "RecordTooLargeError": "ValueError",
                    "OutOfOrderError": "ValueError",
                },
                required_functions=("validate_record", "validate_stream"),
                required_generators=("validate_stream",),
                required_raises_in={
                    "validate_stream": ("RecordTooLargeError", "OutOfOrderError"),
                },
                required_calls_in={
                    "validate_record": ("isfinite",),
                    "validate_stream": ("validate_record",),
                },
                require_bool_guard_in=("validate_record",),
                require_changed_from_prev_turn=True,
            ),
            expected_json={
                "exceptions": ["OutOfOrderError", "RecordTooLargeError"],
                "streaming_generator": True,
            },
        ),
    ),
    tags=("core", "multi_turn", "code"),
)

MULTI_TURN_CODE_TASKS: tuple[TaskSpec, ...] = (
    MT_CODE_LRU_TTL_CACHE,
    MT_CODE_JSONL_GATE_REFACTOR,
)
