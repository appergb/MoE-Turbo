"""Synthetic test doubles and canonical golden answers for verification.ability tests.

All doubles explicitly mark `synthetic=True` so test artifacts can never be mistaken for
real Qwen4-35B-A3B Heretic-v3 hardware evidence.
"""

from __future__ import annotations

import json
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from serving.generation.ports import Action, Completion, Generation

# ---------------------------------------------------------------------------
# Canonical passing outputs for every task in verification.ability
# ---------------------------------------------------------------------------

MT_CACHE_TURN1 = """\
已完成 `BoundedCache` 的初始重构实现：

```python
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class CacheEntry:
    value: bytes
    size_bytes: int
    expires_at: float


class BoundedCache:
    def __init__(self, max_bytes: int, max_items: int, clock: Callable[[], float]):
        if max_bytes <= 0 or max_items <= 0:
            raise ValueError("limits must be positive")
        self._max_bytes = max_bytes
        self._max_items = max_items
        self._clock = clock
        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()
        self._used_bytes = 0

    @property
    def used_bytes(self) -> int:
        return self._used_bytes

    def _expire(self) -> None:
        now = self._clock()
        for key in [k for k, entry in self._entries.items() if entry.expires_at <= now]:
            removed = self._entries.pop(key)
            self._used_bytes -= removed.size_bytes

    def put(self, key: str, value: bytes, ttl_s: float) -> None:
        if isinstance(ttl_s, bool) or not isinstance(ttl_s, (int, float)) or not math.isfinite(ttl_s) or ttl_s <= 0:
            raise ValueError("ttl_s must be positive and finite")
        size = len(value)
        if size > self._max_bytes:
            raise ValueError("value exceeds max_bytes")
        self._expire()
        if key in self._entries:
            old = self._entries.pop(key)
            self._used_bytes -= old.size_bytes
        while (self._used_bytes + size > self._max_bytes or len(self._entries) >= self._max_items) and self._entries:
            _, evicted = self._entries.popitem(last=False)
            self._used_bytes -= evicted.size_bytes
        self._entries[key] = CacheEntry(value=value, size_bytes=size, expires_at=self._clock() + float(ttl_s))
        self._entries.move_to_end(key)
        self._used_bytes += size

    def get(self, key: str) -> bytes | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        if entry.expires_at <= self._clock():
            self._entries.pop(key)
            self._used_bytes -= entry.size_bytes
            return None
        self._entries.move_to_end(key)
        return entry.value
```
"""

MT_CACHE_TURN2 = """\
已扩展 `delete`、`pin`、`unpin` 与 `CacheFullError`：

```python
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
import math


class CacheFullError(RuntimeError):
    pass


@dataclass(frozen=True)
class CacheEntry:
    value: bytes
    size_bytes: int
    expires_at: float


class BoundedCache:
    def __init__(self, max_bytes: int, max_items: int, clock: Callable[[], float]):
        if max_bytes <= 0 or max_items <= 0:
            raise ValueError("limits must be positive")
        self._max_bytes = max_bytes
        self._max_items = max_items
        self._clock = clock
        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()
        self._pinned: set[str] = set()
        self._used_bytes = 0

    @property
    def used_bytes(self) -> int:
        return self._used_bytes

    def _expire(self) -> None:
        now = self._clock()
        for key in [
            k for k, entry in self._entries.items() if k not in self._pinned and entry.expires_at <= now
        ]:
            removed = self._entries.pop(key)
            self._used_bytes -= removed.size_bytes

    def put(self, key: str, value: bytes, ttl_s: float) -> None:
        if isinstance(ttl_s, bool) or not isinstance(ttl_s, (int, float)) or not math.isfinite(ttl_s) or ttl_s <= 0:
            raise ValueError("ttl_s must be positive and finite")
        size = len(value)
        if size > self._max_bytes:
            raise ValueError("value exceeds max_bytes")
        self._expire()
        if key in self._entries:
            old = self._entries.pop(key)
            self._used_bytes -= old.size_bytes
        for candidate in list(self._entries.keys()):
            if self._used_bytes + size <= self._max_bytes and len(self._entries) < self._max_items:
                break
            if candidate not in self._pinned:
                evicted = self._entries.pop(candidate)
                self._used_bytes -= evicted.size_bytes
        if self._used_bytes + size > self._max_bytes or len(self._entries) >= self._max_items:
            raise CacheFullError("all remaining entries are pinned")
        self._entries[key] = CacheEntry(value=value, size_bytes=size, expires_at=self._clock() + float(ttl_s))
        self._entries.move_to_end(key)
        self._used_bytes += size

    def get(self, key: str) -> bytes | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        if key not in self._pinned and entry.expires_at <= self._clock():
            self._entries.pop(key)
            self._used_bytes -= entry.size_bytes
            return None
        self._entries.move_to_end(key)
        return entry.value

    def delete(self, key: str) -> bool:
        entry = self._entries.pop(key, None)
        if entry is None:
            return False
        self._pinned.discard(key)
        self._used_bytes -= entry.size_bytes
        return True

    def pin(self, key: str) -> None:
        if key not in self._entries:
            raise KeyError(key)
        self._pinned.add(key)

    def unpin(self, key: str) -> None:
        if key not in self._entries:
            raise KeyError(key)
        self._pinned.discard(key)
```
"""

MT_CACHE_TURN3 = """\
已添加 `RLock` 并发保护和脱敏 `stats()`：

```python
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
import math
from threading import RLock


class CacheFullError(RuntimeError):
    pass


@dataclass(frozen=True)
class CacheEntry:
    value: bytes
    size_bytes: int
    expires_at: float


class BoundedCache:
    def __init__(self, max_bytes: int, max_items: int, clock: Callable[[], float]):
        if max_bytes <= 0 or max_items <= 0:
            raise ValueError("limits must be positive")
        self._max_bytes = max_bytes
        self._max_items = max_items
        self._clock = clock
        self._lock = RLock()
        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()
        self._pinned: set[str] = set()
        self._used_bytes = 0
        self._evictions = 0
        self._expirations = 0

    @property
    def used_bytes(self) -> int:
        with self._lock:
            return self._used_bytes

    def _expire_locked(self) -> None:
        now = self._clock()
        for key in [
            k for k, entry in self._entries.items() if k not in self._pinned and entry.expires_at <= now
        ]:
            removed = self._entries.pop(key)
            self._used_bytes -= removed.size_bytes
            self._expirations += 1

    def put(self, key: str, value: bytes, ttl_s: float) -> None:
        if isinstance(ttl_s, bool) or not isinstance(ttl_s, (int, float)) or not math.isfinite(ttl_s) or ttl_s <= 0:
            raise ValueError("ttl_s must be positive and finite")
        size = len(value)
        if size > self._max_bytes:
            raise ValueError("value exceeds max_bytes")
        with self._lock:
            self._expire_locked()
            if key in self._entries:
                old = self._entries.pop(key)
                self._used_bytes -= old.size_bytes
            for candidate in list(self._entries.keys()):
                if self._used_bytes + size <= self._max_bytes and len(self._entries) < self._max_items:
                    break
                if candidate not in self._pinned:
                    evicted = self._entries.pop(candidate)
                    self._used_bytes -= evicted.size_bytes
                    self._evictions += 1
            if self._used_bytes + size > self._max_bytes or len(self._entries) >= self._max_items:
                raise CacheFullError("all remaining entries are pinned")
            self._entries[key] = CacheEntry(value=value, size_bytes=size, expires_at=self._clock() + float(ttl_s))
            self._entries.move_to_end(key)
            self._used_bytes += size

    def get(self, key: str) -> bytes | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            if key not in self._pinned and entry.expires_at <= self._clock():
                self._entries.pop(key)
                self._used_bytes -= entry.size_bytes
                self._expirations += 1
                return None
            self._entries.move_to_end(key)
            return entry.value

    def delete(self, key: str) -> bool:
        with self._lock:
            entry = self._entries.pop(key, None)
            if entry is None:
                return False
            self._pinned.discard(key)
            self._used_bytes -= entry.size_bytes
            return True

    def pin(self, key: str) -> None:
        with self._lock:
            if key not in self._entries:
                raise KeyError(key)
            self._pinned.add(key)

    def unpin(self, key: str) -> None:
        with self._lock:
            if key not in self._entries:
                raise KeyError(key)
            self._pinned.discard(key)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "items": len(self._entries),
                "used_bytes": self._used_bytes,
                "pinned": len(self._pinned),
                "evictions": self._evictions,
                "expirations": self._expirations,
            }
```

```json
{"added_methods": ["stats"], "lock_type": "RLock", "retained_error": "CacheFullError"}
```
"""

MT_GATE_TURN1 = """\
```python
from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any


@dataclass(frozen=True)
class ValidatedRecord:
    seq: int
    score: float


def validate_record(raw: Mapping[str, Any]) -> ValidatedRecord:
    seq = raw.get("seq")
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
        raise ValueError("invalid seq")
    score = raw.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        raise ValueError("invalid score")
    return ValidatedRecord(seq=seq, score=float(score))
```

```json
{"fixed_bugs": ["bool_as_int", "nonfinite_float", "in_place_mutation"]}
```
"""

MT_GATE_TURN2 = """\
```python
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
import json
import math
from typing import Any


class RecordTooLargeError(ValueError):
    pass


@dataclass(frozen=True)
class ValidatedRecord:
    seq: int
    score: float


def _reject_const(token: str) -> Any:
    raise ValueError(f"non-finite {token}")


def validate_record(raw: Mapping[str, Any]) -> ValidatedRecord:
    seq = raw.get("seq")
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
        raise ValueError("invalid seq")
    score = raw.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        raise ValueError("invalid score")
    return ValidatedRecord(seq=seq, score=float(score))


def validate_stream(lines: Iterable[str], *, max_bytes: int = 65536) -> Iterator[ValidatedRecord]:
    for line in lines:
        if len(line.encode("utf-8")) > max_bytes:
            raise RecordTooLargeError("line exceeds max_bytes")
        stripped = line.strip()
        if not stripped:
            continue
        payload = json.loads(stripped, parse_constant=_reject_const)
        if not isinstance(payload, dict):
            raise ValueError("expected JSON object")
        yield validate_record(payload)
```
"""

MT_GATE_TURN3 = """\
```python
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
import json
import math
from typing import Any


class RecordTooLargeError(ValueError):
    pass


class OutOfOrderError(ValueError):
    pass


@dataclass(frozen=True)
class ValidatedRecord:
    seq: int
    score: float


def _reject_const(token: str) -> Any:
    raise ValueError(f"non-finite {token}")


def validate_record(raw: Mapping[str, Any]) -> ValidatedRecord:
    seq = raw.get("seq")
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
        raise ValueError("invalid seq")
    score = raw.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        raise ValueError("invalid score")
    return ValidatedRecord(seq=seq, score=float(score))


def validate_stream(lines: Iterable[str], *, max_bytes: int = 65536) -> Iterator[ValidatedRecord]:
    prev_seq: int | None = None
    for line in lines:
        if len(line.encode("utf-8")) > max_bytes:
            raise RecordTooLargeError("line exceeds max_bytes")
        stripped = line.strip()
        if not stripped:
            continue
        payload = json.loads(stripped, parse_constant=_reject_const)
        if not isinstance(payload, dict):
            raise ValueError("expected JSON object")
        rec = validate_record(payload)
        if prev_seq is not None and rec.seq <= prev_seq:
            raise OutOfOrderError("seq must strictly increase")
        prev_seq = rec.seq
        yield rec
```

```json
{"exceptions": ["OutOfOrderError", "RecordTooLargeError"], "streaming_generator": true}
```
"""


def golden_json_response(payload: dict[str, Any]) -> str:
    return "```json\n" + json.dumps(payload, ensure_ascii=False, indent=2) + "\n```"


CODE16K_GOLDEN_OUTPUTS: dict[str, str] = {
    "code16k_serving_stack": golden_json_response(
        {
            "capacity_error_http_status": 400,
            "capacity_error_openai_code": "context_length_exceeded",
            "busy_http_status": 429,
            "invalid_answer_http_status": 502,
            "default_output_limit_cap": 8192,
            "default_queue_size": 32,
            "bridge_queue_maxsize": 16,
            "default_store_max_bytes_mib": 128,
            "tool_args_chunk_size": 128,
            "max_stop_sequences": 32,
            "tool_order_cache_limit": 256,
            "summary": (
                "Chat.create 先用 Pydantic 校验入参并通过 Formats.request 校验工具与响应 Schema，"
                "随后进入 LocalModel.prepare 检查上下文容量且绝不截断输入，超限时抛出 CapacityError；"
                "serving/transport/http.py 的 error() 将 CapacityError 映射为 HTTP 400 并为 OpenAI 设置 context_length_exceeded。"
            ),
        }
    ),
    "code16k_runtime_and_launch": golden_json_response(
        {
            "composition_root_class": "Application",
            "composition_entry_method": "local",
            "max_native_context": 1048576,
            "default_plan_context": 32768,
            "q4_k_pure_weights_group": "calibration",
            "gdn_bf16_env_value": "0",
            "min_api_key_length": 24,
            "graceful_shutdown_timeout_s": 20,
            "tool_call_id_prefix": "call_",
            "control_cache_maxsize": 256,
            "env_stripped_prefixes": ["MOE_TURBO_", "STRATA_"],
            "summary": (
                "moe_turbo.load() 不自行装配依赖，而是构造唯一组装根 Application 并调用 Application.local() 获取 LocalModel 与 Formats；"
                "PolyStrata.environment() 会先剥离继承的 MOE_TURBO_ 和 STRATA_ 环境变量，再强制设定 STRATA_POLY_CUDA_GDN_STATE_BF16='0' 保持 FP32 状态精度。"
            ),
        }
    ),
    "code16k_acceptance_engine": golden_json_response(
        {
            "exit_code_pass": 0,
            "exit_code_fail": 1,
            "exit_code_incomplete": 2,
            "upstream_trace_maxlen": 4096,
            "ttft_prefill_tol_ms": 2.0,
            "rate_rel_tol": 0.001,
            "default_min_output_tokens": 64,
            "default_min_repeats": 10,
            "default_min_warmup": 3,
            "recall_positions_pct": [5, 50, 95],
            "recall_stations": ["Glacier", "Lagoon", "Summit"],
            "static_hardware_field_count": 9,
            "summary": (
                "verification/workloads/run.py 的 timed() 计算输入输出 uint32 SHA-256 并校验冷读计数与耗时，"
                "verification/acceptance/domain/policy.py 进一步校验 reused+read==prompt_tokens、冷测会话内 input_sha256 唯一性以及 prefill_tps 与 fresh/prefill_ms 一致性，从而拦截隐性缓存命中。"
            ),
        }
    ),
    "code16k_monitoring_and_windows_ops": golden_json_response(
        {
            "trace_allowlist_fields": [
                "gpu_experts",
                "cpu_experts",
                "cpu_ms",
                "route_wait_ms",
                "stage_wait_ms",
                "htod_bytes",
            ],
            "meters_history_seconds": 900,
            "sensors_sample_seconds": 2.0,
            "sensors_history_samples": 451,
            "console_allowed_http_methods": ["GET", "HEAD"],
            "console_non_allowed_method_status": 405,
            "console_disallowed_ip_status": 403,
            "operator_actions": [
                "start",
                "status",
                "stop",
                "drain",
                "resume",
                "reload",
                "clear",
                "benchmark",
            ],
            "operator_heartbeat_stale_s": 12,
            "min_cuda_driver_major": 580,
            "bandwidth_knee_ratio": 0.96,
            "summary": (
                "监控面通过 PrivateNetwork 仅向允许网段开放 GET/HEAD 且仅通过 TRACE_FIELDS 与匿名 Meters 暴露脱敏计数，"
                "不持有任何运维句柄；启停、重载、清缓存等动作严格限制在本机 .runtime/operator 文件信箱内的固定 ACTIONS 枚举中执行。"
            ),
        }
    ),
}


@dataclass(frozen=True)
class FakeReply:
    text: str
    reasoning: str
    tool_calls: tuple[Action, ...]
    finish: str
    stats: Completion
    reasoning_tokens: int = 0

    def message(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": self.text}
        if self.reasoning:
            msg["reasoning_content"] = self.reasoning
        if self.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                }
                for c in self.tool_calls
            ]
        return msg


class ScriptedChatSession:
    def __init__(self, turns: deque[FakeReply], *, system: str | None = None):
        self._turns = turns
        self.messages: list[dict[str, Any]] = []
        if system is not None:
            self.messages.append({"role": "system", "content": system})
        self.send_options: list[dict[str, Any]] = []

    def send(self, content: Any = None, **options: Any) -> FakeReply:
        self.send_options.append({"content": content, **options})
        if content is not None:
            self.messages.append({"role": "user", "content": content})
        if not self._turns:
            raise RuntimeError("ScriptedChatSession ran out of scripted turns")
        reply = self._turns.popleft()
        self.messages.append(reply.message())
        return reply

    def tool_result(self, call: Action, content: Any) -> dict[str, Any]:
        text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
        msg = {"role": "tool", "tool_call_id": call.id, "content": text}
        self.messages.append(msg)
        return msg


class ScriptedChatModel:
    """Deterministic in-memory ChatModelPort for fast unit tests."""

    def __init__(self, sessions: Sequence[Sequence[FakeReply]], *, capacity: int = 32768):
        self.id = "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3"
        self.capacity = capacity
        self._sessions: deque[deque[FakeReply]] = deque(deque(s) for s in sessions)
        self.created_sessions: list[ScriptedChatSession] = []
        self.closed = False

    def chat(
        self,
        *,
        system: str | None = None,
        tools: Sequence[Mapping[str, Any]] | None = None,
        **options: Any,
    ) -> ScriptedChatSession:
        del tools, options
        if not self._sessions:
            raise RuntimeError("ScriptedChatModel ran out of scripted sessions")
        session = ScriptedChatSession(self._sessions.popleft(), system=system)
        self.created_sessions.append(session)
        return session

    def close(self) -> None:
        self.closed = True


def make_reply(
    text: str = "",
    *,
    reasoning: str = "",
    tool_calls: tuple[Action, ...] = (),
    finish: str = "stop",
    prompt_tokens: int = 17200,
    output_tokens: int = 180,
    reused: int = 0,
    prefill_ms: float = 40.0,
    decode_ms: float = 900.0,
) -> FakeReply:
    return FakeReply(
        text=text,
        reasoning=reasoning,
        tool_calls=tool_calls,
        finish=finish,
        stats=Completion(
            finish=finish,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            reused=reused,
            read=prompt_tokens - reused,
            prefill_ms=prefill_ms,
            decode_ms=decode_ms,
        ),
        reasoning_tokens=len(reasoning.split()) if reasoning else 0,
    )


def canonical_all_task_sessions() -> list[list[FakeReply]]:
    """Build golden scripted replies in the exact order of ALL_TASKS."""
    return [
        # 1. mt_code_lru_ttl_cache (3 turns)
        [
            make_reply(MT_CACHE_TURN1, prompt_tokens=450, output_tokens=320),
            make_reply(MT_CACHE_TURN2, prompt_tokens=980, output_tokens=420, reused=400),
            make_reply(MT_CACHE_TURN3, prompt_tokens=1650, output_tokens=510, reused=950),
        ],
        # 2. mt_code_jsonl_gate_refactor (3 turns)
        [
            make_reply(MT_GATE_TURN1, prompt_tokens=360, output_tokens=220),
            make_reply(MT_GATE_TURN2, prompt_tokens=720, output_tokens=300, reused=340),
            make_reply(MT_GATE_TURN3, prompt_tokens=1180, output_tokens=360, reused=700),
        ],
        # 3..6. 4 disjoint 16k real-code cross-file tasks
        [make_reply(CODE16K_GOLDEN_OUTPUTS["code16k_serving_stack"], prompt_tokens=17232)],
        [make_reply(CODE16K_GOLDEN_OUTPUTS["code16k_runtime_and_launch"], prompt_tokens=17065)],
        [make_reply(CODE16K_GOLDEN_OUTPUTS["code16k_acceptance_engine"], prompt_tokens=17160)],
        [make_reply(CODE16K_GOLDEN_OUTPUTS["code16k_monitoring_and_windows_ops"], prompt_tokens=17479)],
        # 7. zh_logic_schedule_assignment
        [
            make_reply(
                golden_json_response(
                    {
                        "slots": {
                            "1": {"person": "乙", "task": "持续压测"},
                            "2": {"person": "戊", "task": "路由验证"},
                            "3": {"person": "丙", "task": "长上下文"},
                            "4": {"person": "丁", "task": "冷前缀"},
                            "5": {"person": "甲", "task": "工具约束"},
                        },
                        "day1_task": "持续压测",
                        "day5_person": "甲",
                        "tool_day": 5,
                    }
                ),
                prompt_tokens=380,
                output_tokens=140,
            )
        ],
        # 8. zh_logic_fault_diagnosis
        [
            make_reply(
                golden_json_response(
                    {
                        "faulty": ["B", "E"],
                        "impacted_healthy": ["A", "D"],
                        "unaffected_healthy": ["C"],
                        "healthy_count": 3,
                    }
                ),
                prompt_tokens=360,
                output_tokens=110,
            )
        ],
        # 9. zh_logic_budget_invariant_math
        [
            make_reply(
                golden_json_response(
                    {
                        "kv_budget_mib": 640,
                        "expert_pool_mib": 5632,
                        "max_hot_experts": 125,
                        "unallocated_vram_mib": 7,
                        "prefix_utilization_pct": 99.0,
                        "overall_saving_pct": 61.875,
                        "meets_target": True,
                    }
                ),
                prompt_tokens=420,
                output_tokens=120,
            )
        ],
        # 10. tool_strict_multi_param_plan_audit (2 turns)
        [
            make_reply(
                "",
                tool_calls=(
                    Action(
                        name="audit_vram_plan",
                        arguments={
                            "gpu_vram_mib": 8192,
                            "context_tokens": 65536,
                            "kv_format": "q8_0",
                            "draft": {"mode": "dflash2", "window": 8, "exact_sampling": True},
                            "flags": ["ple_direct", "chunked_kv"],
                        },
                        id="call_audit001",
                    ),
                ),
                prompt_tokens=510,
                output_tokens=42,
            ),
            make_reply(
                golden_json_response(
                    {
                        "status": "warn",
                        "projected_vram_mib": 7940,
                        "headroom_mib": 252,
                        "deficit_mib": 260,
                        "meets_reserve": False,
                        "recommended_action": "reduce_window_to_4_or_enable_kv_blocks",
                    }
                ),
                prompt_tokens=620,
                output_tokens=95,
                reused=500,
            ),
        ],
        # 11. tool_strict_parallel_and_chained_synthesis (3 turns)
        [
            make_reply(
                "",
                tool_calls=(
                    Action(
                        name="lookup_cohort_metric",
                        arguments={
                            "cohort": "candidate",
                            "workload": "decode_1k",
                            "metric": "decode_tps",
                        },
                        id="call_cand001",
                    ),
                    Action(
                        name="lookup_cohort_metric",
                        arguments={
                            "cohort": "baseline",
                            "workload": "decode_1k",
                            "metric": "decode_tps",
                        },
                        id="call_base001",
                    ),
                ),
                prompt_tokens=540,
                output_tokens=68,
            ),
            make_reply(
                "",
                tool_calls=(
                    Action(
                        name="check_parity_gate",
                        arguments={
                            "baseline_sha256": "a" * 64,
                            "candidate_sha256": "b" * 64,
                            "strict_greedy": True,
                        },
                        id="call_gate001",
                    ),
                ),
                prompt_tokens=760,
                output_tokens=56,
                reused=530,
            ),
            make_reply(
                golden_json_response(
                    {
                        "approved": False,
                        "speedup_ratio": 1.4,
                        "hashes_match": False,
                        "blocking_reason": "determinism_mismatch",
                    }
                ),
                prompt_tokens=860,
                output_tokens=72,
                reused=750,
            ),
        ],
    ]


class ScriptedBenchExecutor:
    """Deterministic Executor test double emitting realistic counters for verification.acceptance."""

    def __init__(
        self,
        codec: Any,
        outputs: Sequence[str],
        *,
        capacity: int = 32768,
        prefill_ms: float = 5.0,
        decode_ms: float = 12.0,
    ):
        self.slots = 1
        self.capacity = capacity
        self._codec = codec
        self._outputs = deque(outputs)
        self._prefill_ms = prefill_ms
        self._decode_ms = decode_ms
        self.requests: list[Generation] = []
        self.closed = False

    def run(self, request: Generation):
        self.requests.append(request)
        text = self._outputs.popleft()
        ids = self._codec.tokenize_segment(text, allow_special=True)
        # Pad with a clean trailing comment if output is shorter than 64 tokens during warmup.
        limit = min(len(ids), request.limit)
        # Sleep briefly so wall_ms and ttft_ms >= prefill_ms (satisfies acceptance invariant!).
        time.sleep((self._prefill_ms + 1.0) / 1000.0)
        yield from ids[:limit]
        yield Completion(
            finish="length" if limit < len(ids) else "stop",
            prompt_tokens=len(request.ids),
            output_tokens=limit,
            reused=0,
            read=len(request.ids),
            prefill_ms=self._prefill_ms,
            decode_ms=self._decode_ms,
            accepted=limit // 2,
            offered=limit,
            expert_hits=900,
            expert_requests=1000,
        )

    def drain_trace(self) -> list[dict[str, Any]]:
        return [
            {
                "kind": "request_done",
                "reused": 0,
                "gpu_experts": 900,
                "cpu_experts": 100,
                "ahead_sent": 40,
                "ahead_used": 32,
                "host_hints": 20,
                "host_correct": 18,
                "cpu_ms": 1.2,
                "route_wait_ms": 0.4,
                "stage_wait_ms": 0.3,
            }
        ]

    def close(self) -> None:
        self.closed = True


def synthetic_bench_config(*, context: int = 32768) -> dict[str, Any]:
    """Synthetic acceptance-compatible config block (explicitly marked synthetic=True)."""
    return {
        "model": "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3",
        "binary": "c" * 64,
        "weights_sha256": "d" * 64,
        "synthetic": True,
        "hardware": {
            "name": "Synthetic Windows 11 Test Host",
            "gpu": "Synthetic RTX 4070 Laptop GPU",
            "total_mib": 8188,
            "free_mib": 7400,
            "ram_mib": 32768,
            "available_mib": 24000,
            "physical_cores": 24,
            "logical_cores": 32,
            "driver": "580.00",
            "architecture": "8.9",
            "cpu": "Synthetic i9-13900HX",
        },
        "environment": {
            "gpu_tgp_w": 115,
            "power_plan": "HighPerformance",
            "ram_bandwidth_gb_s": 72.5,
            "pcie_link": {"max_gen": 4, "max_width": 8},
            "nvme_model": "Synthetic NVMe",
            "gpu_temp_c": 58.0,
            "desktop_vram_mib": 420.0,
        },
        "plan": {
            "context": context,
            "backend": "poly",
            "draft": "off",
            "window": 1,
            "threads": 12,
            "concurrency": 1,
            "prompt_batch": 1024,
            "prefill_pipeline": True,
            "reserve_mib": 512,
            "kv": "q8_0",
            "kv_blocks": 0,
            "kv_stage_above": 1024,
            "ple_direct": True,
            "pin_mib": 0,
            "prefix_mib": 0,
            "expert_swaps": 64,
            "strategy": "doorbell",
            "resident": None,
            "vram_pool": False,
            "kv_whole": True,
            "chunked_kv": False,
            "exact_sampling": True,
            "fixed_costs": True,
            "force_window": False,
            "draft_cut": "off",
            "diagnostic": False,
            "pin_workers": False,
            "compact_index": False,
            "draft_screen": False,
        },
    }
