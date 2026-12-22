"""Reproducible end-to-end Agent workload benchmark for the Responses API.

The benchmark deliberately uses the public HTTP contract. It records evidence
for each request and leaves quality judgments in the result file for review.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path


MODEL = "Qwen4-35B-A3B"
DEFAULT_TASKS = ("coding", "reasoning", "tool_call", "long_context")


class ApiError(RuntimeError):
    def __init__(self, status: int, body: str):
        super().__init__(f"HTTP {status}: {body[:300]}")
        self.status = status
        self.body = body


class ResponsesClient:
    def __init__(self, base_url: str, api_key: str, timeout: float):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(self, method: str, path: str, payload=None):
        headers = {"Authorization": f"Bearer {self.api_key}"}
        data = None
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            self.base_url + path, data=data, headers=headers, method=method
        )
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                return response.status, dict(response.headers), response.read()
        except urllib.error.HTTPError as exc:
            raise ApiError(exc.code, exc.read().decode("utf-8", "replace")) from None

    def count_input(self, value: str, *, session: str = "") -> int:
        status, _, raw = self.request(
            "POST",
            "/v1/responses/input_tokens",
            {"model": MODEL, "input": value, "prompt_cache_key": session},
        )
        if status != 200:
            raise ApiError(status, raw.decode("utf-8", "replace"))
        return int(json.loads(raw)["input_tokens"])

    def metrics(self) -> dict:
        status, _, raw = self.request("GET", "/v1/metrics")
        if status != 200:
            raise ApiError(status, raw.decode("utf-8", "replace"))
        return json.loads(raw)

    def capabilities(self) -> dict:
        status, _, raw = self.request("GET", "/v1/capabilities")
        if status != 200:
            raise ApiError(status, raw.decode("utf-8", "replace"))
        return json.loads(raw)

    def response(self, payload: dict) -> tuple[dict, float, float | None, list[dict]]:
        started = time.perf_counter()
        status, headers, raw = self.request("POST", "/v1/responses", payload)
        elapsed = time.perf_counter() - started
        if status != 200:
            raise ApiError(status, raw.decode("utf-8", "replace"))
        if not payload.get("stream"):
            return json.loads(raw), elapsed, None, []
        events = parse_sse(raw)
        first_event = None
        for item in events:
            if first_event is None and item.get("type") in (
                "response.reasoning_text.delta",
                "response.output_text.delta",
                "response.function_call_arguments.delta",
            ):
                first_event = time.perf_counter() - started
        completed = next(
            (event.get("response") for event in reversed(events) if event.get("type") in (
                "response.completed", "response.incomplete", "response.failed"
            )),
            None,
        )
        if completed is None:
            raise RuntimeError("stream ended without a terminal Responses event")
        response_ids = {
            event.get("response", {}).get("id")
            for event in events
            if isinstance(event.get("response"), dict) and event["response"].get("id")
        }
        if len(response_ids) > 1:
            raise RuntimeError("SSE response IDs were inconsistent")
        if not any(event.get("type") == "response.created" for event in events):
            raise RuntimeError("SSE stream omitted response.created")
        terminal = [event for event in events if event.get("type") in (
            "response.completed", "response.incomplete", "response.failed"
        )]
        if len(terminal) != 1:
            raise RuntimeError("SSE stream did not contain exactly one terminal event")
        completed.setdefault("_request_id", headers.get("X-Request-Id"))
        return completed, elapsed, first_event, events


def parse_sse(raw: bytes) -> list[dict]:
    """Parse SSE data fields without silently dropping multi-line events."""
    events = []
    for block in raw.decode("utf-8", "replace").replace("\r\n", "\n").split("\n\n"):
        data = []
        for line in block.splitlines():
            if line.startswith("data:"):
                data.append(line[5:].lstrip())
        if not data:
            continue
        payload = "\n".join(data)
        if payload == "[DONE]":
            continue
        item = json.loads(payload)
        if not isinstance(item, dict):
            raise RuntimeError("SSE data event was not a JSON object")
        events.append(item)
    return events


def hash_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def percentile(values: list[float], percentile_value: float) -> float | None:
    """Return a linearly interpolated percentile, or None for no samples."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile_value
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def summarize_results(results: list[dict], wall_clock_seconds: float) -> dict:
    """Build additive batch metrics from per-request result records."""
    total = len(results)
    failures = sum(1 for result in results if result.get("error"))
    latencies = [
        result["elapsed_seconds"]
        for result in results
        if isinstance(result.get("elapsed_seconds"), (int, float))
        and not result.get("error")
    ]
    output_tokens = sum(
        result["output_tokens"]
        for result in results
        if isinstance(result.get("output_tokens"), (int, float))
    )
    wall = max(wall_clock_seconds, 0.0)
    return {
        "wall_clock_seconds": wall_clock_seconds,
        "requests": total,
        "successful_requests": total - failures,
        "failed_requests": failures,
        "requests_per_second": total / wall if wall else None,
        "output_tokens": output_tokens,
        "output_tokens_per_second": output_tokens / wall if wall else None,
        "failure_rate": failures / total if total else 0.0,
        "latency_seconds": {
            "p50": percentile(latencies, 0.50),
            "p95": percentile(latencies, 0.95),
            "p99": percentile(latencies, 0.99),
            "sample_count": len(latencies),
        },
    }


def result_record(
    *,
    task: str,
    session: str,
    response: dict | None,
    elapsed: float | None,
    ttft: float | None,
    error: str | None = None,
    context_tokens: int | None = None,
    target_tokens: int | None = None,
    events: int = 0,
):
    usage = (response or {}).get("usage") or {}
    local = (response or {}).get("local_metrics") or {}
    output = (response or {}).get("output") or []
    text_parts = []
    calls = []
    for item in output:
        if item.get("type") == "message":
            text_parts.extend(
                part.get("text", "") for part in item.get("content", []) if isinstance(part, dict)
            )
        elif item.get("type") == "function_call":
            calls.append(item.get("name"))
    text = "".join(text_parts)
    measurement_errors = []
    if usage.get("input_tokens") is not None:
        cached_value = (usage.get("input_tokens_details") or {}).get("cached_tokens")
        if not isinstance(cached_value, int) or not 0 <= cached_value <= usage["input_tokens"]:
            measurement_errors.append("cached_tokens_missing_or_invalid")
    return {
        "task": task,
        "session": session,
        "context_tokens": context_tokens,
        "target_tokens": target_tokens,
        "status": (response or {}).get("status"),
        "finish": local.get("finish_reason") or local.get("finish"),
        "error": error,
        "elapsed_seconds": elapsed,
        "ttft_seconds": ttft,
        "decode_tps": local.get("decode_tps"),
        "prefill_ms": local.get("engine_prefill_ms"),
        "input_tokens": usage.get("input_tokens"),
        "cached_tokens": (usage.get("input_tokens_details") or {}).get("cached_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "measurement_errors": measurement_errors,
        "local_metrics": local,
        "events": events,
        "tool_calls": calls,
        "output_sha256": hash_text(text) if text else None,
        "output_preview": text[:500] if text else None,
        "response_id": (response or {}).get("id"),
    }


def long_context(client: ResponsesClient, target: int, session: str) -> tuple[str, int, str]:
    needle = f"QWEN_NEEDLE_{hashlib.sha256(session.encode()).hexdigest()[:12]}"
    unit = "The repository contains a stable module boundary and an explicit testable contract. "
    # The chat template overhead makes a one-unit count a poor estimate for a
    # repeated body. Grow the upper bound from a real request until it brackets
    # the target, then binary-search the largest accepted body. This keeps 1M
    # runs from silently stopping around three quarters of the requested size.
    suffix = f"\nThe exact marker is {needle}. Repeat it in your final answer."

    def body(repeats: int) -> str:
        return unit * repeats + suffix

    low = 0
    high = max(1, target // max(1, client.count_input(unit, session=session)))
    best_body = body(0)
    best_count = client.count_input(best_body, session=session)
    while True:
        candidate = body(high)
        count = client.count_input(candidate, session=session)
        if count > target:
            break
        low = high
        best_body, best_count = candidate, count
        high *= 2
    while low <= high:
        middle = (low + high) // 2
        candidate = body(middle)
        count = client.count_input(candidate, session=session)
        if count <= target:
            best_body, best_count = candidate, count
            low = middle + 1
        else:
            high = middle - 1
    return best_body, best_count, needle


def run_task(
    client: ResponsesClient,
    task: str,
    session: str,
    context_target: int | None,
    capacity: int | None = None,
):
    try:
        if task == "coding":
            payload = {
                "model": MODEL,
                "input": "Write a Python function merge_intervals(intervals) that merges overlapping inclusive integer intervals. Return only code and include two compact assertions.",
                "reasoning": {"effort": "high"},
                "stream": True,
                "store": True,
                "prompt_cache_key": session,
                "max_output_tokens": 1200,
            }
            response, elapsed, ttft, events = client.response(payload)
            text = json.dumps(response, ensure_ascii=False)
            quality = {"has_function": "merge_intervals" in text, "has_assert": "assert" in text}
            record = result_record(task=task, session=session, response=response, elapsed=elapsed, ttft=ttft, events=len(events))
            record["quality_checks"] = quality
            return record

        if task == "reasoning":
            payload = {
                "model": MODEL,
                "input": "A box contains 17 red, 23 blue, and 11 green tokens. Remove 4 red and twice as many blue as green. How many remain? Explain the arithmetic briefly and end with the integer.",
                "reasoning": {"effort": "high", "summary": "concise"},
                "stream": True,
                "store": True,
                "prompt_cache_key": session,
                "max_output_tokens": 800,
            }
            response, elapsed, ttft, events = client.response(payload)
            record = result_record(task=task, session=session, response=response, elapsed=elapsed, ttft=ttft, events=len(events))
            record["quality_checks"] = {"contains_answer": "25" in json.dumps(response, ensure_ascii=False)}
            return record

        if task == "tool_call":
            tool = {
                "type": "function",
                "name": "get_clock",
                "description": "Return the current UTC clock value.",
                "parameters": {"type": "object", "properties": {}},
                "strict": True,
            }
            first, decision_elapsed, decision_ttft, events = client.response(
                {
                    "model": MODEL,
                    "input": "Use get_clock and then state the time.",
                    "reasoning": {"effort": "none"},
                    "tools": [tool],
                    "tool_choice": {"type": "function", "name": "get_clock"},
                    "max_tool_calls": 1,
                    "stream": True,
                    "store": True,
                    "prompt_cache_key": session,
                }
            )
            calls = [item for item in first.get("output", []) if item.get("type") == "function_call"]
            if not calls:
                record = result_record(task=task, session=session, response=first, elapsed=decision_elapsed, ttft=decision_ttft, events=len(events))
                record["quality_checks"] = {"tool_call_emitted": False}
                return record
            call = calls[0]
            second, elapsed2, ttft2, events2 = client.response(
                {
                    "model": MODEL,
                    "previous_response_id": first["id"],
                    "input": [{"type": "function_call_output", "call_id": call["call_id"], "output": json.dumps({"utc": "2026-01-01T00:00:00Z"})}],
                    "stream": True,
                    "store": True,
                    "prompt_cache_key": session,
                    "max_output_tokens": 300,
                }
            )
            record = result_record(task=task, session=session, response=second, elapsed=decision_elapsed + elapsed2, ttft=decision_ttft, events=len(events) + len(events2))
            record["tool_spans"] = {
                "decision_elapsed_seconds": decision_elapsed,
                "decision_ttft_seconds": decision_ttft,
                "tool_result_elapsed_seconds": elapsed2,
                "tool_result_ttft_seconds": ttft2,
                "agent_wall_time_seconds": decision_elapsed + elapsed2,
            }
            record["quality_checks"] = {"tool_call_emitted": True, "tool_result_accepted": second.get("status") == "completed"}
            return record

        if task == "long_context":
            if not context_target:
                raise ValueError("long_context requires a context target")
            if capacity is not None and context_target > capacity:
                return result_record(
                    task=task,
                    session=session,
                    response=None,
                    elapsed=0.0,
                    ttft=None,
                    error="unsupported_capacity",
                    context_tokens=None,
                    target_tokens=context_target,
                )
            max_output_tokens = 256
            # Leave room for the requested output inside the advertised context.
            limit = context_target
            if capacity is not None:
                limit = min(limit, capacity - max_output_tokens - 128)
            body, actual, needle = long_context(client, limit, session)
            response, elapsed, ttft, events = client.response(
                {
                    "model": MODEL,
                    "input": body,
                    "reasoning": {"effort": "high", "summary": "concise"},
                    "stream": True,
                    "store": True,
                    "prompt_cache_key": session,
                    "max_output_tokens": max_output_tokens,
                }
            )
            record = result_record(task=task, session=session, response=response, elapsed=elapsed, ttft=ttft, context_tokens=actual, target_tokens=context_target, events=len(events))
            record["quality_checks"] = {"needle_recalled": needle in json.dumps(response, ensure_ascii=False)}
            return record

        raise ValueError(f"unknown task {task}")
    except Exception as exc:
        return result_record(task=task, session=session, response=None, elapsed=None, ttft=None, error=f"{type(exc).__name__}: {exc}", context_tokens=context_target)


def main():
    parser = argparse.ArgumentParser(description="Run real Agent workloads against the Qwen4 Responses API")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", default=os.getenv("QWEN_API_KEY"))
    parser.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    parser.add_argument("--contexts", default="256k,1m", help="Long-context targets, or empty to skip")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--output", type=Path, default=Path("runtime/agent-e2e.json"))
    args = parser.parse_args()
    if not args.api_key:
        parser.error("--api-key or QWEN_API_KEY is required")
    if not 1 <= args.concurrency <= 16:
        parser.error("--concurrency must be between 1 and 16")

    tasks = [item.strip() for item in args.tasks.split(",") if item.strip()]
    contexts = []
    for raw in args.contexts.split(",") if args.contexts.strip() else []:
        value = raw.strip().lower().replace("_", "")
        if value.endswith("k"):
            contexts.append(int(value[:-1]) * 1024)
        elif value.endswith("m"):
            contexts.append(int(value[:-1]) * 1024 * 1024)
        else:
            contexts.append(int(value))
    client = ResponsesClient(args.base_url, args.api_key, args.timeout)
    try:
        capabilities = client.capabilities()
        capacity = capabilities.get("max_context")
        if not isinstance(capacity, int):
            capacity = None
    except Exception as exc:
        capabilities = {"error": f"{type(exc).__name__}: {exc}"}
        capacity = None
    try:
        metrics_before = client.metrics()
    except Exception as exc:
        metrics_before = {"error": f"{type(exc).__name__}: {exc}"}
    hardware_before = hardware_snapshot()
    run_id = time.strftime("%Y%m%dT%H%M%S")
    jobs = []
    for task in tasks:
        if task == "long_context":
            jobs.extend((task, target) for target in contexts)
        else:
            jobs.append((task, None))
    jobs.extend(("coding", None) for _ in range(max(0, args.concurrency - 1)))
    started = time.time()
    batch_started = time.perf_counter()
    lock = threading.Lock()
    results = []

    def execute(item):
        task, target = item
        session = f"agent-e2e-{run_id}-{task}-{hashlib.blake2b(str(item).encode(), digest_size=5).hexdigest()}"
        return run_task(client, task, session, target, capacity)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(execute, item) for item in jobs]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            with lock:
                results.append(result)
            print(json.dumps(result, ensure_ascii=False, separators=(",", ":")), flush=True)

    finished = time.time()
    batch_wall_clock = time.perf_counter() - batch_started
    task_summaries = {}
    for task_name in sorted({result["task"] for result in results}):
        task_results = [result for result in results if result["task"] == task_name]
        task_summaries[task_name] = summarize_results(task_results, batch_wall_clock)
    report = {
        "schema_version": 1,
        "run_id": run_id,
        "base_url": args.base_url.rstrip("/"),
        "model": MODEL,
        "tasks": tasks,
        "contexts": contexts,
        "concurrency": args.concurrency,
        "started_at": started,
        "finished_at": finished,
        "summary": summarize_results(results, batch_wall_clock),
        "task_summaries": task_summaries,
        "metrics_before": metrics_before,
        "capabilities": capabilities,
        "metrics_after": safe_metrics(client),
        "hardware_before": hardware_before,
        "hardware_after": hardware_snapshot(),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.output}")


def hardware_snapshot():
    try:
        probe = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,compute_cap,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        rows = []
        for line in probe.stdout.splitlines():
            values = [item.strip() for item in line.split(",")]
            if len(values) == 7:
                rows.append(
                    dict(
                        name=values[0],
                        driver=values[1],
                        compute_capability=values[2],
                        utilization_percent=values[3],
                        memory_used_mib=values[4],
                        memory_total_mib=values[5],
                        temperature_c=values[6],
                    )
                )
        return {"gpus": rows}
    except (OSError, subprocess.SubprocessError):
        return {"gpus": []}


def safe_metrics(client):
    try:
        return client.metrics()
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


if __name__ == "__main__":
    main()
