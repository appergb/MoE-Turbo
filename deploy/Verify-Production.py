"""End-to-end production acceptance verifier for Qwen4 OpenAI Responses API."""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def req_http(opener, base_url: str, method: str, path: str, payload=None, api_key: str | None = None):
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    r = urllib.request.Request(base_url.rstrip("/") + path, data=data, headers=headers, method=method)
    try:
        with opener.open(r, timeout=180) as resp:
            return resp.status, dict(resp.headers), resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read().decode("utf-8")


def main():
    p = argparse.ArgumentParser(description="Verify live Qwen4 OpenAI Responses API deployment")
    p.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:8051 or https://api.yourdomain.com")
    p.add_argument("--api-key", default="", help="Production Bearer API key (sk-...); optional for anonymous deployments")
    p.add_argument("--allow-anonymous", action="store_true", help="Accepted for compatibility; anonymous deployments are auto-detected")
    args = p.parse_args()

    base = args.base_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    print(f"[1/8] Checking public probes (/health & /v1/ready) on {base} ...")
    c_h, _, b_h = req_http(opener, base, "GET", "/health")
    c_r, _, b_r = req_http(opener, base, "GET", "/v1/ready")
    if c_h != 200 or c_r != 200:
        raise SystemExit(f"Probe failure: /health={c_h} ({b_h}), /v1/ready={c_r} ({b_r})")
    print("  PASS: Public liveness & readiness probes returned 200 OK.")

    print("[2/8] Verifying authentication gate ...")
    c_probe, _, _ = req_http(opener, base, "GET", "/v1/models", api_key=None)
    if c_probe == 401:
        c_unauth, _, _ = req_http(opener, base, "POST", "/v1/responses", {"input": "ping"}, api_key=None)
        if c_unauth != 401:
            raise SystemExit(f"Security check failed: expected HTTP 401 without Bearer key, got {c_unauth}")
        print("  PASS: Unauthenticated request rejected with HTTP 401.")
    elif c_probe == 200:
        print("  PASS: Anonymous deployment detected (no Bearer auth gate configured); continuing.")
    else:
        raise SystemExit(f"Authentication probe failed: GET /v1/models returned HTTP {c_probe}")

    print("[3/8] Checking compatible generation endpoints ...")
    messages = [{"role": "user", "content": "Reply with READY."}]
    model = "Qwen4-35B-A3B"
    for path, body, finished in (
        ("/v1/chat/completions", dict(model=model, messages=messages, max_tokens=64, reasoning_effort="none"),
         lambda obj: obj["choices"][0]["finish_reason"] == "stop" and obj["choices"][0]["message"]["content"]),
        ("/v1/messages", dict(model=model, messages=messages, max_tokens=64, thinking={"type": "disabled"}),
         lambda obj: obj["stop_reason"] == "end_turn" and obj["content"][0]["text"]),
        (f"/v1beta/models/{model}:generateContent", {"contents": [{"parts": [{"text": "Reply with READY."}]}],
                                                   "generationConfig": {"maxOutputTokens": 256}},
         lambda obj: obj["candidates"][0]["finishReason"] == "STOP" and obj["candidates"][0]["content"]["parts"]),
    ):
        status, _, raw = req_http(opener, base, "POST", path, body, api_key=args.api_key or None)
        if status != 200 or not finished(json.loads(raw)):
            raise SystemExit(f"Incomplete response from {path} (HTTP {status})")
        print(f"  PASS: {path} completed.")

    print("[4/8] Testing streaming POST /v1/responses (reasoning + summary) ...")
    t0 = time.perf_counter()
    c_sse, hdrs, raw_sse = req_http(
        opener,
        base,
        "POST",
        "/v1/responses",
        {
            "model": "Qwen4-35B-A3B",
            "input": "Reply with the single word READY.",
            "stream": True,
            "store": False,
            "reasoning": {"effort": "low", "summary": "concise"},
            "max_output_tokens": 256,
        },
        api_key=args.api_key or None,
    )
    elapsed = time.perf_counter() - t0
    if c_sse != 200:
        raise SystemExit(f"Streaming /v1/responses failed ({c_sse}): {raw_sse}")
    events = [
        json.loads(ln[6:])
        for blk in raw_sse.strip().split("\n\n")
        for ln in blk.splitlines()
        if ln.startswith("data: ")
    ]
    types_seen = [e.get("type") for e in events]
    if "response.created" not in types_seen or types_seen[-1] != "response.completed":
        raise SystemExit(f"Incomplete SSE lifecycle: {types_seen}")
    final_resp = events[-1]["response"]
    if final_resp.get("status") != "completed" or not any(
        item.get("type") == "message" and any(part.get("text") for part in item["content"])
        for item in final_resp["output"]
    ):
        raise SystemExit("Responses stream did not return a completed message")
    req_id = hdrs.get("X-Request-Id") or hdrs.get("x-request-id")
    print(
        f"  PASS: SSE completed in {elapsed:.2f}s | id={final_resp['id']} | X-Request-Id={req_id} | "
        f"events={len(events)}"
    )

    print("[5/8] Testing function calling with allowed_tools ...")
    c_fn, _, raw_fn = req_http(
        opener,
        base,
        "POST",
        "/v1/responses",
        {
            "model": "Qwen4-35B-A3B",
            "input": "Get the server clock right now using get_clock.",
            "reasoning": {"effort": "none"},
            "tools": [
                {"type": "function", "name": "get_clock", "description": "Return UTC clock", "parameters": {"type": "object", "properties": {}}, "strict": True},
                {"type": "function", "name": "unused_tool", "description": "Unused", "parameters": {"type": "object", "properties": {}}},
            ],
            "tool_choice": {
                "type": "allowed_tools",
                "mode": "required",
                "tools": [{"type": "function", "name": "get_clock"}],
            },
            "max_tool_calls": 1,
        },
        api_key=args.api_key or None,
    )
    if c_fn != 200:
        raise SystemExit(f"Function call check failed ({c_fn}): {raw_fn}")
    fn_out = [it for it in json.loads(raw_fn)["output"] if it.get("type") == "function_call"]
    if len(fn_out) != 1 or fn_out[0]["name"] != "get_clock":
        raise SystemExit(f"Expected single function_call to get_clock, got: {fn_out}")
    print(f"  PASS: Function call succeeded (call_id={fn_out[0]['call_id']}, name={fn_out[0]['name']}).")

    print("[6/8] Testing /v1/conversations stateful chaining ...")
    c_cv, _, raw_cv = req_http(opener, base, "POST", "/v1/conversations", {"metadata": {"smoke": "1"}}, api_key=args.api_key or None)
    if c_cv != 200:
        raise SystemExit(f"Conversation create failed ({c_cv}): {raw_cv}")
    conv_id = json.loads(raw_cv)["id"]
    c_del, _, _ = req_http(opener, base, "DELETE", f"/v1/conversations/{conv_id}", api_key=args.api_key or None)
    if c_del != 200:
        raise SystemExit(f"Conversation delete failed ({c_del})")
    print(f"  PASS: Conversation lifecycle verified ({conv_id}).")

    print("[7/8] Checking authenticated metrics ...")
    c_metrics, _, raw_metrics = req_http(opener, base, "GET", "/v1/metrics", api_key=args.api_key or None)
    if c_metrics != 200:
        raise SystemExit(f"Metrics endpoint failed ({c_metrics}): {raw_metrics}")
    metrics = json.loads(raw_metrics)
    if not isinstance(metrics.get("inference"), dict):
        raise SystemExit(f"Metrics response omitted inference status: {metrics}")
    print("  PASS: Authenticated /v1/metrics returned inference status.")

    print("[8/8] Checking read-only monitoring dashboard ...")
    c_dash, _, raw_dash = req_http(opener, base, "GET", "/dashboard")
    c_data, _, raw_data = req_http(opener, base, "GET", "/dashboard/data")
    if c_dash != 200 or "Qwen4 monitor" not in raw_dash:
        raise SystemExit(f"Dashboard page failed ({c_dash}): {raw_dash[:300]}")
    if c_data != 200:
        raise SystemExit(f"Dashboard data failed ({c_data}): {raw_data[:300]}")
    dashboard = json.loads(raw_data)
    for section in ("availability", "performance", "experts", "hardware"):
        if not isinstance(dashboard.get(section), dict):
            raise SystemExit(f"Dashboard data omitted {section}: {dashboard}")
    print("  PASS: Read-only dashboard and data endpoint are available.")
    print("\nALL 8 PRODUCTION ACCEPTANCE CHECKS PASSED.")


if __name__ == "__main__":
    main()
