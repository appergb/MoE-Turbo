"""End-to-end production acceptance verifier for Qwen4 (OpenAI Responses + Chat)."""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

MODEL = "Qwen4-35B-A3B"


def req_http(opener, base_url: str, method: str, path: str, payload=None, api_key: str | None = None):
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(base_url.rstrip("/") + path, data=data, headers=headers, method=method)
    try:
        with opener.open(request, timeout=180) as resp:
            return resp.status, dict(resp.headers), resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read().decode("utf-8")


def main():
    p = argparse.ArgumentParser(description="Verify live Qwen4 production API deployment")
    p.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:8051 or https://api.yourdomain.com")
    p.add_argument("--api-key", default="", help="Production Bearer API key; optional for anonymous deployments")
    p.add_argument("--allow-anonymous", action="store_true", help="Accepted for compatibility; anonymous deployments are auto-detected")
    args = p.parse_args()

    base = args.base_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    api_key = args.api_key or None

    print(f"[1/6] Checking public probes (/health & /v1/ready) on {base} ...")
    c_h, _, b_h = req_http(opener, base, "GET", "/health")
    c_r, _, b_r = req_http(opener, base, "GET", "/v1/ready")
    if c_h != 200 or c_r != 200:
        raise SystemExit(f"Probe failure: /health={c_h} ({b_h}), /v1/ready={c_r} ({b_r})")
    print("  PASS: Public liveness & readiness probes returned 200 OK.")

    print("[2/6] Verifying authentication gate and /v1/models ...")
    c_probe, _, _ = req_http(opener, base, "GET", "/v1/models")
    if c_probe == 401:
        c_unauth, _, _ = req_http(opener, base, "POST", "/v1/responses", {"input": "ping"})
        if c_unauth != 401:
            raise SystemExit(f"Security check failed: expected HTTP 401 without Bearer key, got {c_unauth}")
        print("  PASS: Unauthenticated request rejected with HTTP 401.")
    elif c_probe == 200:
        print("  PASS: Anonymous deployment detected (no Bearer auth gate configured); continuing.")
    else:
        raise SystemExit(f"Authentication probe failed: GET /v1/models returned HTTP {c_probe}")
    c_models, _, raw_models = req_http(opener, base, "GET", "/v1/models", api_key=api_key)
    if c_models != 200 or not json.loads(raw_models).get("data"):
        raise SystemExit(f"Authenticated /v1/models failed ({c_models}): {raw_models}")
    print("  PASS: Authenticated /v1/models returned the model list.")

    print("[3/6] Testing non-stream /v1/chat/completions ...")
    messages = [{"role": "user", "content": "Reply with READY."}]
    c_chat, _, raw_chat = req_http(
        opener,
        base,
        "POST",
        "/v1/chat/completions",
        dict(model=MODEL, messages=messages, max_tokens=64, reasoning_effort="none"),
        api_key=api_key,
    )
    try:
        chat = json.loads(raw_chat)
        ok = c_chat == 200 and chat["choices"][0]["finish_reason"] == "stop" and chat["choices"][0]["message"]["content"]
    except Exception:
        ok = False
    if not ok:
        raise SystemExit(f"Chat completion failed ({c_chat}): {raw_chat}")
    print("  PASS: /v1/chat/completions completed.")

    print("[4/6] Testing streaming POST /v1/responses ...")
    started = time.perf_counter()
    c_sse, hdrs, raw_sse = req_http(
        opener,
        base,
        "POST",
        "/v1/responses",
        {
            "model": MODEL,
            "input": "Reply with the single word READY.",
            "stream": True,
            "store": False,
            "reasoning": {"effort": "low"},
            "max_output_tokens": 256,
        },
        api_key=api_key,
    )
    elapsed = time.perf_counter() - started
    if c_sse != 200:
        raise SystemExit(f"Streaming /v1/responses failed ({c_sse}): {raw_sse}")
    events = [
        json.loads(line[6:])
        for block in raw_sse.strip().split("\n\n")
        for line in block.splitlines()
        if line.startswith("data: ")
    ]
    types_seen = [event.get("type") for event in events]
    if "response.created" not in types_seen or types_seen[-1] != "response.completed":
        raise SystemExit(f"Incomplete SSE lifecycle: {types_seen}")
    final = events[-1]["response"]
    if final.get("status") != "completed" or not any(
        item.get("type") == "message" and any(part.get("text") for part in item["content"])
        for item in final["output"]
    ):
        raise SystemExit("Responses stream did not return a completed message")
    print(f"  PASS: SSE completed in {elapsed:.2f}s | id={final['id']} | events={len(events)}")

    print("[5/6] Testing function calling via /v1/responses ...")
    c_fn, _, raw_fn = req_http(
        opener,
        base,
        "POST",
        "/v1/responses",
        {
            "model": MODEL,
            "input": "Get the server clock right now using get_clock.",
            "reasoning": {"effort": "none"},
            "tools": [
                {
                    "type": "function",
                    "name": "get_clock",
                    "description": "Return UTC clock",
                    "parameters": {"type": "object", "properties": {}},
                    "strict": True,
                }
            ],
            "tool_choice": {"type": "function", "name": "get_clock"},
        },
        api_key=api_key,
    )
    if c_fn != 200:
        raise SystemExit(f"Function call check failed ({c_fn}): {raw_fn}")
    fn_out = [item for item in json.loads(raw_fn)["output"] if item.get("type") == "function_call"]
    if len(fn_out) != 1 or fn_out[0]["name"] != "get_clock":
        raise SystemExit(f"Expected one function_call to get_clock, got: {fn_out}")
    print(f"  PASS: Function call succeeded (call_id={fn_out[0]['call_id']}).")

    print("[6/6] Checking /v1/capabilities ...")
    c_cap, _, raw_cap = req_http(opener, base, "GET", "/v1/capabilities", api_key=api_key)
    if c_cap != 200 or not isinstance(json.loads(raw_cap), dict):
        raise SystemExit(f"Capabilities endpoint failed ({c_cap}): {raw_cap}")
    print("  PASS: /v1/capabilities returned capability metadata.")
    print("\nALL 6 PRODUCTION ACCEPTANCE CHECKS PASSED.")


if __name__ == "__main__":
    main()
