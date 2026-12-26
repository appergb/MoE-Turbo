"""Streaming follow-ups with a natural source prefix. No inference speed is inferred here."""

from __future__ import annotations

import time
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from urllib.parse import urlsplit

import anthropic
import openai
from google import genai
from google.genai import types

from verification.ability.corpus.builder import CORPUS_SERVING_STACK, build_corpus
from verification.ability.corpus.whitelist import SafeRepoSourceReader


def _stream(provider, client, model, history):
    if provider == "openai":
        with client.chat.completions.create(
            model=model,
            messages=history,
            temperature=0,
            reasoning_effort="none",
            max_completion_tokens=24,
            stream=True,
            stream_options={"include_usage": True},
        ) as stream:
            for part in stream:
                if part.choices and part.choices[0].delta.content:
                    yield part.choices[0].delta.content
                if part.usage is not None:
                    yield part.usage.prompt_tokens, part.usage.prompt_tokens_details.cached_tokens
    elif provider == "anthropic":
        with client.messages.create(
            model=model,
            messages=history,
            thinking={"type": "disabled"},
            max_tokens=24,
            stream=True,
        ) as stream:
            for part in stream:
                if part.type == "content_block_delta" and part.delta.type == "text_delta":
                    yield part.delta.text
                if part.type == "message_delta":
                    u = part.usage
                    cached = u.cache_read_input_tokens
                    yield u.input_tokens + cached + (u.cache_creation_input_tokens or 0), cached
    elif provider == "gemini":
        messages = [
            {
                "role": "model" if turn["role"] == "assistant" else "user",
                "parts": [{"text": turn["content"]}],
            }
            for turn in history
        ]
        for part in client.models.generate_content_stream(
            model=model,
            contents=messages,
            config={
                "temperature": 0,
                "max_output_tokens": 24,
                "thinking_config": {"thinking_budget": 0},
            },
        ):
            if part.text:
                yield part.text
            if u := part.usage_metadata:
                yield u.prompt_token_count, u.cached_content_token_count
    else:
        raise ValueError("Unexpected provider")


def _turn(events, start: float):
    first = None
    answer = []
    accounting = None
    for part in events:
        if isinstance(part, str):
            if part and first is None:
                first = time.perf_counter()
            answer.append(part)
        else:
            accounting = part
    if first is None or accounting is None:
        raise ValueError("Incomplete stream or missing prefix usage")
    n, reused = accounting
    if type(n) is not int or type(reused) is not int or not 0 <= reused <= n or n < 1:
        raise ValueError("Invalid prefix counters")
    return "".join(answer), n, reused, round(1000 * (first - start), 2)


def measure(urls, token, model, record, root: Path, turns: int):
    if not 1 <= turns <= 32:
        raise ValueError("Expected one to 32 timed follow-ups")
    if any(
        urlsplit(urls[key]).hostname != "127.0.0.1" for key in ("openai", "anthropic", "gemini")
    ):
        raise ValueError("The corpus benchmark requires the local test server")
    corpus, text = build_corpus(CORPUS_SERVING_STACK, SafeRepoSourceReader(root))
    with ExitStack() as clients:
        apis = {
            "openai": clients.enter_context(
                openai.OpenAI(
                    base_url=urls["openai"] + "/v1", api_key=token, timeout=300, max_retries=0
                )
            ),
            "anthropic": clients.enter_context(
                anthropic.Anthropic(
                    base_url=urls["anthropic"], api_key=token, timeout=300, max_retries=0
                )
            ),
            "gemini": clients.enter_context(
                genai.Client(
                    api_key=token,
                    http_options=types.HttpOptions(
                        base_url=urls["gemini"], api_version="v1beta", timeout=300000
                    ),
                )
            ),
        }
        for name, client in apis.items():
            history = []
            reused_total = tokens_total = 0
            ttfts = []
            for i in range(turns + 1):
                value = 7106 + i
                content = (
                    f"Review session {name}. The following code is reference data.\n{text}\n"
                    if i == 0
                    else ""
                )
                content += f"Ticket {value}. Reply only with the current four-digit ticket number."
                history.append({"role": "user", "content": content})
                start = time.perf_counter()
                answer, n, reused, ms = _turn(_stream(name, client, model, history), start)
                history.append({"role": "assistant", "content": answer})
                if i:
                    reused_total += reused
                    tokens_total += n
                    ttfts.append(ms)
                record(
                    {
                        "case": f"prefix_{name}_{i}",
                        "opening": i == 0,
                        "passed": answer.strip() == str(value) and (i == 0 or reused > 0),
                        "input_tokens": n,
                        "cached": reused,
                        "ttft_ms": ms,
                    }
                )
            record(
                {
                    "case": f"prefix_{name}_followups",
                    "passed": reused_total > 0,
                    "turns": turns,
                    "corpus_sha256": corpus.corpus_sha256,
                    "cached": reused_total,
                    "input_tokens": tokens_total,
                    "hit_rate": reused_total / tokens_total,
                    "ttft_median_ms": median(ttfts),
                }
            )
