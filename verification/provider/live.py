"""Loopback SDK smoke test. All generated inputs are fixtures and only counts are logged."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import secrets
import threading
import time
from contextlib import closing

import anthropic
import openai
from google import genai
from google.genai import types
from PIL import Image


def exercise(urls, token, model, record, *, images=True):
    def sample(case, passed, **info):
        record({"case": case, "passed": bool(passed), **info})

    def correct(value):
        return value is not None and "42" in value.strip()

    prompt = "Compute 6 times 7. Reply with just the two digits."
    messages = [{"role": "user", "content": prompt}]
    args = {
        "model": model,
        "temperature": 0,
        "reasoning_effort": "none",
        "max_completion_tokens": 24,
        "messages": messages,
    }
    with openai.OpenAI(
        base_url=urls["openai"] + "/v1", api_key=token, timeout=240, max_retries=0
    ) as api:
        assert api.models.list().data[0].id == model
        reply = api.chat.completions.create(**args)
        sample(
            "chat", correct(reply.choices[0].message.content), tokens=reply.usage.completion_tokens
        )
        chunks = list(
            api.chat.completions.create(**args, stream=True, stream_options={"include_usage": True})
        )
        text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
        sample(
            "chat_stream",
            correct(text),
            frames=len(chunks),
            cached=chunks[-1].usage.prompt_tokens_details.cached_tokens,
        )
        first = api.responses.create(
            input="Remember the ticket number 84217. Reply OK.",
            model=model,
            temperature=0,
            reasoning={"effort": "none"},
            max_output_tokens=32,
        )
        sample("responses", api.responses.retrieve(first.id).output_text == first.output_text)
        stream = list(
            api.responses.create(
                input="Return just that ticket number.",
                model=model,
                temperature=0,
                reasoning={"effort": "none"},
                max_output_tokens=24,
                previous_response_id=first.id,
                stream=True,
            )
        )
        sample(
            "responses_stream_continue",
            "84217" in stream[-1].response.output_text,
            frames=len(stream),
            cached=stream[-1].response.usage.input_tokens_details.cached_tokens,
        )
        draft = {
            "type": "function",
            "function": {
                "name": "read_sensor",
                "description": "Read a sensor",
                "parameters": {
                    "type": "object",
                    "properties": {"id": {"type": "string"}},
                    "required": ["id"],
                    "additionalProperties": False,
                },
            },
        }
        action = api.chat.completions.create(
            **{
                **args,
                "messages": [{"role": "user", "content": "Call read_sensor on id A17."}],
                "max_completion_tokens": 160,
            },
            tools=[draft],
            tool_choice={"type": "function", "function": {"name": "read_sensor"}},
        )
        calls = action.choices[0].message.tool_calls or []
        success = (
            len(calls) == 1
            and calls[0].function.name == "read_sensor"
            and json.loads(calls[0].function.arguments) == {"id": "A17"}
        )
        sample("tool", success)
        if success:
            continued = api.chat.completions.create(
                **{
                    **args,
                    "messages": [
                        {"role": "user", "content": "Call read_sensor on id A17."},
                        action.choices[0].message,
                        {
                            "role": "tool",
                            "tool_call_id": calls[0].id,
                            "content": "Sensor reading 42. Reply with the reading.",
                        },
                    ],
                },
                tools=[draft],
            )
            sample("tool_result", correct(continued.choices[0].message.content))
        if images:
            buf = io.BytesIO()
            Image.new("RGB", (224, 224), (230, 15, 26)).save(buf, "PNG")
            data = base64.b64encode(buf.getvalue()).decode()
            media = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64," + data},
                        },
                        {
                            "type": "text",
                            "text": "What is the solid color in this image? Use one English word.",
                        },
                    ],
                }
            ]
            for case in ["image", "image_repeat"]:
                start = time.monotonic()
                out = api.chat.completions.create(**{**args, "messages": media})
                answer = out.choices[0].message.content or ""
                sample(
                    case,
                    "red" in answer.lower(),
                    wall_ms=round((time.monotonic() - start) * 1000),
                    cached=out.usage.prompt_tokens_details.cached_tokens,
                    input_tokens=out.usage.prompt_tokens,
                )
    with anthropic.Anthropic(
        base_url=urls["anthropic"], api_key=token, timeout=240, max_retries=0
    ) as api:
        params = {"model": model, "messages": messages, "thinking": {"type": "disabled"}}
        original = api.messages.count_tokens(**params).input_tokens
        result = api.messages.create(**params, max_tokens=24)
        sample(
            "messages",
            bool(result.content) and correct(result.content[0].text),
            input_tokens=original,
        )
        with api.messages.stream(**params, max_tokens=24) as events:
            sample("messages_stream", correct("".join(events.text_stream)))
    with genai.Client(
        api_key=token,
        http_options=types.HttpOptions(
            base_url=urls["gemini"], api_version="v1beta", timeout=240000
        ),
    ) as api:
        params = {
            "model": model,
            "contents": prompt,
            "config": {
                "temperature": 0,
                "max_output_tokens": 24,
                "thinking_config": {"thinking_budget": 0},
            },
        }
        if images:
            from verification.provider.video_fixture import color_changes

            for first_color, last_color in (("red", "blue"), ("blue", "red")):
                movie = color_changes(first_color, last_color)
                parts = [
                    types.Part.from_bytes(data=movie, mime_type="video/mp4"),
                    types.Part.from_text(
                        text="Identify the first and last colors. Write just the two English color names in temporal order."
                    ),
                ]
                answer = api.models.generate_content(
                    model=model, contents=parts, config=params["config"]
                )
                value = (answer.text or "").lower()
                sample(
                    "video_" + first_color + "_to_" + last_color,
                    0 <= value.find(first_color) < value.find(last_color),
                    tokens=answer.usage_metadata.prompt_token_count,
                )
        sample("generate_content", correct(api.models.generate_content(**params).text))
        sample(
            "generate_stream",
            correct(
                "".join(chunk.text or "" for chunk in api.models.generate_content_stream(**params))
            ),
        )
        args = {
            "model": model,
            "input": prompt,
            "generation_config": {
                "temperature": 0,
                "max_output_tokens": 128,
                "thinking_level": "minimal",
            },
        }
        first = api.interactions.create(**args)
        sample("interactions", correct(first.output_text))
        stream = list(api.interactions.create(**args, stream=True))
        sample(
            "interactions_stream",
            stream[-1].event_type == "interaction.completed",
            frames=len(stream),
        )


def run(app, plan, label, images, prefix_turns=0):
    from windows.launch.serve import Address, listen

    key = secrets.token_urlsafe(32)
    samples = []

    async def verify(local, apps, record):
        loop = asyncio.get_running_loop()
        stop = asyncio.Event()
        ready = loop.create_future()
        task = asyncio.create_task(
            listen(apps, [Address(k, "127.0.0.1", 0) for k in apps], stop, ready=ready.set_result)
        )
        try:
            wait, _ = await asyncio.wait([task, ready], return_when=asyncio.FIRST_COMPLETED)
            if task in wait:
                await task
            urls = await ready
            await asyncio.to_thread(exercise, urls, key, local.id, record, images=images)
            if prefix_turns:
                from .prefix import measure

                await asyncio.to_thread(
                    measure, urls, key, local.id, record, app.root, prefix_turns
                )
        finally:
            stop.set()
            await task

    path = app.reports / f"{label}.jsonl"
    lock = threading.Lock()
    with path.open("x", encoding="utf-8") as handle:

        def record(row):
            with lock:
                samples.append(row)
                print(json.dumps(row), file=handle, flush=True)
                print(json.dumps(row), flush=True)

        with closing(app.executor(plan, label)) as engine:
            local, apps = app.bind(engine, {"test": key}, plan=plan)
            try:
                asyncio.run(verify(local, apps, record))
            finally:
                local.media.close()
    return int(not samples or not all(row["passed"] for row in samples))
