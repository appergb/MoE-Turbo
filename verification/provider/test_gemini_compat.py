"""Comprehensive Google Gen AI SDK interoperability tests: GenerateContent, Caches, Files, Interactions."""

from __future__ import annotations

import concurrent.futures
import io
import json
import time

import httpx
import pytest
from google import genai
from google.genai import _interactions_errors as ierrors
from google.genai import errors as gerrors
from google.genai import types
from PIL import Image
from pydantic import BaseModel

SCHEMA = {
    "type": "object",
    "properties": {"code": {"type": "string"}, "count": {"type": "integer"}},
    "required": ["code", "count"],
    "additionalProperties": False,
}
CALL_LOOKUP = (
    "<tool_call>\n<function=lookup>\n<parameter=code>\n009\n</parameter>\n"
    "<parameter=count>\n3\n</parameter>\n</function>\n</tool_call>"
)
CALL_FETCH = (
    "<tool_call>\n<function=fetch>\n<parameter=url>\nlocal://z\n</parameter>\n"
    "</function>\n</tool_call>"
)


class StructuredItem(BaseModel):
    code: str
    count: int


def make_client(url: str, key: str, api_version: str = "v1beta") -> genai.Client:
    return genai.Client(
        api_key=key,
        http_options=types.HttpOptions(base_url=url, api_version=api_version, timeout=10000),
    )


def tiny_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (10, 200, 100)).save(buf, "PNG")
    return buf.getvalue()


def test_gemini_generate_content_structured_candidates_thinking_and_alt_json(service):
    engine, model, urls, key, _ = service
    with make_client(urls["gemini"], key, "v1") as v1_api:
        models = list(v1_api.models.list())
        assert models[0].name == "models/" + model.id

    with make_client(urls["gemini"], key) as api:
        # Pydantic response_schema + .parsed (fixes missing json_schema name bug!).
        engine.output = '{"code":"G7","count":4}'
        reply = api.models.generate_content(
            model=model.id,
            contents="Return JSON",
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=StructuredItem,
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            ),
        )
        assert reply.parsed == StructuredItem(code="G7", count=4)

        # response_json_schema + streaming parity.
        chunks = list(
            api.models.generate_content_stream(
                model=model.id,
                contents="Return JSON",
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_json_schema=SCHEMA,
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            )
        )
        assert json.loads("".join(c.text or "" for c in chunks)) == {"code": "G7", "count": 4}

        # Thinking levels: THINKING_LEVEL_UNSPECIFIED, XHIGH, positive budget, include_thoughts.
        engine.output = "thought trace</think>final text"
        res_unspec = api.models.generate_content(
            model=model.id,
            contents="Think default",
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(
                    thinking_level=types.ThinkingLevel.THINKING_LEVEL_UNSPECIFIED,
                    include_thoughts=True,
                )
            ),
        )
        parts = res_unspec.candidates[0].content.parts
        assert parts[0].thought is True and parts[0].text == "thought trace"
        assert parts[1].text == "final text"
        assert res_unspec.usage_metadata.thoughts_token_count > 0

        res_budget = api.models.generate_content(
            model=model.id,
            contents="Think low",
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_budget=1024, include_thoughts=False)
            ),
        )
        assert "Reasoning effort is set to low." in model.codec.decode(engine.last.ids)
        assert res_budget.text == "final text"

        # Multiple candidates with deterministic seed offset.
        engine.outputs = ["first cand", "second cand"]
        multi = api.models.generate_content(
            model=model.id,
            contents="Two options",
            config=types.GenerateContentConfig(
                candidate_count=2,
                seed=10,
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            ),
        )
        assert [c.content.parts[0].text for c in multi.candidates] == ["first cand", "second cand"]
        assert engine.history[-2].sampling["seed"] == 10
        assert engine.history[-1].sampling["seed"] == 11

        # Raw alt=json array streaming mode.
        engine.output = "array stream ok"
        raw = httpx.post(
            f"{urls['gemini']}/v1beta/models/{model.id}:streamGenerateContent?alt=json",
            headers={"x-goog-api-key": key},
            json={
                "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
                "generationConfig": {"thinkingConfig": {"thinkingBudget": 0}},
            },
            trust_env=False,
        )
        assert raw.status_code == 200
        arr = raw.json()
        assert isinstance(arr, list) and arr[-1]["candidates"][0]["finishReason"] == "STOP"


def test_gemini_multiturn_tools_caches_files_and_prefix_reuse(service):
    engine, model, urls, key, second = service
    engine.compute_reuse = True
    with make_client(urls["gemini"], key) as api:
        tool_decl = types.Tool(
            function_declarations=[
                types.FunctionDeclaration(name="lookup", parameters_json_schema=SCHEMA),
                types.FunctionDeclaration(
                    name="fetch",
                    parameters_json_schema={
                        "type": "object",
                        "properties": {"url": {"type": "string"}},
                        "required": ["url"],
                        "additionalProperties": False,
                    },
                ),
            ]
        )
        # Parallel function calls -> client replies with Part.from_function_response (NO id!) out of order.
        engine.output = CALL_LOOKUP + CALL_FETCH
        first = api.models.generate_content(
            model=model.id,
            contents="Run both tools",
            config=types.GenerateContentConfig(
                tools=[tool_decl],
                tool_config=types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(mode="ANY")
                ),
                thinking_config=types.ThinkingConfig(thinking_budget=0),
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            ),
        )
        assert [fc.name for fc in first.function_calls] == ["lookup", "fetch"]
        assert first.function_calls[0].id

        engine.output = "tool answer"
        second_reply = api.models.generate_content(
            model=model.id,
            contents=[
                types.Content(role="user", parts=[types.Part.from_text(text="Run both tools")]),
                first.candidates[0].content,
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_function_response(name="fetch", response={"doc": "FETCH_V"}),
                        types.Part.from_function_response(
                            name="lookup", response={"val": "LOOKUP_V"}
                        ),
                    ],
                ),
            ],
            config=types.GenerateContentConfig(
                tools=[tool_decl],
                thinking_config=types.ThinkingConfig(thinking_budget=0),
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            ),
        )
        assert second_reply.text == "tool answer"
        decoded = model.codec.decode(engine.last.ids)
        # Out-of-order ID-less function_responses were correlated by name and reordered to match call order!
        assert decoded.index("LOOKUP_V") < decoded.index("FETCH_V")

        # Hosted Gemini tools rejected even when mixed with functionDeclarations.
        with pytest.raises(gerrors.ClientError):
            api.models.generate_content(
                model=model.id,
                contents="search web",
                config=types.GenerateContentConfig(
                    tools=[
                        types.Tool(
                            function_declarations=[
                                types.FunctionDeclaration(name="lookup", parameters_json_schema=SCHEMA)
                            ],
                            google_search=types.GoogleSearch(),
                        )
                    ]
                ),
            )

        with pytest.raises(gerrors.ClientError):
            api.models.generate_content(
                model=model.id,
                contents="validated tool mode",
                config=types.GenerateContentConfig(
                    tools=[tool_decl],
                    tool_config=types.ToolConfig(
                        function_calling_config=types.FunctionCallingConfig(mode="VALIDATED")
                    ),
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            )

        with pytest.raises(gerrors.ClientError):
            api.models.generate_content(
                model=model.id,
                contents=[
                    types.Content(
                        role="model",
                        parts=[
                            types.Part(
                                function_call=types.FunctionCall(
                                    id="call-signed", name="lookup", args={"code": "1"}
                                ),
                                thought_signature="opaque-signature",
                            )
                        ],
                    )
                ],
                config=types.GenerateContentConfig(
                    tools=[tool_decl],
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            )

        with pytest.raises(gerrors.ClientError):
            api.models.generate_content(
                model=model.id,
                contents=[
                    types.Part(
                        inline_data=types.Blob(mime_type="audio/wav", data=b"RIFF")
                    )
                ],
                config=types.GenerateContentConfig(
                    thinking_config=types.ThinkingConfig(thinking_budget=0)
                ),
            )

        # CachedContents CRUD + prefix reuse + account isolation + conflict rejection.
        cache = api.caches.create(
            model=model.id,
            config=types.CreateCachedContentConfig(
                display_name="shared-context",
                system_instruction="Shared system prompt.",
                contents=["Document paragraph one."],
                ttl="600s",
            ),
        )
        assert cache.name.startswith("cachedContents/")
        assert cache.usage_metadata.total_token_count > 0
        assert api.caches.get(name=cache.name).name == cache.name
        assert any(c.name == cache.name for c in api.caches.list())
        patched = api.caches.update(
            name=cache.name, config=types.UpdateCachedContentConfig(ttl="1200s")
        )
        assert patched.name == cache.name

        engine.output = "cached answer 1"
        r1 = api.models.generate_content(
            model=model.id,
            contents="Question A",
            config=types.GenerateContentConfig(
                cached_content=cache.name,
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            ),
        )
        r1_ids = list(engine.last.ids)
        engine.output = "cached answer 2"
        r2 = api.models.generate_content(
            model=model.id,
            contents="Question B",
            config=types.GenerateContentConfig(
                cached_content=cache.name,
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            ),
        )
        assert r1.text == "cached answer 1" and r2.text == "cached answer 2"
        assert r2.usage_metadata.cached_content_token_count > 0
        assert r1_ids[: engine.last.prefix] == engine.last.ids[: engine.last.prefix]
        assert "Document paragraph one." in model.codec.decode(engine.last.ids)

        # Redefining systemInstruction alongside cachedContent fails with 400.
        with pytest.raises(gerrors.ClientError):
            api.models.generate_content(
                model=model.id,
                contents="Conflict",
                config=types.GenerateContentConfig(
                    cached_content=cache.name,
                    system_instruction="Override",
                ),
            )
        # Account isolation on cachedContent.
        with make_client(urls["gemini"], second) as other, pytest.raises(gerrors.ClientError):
            other.caches.get(name=cache.name)

        # Files upload/get/list/delete + multimodal generate_content using uploaded file!
        uploaded = api.files.upload(
            file=io.BytesIO(tiny_png_bytes()),
            config=types.UploadFileConfig(mime_type="image/png", display_name="swatch.png"),
        )
        assert uploaded.name.startswith("files/")
        assert api.files.get(name=uploaded.name).display_name == "swatch.png"
        assert any(f.name == uploaded.name for f in api.files.list())

        raw_upload = httpx.post(
            f"{urls['gemini']}/upload/v1beta/files",
            headers={
                "x-goog-api-key": key,
                "x-goog-upload-header-content-length": str(len(tiny_png_bytes())),
                "x-goog-upload-header-content-type": "image/png",
            },
            json={"file": {"name": "files/A"}},
            trust_env=False,
        )
        assert raw_upload.status_code == 200
        invalid_name = httpx.post(
            raw_upload.headers["X-Goog-Upload-URL"],
            headers={
                "x-goog-upload-command": "upload, finalize",
                "x-goog-upload-offset": "0",
            },
            content=tiny_png_bytes(),
            trust_env=False,
        )
        assert invalid_name.status_code == 400

        engine.output = "green square"
        vis = api.models.generate_content(
            model=model.id,
            contents=[uploaded, "What color is this?"],
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_budget=0)
            ),
        )
        assert vis.text == "green square"
        assert len(engine.last.image_keys) == 1

        api.files.delete(name=uploaded.name)
        with pytest.raises(gerrors.ClientError):
            api.files.get(name=uploaded.name)
        api.caches.delete(name=cache.name)
        with pytest.raises(gerrors.ClientError):
            api.caches.get(name=cache.name)


def test_gemini_interactions_full_lifecycle_tools_structured_cache_and_errors(service):
    engine, model, urls, key, second = service
    engine.compute_reuse = True
    with make_client(urls["gemini"], key) as api:
        # 1) Hidden thinking (thinking_summaries="none") STILL preserves internal KV prefix on continuation!
        engine.output = "secret chain</think>public reply"
        first = api.interactions.create(
            model=model.id,
            input="Start turn",
            generation_config={"thinking_level": "high", "thinking_summaries": "none"},
        )
        assert first.output_text == "public reply"
        assert all(s.type != "thought" for s in first.steps)
        # include_input=True returns original input.
        fetched = api.interactions.get(id=first.id, include_input=True)
        assert fetched.input == "Start turn"
        first_ids = list(engine.last.ids)

        engine.output = "turn2 thought</think>turn2 reply"
        cont = api.interactions.create(
            model=model.id,
            previous_interaction_id=first.id,
            input="Continue",
            generation_config={"thinking_level": "high"},
        )
        assert cont.output_text == "turn2 reply"
        assert engine.last.ids[: len(first_ids)] == first_ids
        assert "secret chain" in model.codec.decode(engine.last.ids)
        assert cont.usage.total_cached_tokens >= len(first_ids)

        # 2) Multi-turn tool calling with function_call + function_result (and multimodal tool result).
        engine.output = CALL_LOOKUP
        tool_turn = api.interactions.create(
            model=model.id,
            input="Run lookup",
            tools=[{"type": "function", "name": "lookup", "description": "find", "parameters": SCHEMA}],
            generation_config={"thinking_level": "none", "tool_choice": "any"},
        )
        assert tool_turn.status == "requires_action"
        fc = next(s for s in tool_turn.steps if s.type == "function_call")
        assert fc.name == "lookup" and fc.arguments == {"code": "009", "count": 3}

        engine.output = "lookup finished"
        after_tool = api.interactions.create(
            model=model.id,
            previous_interaction_id=tool_turn.id,
            input=[
                {
                    "type": "function_result",
                    "call_id": fc.id,
                    "name": "lookup",
                    "result": {"found": True},
                }
            ],
            tools=[{"type": "function", "name": "lookup", "description": "find", "parameters": SCHEMA}],
            generation_config={"thinking_level": "none"},
        )
        assert after_tool.status == "completed"
        assert after_tool.output_text == "lookup finished"
        assert '"found": true' in model.codec.decode(engine.last.ids)

        # 3) Structured outputs: BOTH raw JSON schema + response_mime_type AND TextResponseFormat!
        engine.output = '{"code":"INT","count":8}'
        raw_schema_res = api.interactions.create(
            model=model.id,
            input={"type": "text", "text": "JSON please"},
            response_format=SCHEMA,
            response_mime_type="application/json",
            generation_config={"thinking_level": "none"},
        )
        assert json.loads(raw_schema_res.output_text) == {"code": "INT", "count": 8}

        text_fmt_res = api.interactions.create(
            model=model.id,
            input="JSON please 2",
            response_format={"type": "text", "mime_type": "application/json", "schema": SCHEMA},
            generation_config={"thinking_level": "none"},
        )
        assert json.loads(text_fmt_res.output_text) == {"code": "INT", "count": 8}

        # 4) cached_content works inside Interactions too!
        cache = api.caches.create(
            model=model.id,
            config=types.CreateCachedContentConfig(
                system_instruction="Cached sys for interactions.",
                contents=["Cached doc body."],
                ttl="600s",
            ),
        )
        engine.output = "used cache"
        cached_int = api.interactions.create(
            model=model.id,
            cached_content=cache.name,
            input="Ask about doc",
            generation_config={"thinking_level": "none"},
        )
        assert cached_int.output_text == "used cache"
        assert "Cached doc body." in model.codec.decode(engine.last.ids)
        api.caches.delete(name=cache.name)

        # 5) Mid-stream error emits typed ErrorEvent (event_type="error") and persists failed status + errors.
        engine.output = "broken non-json"
        err_events = list(
            api.interactions.create(
                model=model.id,
                input="Break JSON",
                response_format=SCHEMA,
                response_mime_type="application/json",
                generation_config={"thinking_level": "none"},
                stream=True,
            )
        )
        assert err_events[0].event_type == "interaction.created"
        assert err_events[-1].event_type == "error"
        assert err_events[-1].error.code == "INTERNAL"
        failed_state = api.interactions.get(id=err_events[0].interaction.id)
        assert failed_state.status == "failed"
        assert failed_state.errors and failed_state.errors[0].code == "INTERNAL"

        # 6) Background interaction: disconnect-survives-stream + explicit cancel + delete + account isolation.
        engine.output = "one two three four five six"
        engine.delay = 0.03
        bg_stream = api.interactions.create(
            model=model.id,
            input="bg stream int",
            background=True,
            stream=True,
            generation_config={"thinking_level": "none"},
        )
        created_ev = next(iter(bg_stream))
        assert created_ev.event_type == "interaction.created"
        bg_id = created_ev.interaction.id
        bg_stream.close()

        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            state = api.interactions.get(id=bg_id)
            if state.status == "completed":
                break
            time.sleep(0.03)
        assert state.status == "completed"
        assert state.output_text == engine.output

        # Account isolation on interaction.
        with make_client(urls["gemini"], second) as other, pytest.raises(ierrors.APIError):
            other.interactions.get(id=bg_id)

        api.interactions.delete(id=bg_id)

        # Background cancel.
        engine.output = "slow " * 300
        engine.delay = 0.02
        bg_job = api.interactions.create(
            model=model.id,
            input="cancel me",
            background=True,
            generation_config={"thinking_level": "none"},
        )
        cancelled = api.interactions.cancel(id=bg_job.id)
        assert cancelled.status == "cancelled"
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and api.interactions.get(id=bg_job.id).status != "cancelled":
            time.sleep(0.02)
        assert api.interactions.get(id=bg_job.id).status == "cancelled"
        api.interactions.delete(id=bg_job.id)


def test_gemini_chunked_tool_deltas_thinking_prefix_reuse_and_stream_cancel(service):
    engine, model, urls, key, _ = service
    engine.compute_reuse = True
    long_code = "009-中文🚀-\nline2-" + ("z" * 220)
    big_call = (
        f"<tool_call>\n<function=lookup>\n<parameter=code>\n{long_code}\n</parameter>\n"
        "<parameter=count>\n5\n</parameter>\n</function>\n</tool_call>"
    )
    with make_client(urls["gemini"], key) as api:
        # 1) GenerateContent multi-turn with include_thoughts=True preserves exact token prefix!
        engine.output = "first reasoning</think>first answer"
        t1 = api.models.generate_content(
            model=model.id,
            contents="Start",
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(include_thoughts=True)
            ),
        )
        t1_ids = list(engine.last.ids)
        engine.output = "second reasoning</think>second answer"
        t2 = api.models.generate_content(
            model=model.id,
            contents=[
                types.Content(role="user", parts=[types.Part.from_text(text="Start")]),
                t1.candidates[0].content,
                types.Content(role="user", parts=[types.Part.from_text(text="Next")]),
            ],
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(include_thoughts=True)
            ),
        )
        assert t2.usage_metadata.cached_content_token_count >= len(t1_ids)
        assert engine.last.ids[: len(t1_ids)] == t1_ids

        # 2) Interactions streaming chunks >200-char tool arguments into multiple arguments_delta events.
        engine.output = big_call
        events = list(
            api.interactions.create(
                model=model.id,
                input="call big",
                tools=[
                    {"type": "function", "name": "lookup", "description": "find", "parameters": SCHEMA}
                ],
                generation_config={"thinking_level": "none", "tool_choice": "any"},
                store=False,
                stream=True,
            )
        )
        arg_deltas = [
            e.delta.arguments
            for e in events
            if e.event_type == "step.delta" and e.delta.type == "arguments_delta"
        ]
        assert len(arg_deltas) >= 2
        assert json.loads("".join(arg_deltas)) == {"code": long_code, "count": 5}
        assert events[-1].event_type == "interaction.completed"
        assert events[-1].interaction.status == "requires_action"
        # store=False must NOT be retrievable.
        with pytest.raises(ierrors.APIError):
            api.interactions.get(id=events[-1].interaction.id)

        # 3) Non-background GenerateContent stream early close cancels engine promptly.
        engine.output = "word " * 400
        engine.delay = 0.02
        before_stopped = engine.stopped
        gen_stream = api.models.generate_content_stream(
            model=model.id,
            contents="slow stream",
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_budget=0)
            ),
        )
        first_chunk = next(gen_stream)
        assert first_chunk.text
        gen_stream.close()
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and engine.stopped == before_stopped:
            time.sleep(0.02)
        assert engine.stopped > before_stopped


def test_gemini_interactions_background_stream_resume_tools_terminals_and_concurrency(service):
    engine, model, urls, key, second = service
    with make_client(urls["gemini"], key) as api:
        # 1) Multi-hop disconnect + last_event_id incremental resume on background stream=True.
        engine.output = "one two three four five six seven eight nine ten"
        engine.delay = 0.025
        initial_stream = api.interactions.create(
            model=model.id,
            input="resume interaction",
            background=True,
            stream=True,
            generation_config={"thinking_level": "none"},
        )
        hop1 = []
        for ev in initial_stream:
            hop1.append(ev)
            if ev.event_type == "step.delta":
                break
        initial_stream.close()
        iid = hop1[0].interaction.id
        assert hop1[0].event_type == "interaction.created"

        # Hop 2: resume from hop1's last event_id, read 2 events, disconnect again.
        hop2_stream = api.interactions.get(id=iid, stream=True, last_event_id=hop1[-1].event_id)
        hop2 = []
        for ev in hop2_stream:
            hop2.append(ev)
            if len(hop2) == 2 or ev.event_type == "interaction.completed":
                break
        hop2_stream.close()

        # Hop 3: resume to completion.
        hop3 = list(api.interactions.get(id=iid, stream=True, last_event_id=hop2[-1].event_id))
        combined = hop1 + hop2 + hop3
        ids = [e.event_id for e in combined]
        assert ids == [str(i) for i in range(1, len(ids) + 1)]
        assert combined[-1].event_type == "interaction.completed"
        reassembled = "".join(
            e.delta.text for e in combined if e.event_type == "step.delta" and e.delta.type == "text"
        )
        assert reassembled == engine.output
        assert api.interactions.get(id=iid).output_text == engine.output

        # Post-terminal replay: full, Last-Event-ID HTTP header, and at-end (empty clean stream).
        full_replay = list(api.interactions.get(id=iid, stream=True))
        assert [e.event_id for e in full_replay] == ids
        end_replay = list(api.interactions.get(id=iid, stream=True, last_event_id=ids[-1]))
        assert end_replay == []
        raw_hdr = httpx.get(
            f"{urls['gemini']}/v1beta/interactions/{iid}?stream=true",
            headers={"x-goog-api-key": key, "Last-Event-ID": ids[-2]},
            trust_env=False,
        )
        assert raw_hdr.status_code == 200
        assert f"id: {ids[-1]}\n" in raw_hdr.text
        assert '"interaction.completed"' in raw_hdr.text

        # Invalid cursors & stream=False guard.
        with pytest.raises(ierrors.APIError) as bad_non_stream:
            api.interactions.get(id=iid, last_event_id="1")
        assert bad_non_stream.value.status_code == 400
        with pytest.raises(ierrors.APIError) as bad_unknown:
            list(api.interactions.get(id=iid, stream=True, last_event_id="99999"))
        assert bad_unknown.value.status_code == 400
        with pytest.raises(ierrors.APIError) as bad_empty:
            list(api.interactions.get(id=iid, stream=True, last_event_id=""))
        assert bad_empty.value.status_code == 400

        # Auth & account isolation on GET stream.
        with make_client(urls["gemini"], second) as other, pytest.raises(ierrors.APIError) as iso:
            list(other.interactions.get(id=iid, stream=True))
        assert iso.value.status_code == 404
        unauth = httpx.get(
            f"{urls['gemini']}/v1beta/interactions/{iid}?stream=true", trust_env=False
        )
        assert unauth.status_code == 401

        # Deletion removes interaction and its event stream (404 on subsequent GET stream).
        api.interactions.delete(id=iid)
        with pytest.raises(ierrors.APIError) as deleted_err:
            list(api.interactions.get(id=iid, stream=True))
        assert deleted_err.value.status_code == 404

        # 2) Non-background & store=False hot paths do NOT retain resumable event streams.
        engine.delay = 0
        engine.output = "plain interaction"
        plain = api.interactions.create(
            model=model.id,
            input="plain",
            store=True,
            generation_config={"thinking_level": "none"},
        )
        with pytest.raises(ierrors.APIError) as plain_err:
            list(api.interactions.get(id=plain.id, stream=True))
        assert plain_err.value.status_code == 400
        ephemeral = api.interactions.create(
            model=model.id,
            input="ephemeral",
            store=False,
            generation_config={"thinking_level": "none"},
        )
        with pytest.raises(ierrors.APIError) as eph_err:
            list(api.interactions.get(id=ephemeral.id, stream=True))
        assert eph_err.value.status_code == 404

        # 3) background=True, stream=False with thinking -> GET ?stream=true full stream.
        engine.output = "deep plan</think>final answer"
        engine.delay = 0.015
        bg_think = api.interactions.create(
            model=model.id,
            input="think in bg",
            background=True,
            generation_config={"thinking_level": "high"},
        )
        think_events = list(api.interactions.get(id=bg_think.id, stream=True))
        assert think_events[0].event_type == "interaction.created"
        assert any(
            e.event_type == "step.delta" and e.delta.type == "thought_summary"
            for e in think_events
        )
        assert think_events[-1].event_type == "interaction.completed"
        assert think_events[-1].interaction.status == "completed"

        # 4) Tools in background stream: disconnect mid-arguments_delta -> resume -> follow-up!
        long_code = "009-中文🚀-" + ("q" * 200)
        engine.output = (
            f"<tool_call>\n<function=lookup>\n<parameter=code>\n{long_code}\n</parameter>\n"
            "<parameter=count>\n6\n</parameter>\n</function>\n</tool_call>"
        )
        engine.delay = 0.015
        tool_stream = api.interactions.create(
            model=model.id,
            input="run tool in bg",
            tools=[
                {"type": "function", "name": "lookup", "description": "find", "parameters": SCHEMA}
            ],
            background=True,
            stream=True,
            generation_config={"thinking_level": "none", "tool_choice": "any"},
        )
        part1 = []
        for ev in tool_stream:
            part1.append(ev)
            if ev.event_type == "step.delta" and ev.delta.type == "arguments_delta":
                break
        tool_stream.close()
        tool_iid = part1[0].interaction.id
        part2 = list(
            api.interactions.get(id=tool_iid, stream=True, last_event_id=part1[-1].event_id)
        )
        tool_all = part1 + part2
        assert [e.event_id for e in tool_all] == [str(i) for i in range(1, len(tool_all) + 1)]
        assert tool_all[-1].event_type == "interaction.completed"
        assert tool_all[-1].interaction.status == "requires_action"
        arg_deltas = [
            e.delta.arguments
            for e in tool_all
            if e.event_type == "step.delta" and e.delta.type == "arguments_delta"
        ]
        assert len(arg_deltas) >= 2
        assert json.loads("".join(arg_deltas)) == {"code": long_code, "count": 6}
        fc_step = next(s for s in tool_all[-1].interaction.steps if s.type == "function_call")

        engine.delay = 0
        engine.output = "after bg tool"
        cont = api.interactions.create(
            model=model.id,
            previous_interaction_id=tool_iid,
            input=[
                {
                    "type": "function_result",
                    "call_id": fc_step.id,
                    "name": "lookup",
                    "result": {"ok": True},
                }
            ],
            tools=[
                {"type": "function", "name": "lookup", "description": "find", "parameters": SCHEMA}
            ],
            generation_config={"thinking_level": "none"},
        )
        assert cont.status == "completed" and cont.output_text == "after bg tool"

        # 5) Terminal states: incomplete (max_output_tokens) and failed (mid-stream failure).
        engine.output = "word " * 40
        engine.delay = 0.01
        inc = api.interactions.create(
            model=model.id,
            input="short limit",
            background=True,
            generation_config={"thinking_level": "none", "max_output_tokens": 2},
        )
        inc_events = list(api.interactions.get(id=inc.id, stream=True))
        assert inc_events[-1].event_type == "interaction.completed"
        assert inc_events[-1].interaction.status == "incomplete"

        engine.output = "hello world token three four five"
        engine.fail_after = 2
        engine.delay = 0.01
        fail_bg = api.interactions.create(
            model=model.id,
            input="fail bg",
            background=True,
            generation_config={"thinking_level": "none"},
        )
        fail_events = list(api.interactions.get(id=fail_bg.id, stream=True))
        assert fail_events[-1].event_type == "error"
        assert fail_events[-1].error.code == "INTERNAL"
        assert api.interactions.get(id=fail_bg.id).status == "failed"
        engine.fail_after = None

        # 6) Live cancellation delivers interaction.status_update(cancelled) & post-cancel replay.
        engine.output = "slow " * 200
        engine.delay = 0.02
        cancel_bg = api.interactions.create(
            model=model.id,
            input="cancel live int",
            background=True,
            generation_config={"thinking_level": "none"},
        )

        def watch_int(int_id: str):
            with make_client(urls["gemini"], key) as sub_api:
                return list(sub_api.interactions.get(id=int_id, stream=True))

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            watcher = pool.submit(watch_int, cancel_bg.id)
            time.sleep(0.08)
            assert api.interactions.cancel(id=cancel_bg.id).status == "cancelled"
            cancel_events = watcher.result(timeout=5)
        assert cancel_events[-1].event_type == "interaction.status_update"
        assert cancel_events[-1].status == "cancelled"
        assert [e.event_id for e in cancel_events] == [
            str(i) for i in range(1, len(cancel_events) + 1)
        ]
        replay_cancel = list(
            api.interactions.get(id=cancel_bg.id, stream=True, last_event_id="1")
        )
        assert replay_cancel[-1].event_type == "interaction.status_update"
        assert replay_cancel[-1].status == "cancelled"

        # 7) Concurrent reconnects at different cursors while one subscriber disconnects early.
        engine.output = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
        engine.delay = 0.025
        conc_bg = api.interactions.create(
            model=model.id,
            input="concurrent int",
            background=True,
            generation_config={"thinking_level": "none"},
        )

        def sub_int(last_id):
            with make_client(urls["gemini"], key) as sub_api:
                kwargs = {"id": conc_bg.id, "stream": True}
                if last_id is not None:
                    kwargs["last_event_id"] = last_id
                return list(sub_api.interactions.get(**kwargs))

        def sub_int_drop():
            with make_client(urls["gemini"], key) as sub_api:
                s = sub_api.interactions.get(id=conc_bg.id, stream=True)
                first = next(iter(s))
                s.close()
                return first.event_type

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            f_all = pool.submit(sub_int, None)
            f_after1 = pool.submit(sub_int, "1")
            f_all2 = pool.submit(sub_int, None)
            f_drop = pool.submit(sub_int_drop)
            assert f_drop.result(timeout=5) == "interaction.created"
            ev_all = f_all.result(timeout=5)
            ev_after1 = f_after1.result(timeout=5)
            ev_all2 = f_all2.result(timeout=5)

        assert ev_all[-1].event_type == "interaction.completed"
        assert [e.event_id for e in ev_all] == [e.event_id for e in ev_all2]
        assert [e.event_id for e in ev_after1] == [e.event_id for e in ev_all[1:]]
        assert "".join(
            e.delta.text
            for e in ev_after1
            if e.event_type == "step.delta" and e.delta.type == "text"
        ) == engine.output

