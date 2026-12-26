"""The composed SDK endpoints must use the same prompt for equivalent declarations."""

from contextlib import ExitStack

from google.genai import types

from verification.provider import test_anthropic_compat as anthropic
from verification.provider import test_gemini_compat as gemini
from verification.provider import test_openai_compat as openai


def test_equivalent_tool_sets_share_order_without_crossing_accounts(service):
    engine, model, urls, key, second = service
    engine.output = "shared"
    engine.compute_reuse = True
    prompt = "Same SDK request. " * 320
    tools = [dict(t["function"]) for t in [openai.TOOL_LOOKUP, openai.TOOL_FETCH]]
    tools[0]["name"] = "lookup_session"
    tools[1]["name"] = "fetch_session"
    with ExitStack() as stack:
        o = stack.enter_context(openai.make_client(urls["openai"], key))
        a = stack.enter_context(anthropic.make_client(urls["anthropic"], key))
        g = stack.enter_context(gemini.make_client(urls["gemini"], key))
        messages = [{"role": "user", "content": prompt}]
        o.chat.completions.create(
            model=model.id,
            messages=messages,
            reasoning_effort="none",
            tools=[{"type": "function", "function": t} for t in tools],
        )
        original = engine.last
        tools.reverse()
        r = o.responses.create(
            model=model.id,
            input=prompt,
            reasoning={"effort": "none"},
            tools=[{"type": "function", **t} for t in tools],
        )
        aa = a.messages.create(
            model=model.id,
            messages=messages,
            thinking={"type": "disabled"},
            max_tokens=32,
            tools=[
                {
                    "name": t["name"],
                    "description": t["description"],
                    "input_schema": t["parameters"],
                }
                for t in tools
            ],
        )
        gg = g.models.generate_content(
            model=model.id,
            contents=prompt,
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_budget=0),
                tools=[
                    types.Tool(
                        function_declarations=[
                            types.FunctionDeclaration(
                                name=t["name"],
                                description=t["description"],
                                parameters_json_schema=t["parameters"],
                            )
                            for t in tools
                        ]
                    )
                ],
            ),
        )

        interaction = g.interactions.create(
            model=model.id,
            input=prompt,
            generation_config={"thinking_level": "none"},
            tools=[{"type": "function", **t} for t in tools],
        )
        hits = [
            r.usage.input_tokens_details.cached_tokens,
            aa.usage.cache_read_input_tokens,
            gg.usage_metadata.cached_content_token_count,
            interaction.usage.total_cached_tokens,
        ]
        assert hits == [len(original.ids) - 1] * 4
        assert all(req.ids == original.ids for req in engine.history)
        other = stack.enter_context(openai.make_client(urls["openai"], second))
        other.responses.create(
            model=model.id,
            input=prompt,
            reasoning={"effort": "none"},
            tools=[{"type": "function", **t} for t in tools],
        )
        assert engine.last.ids != original.ids
        other_text = model.codec.decode(engine.last.ids)
        assert other_text.index("fetch_session") < other_text.index("lookup_session")
        tools[0]["description"] = "NEW_DOCUMENTATION"
        o.responses.create(
            model=model.id,
            input=prompt,
            reasoning={"effort": "none"},
            tools=[{"type": "function", **t} for t in tools],
        )
        changed = model.codec.decode(engine.last.ids)
        assert changed.index("lookup_session") < changed.index("fetch_session")
        assert "NEW_DOCUMENTATION" in changed and "Fetch a document" not in changed
