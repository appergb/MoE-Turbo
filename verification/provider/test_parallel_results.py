"""Real SDK continuations must associate each tool result with the original call."""

import pytest
from google.genai import types

from verification.provider.test_gemini_compat import CALL_FETCH, CALL_LOOKUP, SCHEMA, make_client


@pytest.mark.parametrize(
    "mode", ["plain", "first-id", "last-id", "without-ids", "split", "explicit"]
)
def test_gemini_parallel_repeated_tools_keep_call_order(service, mode):
    engine, model, urls, key, _ = service
    engine.output = CALL_LOOKUP + CALL_FETCH + CALL_LOOKUP.replace("009", "010")
    prompt = types.Content(role="user", parts=[types.Part.from_text(text="Run all three tools")])
    config = types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_budget=0),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        tools=[
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(name="lookup", parameters_json_schema=SCHEMA),
                    types.FunctionDeclaration(
                        name="fetch",
                        parameters_json_schema={
                            "type": "object",
                            "properties": {"url": {"type": "string"}},
                        },
                    ),
                ]
            )
        ],
    )
    with make_client(urls["gemini"], key) as api:
        first = api.models.generate_content(model=model.id, contents=[prompt], config=config)
        previous = first.candidates[0].content
        calls = [part.function_call for part in previous.parts]
        assert [c.name for c in calls] == ["lookup", "fetch", "lookup"]
        assert calls[0].args["code"] == "009" and calls[2].args["code"] == "010"
        if mode == "without-ids":
            for call in calls:
                call.id = None
        # Names alone disambiguate different functions. Within a name, reserve explicit IDs.
        labels = ["FIRST_RESULT", "MIDDLE_RESULT", "FINAL_RESULT"]
        explicit = {"first-id": {0}, "last-id": {0}, "split": {0}, "explicit": {0, 1, 2}}.get(
            mode, set()
        )
        order = [2, 0, 1] if mode in ("last-id", "split", "explicit") else [0, 2, 1]
        replies = [
            types.Part.from_function_response(
                name=calls[i].name,
                id=calls[i].id if i in explicit else None,
                response={"value": labels[i]},
            )
            for i in order
        ]
        parts = [[reply] for reply in replies] if mode == "split" else [replies]
        engine.output = "continued"
        result = api.models.generate_content(
            model=model.id,
            contents=[prompt, previous, *[types.Content(role="user", parts=p) for p in parts]],
            config=config,
        )
        assert result.text == "continued"
        decoded = model.codec.decode(engine.last.ids)
        assert all(decoded.count(label) == 1 for label in labels)
        assert sorted(labels, key=decoded.index) == labels
