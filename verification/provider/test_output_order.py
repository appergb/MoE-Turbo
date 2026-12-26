"""Guard the chronological order of unstructured text and tool calls with a fallback schema."""

import pytest

from verification.provider import test_gemini_compat as gemini
from verification.provider import test_openai_compat as openai


@pytest.mark.parametrize("provider", ["openai", "gemini"])
def test_tools_before_schema_fallback_do_not_move_prior_text(service, provider):
    engine, model, urls, key, _ = service
    engine.output = "checking details" + openai.CALL_LOOKUP
    request = {
        "model": model.id,
        "input": "choose",
        "tools": [openai.RESP_TOOL_LOOKUP],
        "stream": True,
    }
    if provider == "openai":
        with openai.make_client(urls["openai"], key) as api:
            stream = api.responses.create(
                **request,
                reasoning={"effort": "none"},
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "answer",
                        "schema": openai.SCHEMA,
                        "strict": True,
                    }
                },
            )
            events = list(stream)
            assert events[-1].type == "response.completed"
            assert [it.type for it in events[-1].response.output] == ["message", "function_call"]
            assert [e.item.type for e in events if e.type == "response.output_item.added"] == [
                "message",
                "function_call",
            ]
            assert events[-1].response.output_text == "checking details"
    else:
        with gemini.make_client(urls["gemini"], key) as api:
            stream = api.interactions.create(
                **request,
                generation_config={"thinking_level": "none"},
                response_mime_type="application/json",
                response_format=gemini.SCHEMA,
            )
            events = list(stream)
            assert events[-1].event_type == "interaction.completed"
            assert [it.type for it in events[-1].interaction.steps] == [
                "model_output",
                "function_call",
            ]
            assert [e.step.type for e in events if e.event_type == "step.start"] == [
                "model_output",
                "function_call",
            ]
            assert events[-1].interaction.output_text == "checking details"
