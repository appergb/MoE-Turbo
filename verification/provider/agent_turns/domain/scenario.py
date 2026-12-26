"""Deterministic synthetic scenario shared by every protocol driver and offline fixture."""

from __future__ import annotations

TOOL_NAME = "record_note"
TOOL_DESCRIPTION = "Record a structured verification note for the caller."

# Deliberately longer than the provider's 128-character tool-argument split boundary and
# composed only of unambiguous ASCII so a real model can copy it verbatim.
TOOL_PAYLOAD = (
    "alpha-7f3a/bravo-8c2d/charlie-9e4b/delta-1a2b/echo-5c6d/foxtrot-3e4f/"
    "golf-7a8b/hotel-9c0d/india-1e2f/juliet-3a4b/kilo-5c6d/lima-7e8f"
)

NOTE_SCHEMA = {
    "type": "object",
    "properties": {
        "code": {"type": "string"},
        "count": {"type": "integer"},
        "payload": {"type": "string"},
    },
    "required": ["code", "count", "payload"],
    "additionalProperties": False,
}

EXPECTED_ARGUMENTS = {"code": "007", "count": 2, "payload": TOOL_PAYLOAD}

SYSTEM_PROMPT = (
    "You are a precise tool-using assistant. When asked, call the declared function exactly "
    "as instructed. After a tool result is returned, reply with the verification_code value "
    "from that result and nothing else."
)

TOOL_PROMPT = (
    'Call record_note exactly once with code "007", count 2, and payload exactly:\n'
    f"{TOOL_PAYLOAD}\n"
    "Do not change any character of the payload."
)

TOOL_RESULT = {"status": "ok", "verification_code": "K7-419"}
TOOL_RESULT_JSON = '{"status":"ok","verification_code":"K7-419"}'
FINAL_CODE = "K7-419"

LONG_OUTPUT_PROMPT = (
    "Write the integers from 1 to 400, one per line, with no explanation or other text."
)
PROBE_PROMPT = "Compute 6 times 7. Reply with just the two digits."
PROBE_CODE = "42"

TOOL_MAX_TOKENS = 384
FINAL_MAX_TOKENS = 32
LONG_OUTPUT_MAX_TOKENS = 384
PROBE_MAX_TOKENS = 24

MIN_DELTA_FRAGMENTS = 2

NOT_APPLICABLE_CANCEL_STATE = (
    "This protocol's streaming responses are not addressable resources; client-disconnect "
    "recovery is verified by stream_close_recovery."
)
