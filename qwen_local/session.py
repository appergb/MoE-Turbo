"""A single resident Qwen4 worker and lossless conversation history for coding clients."""

import array
import contextlib
import ctypes
import hashlib
import json
import os
import re
import secrets
import sys
import tempfile
import threading
import time
from functools import lru_cache
from collections import OrderedDict
from types import SimpleNamespace

from qwen_local import polystrata as poly
from qwen_local.chat import TextTokenizer, append_turn, chat_ids
from qwen_local.config import load_config
from qwen_local.dispatch import Cancelled, EngineError, NativeBatch, Turn
from qwen_local.lowbit_engine import (
    BASE,
    EDITION,
    MAX_CONTEXT,
    QUANTIZATION,
    REVISION,
    SERVING_PLE,
    Decode,
    build_info,
    executable,
    kv_format,
    poly_session,
    uses_kv_block_cache,
)
from qwen_local.streaming import LoopGuard, TokenStream
from qwen_local.vision import Picture, expand

MODEL = "Qwen4-35B-A3B"
MODEL_IDS = {MODEL.lower(), "qwen/" + MODEL.lower(), "qwen-lo/" + MODEL.lower(), "qwen4-local"}
RESIDENT_CONTEXT = MAX_CONTEXT
RUNTIME_CONFIG = load_config()


@contextlib.contextmanager
def awake():
    """Prevent Windows host idle-sleep while a generation is active; no-op on Linux/macOS."""
    if sys.platform != "win32":
        yield
        return
    set_state = ctypes.windll.kernel32.SetThreadExecutionState
    previous = set_state(0x80000001)
    try:
        yield
    finally:
        if previous:
            set_state(previous)


class BudgetError(ValueError):
    """A request cannot be admitted, even without reserving any optional output."""

    def __init__(self, message, code, input_tokens):
        super().__init__(message)
        self.code = code
        self.input_tokens = input_tokens


def output_budget(requested, input_tokens, context, default=16384):
    """Admit only a generation budget the caller explicitly asked the model to keep."""
    remaining = context - input_tokens
    if remaining <= 0:
        raise BudgetError(
            f"Input including history and tools uses {input_tokens} tokens. "
            f"Context is {context}. Reduce input to at most {context - 1} tokens to allow generation.",
            "context_length_exceeded",
            input_tokens,
        )
    if requested is None:
        return min(default, remaining)
    if type(requested) is float and requested.is_integer():
        requested = int(requested)
    if type(requested) is not int or requested < 1:
        raise BudgetError(
            "The output token limit must be a positive integer.", "invalid_output_limit", input_tokens
        )
    if requested > remaining:
        raise BudgetError(
            f"Requested output uses {requested} tokens, but only {remaining} remain in the context. "
            f"Reduce input to at most {context - requested} tokens or lower max_output_tokens.",
            "context_length_exceeded",
            input_tokens,
        )
    return requested


def prompt_anchor(ids):
    if len(ids) >= 16384:
        return len(ids) - 256
    if len(ids) >= 2048:
        return len(ids) - 128
    return None


DEFAULT_EFFORT = RUNTIME_CONFIG["model"]["default_reasoning_effort"]
DEFAULT_MAX_OUTPUT_TOKENS = RUNTIME_CONFIG["model"]["default_max_output_tokens"]
EFFORT = {
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
    "medium": "high",
    "minimal": "low",
    "low": "low",
    "none": "off",
    "off": "off",
}


def resolve_effort(req, tok):
    """Follow client-sent reasoning effort without imposing a server default.

    When the client omits all reasoning controls, delegates directly to
    Qwen4ChatEncoder native defaults (None -> high).
    """
    reasoning = req.get("reasoning")
    if reasoning is not None and not isinstance(reasoning, dict):
        raise ValueError("reasoning must be an object")
    ctk = req.get("chat_template_kwargs")
    if ctk is not None and not isinstance(ctk, dict):
        raise ValueError("chat_template_kwargs must be an object")
    raw_effort = req.get("reasoning_effort")
    if isinstance(raw_effort, str) and not raw_effort.strip():
        raw_effort = None
    if raw_effort is None and isinstance(reasoning, dict):
        raw_effort = reasoning.get("effort")
        if isinstance(raw_effort, str) and not raw_effort.strip():
            raw_effort = None
    if raw_effort is None and isinstance(ctk, dict):
        raw_effort = ctk.get("reasoning_effort")
        if isinstance(raw_effort, str) and not raw_effort.strip():
            raw_effort = None
    if "enable_thinking" in req:
        enable_thinking = req.get("enable_thinking")
    elif isinstance(ctk, dict) and "enable_thinking" in ctk:
        enable_thinking = ctk.get("enable_thinking")
    else:
        enable_thinking = None
    if enable_thinking is not None and type(enable_thinking) is not bool:
        raise ValueError("enable_thinking must be boolean")
    mapped = None
    if raw_effort is not None:
        if not isinstance(raw_effort, str):
            raise ValueError("Unknown reasoning effort")
        mapped = EFFORT.get(raw_effort.strip().lower())
        if not mapped:
            raise ValueError("Unknown reasoning effort")
    encoder = getattr(tok, "encoder", None)
    if encoder is not None and hasattr(encoder, "normalize_thinking_controls"):
        return encoder.normalize_thinking_controls(enable_thinking, mapped)
    if enable_thinking is False:
        if mapped is not None and mapped != "off":
            raise ValueError("Conflicting enable_thinking and reasoning_effort")
        return "off"
    if enable_thinking is True and mapped == "off":
        raise ValueError("Conflicting enable_thinking and reasoning_effort")
    return mapped or "high"


def json_text(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def as_text(body):
    if body is None:
        return ""
    if isinstance(body, str):
        return body
    if not isinstance(body, list):
        raise ValueError("Expected text or text content parts")
    parts = []
    for p in body:
        if isinstance(p, str):
            parts.append(p)
        elif (
            isinstance(p, dict)
            and p.get("type") in ("text", "input_text", "output_text")
            and isinstance(p.get("text"), str)
        ):
            parts.append(p["text"])
        else:
            raise ValueError("Expected text content parts")
    return "".join(parts)


def normalize_messages(messages, pictures=None):
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected a non-empty messages array")
    out = []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in (
            "developer",
            "system",
            "assistant",
            "user",
            "tool",
        ):
            raise ValueError("Invalid message format or role")
        content = m.get("content")
        if isinstance(content, list) and any(isinstance(p, Picture) for p in content):
            if pictures is None or m["role"] not in ("user", "tool"):
                raise ValueError("Images are valid in user messages and tool results only")
            parts = []
            for part in content:
                if isinstance(part, Picture):
                    pictures.append(part)
                    parts.append(dict(type="image", key=part.key))
                else:
                    parts.append(dict(type="text", text=as_text([part])))
            normalized = dict(role=m["role"], content=parts)
        else:
            normalized = dict(role=m["role"], content=as_text(content))
        if m.get("role") == "tool":
            normalized["tool_call_id"] = str(m.get("tool_call_id", ""))
        if m.get("role") == "assistant":
            if m.get("reasoning_content") or m.get("reasoning"):
                normalized["reasoning_content"] = as_text(m.get("reasoning_content") or m.get("reasoning"))
            if m.get("tool_calls"):
                normalized["tool_calls"] = []
                for c in m["tool_calls"]:
                    f = c.get("function", c)
                    args = f.get("arguments", {})
                    if isinstance(args, str):
                        args = json.loads(args)
                    if not isinstance(args, dict) or not isinstance(f.get("name"), str):
                        raise ValueError("Invalid function call")
                    normalized["tool_calls"].append(
                        dict(
                            id=str(c.get("id", "")),
                            type="function",
                            function=dict(name=f["name"], arguments=args),
                        )
                    )
        out.append(normalized)
    return out


def normalize_tools(tools):
    result = []
    for item in tools or []:
        if not isinstance(item, dict) or item.get("type", "function") != "function":
            raise ValueError("Only function tools are supported")
        f = item.get("function", item)
        if not isinstance(f, dict) or not isinstance(f.get("name"), str) or not f["name"]:
            raise ValueError("Missing tool name")
        params = f.get("parameters") or {"type": "object", "properties": {}}
        if not isinstance(params, dict):
            raise ValueError("Invalid parameters schema")
        result.append(
            dict(
                type="function",
                function=dict(name=f["name"], description=f.get("description", ""), parameters=params),
            )
        )
    return result


class ModelOutputError(RuntimeError):
    """Invalid or incomplete generated markup. The original request may be retried."""

    def __init__(self, message, code="invalid_model_output"):
        super().__init__(message)
        self.code = code


class LoopDetected(ModelOutputError):
    """NativeBatch stops the slot in its finally block."""

    def __init__(self, reason: str):
        super().__init__(reason, "generation_loop")
        self.reason = reason


def _canonical_assistant_signature(msg):
    """Stable assistant output signature ignoring reasoning_content and tool_call IDs."""
    calls = []
    for c in msg.get("tool_calls") or ():
        fn = c.get("function", c)
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                pass
        calls.append([fn.get("name", ""), args])
    return {
        "role": "assistant",
        "content": msg.get("content") or "",
        "tool_calls": calls,
    }


def _decode_calls(block, schemas):
    """Decode and recover every call inside one complete Qwen control-token block.

    Returns (calls, commentary_text). A block may hold more than one <function=...>
    call (parallel calls written in one wrapper) and recovered calls may carry text
    written next to them. Truly unparseable blocks still fail closed.
    """
    def parse(text, wrapped):
        parser = poly.OutputParser(thinking=False, tools=list(schemas.values()), compact_think=True,
                                   recover=True, declared_only=True, stream_tools=False)
        feed = "<tool_call>" + text + "</tool_call>" if wrapped else text
        return parser, parser.feed(feed) + parser.finish("stop")

    # The control tokens already delimited the block; parse its text directly first so
    # recovered calls can carry commentary before/after them or several calls at once.
    parser, events = parse(block, False)
    accepted = [e.call for e in events if e.kind == "tool_call"]
    if not accepted:
        # Wrapped JSON calls and undeclared-name detection only surface inside a wrapper.
        parser, events = parse(block, True)
        accepted = [e.call for e in events if e.kind == "tool_call"]
    try:
        if not accepted or parser.unread:
            if parser.unread_names:
                raise ModelOutputError("Function not offered", "unknown_tool")
            raise ValueError("Unconfirmed tool call")
        calls = []
        for call in accepted:
            if call.name not in schemas:
                raise ModelOutputError("Function not offered", "unknown_tool")
            calls.append(dict(id=call.id, type="function",
                              function=dict(name=call.name, arguments=json_text(call.arguments))))
        # OutputParser's own wrapper markers can surface as content when a call is
        # recovered from a differently-spelled opener; they are not model answer text.
        commentary = "".join(e.text for e in events if e.kind == "content"
                             and (e.text or "").strip() not in ("<tool_call>", "</tool_call>"))
        return calls, commentary
    except (ModelOutputError, ValueError) as exc:
        print("tool_call_decode_failed", json.dumps(dict(
            error=type(exc).__name__, code=getattr(exc, "code", None),
            unread=parser.unread, unread_names=parser.unread_names,
            notes=list(parser.notes), block=block[:8000],
            events=[[e.kind, (e.text or "")[:200], getattr(e.call, "name", None)] for e in events]
            if "events" in locals() else [],
        ), ensure_ascii=False), flush=True)
        raise


def parse_completion(tok, effort, raw, tools):
    ids = raw["ids"]
    stopped = raw["finish"] == "stop"
    start = 0
    if effort != "off":
        if 248069 not in ids:
            if stopped:
                raise ModelOutputError("Unclosed reasoning", "incomplete_reasoning")
            return "", []
        start = ids.index(248069) + 1
    elif ids and ids[0] == 248069:
        start = 1
    # Literal tag text in code samples is ordinary data, only control IDs delimit calls.
    try:
        pos = ids.index(248058, start)
    except ValueError:
        pos = len(ids)
    text = tok.model.decode(ids[start:pos])
    if not stopped or pos == len(ids):
        return text, []
    schemas = {t["function"]["name"]: t["function"] for t in tools}
    calls = []
    try:
        while pos < len(ids):
            try:
                end = ids.index(248059, pos + 1)
                closed = True
            except ValueError:
                # Natural stop with the closing control token omitted: recover the
                # completed call from the rest of the turn, as PolyStrata does.
                end, closed = len(ids), False
            decoded, commentary = _decode_calls(tok.model.decode(ids[pos + 1:end]), schemas)
            calls.extend(decoded)
            if commentary:
                text += commentary
            if not closed:
                break
            try:
                pos = ids.index(248058, end + 1)
            except ValueError:
                pos = len(ids)
            tail = tok.model.decode(ids[end + 1:pos])
            if tail.strip():
                if 248059 in ids[end + 1:pos]:
                    raise ValueError("Unexpected tool closing token")
                text += tail
    except (KeyError, ValueError, TypeError, RecursionError) as exc:
        print("tool_call_parse_failed", json.dumps(dict(
            error=type(exc).__name__, detail=str(exc)[:300], effort=effort,
            finish=raw.get("finish"), position=pos, total=len(ids),
            tail_ids=ids[max(0, pos - 4):pos + 24],
            tail_text=tok.model.decode(ids[max(0, pos - 4):pos + 600])[:4000],
        ), ensure_ascii=False), flush=True)
        raise ModelOutputError("Malformed function call", "invalid_tool_call") from exc
    return text, calls


def digest(session, effort, tools, messages):
    doc = []
    for message in messages:
        text = message.get("content") or ""
        if len(text) > 65536:
            message = dict(message, content={"sha256": hashlib.sha256(text.encode()).hexdigest()})
        doc.append(message)
    return hashlib.sha256(json_text([session, effort, tools, doc]).encode()).digest()


class History:
    """Bounded immutable continuations keyed by tenant-scoped session, render parameters and transcript."""

    def __init__(self, tok, *, max_turns=96, max_reasoning=256, max_reasoning_bytes=16 << 20):
        self.tok = tok
        self.lock = threading.Lock()
        self.turns = OrderedDict()
        self.boundaries = OrderedDict()
        self.reasoning_cache = OrderedDict()
        self._reasoning_bytes = 0
        self._max_turns = max_turns
        self._max_reasoning = max_reasoning
        self._max_reasoning_bytes = max_reasoning_bytes

    def clear(self):
        with self.lock:
            self.turns.clear()
            self.boundaries.clear()
            self.reasoning_cache.clear()
            self._reasoning_bytes = 0

    @staticmethod
    def _recovery_key(session, effort, tools, prior_messages, assistant_msg):
        scope = session[:2] if isinstance(session, tuple) else str(session)
        prior = []
        for m in prior_messages:
            if m.get("role") == "assistant":
                prior.append(_canonical_assistant_signature(m))
            else:
                text = m.get("content") or ""
                if len(text) > 65536:
                    m = dict(m, content={"sha256": hashlib.sha256(text.encode()).hexdigest()})
                prior.append(m)
        payload = [scope, effort, tools, prior, _canonical_assistant_signature(assistant_msg)]
        return hashlib.sha256(json_text(payload).encode()).digest()

    def _put_reasoning(self, key, text, t_ids):
        if not text:
            return
        packed = array.array("i", t_ids) if t_ids else None
        size = len(text.encode("utf-8")) + (len(packed) * 4 if packed is not None else 0)
        if size > self._max_reasoning_bytes:
            return
        with self.lock:
            old = self.reasoning_cache.pop(key, None)
            if old is not None:
                self._reasoning_bytes -= old[2]
            self.reasoning_cache[key] = (text, packed, size)
            self._reasoning_bytes += size
            self.reasoning_cache.move_to_end(key)
            while (
                len(self.reasoning_cache) > self._max_reasoning
                or self._reasoning_bytes > self._max_reasoning_bytes
            ):
                _, evicted = self.reasoning_cache.popitem(last=False)
                self._reasoning_bytes -= evicted[2]

    def _restore_reasoning(self, session, effort, tools, messages):
        """Non-destructively re-attach original reasoning_content when clients strip it."""
        if not session or effort == "off" or not self.reasoning_cache:
            return messages, False
        restored = None
        changed = False
        for i, m in enumerate(messages):
            if m.get("role") == "assistant" and not m.get("reasoning_content"):
                key = self._recovery_key(session, effort, tools, messages[:i], m)
                with self.lock:
                    hit = self.reasoning_cache.get(key)
                    if hit is not None:
                        self.reasoning_cache.move_to_end(key)
                if hit is not None:
                    if restored is None:
                        restored = list(messages)
                    restored[i] = dict(m, reasoning_content=hit[0])
                    changed = True
        return (restored if changed else messages), changed

    @staticmethod
    def _fingerprint(session, prefix, text):
        scope = session[:2] if isinstance(session, tuple) else ("local", "")
        h = hashlib.sha256(json_text(scope).encode())
        h.update(len(prefix).to_bytes(8, "little"))
        h.update(prefix if isinstance(prefix, array.array) else array.array("i", prefix))
        h.update(text.encode())
        return h.digest()

    def mark_boundaries(self, session, ids, thought, raw):
        if len(raw) < 128 or not thought or thought != thought.strip():
            return
        if self.tok.tokenize_segment(thought) == raw:
            return
        if any(i >= 248044 or i < 0 for i in raw):
            return
        encoded = self.tok.model.decode_bytes(raw)
        if thought.encode() != encoded:
            return
        lengths = [len(self.tok.model.decode_single_token_bytes(i)) for i in raw]
        if max(lengths) > 255:
            return
        key = self._fingerprint(session, ids, thought)
        with self.lock:
            self.boundaries[key] = bytes(lengths)
            self.boundaries.move_to_end(key)
            while len(self.boundaries) > 96 or sum(map(len, self.boundaries.values())) > 8 << 20:
                self.boundaries.popitem(last=False)

    def _replay(self, session, effort, tools, messages):
        if not self.boundaries:
            return chat_ids(self.tok, messages, effort, tools)
        parts = self.tok.encoder.encode(
            messages, tools=tools, reasoning_effort=effort, add_generation_prompt=True
        )
        ids = []
        for part in parts:
            if not part.allow_special and part.tag == "asst/think" and len(part.text) >= 128:
                key = self._fingerprint(session, ids, part.text)
                with self.lock:
                    sizes = self.boundaries.get(key)
                    if sizes:
                        self.boundaries.move_to_end(key)
                if sizes:
                    buf = part.text.encode()
                    replay = []
                    offset = 0
                    for width in sizes:
                        piece = self.tok.model.encode_single_token(buf[offset : offset + width])
                        if not 0 <= piece < 248044:
                            break
                        replay.append(piece)
                        offset += width
                    if offset == len(buf):
                        ids.extend(replay)
                        continue
            ids.extend(self.tok.tokenize_segment(part.text, allow_special=part.allow_special))
        return ids

    def _lookup_turn(self, session, effort, tools, messages):
        count = len(messages)
        while count and messages[count - 1]["role"] in ("tool", "user"):
            count -= 1
        if 0 < count < len(messages) and messages[count - 1]["role"] == "assistant":
            identity = digest(session, effort, tools, messages[:count])
            with self.lock:
                match = self.turns.get(identity)
                if match is not None:
                    self.turns.move_to_end(identity)
            if match is not None:
                prefix, call_ids = match
                rest = messages[count:]
                if call_ids and rest[0]["role"] == "tool":
                    n = next((i for i, m in enumerate(rest) if m["role"] != "tool"), len(rest))
                    batch = {m.get("tool_call_id"): m for m in rest[:n]}
                    if set(batch) != set(call_ids) or len(batch) != n or len(call_ids) != n:
                        return None
                    rest = [batch[k] for k in call_ids] + rest[n:]
                suffix = append_turn(self.tok, [], [], rest, effort)
                ids = prefix[:]
                ids.extend(suffix)
                return ids, len(prefix) + 2
        return None

    def prepare(self, session, effort, tools, messages):
        if session:
            hit = self._lookup_turn(session, effort, tools, messages)
            if hit is not None:
                return hit
            recovered, changed = self._restore_reasoning(session, effort, tools, messages)
            if changed:
                hit = self._lookup_turn(session, effort, tools, recovered)
                if hit is not None:
                    return hit
                return self._replay(session, effort, tools, recovered), None
        return self._replay(session, effort, tools, messages), None

    def remember(self, session, effort, tools, messages, reply, ids, generated):
        if not session:
            return
        t_ids = reply.get("_thinking_ids")
        visible = normalize_messages([reply])[0]
        key = digest(session, effort, tools, messages + [visible])
        prefix = array.array("i", ids)
        prefix.extend(generated)
        with self.lock:
            self.turns[key] = (prefix, [c["id"] for c in visible.get("tool_calls", [])])
            self.turns.move_to_end(key)
            while len(self.turns) > self._max_turns:
                self.turns.popitem(last=False)
        if effort != "off" and visible.get("reasoning_content"):
            rkey = self._recovery_key(session, effort, tools, messages, visible)
            self._put_reasoning(rkey, visible["reasoning_content"], t_ids)


def sampling(req):
    opts = {}
    for k, low, high in [("temperature", 0, 2), ("top_p", 0, 1), ("top_k", 0, 248320), ("min_p", 0, 1), ("presence_penalty", -2, 2)]:
        value = req.get(k)
        if value is None:
            continue
        if (
            type(value) not in (float, int)
            or not low <= value <= high
            or (k == "top_k" and not isinstance(value, int))
        ):
            raise ValueError("Invalid " + k)
        opts["penalty_present" if k == "presence_penalty" else k] = value
    return opts


@lru_cache(maxsize=256)
def _compiled_json_validator(schema_text):
    """Compile a validated schema once for repeated Agent/tool turns."""
    from jsonschema import Draft202012Validator, SchemaError

    schema = json.loads(schema_text)
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError:
        raise ValueError("Invalid JSON schema") from None
    return Draft202012Validator(schema)


def response_validator(spec):
    kind = spec.get("type", "text")
    if kind == "text":
        return None
    if kind == "json_object":
        schema = {"type": "object"}
    elif kind == "json_schema":
        schema = spec.get("json_schema", spec).get("schema")
    else:
        raise ValueError("Expected text, json_object or json_schema")
    if not isinstance(schema, dict) or len(json_text(schema)) > 16384:
        raise ValueError("Expected a JSON schema of up to 16384 characters")
    def check(item, depth=0):
        if depth > 24:
            raise ValueError("Schema too deep")
        if isinstance(item, dict):
            if set(item) & {
                "$ref",
                "$dynamicRef",
                "$recursiveRef",
                "pattern",
                "patternProperties",
                "$schema",
                "$id",
            }:
                raise ValueError("Use inline JSON Schema without references or patterns")
            for child in item.values():
                check(child, depth + 1)
        if isinstance(item, list):
            for child in item:
                check(child, depth + 1)

    check(schema)
    return _compiled_json_validator(json_text(schema))


class LocalSession:
    """One fixed engine lifetime, shared weights, native per-sequence KV."""

    def __init__(self, backend="q4", threads=24, context=0, *, slots=1, verbose=True):
        if backend != "q4" or not 1 <= slots <= 16:
            raise ValueError("Expected q4 and 1 to 16 native slots")
        if context and not 8192 <= context <= MAX_CONTEXT:
            raise ValueError("Invalid context")
        self.tok = TextTokenizer()
        self.history = History(self.tok)
        self.backend, self.threads, self.slots = backend, threads or 24, slots
        self.capacity = context or RESIDENT_CONTEXT
        self.minimum = context
        self.verbose = verbose
        self.proc = self.batch = self.last = None
        self.runtime = contextlib.ExitStack()
        self.state = "idle"
        self.build = build_info()
        self.generation = 0
        self.last_used = time.monotonic()
        self.load_seconds = self.warm_seconds = None
        self.lock = threading.Lock()
        self.counters = dict(
            success=0, canceled=0, failed=0, cached_tokens=0, read_tokens=0, generated_tokens=0
        )

    def close(self):
        batch = self.batch
        if batch:
            batch.closing = True
        self.runtime.close()
        if batch:
            batch.reader.join(timeout=3)
        self.batch = self.proc = None
        self.history.clear()
        self.state = "idle"

    def status(self):
        proc, batch = self.proc, self.batch
        alive = bool(proc and proc.poll() is None and batch and not batch.fault)
        details = batch.status() if batch else {}
        state = self.state
        if state == "ready":
            if not alive:
                state = "failed"
            elif details.get("native_active"):
                state = "generating"
        return dict(
            model=MODEL,
            edition=EDITION,
            revision=REVISION,
            backend=self.backend,
            quantization=QUANTIZATION,
            ple=SERVING_PLE,
            kv_format="q8_0" if self.slots > 1 else kv_format(self.capacity, self.backend),
            kv_backing="kv_block_cache_4096_pinned_host" if uses_kv_block_cache(self.capacity, self.slots) else "cuda_vmm_device_host",
            kv_index="bf16" if os.environ.get("QWEN_KV_INDEX_BF16", "1") == "1" else "fp32",
            effort=DEFAULT_EFFORT,
            default_reasoning_effort=DEFAULT_EFFORT,
            default_max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS,
            max_context=self.capacity,
            minimum_context=self.minimum,
            threads=self.threads,
            context=self.capacity,
            loaded=alive,
            state=state,
            counters=self.counters.copy(),
            engine=executable().name,
            engine_revision=self.build.get("upstream"),
            engine_sha256=self.build.get("installed_sha256"),
            worker_pid=proc.pid if alive else None,
            generation=self.generation,
            load_seconds=self.load_seconds,
            warm_seconds=self.warm_seconds,
            last=self.last,
            parallel=self.slots,
            **details,
        )

    def warm(self):
        if self.batch and not self.batch.fault and self.proc.poll() is None:
            return
        self.close()
        self.state = "loading"
        args = SimpleNamespace(
            backend=self.backend,
            threads=self.threads,
            greedy=False,
            ple=SERVING_PLE,
            draft=RUNTIME_CONFIG["model"]["draft"],
            result=self.verbose,
            fresh_profile=False,
            production=True,
            slots=self.slots,
        )
        try:
            folder = self.runtime.enter_context(tempfile.TemporaryDirectory(dir=BASE))
            self.proc, self.load_seconds = self.runtime.enter_context(
                poly_session(args, self.capacity, folder)
            )
            self.batch = NativeBatch(self.proc, self.slots)
            self.generation += 1
            self.state = "warming"
            start = time.monotonic()
            sample = "".join(
                f"Build item {n}: module_{n % 13} checksum={n * 9871 % 7927} status=ready.\n"
                for n in range(72)
            )
            ids = chat_ids(self.tok, [dict(role="user", content=sample + "Reply OK.")], "off")
            warm = SimpleNamespace(
                seed=7, effort="off", max_new=1, greedy=True, pictures=[], serial_tools=False
            )
            self.batch.generate(Turn(), ids, warm, Decode(self.tok, "off", stream=False), None, None)
            self.warm_seconds = time.monotonic() - start
            self.last_used = time.monotonic()
            self.state = "ready"
            print(
                "resident batch ready",
                dict(
                    context=self.capacity,
                    slots=self.slots,
                    pid=self.proc.pid,
                    warm_s=round(self.warm_seconds, 3),
                ),
                flush=True,
            )
        except BaseException:
            self.close()
            self.state = "failed"
            raise

    def _encode(self, req, session):
        if req.get("model", MODEL).lower() not in MODEL_IDS:
            raise ValueError("Unknown model")
        if req.get("n", 1) != 1 or req.get("stop") or req.get("logprobs"):
            raise ValueError("Only one text completion without custom stop strings or logprobs is supported")
        effort = resolve_effort(req, self.tok)
        tool_choice = req.get("tool_choice") or "auto"
        forced_name = None
        if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
            forced_name = tool_choice.get("function", tool_choice).get("name")
            if not isinstance(forced_name, str) or not forced_name:
                raise ValueError("Expected a function name")
            tool_choice = "required"
        if tool_choice not in ("none", "auto", "required"):
            raise ValueError("Invalid tool_choice")
        tools = normalize_tools(req.get("tools")) if tool_choice != "none" else []
        if forced_name:
            tools = [t for t in tools if t["function"]["name"] == forced_name]
        if tool_choice == "required" and not tools:
            raise ValueError("tool_choice requires an available function")
        strict = {}
        for spec in req.get("tools") or []:
            fn = spec.get("function", spec)
            if fn.get("strict") and fn.get("parameters"):
                strict[fn["name"]] = response_validator(dict(type="json_schema", schema=fn["parameters"]))
        pictures = []
        msgs = normalize_messages(req.get("messages"), pictures)
        validator = response_validator(req.get("response_format") or {})
        if tool_choice == "required":
            directive = "You must call a provided function in this turn."
            if msgs[0]["role"] == "system":
                msgs[0] = dict(msgs[0], content=msgs[0]["content"] + "\n" + directive)
            else:
                msgs.insert(0, dict(role="system", content=directive))
        if validator:
            instruction = (
                "Return only valid JSON without Markdown. Match this JSON Schema exactly.\n"
                + json_text(validator.schema)
            )
            if msgs[0]["role"] == "system":
                msgs[0] = dict(msgs[0], content=msgs[0]["content"] + "\n" + instruction)
            else:
                msgs.insert(0, dict(role="system", content=instruction))
        def _build_ids(cur_msgs, cur_pics):
            if cur_pics:
                return expand(chat_ids(self.tok, cur_msgs, effort, tools), cur_pics), None
            return self.history.prepare(session, effort, tools, cur_msgs)

        ids, turn = _build_ids(msgs, pictures)
        if req.get("truncation") == "auto" and len(ids) >= self.capacity:
            # Drop oldest non-system/developer turns (keeping assistant tool_calls paired with tool outputs)
            while len(ids) >= self.capacity:
                drop_idx = next(
                    (i for i, m in enumerate(msgs) if m["role"] not in ("system", "developer")),
                    None,
                )
                if drop_idx is None or drop_idx >= len(msgs) - 1:
                    break
                drop_end = drop_idx + 1
                if msgs[drop_idx]["role"] == "assistant" and msgs[drop_idx].get("tool_calls"):
                    while drop_end < len(msgs) - 1 and msgs[drop_end]["role"] == "tool":
                        drop_end += 1
                if drop_end >= len(msgs):
                    break
                removed_img_count = sum(
                    1
                    for m in msgs[drop_idx:drop_end]
                    if isinstance(m.get("content"), list)
                    for part in m["content"]
                    if isinstance(part, dict) and part.get("type") == "image"
                )
                del msgs[drop_idx:drop_end]
                if removed_img_count:
                    del pictures[:removed_img_count]
                ids, turn = _build_ids(msgs, pictures)
        return ids, turn, pictures, msgs, tools, tool_choice, effort, validator, strict

    def count_input(self, req, session=""):
        return len(self._encode(req, session)[0])

    def chat(self, req, session="", on_text=None, tick=None, *, on_validated=None):
        started = time.perf_counter()
        ids, turn, pictures, msgs, tools, tool_choice, effort, validator, strict = self._encode(req, session)
        parallel = req.get("parallel_tool_calls", True)
        if type(parallel) is not bool:
            raise ValueError("parallel_tool_calls must be boolean")
        opts = sampling(req)
        seed = req.get("seed")
        if seed is None:
            seed = secrets.randbits(63) or 1
        if type(seed) is not int or not -(1 << 63) <= seed < (1 << 64):
            raise ValueError("Invalid seed")
        requested = req.get("max_completion_tokens")
        if requested is None:
            requested = req.get("max_tokens")
        store = req.get("store", True)
        if type(store) is not bool:
            raise ValueError("store must be boolean")
        checkpoint = turn if turn is not None else prompt_anchor(ids)
        max_new = output_budget(
            requested,
            len(ids),
            self.capacity,
            DEFAULT_MAX_OUTPUT_TOKENS if effort == "xhigh" else min(DEFAULT_MAX_OUTPUT_TOKENS, 16384),
        )
        args = SimpleNamespace(
            seed=seed % (1 << 64),
            effort=effort,
            max_new=max_new,
            greedy=opts.get("temperature") == 0,
            sampling=opts,
            serial_tools=bool(tools) and not parallel,
            pictures=pictures,
        )
        job = on_validated() if on_validated else Turn()
        job.prompt, job.effort = len(ids), effort
        job.affinity = session if store else None
        batch = self.batch
        if not batch or batch.fault:
            raise EngineError("Native engine is not ready")

        def decode(n):
            if n and job.first_token is None:
                job.first_token = time.monotonic() - job.started
            job.generated = n
            job.phase = "thinking" if output.answer is None else "answer"
            if output.answer is None:
                job.thinking = n

        def on_loop(reason):
            print("loop_guard_tripped", dict(request=job.number, generated=job.generated, reason=reason), flush=True)
            raise LoopDetected(reason)

        loop_guard = LoopGuard(json_mode=validator is not None)
        output = TokenStream(
            self.tok,
            effort,
            None if validator else on_text,
            decode,
            sink=job.sink,
            loop_guard=loop_guard,
            on_loop=on_loop,
        )
        try:
            with awake():
                raw = batch.generate(job, ids, args, output, checkpoint, tick)
            job.check()
            try:
                text, calls = parse_completion(self.tok, effort, raw, tools)
                if raw["finish"] == "stop":
                    if not calls and not text.strip():
                        raise ModelOutputError("Empty response", "empty_model_output")
                    if tool_choice == "required" and not calls:
                        raise ModelOutputError("Missing required function call", "missing_tool_call")
                    for call in calls:
                        fn = call["function"]
                        if fn["name"] in strict and not strict[fn["name"]].is_valid(
                            json.loads(fn["arguments"])
                        ):
                            raise ModelOutputError("Function arguments do not match schema", "tool_schema_mismatch")
                    if validator and not calls:
                        # Accept a single fenced JSON document, never extract JSON from surrounding prose.
                        fenced = re.fullmatch(r"\s*```(?:json)?[ \t]*\r?\n(.*?)\r?\n```\s*", text, re.I | re.S)
                        if fenced:
                            text = fenced[1]
                        value = json.loads(text)
                        json_text(value)
                        if not validator.is_valid(value):
                            raise ModelOutputError("Output schema mismatch", "output_schema_mismatch")
            except (ValueError, KeyError, RecursionError) as exc:
                raise ModelOutputError("Invalid model-generated JSON", "invalid_json_output") from exc
        except (ConnectionError, TimeoutError, Cancelled):
            with self.lock:
                self.counters["canceled"] += 1
            raise
        except Exception:
            with self.lock:
                self.counters["failed"] += 1
            raise
        finally:
            self.last_used = time.monotonic()
        max_tc = req.get("max_tool_calls")
        if max_tc is not None and len(calls) > max_tc:
            calls = calls[:max_tc]
        reply = {"role": "assistant", "content": text or None}
        if raw["thinking_tokens"]:
            t_ids = list(raw["ids"][: raw["thinking_tokens"]])
            reply["reasoning_content"] = self.tok.model.decode(t_ids)
            reply["_thinking_ids"] = t_ids
            if not pictures and raw["finish"] == "stop":
                self.history.mark_boundaries(
                    session, ids, reply["reasoning_content"], t_ids
                )
        if validator and on_text and text:
            on_text(text)
        if calls:
            reply["tool_calls"] = calls
        if store and raw["finish"] == "stop" and not pictures:
            self.history.remember(session, effort, tools, msgs, reply, ids, raw["ids"])
        stats = {k: v for k, v in raw.items() if k not in ("answer", "ids", "text", "events")}
        stats.update(
            edition=EDITION,
            prompt_tokens=len(ids),
            requested_max_output_tokens=requested,
            effective_max_output_tokens=max_new,
            output_limit_reduced=requested is not None and requested > max_new,
            images=len(pictures),
            image_tokens=sum(p.rows for p in pictures),
            effort=effort,
            quantization=QUANTIZATION,
            ple=SERVING_PLE,
            kv_format="q8_0" if self.slots > 1 else kv_format(self.capacity, self.backend),
            kv_index="bf16" if os.environ.get("QWEN_KV_INDEX_BF16", "1") == "1" else "fp32",
            loaded_now=False,
            load_seconds=0,
            history_matched=turn is not None,
            read_tokens=len(ids) - raw["prefix_reused"],
            context=self.capacity,
            total_seconds=time.perf_counter() - started,
        )
        with self.lock:
            self.last = stats
            self.counters["success"] += 1
            self.counters["cached_tokens"] += stats["prefix_reused"]
            self.counters["read_tokens"] += stats["read_tokens"]
            self.counters["generated_tokens"] += stats["generated_tokens"]
            job.accounted = True
        usage = dict(
            prompt_tokens=len(ids),
            completion_tokens=raw["generated_tokens"],
            total_tokens=len(ids) + raw["generated_tokens"],
            prompt_tokens_details={"cached_tokens": raw["prefix_reused"]},
            completion_tokens_details={"reasoning_tokens": raw["thinking_tokens"]},
        )
        return reply, ("tool_calls" if calls else raw["finish"]), usage, stats
