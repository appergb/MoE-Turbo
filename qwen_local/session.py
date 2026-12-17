"""A single resident Qwen4 worker and lossless conversation history for coding clients."""

import array
import contextlib
import hashlib
import json
import os
import secrets
import tempfile
import threading
import time
from collections import OrderedDict
from types import SimpleNamespace

from qwen_local.chat import TextTokenizer, append_turn, chat_ids
from qwen_local.dispatch import Cancelled, EngineError, NativeBatch, Turn
from qwen_local.lowbit_engine import (
    BASE,
    EDITION,
    MAX_CONTEXT,
    PACKAGE_PLE,
    QUANTIZATION,
    REVISION,
    Decode,
    executable,
    poly_session,
)
from qwen_local.resume import awake
from qwen_local.streaming import TokenStream
from qwen_local.vision import Picture, expand

MODEL = "Qwen4-35B-A3B"
RESIDENT_CONTEXT = MAX_CONTEXT


class BudgetError(ValueError):
    """A request cannot be admitted, even without reserving any optional output."""

    def __init__(self, message, code, input_tokens):
        super().__init__(message)
        self.code = code
        self.input_tokens = input_tokens


def output_budget(requested, input_tokens, context, default=16384):
    """Only the actual prompt consumes capacity at admission. Never drop input tokens."""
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
    return min(requested, remaining)


def prompt_anchor(ids):
    # Preserve the large stable document if the caller rewrites the last question.
    # The other mark immediately before the last token still handles exact retries.
    if len(ids) >= 16384:
        return len(ids) - 256
    if len(ids) >= 2048:
        return len(ids) - 128
    return None


DEFAULT_EFFORT = "xhigh"
DEFAULT_MAX_OUTPUT_TOKENS = 131072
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


def parse_completion(tok, effort, raw, tools):
    generated = raw["ids"]
    if raw["finish"] != "stop":
        return raw["answer"].split("<tool_call>", 1)[0], []
    header = [248068, 248069] if effort == "off" else [248068]
    try:
        parsed = tok.parse_response(header + generated, tok)
    except ValueError as exc:
        raise ModelOutputError("The model returned an incomplete reasoning or tool block") from exc
    schema = {f["function"]["name"]: f["function"]["parameters"].get("properties", {}) for f in tools}
    calls = []
    public = parsed["tool_calls"]
    literals = tok.tool_literals(header + generated) if public else ()
    for c, (name, values) in zip(public, literals, strict=True):
        if name != c["name"] or name not in schema:
            raise ModelOutputError("The model returned an undeclared tool")
        args = c["arguments"]
        # The checkpoint parser JSON-decodes all parameters. Tool schemas
        # declaring strings must preserve source, whitespace and quoted IDs.
        for k in args:
            spec = schema.get(name, {}).get(k, {})
            if isinstance(spec, dict) and spec.get("type") == "string":
                args[k] = values[k]
        calls.append(
            dict(
                id="call_" + secrets.token_hex(12),
                type="function",
                function=dict(name=c["name"], arguments=json_text(args)),
            )
        )
    return parsed["content"] or "", calls


def digest(session, effort, tools, messages):
    # Avoid escaping a multi-MiB document into JSON on every tool round.
    # Normalized input always has string content, so the digest object is unambiguous.
    doc = []
    for message in messages:
        text = message.get("content") or ""
        if len(text) > 65536:
            message = dict(message, content={"sha256": hashlib.sha256(text.encode()).hexdigest()})
        doc.append(message)
    # Schema and argument order affect rendering. Treat reordered input as a miss.
    return hashlib.sha256(json_text([session, effort, tools, doc]).encode()).digest()


class History:
    """Bounded immutable continuations keyed by session, render parameters and visible transcript."""

    def __init__(self, tok):
        self.tok = tok
        self.lock = threading.Lock()
        self.turns = OrderedDict()
        self.boundaries = OrderedDict()

    def clear(self):
        with self.lock:
            self.turns.clear()
            self.boundaries.clear()

    @staticmethod
    def _fingerprint(session, prefix, text):
        # Include prior rendered token IDs (roles, effort, tools and earlier
        # data) and the actual replayed bytes. An anonymous response ID may
        # change on every request, but the client scope is stable.
        scope = session[:2] if isinstance(session, tuple) else ("local", "")
        h = hashlib.sha256(json_text(scope).encode())
        h.update(len(prefix).to_bytes(8, "little"))
        h.update(prefix if isinstance(prefix, array.array) else array.array("i", prefix))
        h.update(text.encode())
        return h.digest()

    def mark_boundaries(self, session, ids, thought, raw):
        # Generated BPE pieces can be different from a fresh tokenization of
        # exactly the same Unicode. Store only byte lengths, never text or
        # token IDs, for clients that send their own transcript (store=false).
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

    def prepare(self, session, effort, tools, messages):
        if session:
            count = len(messages)
            while count and messages[count - 1]["role"] in ("tool", "user"):
                count -= 1
            if 0 < count < len(messages) and messages[count - 1]["role"] == "assistant":
                identity = digest(session, effort, tools, messages[:count])
                with self.lock:
                    match = self.turns.get(identity)
                    if match:
                        self.turns.move_to_end(identity)
                if match is not None:
                    prefix, call_ids = match
                    rest = messages[count:]
                    if call_ids and rest[0]["role"] == "tool":
                        n = next((i for i, m in enumerate(rest) if m["role"] != "tool"), len(rest))
                        batch = {m.get("tool_call_id"): m for m in rest[:n]}
                        if set(batch) != set(call_ids) or len(batch) != n or len(call_ids) != n:
                            return chat_ids(self.tok, messages, effort, tools), None
                        rest = [batch[k] for k in call_ids] + rest[n:]
                    suffix = append_turn(self.tok, [], [], rest, effort)
                    ids = prefix[:]
                    ids.extend(suffix)
                    return ids, len(prefix) + 2
        return self._replay(session, effort, tools, messages), None

    def remember(self, session, effort, tools, messages, reply, ids, generated):
        if not session:
            return
        visible = normalize_messages([reply])[0]
        key = digest(session, effort, tools, messages + [visible])
        prefix = array.array("i", ids)
        prefix.extend(generated)
        with self.lock:
            self.turns[key] = (prefix, [c["id"] for c in visible.get("tool_calls", [])])
            self.turns.move_to_end(key)
            while len(self.turns) > 96:
                self.turns.popitem(last=False)


def sampling(req):
    opts = {}
    for k, low, high in [("temperature", 0, 2), ("top_p", 0, 1), ("top_k", 0, 248320), ("min_p", 0, 1)]:
        value = req.get(k)
        if value is None:
            continue
        if (
            type(value) not in (float, int)
            or not low <= value <= high
            or (k == "top_k" and not isinstance(value, int))
        ):
            raise ValueError("Invalid " + k)
        opts[k] = value
    return opts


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
    from jsonschema import Draft202012Validator, SchemaError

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
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError:
        raise ValueError("Invalid JSON schema") from None
    return Draft202012Validator(schema)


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
        self.build = json.loads((BASE.parent / "native/build-info.json").read_bytes())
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
            ple=PACKAGE_PLE,
            kv_format="q8_0",
            kv_backing="cuda_vmm_device_host",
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
            engine_revision=self.build["upstream"],
            engine_sha256=self.build["installed_sha256"],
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
            ple=PACKAGE_PLE,
            draft="df2",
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
        if req.get("model", MODEL).lower() not in (MODEL.lower(), "qwen/" + MODEL.lower(), "qwen4-local"):
            raise ValueError("Unknown model")
        if req.get("n", 1) != 1 or req.get("stop") or req.get("logprobs"):
            raise ValueError("Only one text completion without custom stop strings or logprobs is supported")
        effort = EFFORT.get(req.get("reasoning_effort") or DEFAULT_EFFORT)
        if not effort:
            raise ValueError("Unknown reasoning effort")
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
        if pictures:
            ids, turn = expand(chat_ids(self.tok, msgs, effort, tools), pictures), None
        else:
            ids, turn = self.history.prepare(session, effort, tools, msgs)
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
        max_new = output_budget(requested, len(ids), self.capacity, 131072 if effort == "xhigh" else 16384)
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

        output = TokenStream(
            self.tok, effort, None if validator else on_text, decode, sink=job.sink, tools=tools
        )
        try:
            with awake():
                raw = batch.generate(job, ids, args, output, checkpoint, tick)
            job.check()
            try:
                text, calls = parse_completion(self.tok, effort, raw, tools)
                if raw["finish"] == "stop":
                    if tool_choice == "required" and not calls:
                        raise ModelOutputError("Missing required function call")
                    for call in calls:
                        fn = call["function"]
                        if fn["name"] in strict and not strict[fn["name"]].is_valid(
                            json.loads(fn["arguments"])
                        ):
                            raise ModelOutputError("Function arguments do not match schema")
                    if validator and not calls:
                        value = json.loads(text)
                        json_text(value)
                        if not validator.is_valid(value):
                            raise ModelOutputError("Output schema mismatch")
            except (ValueError, KeyError) as exc:
                raise ModelOutputError("Invalid model-generated markup or JSON") from exc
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
        reply = {"role": "assistant", "content": text or None}
        if raw["thinking_tokens"]:
            reply["reasoning_content"] = self.tok.model.decode(raw["ids"][: raw["thinking_tokens"]])
            if not pictures and raw["finish"] == "stop":
                self.history.mark_boundaries(
                    session, ids, reply["reasoning_content"], raw["ids"][: raw["thinking_tokens"]]
                )
        if job.sink and calls:
            for call, (item, _) in zip(calls, job.sink.calls):
                call["id"] = item["call_id"]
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
            ple=PACKAGE_PLE,
            kv_format="q8_0",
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
        usage = dict(
            prompt_tokens=len(ids),
            completion_tokens=raw["generated_tokens"],
            total_tokens=len(ids) + raw["generated_tokens"],
            prompt_tokens_details={"cached_tokens": raw["prefix_reused"]},
            completion_tokens_details={"reasoning_tokens": raw["thinking_tokens"]},
        )
        return reply, ("tool_calls" if calls else raw["finish"]), usage, stats
