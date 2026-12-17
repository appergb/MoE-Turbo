"""Run the pinned checkpoint's chat encoder without importing the PyTorch stack."""

import array
import ast
import hashlib
import importlib
import json
import threading
from collections import OrderedDict

import tiktoken
from tiktoken.load import load_tiktoken_bpe

from setup_tools.fetch import ROOT


class TextTokenizer:
    def __init__(self):
        # Keep the upstream BPE regex and special-token map tied to this checkpoint.
        source = ast.parse((ROOT / "tokenization_qwen4.py").read_text(encoding="utf8"))
        pattern = next(
            ast.literal_eval(node.value)
            for node in ast.walk(source)
            if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "pat_str"
        )
        special = json.loads((ROOT / "tokenizer_config.json").read_bytes())["added_tokens_decoder"]
        ranks = load_tiktoken_bpe(
            str(ROOT / "tiktoken.model"),
            expected_hash=json.loads((ROOT.parent / "qwen_local/package.json").read_bytes())["files"][
                "tiktoken.model"
            ],
        )
        specials = {
            special.get(str(i), {}).get("content", f"<|reserved_token_{i}|>"): i
            for i in range(len(ranks), 248320)
        }
        self.model = tiktoken.Encoding(
            "qwen4-local",
            pat_str=pattern,
            mergeable_ranks=ranks,
            special_tokens=specials,
            explicit_n_vocab=248320,
        )
        protocol = importlib.import_module(ROOT.name + ".encoding_qwen4")
        self.encoder = protocol.Qwen4ChatEncoder(self)
        self.parse_response = protocol.parse_assistant_response_ids
        self.tool_block = protocol._TOOLCALL_RE
        self.tool_parameter = protocol._PARAMETER_RE
        self._seg_lock = threading.Lock()
        self._seg_cache: "OrderedDict[tuple, array.array]" = OrderedDict()
        self._seg_tokens = 0
        self._seg_max_items = 2048
        self._seg_max_tokens = 16_000_000

    def tool_literals(self, ids):
        """Return exact parameter strings only for control-delimited public calls."""
        start = ids.index(248069) + 1 if 248069 in ids else 0
        while True:
            try:
                start = ids.index(248058, start)
            except ValueError:
                return
            end = ids.index(248059, start + 1)
            block = self.tool_block.fullmatch(self.decode(ids[start : end + 1]))
            if not block:
                raise ValueError("Malformed function call")
            yield block["name"], {m["key"]: m["value"] for m in self.tool_parameter.finditer(block["body"])}
            start = end + 1

    def tokenize_segment(self, text, *, allow_special=False):
        if len(text) < 128:
            if allow_special:
                return self.model.encode(text, allowed_special="all")
            return self.model.encode_ordinary(text)
        key = (allow_special, len(text), hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest())
        with self._seg_lock:
            cached = self._seg_cache.get(key)
            if cached is not None:
                self._seg_cache.move_to_end(key)
                return cached.tolist()
        ids = self.model.encode(text, allowed_special="all") if allow_special else self.model.encode_ordinary(text)
        if len(ids) <= 2_000_000:
            packed = array.array("i", ids)
            with self._seg_lock:
                old = self._seg_cache.pop(key, None)
                if old is not None:
                    self._seg_tokens -= len(old)
                self._seg_cache[key] = packed
                self._seg_tokens += len(packed)
                while len(self._seg_cache) > self._seg_max_items or self._seg_tokens > self._seg_max_tokens:
                    _, evicted = self._seg_cache.popitem(last=False)
                    self._seg_tokens -= len(evicted)
        return ids

    def decode(self, token_ids):
        return self.model.decode([token_ids] if isinstance(token_ids, int) else token_ids)


def chat_ids(tok, messages, effort, tools=None):
    if isinstance(tok, TextTokenizer):
        return tok.encoder.render_tokens(
            messages, tools=tools, reasoning_effort=effort, add_generation_prompt=True
        )
    return tok.apply_chat_template(
        messages,
        tools=tools,
        reasoning_effort=effort,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
    )["input_ids"][0]


def append_turn(tok, prompt, generated, messages, effort):
    """Keep actual assistant IDs so that a valid continuation can reuse its KV and GDN state."""
    segments = []
    for message in messages:
        if message["role"] == "tool":
            tok.encoder._render_tool(segments, message)
        elif message["role"] == "user":
            tok.encoder._render_user(segments, message)
        else:
            raise ValueError("Expected tool results or a new user turn")
    suffix = "<|im_start|>assistant\n<think>" + ("</think>" if effort == "off" else "")
    end = tok.tokenize_segment("<|im_end|>\n", allow_special=True)
    return (
        prompt
        + generated
        + end
        + tok.encoder.to_tokens(segments)
        + tok.tokenize_segment(suffix, allow_special=True)
    )
