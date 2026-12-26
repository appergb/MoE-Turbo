"""Direct, in-process execution on Vulkan, CPU, or the independent CUDA reference."""

from __future__ import annotations

import ctypes as c
import secrets
import struct
import time
from contextlib import contextmanager
from pathlib import Path

from inference.placement.plan import Plan
from serving.generation.ports import Completion, Generation

from .abi import BufferOverride, ChainParams, Embedding, LlamaABI, i32, ptr, size


def _images(path):
    if path:
        with Path(path).open("rb") as handle:
            while hdr := handle.read(20):
                if len(hdr) != 20:
                    raise ValueError("Incomplete vision header")
                marker, n, w, h, dim = struct.unpack("<5i", hdr)
                if (
                    marker != 0x31455653
                    or not 0 < n <= 16384
                    or w <= 0
                    or h <= 0
                    or w * h != n
                    or dim != 2048
                ):
                    raise ValueError("Invalid Qwen picture layout")
                rows = bytearray(n * dim * 4)
                if handle.readinto(rows) != len(rows):
                    raise ValueError("Incomplete vision embeddings")
                yield w, h, dim, rows


def _chunks(ids, media, batch):
    pictures = _images(media)
    read = 0
    while read < len(ids):
        if media and ids[read] in (248056, 248057):
            image = next(pictures, None)
            if image is None:
                raise ValueError("Missing vision data")
            w, h, dim, raw = image
            n = w * h
            if read + n > len(ids) or any(t != ids[read] for t in ids[read : read + n]):
                raise ValueError("Vision span mismatch")
            view = (c.c_char * len(raw)).from_buffer(raw)
            for offset in range(0, n, batch):
                count = min(batch, n - offset)
                yield (
                    [
                        (Embedding(c.addressof(view) + row * dim * 4, 1, dim), row // w, row % w)
                        for row in range(offset, offset + count)
                    ],
                    max(w, h) if offset + count == n else 0,
                )
            read += n
        else:
            start = read
            while (
                read < len(ids)
                and read - start < batch
                and (not media or ids[read] not in (248056, 248057))
            ):
                read += 1
            yield ids[start:read], read - start
    if next(pictures, None) is not None:
        raise ValueError("Unmatched vision data")


class Llama:
    slots = 1

    def __init__(self, folder, expected, weights, plan: Plan):
        if plan.concurrency != 1 or plan.kv_blocks or plan.kv == "k8v4" or plan.draft != "off":
            raise ValueError("Use one sequence, fp16 or q8_0, and --draft off on this backend")
        self.lib = LlamaABI(folder, expected)
        self._plan = plan
        self.weights = weights
        self.capacity = plan.context
        self._batch = self._model = self._ctx = None
        self._history = []
        self._closed = False
        self.progress = None
        try:
            self._load()
        except BaseException:
            self.close()
            raise

    def _load(self):
        lib = self.lib
        mp = lib.model_default_params()
        cp = lib.context_default_params()
        mp.load_mode = 1
        mp.lazy_mode = 2
        mp.n_gpu_layers = 0
        if self._plan.backend != "llama-cpu":
            dev = lib.get_device(1) or lib.get_device(2)
            if not dev:
                raise RuntimeError(
                    "No compatible accelerator. Install the CPU backend for this machine."
                )
            free, total = size(), size()
            lib.device_info(dev, c.byref(free), c.byref(total))
            budget = max(
                0, (free.value >> 20) - self._plan.reserve_mib - 2800 - self.capacity // 80
            )
            mp.n_gpu_layers = 99
            if budget < 21500:
                host = lib.get_device(0)
                if not host:
                    raise RuntimeError("CPU backend unavailable")
                override = (BufferOverride * 2)(
                    BufferOverride(
                        rb"\.ffn_(up|down|gate|gate_up)_(ch|)exps", lib.buffer_type(host)
                    ),
                    BufferOverride(),
                )
                mp.tensor_buft_overrides = c.cast(override, ptr)
                cp.moe_cache_size = min(budget, self._plan.moe_cache_mib) << 20
                cp.moe_cache_cpu_share = 1.0
        cp.n_ctx = self.capacity
        cp.n_seq_max = 1
        cp.n_batch = self._plan.prompt_batch
        cp.n_ubatch = min(256, self._plan.prompt_batch)
        cp.n_threads = cp.n_threads_batch = self._plan.threads or 8
        cp.type_k = cp.type_v = 8 if self._plan.kv == "q8_0" else 1
        cp.flash_attn_type = 1
        self._model = lib.model_load_from_file(str(self.weights).encode(), mp)
        if not self._model:
            raise RuntimeError("llama.cpp rejected the pinned weights")
        self._vocab = lib.model_get_vocab(self._model)
        if lib.vocab_n_tokens(self._vocab) != 248320:
            raise ValueError("Model and tokenizer differ")
        self._ctx = lib.init_from_model(self._model, cp)
        if not self._ctx or lib.n_ctx(self._ctx) < self.capacity:
            raise RuntimeError("Cannot allocate the requested context")
        self._batch = lib.batch_ext_init(self._ctx)
        self._mem = lib.get_memory(self._ctx)
        self._width = min(lib.n_batch(self._ctx), self._plan.prompt_batch)
        if not self._batch or not self._mem or not self._width:
            raise RuntimeError("Missing native batch or sequence memory")

    @contextmanager
    def _sampler(self, p):
        lib = self.lib
        sampler = lib.sampler_chain_init(ChainParams(True))
        try:

            def add(value):
                if not value:
                    raise ValueError("Invalid sampler")
                lib.sampler_chain_add(sampler, value)

            if any(k in p for k in ("frequency_penalty", "presence_penalty", "repetition_penalty")):
                add(
                    lib.sampler_init_penalties(
                        248320,
                        64,
                        p.get("repetition_penalty", 1),
                        p.get("frequency_penalty", 0),
                        p.get("presence_penalty", 0),
                    )
                )
            if p.get("temperature", 0) > 0:
                if p.get("top_k"):
                    add(lib.sampler_init_top_k(p["top_k"]))
                if p.get("top_p", 1) < 1:
                    add(lib.sampler_init_top_p(p["top_p"], 1))
                if p.get("min_p"):
                    add(lib.sampler_init_min_p(p["min_p"], 1))
                add(lib.sampler_init_temp(p["temperature"]))
                add(lib.sampler_init_dist(p.get("seed", secrets.randbits(32))))
            else:
                add(lib.sampler_init_greedy())
            yield sampler
        finally:
            lib.sampler_free(sampler)

    def _eval(self, chunk, position, last):
        lib = self.lib
        lib.batch_ext_clear(self._batch)
        for i, entry in enumerate(chunk):
            if isinstance(entry, int):
                index = lib.batch_ext_add_token(self._batch, 0, entry)
                positions = (i32 * 4)(position + i, position + i, position + i, 0)
            else:
                vector, y, x = entry
                index = lib.batch_ext_add_embd(self._batch, 0, vector)
                positions = (i32 * 4)(position, position + y, position + x, 0)
            if index < 0 or not lib.batch_ext_set_pos(self._batch, index, positions):
                raise RuntimeError("Cannot represent token in the model batch")
        if last and not lib.batch_ext_set_output_logits(self._batch, index, True):
            raise RuntimeError("No logits requested")
        if lib.process(self._ctx, 1, self._batch) != 0:
            raise RuntimeError("Local model evaluation failed")

    def _start(self, request):
        ids = request.ids
        prefix = 0
        if not request.media:
            for current, old in zip(ids[:-1], self._history, strict=False):
                if current != old:
                    break
                prefix += 1
        if prefix == 0 or (
            prefix < len(self._history) and not self.lib.memory_seq_rm(self._mem, 0, prefix, -1)
        ):
            self.lib.memory_clear(self._mem, True)
            prefix = 0
        self._history = []
        return prefix

    def run(self, request: Generation):
        if not request.ids or request.limit < 1 or len(request.ids) + request.limit > self.capacity:
            raise ValueError("Context overflow")
        start = time.perf_counter()
        prefix = self._start(request)
        consumed = position = prefix
        for chunk, advance in _chunks(request.ids[prefix:], request.media, self._width):
            if request.cancel.is_set():
                return
            consumed += len(chunk)
            self._eval(chunk, position, consumed == len(request.ids))
            position += advance
            if self.progress:
                self.progress(consumed, len(request.ids), 1000 * (time.perf_counter() - start))
        self.lib.synchronize(self._ctx)
        ready = time.perf_counter()
        answer = []
        reason = "length"
        with self._sampler(request.sampling) as sampler:
            for i in range(request.limit):
                if request.cancel.is_set():
                    return
                token = self.lib.sampler_sample(sampler, self._ctx, -1)
                if token < 0:
                    raise RuntimeError("No valid next token")
                answer.append(token)
                yield token
                if self.lib.vocab_is_eog(self._vocab, token):
                    reason = "stop"
                    break
                if i + 1 < request.limit:
                    self._eval([token], position, True)
                    position += 1
        end = time.perf_counter()
        if not request.media:
            self._history = request.ids + answer[:-1]
        yield Completion(
            reason,
            len(request.ids),
            len(answer),
            prefix,
            len(request.ids) - prefix,
            (ready - start) * 1000,
            (end - ready) * 1000,
        )

    def last_logits(self, ids):
        """Force cold ingestion of an exact token sequence for reference comparisons."""
        if not 0 < len(ids) <= self.capacity:
            raise ValueError("Reference input exceeds native context")
        self._history = []
        self.lib.memory_clear(self._mem, True)
        for start in range(0, len(ids), self._width):
            part = ids[start : start + self._width]
            self._eval(part, start, start + len(part) == len(ids))
        return self._current_logits()

    def continuation_logits(self, ids, first):
        """Feed a cold prefix once, then one known token per scored position."""
        if not 0 <= first < len(ids) <= self.capacity:
            raise ValueError("Invalid continuation interval")
        yield self.last_logits(ids[: first + 1])
        for pos in range(first + 1, len(ids)):
            self._eval([ids[pos]], pos, True)
            yield self._current_logits()

    def _current_logits(self):
        self.lib.synchronize(self._ctx)
        address = self.lib.get_logits_ith(self._ctx, -1)
        if not address:
            raise RuntimeError("Missing dense reference logits")
        return c.string_at(address, self.lib.vocab_n_tokens(self._vocab) * 4)

    def drain_trace(self):
        return []

    def trace(self):
        return []

    def _free(self):
        if self._batch:
            self.lib.batch_ext_free(self._batch)
            self._batch = None
        if self._ctx:
            self.lib.free(self._ctx)
            self._ctx = None
        if self._model:
            self.lib.model_free(self._model)
            self._model = None
        self._history = []

    def restart(self):
        self._free()
        self._load()

    def close(self):
        if not self._closed:
            self._free()
            self.lib.close()
            self._closed = True
