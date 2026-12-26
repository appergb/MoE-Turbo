"""Offline reference adapter. Only weights for the current decoder layer are mapped."""

from __future__ import annotations

import json
import os
from collections import defaultdict

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import torch
from safetensors import safe_open
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeForCausalLM,
    Qwen4MoeTextRotaryEmbedding,
)


class SegmentedTable(torch.nn.Module):
    """The published PLE weight is a concatenation along dimension zero.

    Perform that exact row lookup on the relevant parts, avoiding a dense
    41 GB temporary tensor. The indices are produced by the original model.
    """

    def __init__(self, parts, shape, dtype):
        super().__init__()
        self.dtype = dtype
        self.parts = []
        self.width = shape[1]
        offset = 0
        for path, key, dims in parts:
            if len(dims) != 2 or dims[1] != self.width:
                raise ValueError("Unexpected PLE layout")
            self.parts.append((offset, offset + dims[0], path, key))
            offset += dims[0]
        if offset != shape[0]:
            raise ValueError("Incomplete PLE vocabulary")
        self.register_buffer("weight", torch.empty(0, dtype=dtype), persistent=False)

    def forward(self, indices):
        flat = indices.flatten()
        result = torch.empty((flat.numel(), self.width), dtype=self.dtype)
        done = 0
        for first, stop, path, key in self.parts:
            at = torch.where((flat >= first) & (flat < stop))[0]
            if not at.numel():
                continue
            with safe_open(path, framework="pt", device="cpu") as store:
                rows = store.get_tensor(key)
                result.index_copy_(0, at, rows.index_select(0, flat[at] - first).to(self.dtype))
                del rows
            done += at.numel()
        if done != flat.numel():
            raise IndexError("Invalid PLE row")
        return result.view(*indices.shape, self.width)


def _physical(name):
    return name.replace("model.", "model.language_model.", 1) if name.startswith("model.") else name


def _set(module, key, value, is_parameter):
    parent, _, leaf = key.rpartition(".")
    owner = module.get_submodule(parent) if parent else module
    setattr(owner, leaf, torch.nn.Parameter(value, requires_grad=False) if is_parameter else value)


class FrozenReference:
    def __init__(self, config_path, files, fp16, threads):
        torch.set_num_threads(threads)
        self._fp16 = fp16
        self._dtype = torch.float16 if fp16 else torch.bfloat16
        self._hooks = []
        self._index = {}
        for path in files:
            with safe_open(path, framework="pt", device="cpu") as source:
                for name in source.keys():  # noqa: SIM118 - safe_open is not a mapping
                    if name in self._index:
                        raise ValueError(f"Duplicate weight {name}")
                    self._index[name] = (path, name, source.get_slice(name).get_shape())
        cfg = json.loads(config_path.read_text(encoding="utf-8"))["text_config"]
        config = Qwen4MoeTextConfig.from_dict(cfg)
        config._attn_implementation = "eager"
        config._experts_implementation = "eager"
        config.use_cache = False
        config.dtype = self._dtype
        with torch.device("meta"):
            model = Qwen4MoeForCausalLM(config)
        model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(config)
        for i in config.ple_layer_ids:
            layer = i - 1
            prefix = f"model.layers.{layer}.ple.ple_embedding"
            block = model.get_submodule(prefix)
            parts = [
                self._index[_physical(f"{prefix}.ngram_embedding.shard_{k}.weight")]
                for k in range(config.split_ngram_parts)
            ]
            block.ngram_embedding = SegmentedTable(
                parts, block.ngram_embedding.weight.shape, self._dtype
            )
        self.model = model.eval()
        groups = [
            "model.embed_tokens",
            *[f"model.layers.{i}" for i in range(config.num_hidden_layers)],
            "model.hyper_connection_mixer",
            "lm_head",
        ]
        names = set()
        for name in groups:
            names.update(self._install(name))
        missing = set(model.state_dict()) - names
        if missing:
            raise ValueError(f"Unassigned weights: {sorted(missing)[:3]}")

    def _install(self, group):
        module = self.model.get_submodule(group)
        params = {name for name, _ in module.named_parameters()}
        placeholders = module.state_dict(keep_vars=True)
        by_shard = defaultdict(list)
        for name, value in placeholders.items():
            key = _physical(group + "." + name)
            path, _, shape = self._index[key]
            if list(value.shape) != shape:
                raise ValueError(
                    f"Reference shape mismatch at {key}: {shape} vs {list(value.shape)}"
                )
            by_shard[path].append((name, key))

        def materialize(owner, _inputs):
            for path, keys in by_shard.items():
                with safe_open(path, framework="pt", device="cpu") as file:
                    for name, key in keys:
                        value = file.get_tensor(key)
                        if self._fp16 and value.dtype == torch.bfloat16:
                            value = value.to(self._dtype)
                        _set(owner, name, value, name in params)
                        del value

        def release(owner, _inputs, _result):
            for name, value in placeholders.items():
                _set(owner, name, value, name in params)

        self._hooks.extend(
            [
                module.register_forward_pre_hook(materialize),
                module.register_forward_hook(release, always_call=True),
            ]
        )
        return {group + "." + name for name in placeholders}

    @torch.inference_mode()
    def run(self, ids, logits_to_keep=1):
        if isinstance(logits_to_keep, bool) or not isinstance(logits_to_keep, int):
            raise TypeError("logits_to_keep must be an integer")
        if logits_to_keep < 1 or logits_to_keep > len(ids):
            raise ValueError("logits_to_keep must be within [1, len(ids)]")
        logits = self.model(
            input_ids=torch.tensor([ids], dtype=torch.long),
            use_cache=False,
            logits_to_keep=logits_to_keep,
            return_dict=True,
        ).logits
        expected_shape = (1, logits_to_keep, self.model.config.vocab_size)
        if logits.shape != expected_shape or not torch.isfinite(logits).all():
            raise ValueError("Non-finite or incomplete reference logits")
        return logits[0].to(torch.float32).contiguous().numpy().astype("<f4", copy=False).tobytes()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
