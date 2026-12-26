"""Windows x64 C ABI of the pinned llama.cpp b13710 distribution."""

from __future__ import annotations

import ctypes as c
import hashlib
import os
from pathlib import Path

ptr = c.c_void_p
i32 = c.c_int32
u32 = c.c_uint32
real = c.c_float
flag = c.c_bool
size = c.c_size_t
chars = c.c_char_p


def fields(names, kind):
    return [(n, kind) for n in names.split()]


class ModelParams(c.Structure):
    _fields_ = [
        *fields("devices tensor_buft_overrides", ptr),
        *fields("n_gpu_layers split_mode load_mode lazy_mode main_gpu", i32),
        *fields("tensor_split progress_callback progress_callback_user_data kv_overrides", ptr),
        *fields("vocab_only check_tensors use_extra_bufts no_host no_alloc load_mtp", flag),
    ]


class BufferOverride(c.Structure):
    _fields_ = [("pattern", chars), ("buft", ptr)]


class ContextParams(c.Structure):
    _fields_ = [
        *fields(
            "n_ctx n_batch n_ubatch n_seq_max n_rs_seq n_outputs_max n_outputs_max_per_seq", u32
        ),
        *fields(
            "n_threads n_threads_batch ctx_type rope_scaling_type pooling_type attention_type flash_attn_type",
            i32,
        ),
        *fields(
            "rope_freq_base rope_freq_scale yarn_ext_factor yarn_attn_factor yarn_beta_fast yarn_beta_slow",
            real,
        ),
        ("yarn_orig_ctx", u32),
        *fields("cb_eval cb_eval_user_data", ptr),
        *fields("type_k type_v", i32),
        ("moe_cache_size", size),
        ("moe_cache_cpu_share", real),
        *fields("kv_offload_dir abort_callback abort_callback_data", ptr),
        *fields("embeddings offload_kqv no_perf op_offload swa_full kv_unified", flag),
        ("samplers", ptr),
        ("n_samplers", size),
        ("ctx_other", ptr),
    ]


class ChainParams(c.Structure):
    _fields_ = [("no_perf", flag)]


class Embedding(c.Structure):
    _fields_ = [("data", ptr), ("n_rows", size), ("n_embd", size)]


def _function(lib, name, ret, *args):
    f = getattr(lib, name)
    f.argtypes = args
    f.restype = ret
    return f


class LlamaABI:
    def __init__(self, folder: Path, expected: str):
        folder = folder.resolve(strict=True)
        with (folder / "llama.dll").open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError("Incompatible llama.dll. Install the locked release.")
        self.directory = os.add_dll_directory(str(folder))
        self.base = base = c.CDLL(str(folder / "ggml-base.dll"))
        self.ggml = g = c.CDLL(str(folder / "ggml.dll"))
        self.native = lib = c.CDLL(str(folder / "llama.dll"))
        _function(g, "ggml_backend_load_all_from_path", None, chars)(str(folder).encode())
        self.get_device = _function(g, "ggml_backend_dev_by_type", ptr, i32)
        self.buffer_type = _function(base, "ggml_backend_dev_buffer_type", ptr, ptr)
        self.device_info = _function(
            base, "ggml_backend_dev_memory", None, ptr, c.POINTER(size), c.POINTER(size)
        )
        signatures = {
            "backend_init": (None,),
            "backend_free": (None,),
            "model_default_params": (ModelParams,),
            "context_default_params": (ContextParams,),
            "model_load_from_file": (ptr, chars, ModelParams),
            "model_free": (None, ptr),
            "init_from_model": (ptr, ptr, ContextParams),
            "free": (None, ptr),
            "model_get_vocab": (ptr, ptr),
            "vocab_n_tokens": (i32, ptr),
            "vocab_is_eog": (flag, ptr, i32),
            "n_ctx": (u32, ptr),
            "n_batch": (u32, ptr),
            "get_memory": (ptr, ptr),
            "memory_seq_rm": (flag, ptr, i32, i32, i32),
            "memory_clear": (None, ptr, flag),
            "batch_ext_init": (ptr, ptr),
            "batch_ext_free": (None, ptr),
            "batch_ext_clear": (None, ptr),
            "batch_ext_add_token": (i32, ptr, i32, i32),
            "batch_ext_set_pos": (flag, ptr, i32, c.POINTER(i32)),
            "batch_ext_add_embd": (i32, ptr, i32, Embedding),
            "batch_ext_set_output_logits": (flag, ptr, i32, flag),
            "process": (i32, ptr, i32, ptr),
            "synchronize": (None, ptr),
            "get_logits_ith": (ptr, ptr, i32),
            "sampler_chain_init": (ptr, ChainParams),
            "sampler_chain_add": (None, ptr, ptr),
            "sampler_init_greedy": (ptr,),
            "sampler_init_dist": (ptr, u32),
            "sampler_init_top_k": (ptr, i32),
            "sampler_init_top_p": (ptr, real, size),
            "sampler_init_min_p": (ptr, real, size),
            "sampler_init_temp": (ptr, real),
            "sampler_init_penalties": (ptr, i32, i32, real, real, real),
            "sampler_sample": (i32, ptr, ptr, i32),
            "sampler_free": (None, ptr),
        }
        for name, signature in signatures.items():
            setattr(self, name, _function(lib, "llama_" + name, *signature))
        self.backend_init()

    def close(self):
        self.backend_free()
        self.directory.close()
