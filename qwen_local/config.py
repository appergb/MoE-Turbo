"""Machine-validated, versioned runtime configuration."""

import json
from functools import lru_cache
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = ROOT / "config.md"


class ConfigError(ValueError):
    """The versioned runtime configuration is missing or invalid."""


def _json_block(text: str) -> dict:
    blocks = []
    inside = False
    lines: list[str] = []
    for line in text.splitlines():
        if line.strip().lower() == "```json":
            if inside:
                raise ConfigError("config.md contains a nested JSON block")
            inside = True
            lines = []
        elif inside and line.strip() == "```":
            blocks.append("\n".join(lines))
            inside = False
        elif inside:
            lines.append(line)
    if inside:
        raise ConfigError("config.md has an unterminated JSON block")
    if len(blocks) != 1:
        raise ConfigError("config.md must contain exactly one JSON configuration block")
    try:
        value = json.loads(blocks[0])
    except json.JSONDecodeError as exc:
        raise ConfigError(f"invalid JSON in config.md: {exc}") from None
    if not isinstance(value, dict):
        raise ConfigError("the root of config.md must be a JSON object")
    return value


def _require(mapping: dict, key: str, kind, where: str):
    # bool is an int subclass, but accepting it for numeric runtime settings
    # would make malformed configuration silently change process behavior.
    if key not in mapping or not isinstance(mapping[key], kind) or (kind is int and isinstance(mapping[key], bool)):
        raise ConfigError(f"{where}.{key} must be {kind.__name__}")
    return mapping[key]


def _reject_unknown(mapping: dict, allowed: set[str], where: str):
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ConfigError(f"{where} contains unknown field(s): {', '.join(unknown)}")


def validate_config(config: dict) -> dict:
    """Validate the stable shape and safety bounds used by the runtime."""
    _reject_unknown(config, {"schema_version", "paths", "server", "model", "native", "monitoring"}, "config.md")
    if type(config.get("schema_version")) is not int or config["schema_version"] != 1:
        raise ConfigError("config.md schema_version must be 1")
    for section in ("paths", "server", "model", "native", "monitoring"):
        if not isinstance(config.get(section), dict):
            raise ConfigError(f"config.md.{section} must be an object")
    paths = config["paths"]
    _reject_unknown(
        paths,
        {
            "context_file", "api_keys_file", "runtime_dir", "prefix_cache_dir", "conversation_cache_dir",
            "response_store_file",
        },
        "config.md.paths",
    )
    for key in (
        "context_file", "api_keys_file", "runtime_dir", "prefix_cache_dir", "conversation_cache_dir",
        "response_store_file",
    ):
        _require(paths, key, str, "paths")
    server = config["server"]
    _reject_unknown(
        server,
        {
            "host", "port", "max_queue", "cors_origins", "parallel", "threads", "idle_seconds",
            "warm", "max_body_mib", "keepalive_seconds", "request_timeout_seconds",
            "body_read_timeout_seconds", "startup_timeout_seconds", "cancel_timeout_seconds",
        },
        "config.md.server",
    )
    for key in ("host", "cors_origins"):
        _require(server, key, str, "server")
    for key in (
        "port", "max_queue", "parallel", "threads", "idle_seconds", "max_body_mib",
        "keepalive_seconds", "request_timeout_seconds", "body_read_timeout_seconds",
        "startup_timeout_seconds", "cancel_timeout_seconds",
    ):
        value = _require(server, key, int, "server")
        if value < 0 or (key != "idle_seconds" and value == 0):
            raise ConfigError(
                f"server.{key} must be non-negative"
                if key == "idle_seconds"
                else f"server.{key} must be positive"
            )
    if not isinstance(server.get("warm"), bool):
        raise ConfigError("server.warm must be boolean")
    model = config["model"]
    _reject_unknown(
        model,
        {"backend", "context_default", "max_context", "ple", "draft", "default_reasoning_effort", "default_max_output_tokens"},
        "config.md.model",
    )
    for key in ("backend", "ple", "draft"):
        _require(model, key, str, "model")
    if model["backend"] != "q4":
        raise ConfigError("model.backend must be 'q4'")
    for key in ("context_default", "max_context", "default_max_output_tokens"):
        value = _require(model, key, int, "model")
        if value <= 0:
            raise ConfigError(f"model.{key} must be positive")
    if not (8192 <= model["context_default"] <= model["max_context"] <= 1048576):
        raise ConfigError("model context bounds must be within 8192..1048576")
    effort = model.get("default_reasoning_effort")
    if effort is not None and effort not in {"none", "minimal", "low", "medium", "high", "xhigh", "max", "off"}:
        raise ConfigError("model.default_reasoning_effort is unsupported")
    native = config["native"]
    _reject_unknown(
        native,
        {
            "dense_requant", "snap_dtype", "kv_format", "checkpoint_dtype", "draw_temp", "cold_lut", "cold_lut_ram_mib", "eos_ids", "window", "prompt_batch_single",
            "prompt_batch_multi", "stage_ahead", "stage_ring", "stage_next", "tail_skip", "defer_rank",
            "radix_fork_min", "shared_prefix_mib", "conversation_cache_mib", "conversation_cache_slots_min",
            "conversation_cache_slots_multiplier", "conversation_cache_min_tokens", "conversation_cache_min_free_mib",
            "conversation_cache_disk_mib", "conversation_cache_disk_min_tokens", "admission_output_reserve_tokens", "kv_block_cache_threshold",
            "kv_block_cache_size", "kv_block_stage_above", "progress_timeout_seconds", "cancel_ack_timeout_seconds",
            "vram_reserve_mib", "environment_defaults",
        },
        "config.md.native",
    )
    for key in ("dense_requant", "snap_dtype", "kv_format", "checkpoint_dtype", "defer_rank"):
        _require(native, key, str, "native")
    if native["kv_format"] not in {"q8_0", "k8v4", "nvfp4"}:
        raise ConfigError("native.kv_format must be 'q8_0', 'k8v4' or 'nvfp4'")
    draw_temp = native.get("draw_temp")
    if not isinstance(draw_temp, (int, float)) or isinstance(draw_temp, bool) or not 0.0 < float(draw_temp) <= 2.0:
        raise ConfigError("native.draw_temp must be a number in (0, 2]")
    if native.get("cold_lut") not in {"off", "q4", "q2"}:
        raise ConfigError("native.cold_lut must be 'off', 'q4' or 'q2'")
    if not isinstance(native.get("cold_lut_ram_mib"), int) or isinstance(native.get("cold_lut_ram_mib"), bool) or native["cold_lut_ram_mib"] < 0:
        raise ConfigError("native.cold_lut_ram_mib must be a non-negative integer")
    for key in (
        "window", "prompt_batch_single", "prompt_batch_multi", "stage_ahead", "stage_ring", "stage_next",
        "tail_skip", "radix_fork_min", "shared_prefix_mib", "conversation_cache_mib",
        "conversation_cache_slots_min", "conversation_cache_slots_multiplier", "conversation_cache_min_tokens",
        "conversation_cache_min_free_mib", "conversation_cache_disk_mib", "conversation_cache_disk_min_tokens", "admission_output_reserve_tokens",
        "kv_block_cache_threshold", "kv_block_cache_size", "kv_block_stage_above",
        "progress_timeout_seconds", "cancel_ack_timeout_seconds",
    ):
        value = _require(native, key, int, "native")
        if value < 0 or (key in ("progress_timeout_seconds", "cancel_ack_timeout_seconds") and value == 0):
            raise ConfigError(
                f"native.{key} must be positive"
                if key in ("progress_timeout_seconds", "cancel_ack_timeout_seconds")
                else f"native.{key} must be non-negative"
            )
    if (
        not isinstance(native.get("eos_ids"), list)
        or not native["eos_ids"]
        or not all(isinstance(x, int) and not isinstance(x, bool) for x in native["eos_ids"])
    ):
        raise ConfigError("native.eos_ids must be a non-empty integer list")
    if native["admission_output_reserve_tokens"] <= 0:
        raise ConfigError("native.admission_output_reserve_tokens must be positive")
    reserves = _require(native, "vram_reserve_mib", dict, "native")
    for key in ("linux", "windows_single_short", "windows_multi_short", "windows_long"):
        value = _require(reserves, key, int, "native.vram_reserve_mib")
        if value < 64:
            raise ConfigError(f"native.vram_reserve_mib.{key} must be at least 64")
    defaults = _require(native, "environment_defaults", dict, "native")
    if not all(isinstance(key, str) and isinstance(value, str) for key, value in defaults.items()):
        raise ConfigError("native.environment_defaults must map strings to strings")
    monitoring = config["monitoring"]
    _reject_unknown(monitoring, {"enabled", "metrics_path", "dashboard_path", "poll_interval_ms"}, "config.md.monitoring")
    for key in ("metrics_path", "dashboard_path"):
        value = _require(monitoring, key, str, "monitoring")
        if not value.startswith("/") or "?" in value or "#" in value:
            raise ConfigError(f"monitoring.{key} must be an absolute route path")
    interval = _require(monitoring, "poll_interval_ms", int, "monitoring")
    if interval < 100:
        raise ConfigError("monitoring.poll_interval_ms must be at least 100")
    if not isinstance(monitoring.get("enabled"), bool):
        raise ConfigError("monitoring.enabled must be boolean")
    return config


@lru_cache(maxsize=1)
def load_config(path: str | Path = CONFIG_FILE) -> dict:
    target = Path(path)
    if not target.is_file():
        raise ConfigError(f"missing versioned runtime configuration: {target}")
    return validate_config(_json_block(target.read_text(encoding="utf-8")))


def repo_path(relative: str) -> Path:
    """Resolve a repository-relative path declared by config.md."""
    target = (ROOT / relative).resolve()
    if ROOT not in target.parents and target != ROOT:
        raise ConfigError(f"configured path escapes repository root: {relative}")
    return target
