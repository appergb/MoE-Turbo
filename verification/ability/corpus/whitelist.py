"""Strict explicit whitelist reader for refactored project source files.

NEVER reads Windows.md, credentials, .runtime, .work, .git, symlinks, or any non-whitelisted path.
NEVER truncates file contents.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from ..domain.models import CorpusFileSnapshot


class WhitelistViolationError(PermissionError):
    """Raised when a path is outside the explicit safe repository whitelist."""


# Explicit, auditable allowlist of refactored project source files only.
ALLOWED_REPO_FILES: frozenset[str] = frozenset(
    {
        # Slice 1: Serving stack
        "serving/generation/ports.py",
        "serving/generation/turn.py",
        "serving/generation/constraints.py",
        "serving/transport/operation.py",
        "serving/transport/http.py",
        "serving/resources/streams.py",
        "serving/resources/store.py",
        "serving/openai/chat.py",
        # Slice 2: Runtime, codec, direct Python API & single composition root
        "inference/placement/plan.py",
        "inference/execute/polystrata.py",
        "inference/execute/tuning.py",
        "models/qwen4_35b_a3b/assets.py",
        "models/qwen4_35b_a3b/codec.py",
        "models/qwen4_35b_a3b/decode.py",
        "moe_turbo/loading.py",
        "moe_turbo/model.py",
        "moe_turbo/chat.py",
        "windows/launch/composition.py",
        "windows/launch/serve.py",
        # Slice 3: Workloads & acceptance engine
        "verification/workloads/run.py",
        "verification/workloads/session.py",
        "verification/workloads/recall.py",
        "verification/acceptance/domain/models.py",
        "verification/acceptance/domain/ports.py",
        "verification/acceptance/domain/statistics.py",
        "verification/acceptance/domain/policy.py",
        "verification/acceptance/cli.py",
        # Slice 4: Monitoring, Windows sensors, operator & setup selection
        "monitoring/health/trace.py",
        "monitoring/health/meters.py",
        "monitoring/console/api.py",
        "windows/maintenance/operator.py",
        "windows/machine/topology.py",
        "windows/machine/probe.py",
        "windows/machine/measure.py",
        "windows/machine/observe.py",
        "windows/setup/assets.py",
        "windows/setup/selection.py",
        "windows/setup/service.py",
    }
)

_FORBIDDEN_BASENAMES = frozenset(
    {
        "windows.md",
        "accounts.json",
        ".env",
        ".env.local",
        "id_rsa",
        "id_ed25519",
    }
)
_FORBIDDEN_PARTS = frozenset({".git", ".runtime", ".work", ".venv", "__pycache__", "build"})
_FORBIDDEN_NAME_FRAGMENTS = ("secret", "credential", "password", "passwd", "private_key")
_FORBIDDEN_SUFFIXES = frozenset({".pem", ".key", ".pfx", ".p12", ".gguf", ".safetensors"})
_PRIVATE_KEY_HEADER_RE = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")


def validate_rel_path(rel_path: str, allowed: frozenset[str] = ALLOWED_REPO_FILES) -> tuple[str, ...]:
    """Validate relative POSIX path against hard-deny rules and the explicit whitelist."""
    if not isinstance(rel_path, str) or not rel_path:
        raise WhitelistViolationError("Empty or non-string path is forbidden")
    if "\x00" in rel_path or "\\" in rel_path or rel_path.startswith("/"):
        raise WhitelistViolationError(f"Unsafe path syntax forbidden: {rel_path!r}")
    parts = tuple(rel_path.split("/"))
    if any(p in ("", ".", "..") for p in parts):
        raise WhitelistViolationError(f"Path traversal forbidden: {rel_path!r}")

    lower_parts = [p.lower() for p in parts]
    basename = lower_parts[-1]
    if basename in _FORBIDDEN_BASENAMES:
        raise WhitelistViolationError(f"Forbidden private/secret file: {rel_path!r}")
    if any(part in _FORBIDDEN_PARTS for part in lower_parts):
        raise WhitelistViolationError(f"Forbidden internal directory: {rel_path!r}")
    if any(frag in basename for frag in _FORBIDDEN_NAME_FRAGMENTS):
        raise WhitelistViolationError(f"Forbidden secret-like filename: {rel_path!r}")
    if any(basename.endswith(sfx) for sfx in _FORBIDDEN_SUFFIXES):
        raise WhitelistViolationError(f"Forbidden secret/binary file suffix: {rel_path!r}")
    if rel_path not in allowed:
        raise WhitelistViolationError(f"Path is not in the explicit source whitelist: {rel_path!r}")
    return parts


class SafeRepoSourceReader:
    """Read-only, whitelist-enforced loader for refactored repository source files."""

    def __init__(self, root: Path, *, allowed: frozenset[str] = ALLOWED_REPO_FILES):
        self._root = Path(root).resolve()
        # Defense-in-depth: even custom test allowlists may never include forbidden files.
        for path in allowed:
            validate_rel_path(path, allowed)
        self._allowed = allowed

    @property
    def root(self) -> Path:
        return self._root

    def read_whitelisted(self, rel_path: str) -> CorpusFileSnapshot:
        parts = validate_rel_path(rel_path, self._allowed)

        # Reject symlinks at every path component so no file can escape the repo root.
        cursor = self._root
        for part in parts:
            cursor = cursor / part
            if cursor.is_symlink():
                raise WhitelistViolationError(f"Symlink component forbidden: {rel_path!r}")

        resolved = cursor.resolve()
        if not resolved.is_relative_to(self._root):
            raise WhitelistViolationError(f"Path escapes repository root: {rel_path!r}")
        if not resolved.is_file():
            raise FileNotFoundError(f"Whitelisted source file missing: {resolved}")

        raw = resolved.read_bytes()
        text = raw.decode("utf-8")
        if _PRIVATE_KEY_HEADER_RE.search(text):
            raise WhitelistViolationError(f"Private key material detected in {rel_path!r}")

        return CorpusFileSnapshot(
            rel_path=rel_path,
            sha256=hashlib.sha256(raw).hexdigest(),
            line_count=len(text.splitlines()),
            byte_count=len(raw),
            content=text,
        )
