import hashlib
import subprocess
from pathlib import Path

import pytest

from upstream.prepare import git, stage_sources


def change(tmp_path: Path, name: str, before: str, after: str, file: str = "src/a.cpp"):
    patch = tmp_path / f"{name}.patch"
    patch.write_text(
        f"diff --git a/{file} b/{file}\n--- a/{file}\n+++ b/{file}\n"
        f"@@ -1 +1 @@\n-{before}\n+{after}\n",
        encoding="utf-8",
    )
    return patch, {file: hashlib.sha256((before + "\n").encode()).hexdigest()}


@pytest.mark.parametrize("start", [b"original\r\n", b"a\n", b"b\n"])
def test_staging_overlapping_hunks_preserves_repeat_builds(tmp_path, start):
    # Archive users often unpack an upstream snapshot inside another repository.
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    root = tmp_path / "upstream"
    (root / "src").mkdir(parents=True)
    file = root / "src/a.cpp"
    file.write_bytes(start)
    layers = [change(tmp_path, "one", "original", "a"), change(tmp_path, "two", "a", "b")]
    stage_sources(root, layers)
    assert file.read_bytes() == b"b\n"
    stamp = file.stat().st_mtime_ns
    stage_sources(root, layers)
    assert file.read_bytes() == b"b\n" and file.stat().st_mtime_ns == stamp


def test_later_mismatch_leaves_earlier_source_and_local_edits_untouched(tmp_path):
    root = tmp_path / "upstream"
    (root / "src").mkdir(parents=True)
    a, b = root / "src/a.cpp", root / "src/b.cpp"
    a.write_bytes(b"original\r\n")
    b.write_bytes(b"my edit\n")
    layers = [
        change(tmp_path, "one", "original", "a"),
        change(tmp_path, "two", "b", "c", "src/b.cpp"),
    ]
    with pytest.raises(ValueError, match="b.cpp diverged"):
        stage_sources(root, layers)
    assert a.read_bytes() == b"original\r\n"
    assert b.read_bytes() == b"my edit\n"


def test_diagnostic_patch_roundtrip_accepts_unmodified_crlf_archives(tmp_path):
    root = tmp_path / "upstream"
    (root / "src").mkdir(parents=True)
    path = root / "src/a.cpp"
    path.write_bytes(b"release\r\n")
    patch, _ = change(tmp_path, "instrumentation", "release", "probe")
    git(root, "apply", "--check", "--whitespace=error", str(patch))
    git(root, "apply", "--whitespace=error", str(patch))
    assert path.read_text() == "probe\n"
    git(root, "apply", "--reverse", str(patch))
    assert path.read_text() == "release\n"


def test_include_names_are_unique_on_windows_and_preserve_the_feature_paths():
    from upstream.prepare import native_bindings

    bindings = list(native_bindings())
    assert bindings and all(src.is_file() for src, _ in bindings)
    assert all(not dest.is_absolute() and ".." not in dest.parts for _, dest in bindings)
    keys = [dest.as_posix().casefold() for _, dest in bindings]
    assert len(keys) == len(set(keys))
    assert "inference/prefill/gather/kernels.cuh" in keys
    assert "inference/kv/spill/chunks.inc" in keys
    assert "moe_turbo_short_rows_codec.hpp" in keys
    assert "moe_turbo_kv_policy.hpp" in keys
    assert "striped_gdn/kernels.cuh" in keys
