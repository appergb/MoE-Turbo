"""Rebuild a customized native engine without changing model or service settings."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from .environment import SetupError

_REQUIRED = (
    Path("strata-poly.exe"),
    Path("strata-vision.exe"),
    Path("profiles/qwen4exp-40x256.prof"),
)
_PROGRAMS = (*_REQUIRED, Path("poly_logits_dump.exe"))


def _restore(native: Path, backup: Path) -> None:
    failures = []
    for name in _PROGRAMS:
        previous, target = backup / name, native / name
        try:
            if previous.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                # Keep every backup intact until the entire set is restored.
                pending = previous.with_suffix(previous.suffix + ".restore")
                shutil.copy2(previous, pending)
                pending.replace(target)
            else:
                target.unlink(missing_ok=True)
        except OSError as exc:
            failures.append(f"{name} ({exc})")
    if failures:
        raise SetupError(f"以下文件未能还原，原件保留在 {backup}。{'、'.join(failures)}")


@contextmanager
def protect_native_outputs(root: Path) -> Iterator[Path]:
    """Restore the prior program set on any failed build, leaving the build cache alone."""
    native = root / "build" / "native"
    temporary = root / ".work" / "tmp"
    temporary.mkdir(parents=True, exist_ok=True)
    backup = Path(tempfile.mkdtemp(dir=temporary, prefix="before-rebuild-"))
    try:
        for name in _PROGRAMS:
            if (native / name).is_file():
                (backup / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(native / name, backup / name)
    except BaseException:
        shutil.rmtree(backup, ignore_errors=True)
        raise
    try:
        yield native
    except BaseException:
        _restore(native, backup)
        shutil.rmtree(backup, ignore_errors=True)
        raise
    shutil.rmtree(backup, ignore_errors=True)


def rebuild(
    root: Path,
    source: Path,
    *,
    stage: Callable[[Path], None],
    compile_engine: Callable[[], Path],
    require_logits: bool = False,
) -> Path:
    if not (source / "engine" / "CMakeLists.txt").is_file():
        raise SetupError("本地缺少锁定的引擎源码，请先运行 MoE-Turbo.cmd setup")
    stage(source)
    with protect_native_outputs(root) as native:
        result = compile_engine()
        if result != native:
            raise SetupError("编译输出目录不匹配，已取消更新")
        for name in _PROGRAMS if require_logits else _REQUIRED:
            target = native / name
            if not target.is_file() or target.stat().st_size == 0:
                raise SetupError(f"编译输出不完整，已取消更新。请检查 {name}")
    return native
