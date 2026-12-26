"""Value objects for the isolated CPU-only vision setup slice."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExeReport:
    ok: bool
    pe_ok: bool
    reason: str = ""
    machine: int = 0
    machine_name: str = ""
    pe32plus: bool = False
    imports: tuple[str, ...] = ()
    forbidden_imports: tuple[str, ...] = ()
    temporal_video: bool = False
    size: int = 0
    sha256: str = ""


@dataclass(frozen=True)
class SourceInfo:
    state: str
    path: Path | None = None
    problem: str = ""
    temporal_video: bool = False
    missing_markers: tuple[str, ...] = ()

    @property
    def ready(self) -> bool:
        return self.state == "ready"


@dataclass(frozen=True)
class Toolchain:
    kind: str
    ready: bool
    compiler: Path | None = None
    cmake: Path | None = None
    ninja: Path | None = None
    local_msvc: Path | None = None
    vcvars: Path | None = None
    toolchain_dir: Path | None = None
    portable: bool = False
    can_install: bool = False
    problems: tuple[str, ...] = ()


@dataclass(frozen=True)
class VisionInfo:
    state: str
    ready: bool
    exe: Path
    problem: str = ""
    exe_report: ExeReport | None = None
    source: SourceInfo | None = None
    toolchain: Toolchain | None = None

    def as_dict(self) -> dict:
        return {
            "state": self.state,
            "ready": self.ready,
            "exe": str(self.exe),
            "problem": self.problem,
            "exe_report": _exe_dict(self.exe_report),
            "source": _source_dict(self.source),
            "toolchain": _toolchain_dict(self.toolchain),
        }


def _exe_dict(report: ExeReport | None) -> dict | None:
    if report is None:
        return None
    return {
        "ok": report.ok,
        "pe_ok": report.pe_ok,
        "reason": report.reason,
        "machine": f"0x{report.machine:04x}" if report.machine else "",
        "machine_name": report.machine_name,
        "pe32plus": report.pe32plus,
        "imports": list(report.imports),
        "forbidden_imports": list(report.forbidden_imports),
        "temporal_video": report.temporal_video,
        "size": report.size,
        "sha256": report.sha256,
    }


def _source_dict(source: SourceInfo | None) -> dict | None:
    if source is None:
        return None
    return {
        "state": source.state,
        "path": str(source.path) if source.path is not None else None,
        "problem": source.problem,
        "temporal_video": source.temporal_video,
        "missing_markers": list(source.missing_markers),
    }


def _toolchain_dict(toolchain: Toolchain | None) -> dict | None:
    if toolchain is None:
        return None
    return {
        "kind": toolchain.kind,
        "ready": toolchain.ready,
        "compiler": str(toolchain.compiler) if toolchain.compiler is not None else None,
        "cmake": str(toolchain.cmake) if toolchain.cmake is not None else None,
        "ninja": str(toolchain.ninja) if toolchain.ninja is not None else None,
        "local_msvc": str(toolchain.local_msvc) if toolchain.local_msvc is not None else None,
        "vcvars": str(toolchain.vcvars) if toolchain.vcvars is not None else None,
        "toolchain_dir": (
            str(toolchain.toolchain_dir) if toolchain.toolchain_dir is not None else None
        ),
        "portable": toolchain.portable,
        "can_install": toolchain.can_install,
        "problems": list(toolchain.problems),
    }
