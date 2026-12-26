"""CLI for the CPU-only vision slice: python -m windows.setup.vision [--build]."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from ..environment import SetupError, apply_environment, repository_root
from .state import ensure_cpu_vision, inspect_cpu_vision


def render_report(info) -> str:
    lines = [
        "MoE-Turbo 纯 CPU 视觉阅读器",
        "=" * 28,
        f"状态：{info.state}",
        f"可执行文件：{info.exe}",
    ]
    if info.ready:
        lines.append(
            "检测结果：可用（x64 PE，无 CUDA/外置 C++ 运行库依赖，含 temporal-video 补丁）"
        )
    elif info.problem:
        lines.append(f"问题：{info.problem}")
    report = info.exe_report
    if report is not None:
        pe = "x86-64 PE32+" if report.pe_ok else (report.machine_name or "未知")
        lines.append(f"PE：{pe}；大小 {report.size} 字节；SHA-256 {report.sha256 or '无'}")
        lines.append("导入库：" + (", ".join(report.imports) if report.imports else "无"))
        if report.forbidden_imports:
            lines.append("禁止的依赖：" + ", ".join(report.forbidden_imports))
        lines.append("temporal-video 补丁标记：" + ("是" if report.temporal_video else "否"))
    if info.source is not None:
        lines.append(f"上游源码：{info.source.path or '未找到'}（{info.source.state}）")
        if info.source.problem:
            lines.append(f"  源码问题：{info.source.problem}")
    if info.toolchain is not None:
        toolchain = info.toolchain
        lines.append(f"工具链：{toolchain.kind or '未就绪'}（ready={toolchain.ready}）")
        if toolchain.cmake is not None:
            lines.append(f"  cmake：{toolchain.cmake}")
        if toolchain.ninja is not None:
            lines.append(f"  ninja：{toolchain.ninja}")
        if toolchain.compiler is not None:
            lines.append(f"  编译器：{toolchain.compiler}")
        if toolchain.toolchain_dir is not None:
            lines.append(f"  便携工具链：{toolchain.toolchain_dir}")
        if toolchain.problems:
            lines.append("  缺少：" + "、".join(toolchain.problems))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m windows.setup.vision",
        description="检测或构建非 CUDA 主机使用的纯 CPU strata-vision.exe。",
    )
    parser.add_argument("--root", type=Path, default=None, help="项目根目录（默认脚本所在项目）")
    parser.add_argument("--source", type=Path, default=None, help="上游源码目录（默认自动查找）")
    parser.add_argument(
        "--build", action="store_true", help="构建/复用 build/vision-cpu/bin/strata-vision.exe"
    )
    parser.add_argument("--no-download", action="store_true", help="不下载便携 llvm-mingw 工具链")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出检测结果")
    parser.add_argument("--check", action="store_true", help="可执行文件未就绪时返回非零退出码")
    args = parser.parse_args(argv)
    root = args.root if args.root is not None else repository_root()
    try:
        if args.build:
            apply_environment(root)
            log = (lambda line: print(line, file=sys.stderr, flush=True)) if args.json else print
            ensure_cpu_vision(
                root,
                dict(os.environ),
                log=log,
                source=args.source,
                download=not args.no_download,
            )
        info = inspect_cpu_vision(root, dict(os.environ), source=args.source)
    except SetupError as exc:
        print(f"[错误] {exc}", file=sys.stderr, flush=True)
        return 1
    if args.json:
        print(json.dumps(info.as_dict(), ensure_ascii=False, indent=2))
    else:
        print(render_report(info))
    if args.check and not info.ready:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
