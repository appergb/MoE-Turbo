"""Verify and fetch pinned Heretic-v3 assets through the existing assets module."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from models.qwen4_35b_a3b.assets import Asset, group_assets

from .environment import SetupError, require_local_volume


@dataclass(frozen=True)
class AssetStatus:
    group: str
    asset: Asset
    path: Path
    state: str  # valid-cached, unverified, missing, corrupt


def asset_root(root: Path) -> Path:
    return root / ".runtime" / "model"


def _state_path(root: Path) -> Path:
    return root / ".runtime" / "setup-assets.json"


def _metadata(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _read_state(root: Path) -> dict[str, list[int]]:
    path = _state_path(root)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(key): value for key, value in data.items() if isinstance(value, list)}


def _write_state(root: Path, state: dict[str, list[int]]) -> None:
    path = _state_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        temp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _key(group: str, asset: Asset) -> str:
    return f"{group}/{asset.sha256}"


def asset_report(root: Path, groups: tuple[str, ...] | list[str]) -> list[AssetStatus]:
    model_root = asset_root(root)
    state = _read_state(root)
    report: list[AssetStatus] = []
    for group in groups:
        try:
            assets = group_assets(group)
        except KeyError as exc:
            raise SetupError(f"模型清单中没有资产组：{group}") from exc
        for asset in assets:
            path = asset.path(model_root)
            if not path.is_file():
                status = "missing"
            elif path.stat().st_size != asset.size:
                status = "corrupt"
            elif state.get(_key(group, asset)) == _metadata(path):
                status = "valid-cached"
            else:
                status = "unverified"
            report.append(AssetStatus(group=group, asset=asset, path=path, state=status))
    return report


def missing_asset_bytes(root: Path, groups: tuple[str, ...] | list[str]) -> int:
    return sum(item.asset.size for item in asset_report(root, groups) if item.state == "missing")


def ensure_assets(
    root: Path,
    groups: tuple[str, ...] | list[str],
    *,
    download: bool = True,
    reuse: tuple[str, ...] | list[str] = (),
    python: Path | None = None,
    env: dict[str, str] | None = None,
    log=print,
    runner=None,
) -> None:
    model_root = asset_root(root)
    if os.name == "nt":
        require_local_volume(root)
        if not model_root.resolve().is_relative_to(root.resolve()):
            raise SetupError(f"模型资产目录解析到项目根目录之外：{model_root}")
        require_local_volume(model_root.resolve())
    log(f"模型资产目标目录：{model_root}")
    report = asset_report(root, groups)
    if report and all(item.state == "valid-cached" for item in report):
        log(f"模型资产已存在并已校验（{', '.join(groups)}），跳过重复下载。")
        return
    reuse_dirs: list[Path] = []
    for value in reuse:
        directory = Path(value).expanduser()
        if not directory.is_dir():
            raise SetupError(f"--reuse 目录不存在或不是目录：{directory}")
        reuse_dirs.append(directory.resolve())
    missing_local = [
        item
        for item in report
        if item.state == "missing" and str(item.asset.repo) == "local"
    ]
    if missing_local and not reuse_dirs:
        names = ", ".join(item.asset.name for item in missing_local)
        raise SetupError(
            f"资产组 {missing_local[0].group} 来自本地参考文件，无法自动下载（缺少：{names}）。"
            "请用 setup --reuse <包含该资产组的目录> 指定已有文件位置。"
        )
    if any(item.state == "unverified" for item in report):
        log("发现已有模型资产，正在校验 SHA-256（大文件首次校验可能需要一些时间）...")
    command = [
        str(python or sys_python()),
        "-m",
        "models.qwen4_35b_a3b.assets",
        "--root",
        str(model_root),
    ]
    for directory in reuse_dirs:
        command.extend(["--reuse", str(directory)])
    if download:
        command.append("--download")
    command.extend(groups)
    result = (
        runner(command, cwd=root, env=env)
        if runner
        else subprocess.run(command, check=False, cwd=root, env=env)
    )
    if result.returncode != 0:
        states = {item.state for item in report}
        if repairable := [item for item in report if item.state == "corrupt"]:
            names = ", ".join(str(item.path) for item in repairable)
            raise SetupError(
                f"已有模型资产大小与清单不符（未覆盖）：{names}。"
                "请手动移走这些文件后重新运行 setup。"
            )
        if "unverified" in states and "missing" not in states:
            raise SetupError(
                "已有模型资产与锁定摘要不一致（可能被修改或损坏），未覆盖原文件。"
                "请检查或移走对应文件后重新运行 setup。"
            )
        reuse_hint = (
            "；如使用 --reuse，请确认目录与 项目根目录同卷（复用采用硬链接），且包含所需资产组文件"
            if reuse_dirs
            else ""
        )
        if not download:
            raise SetupError(
                "缺少模型资产且已禁用下载（--no-download）。"
                f"请用 setup --reuse <已有资产目录> 复用本地文件，或去掉 --no-download 后重试{reuse_hint}。"
            )
        extra = reuse_hint
        raise SetupError(
            "模型资产准备失败。请检查网络（Hugging Face 可达性）、代理设置或 项目所在盘空间后重试；"
            f"已完成的分片会自动复用，不会从头重新下载{extra}。"
        )
    state = _read_state(root)
    for item in report:
        state[_key(item.group, item.asset)] = _metadata(item.path)
    try:
        _write_state(root, state)
    except OSError as exc:
        log(f"警告：无法写入资产校验记录 {_state_path(root)}：{exc}")
    log(f"模型资产已校验就绪（{', '.join(groups)}）。")


def sys_python() -> Path:
    import sys

    return Path(sys.executable)
