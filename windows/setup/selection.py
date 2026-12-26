"""Hardware probe, run-plan overrides and backend/asset-group selection."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from inference.placement.device import choose, supports_cuda
from inference.placement.features import DRAFTERS

from .engines import has_program
from .environment import SetupError

BACKENDS = ("poly", "llama-cpu", "llama-vulkan", "llama-cuda")
QUANTIZATIONS = ("ud-q4-k-xl", "q4-k-pure")
DRAFTS = ("off", "mtp", "dflash2")
MIN_CUDA_DRIVER = 580


@dataclass(frozen=True)
class Selection:
    backend: str
    explicit_backend: bool
    recommended_backend: str
    plan_exists: bool
    plan: dict
    draft: str
    drafter: str
    quantization: str
    weights_group: str
    asset_groups: tuple[str, ...]
    note: str = ""


def probe_host():
    if os.name != "nt":
        raise SetupError("硬件探测仅支持 Windows。")
    try:
        from windows.machine.probe import probe

        return probe()
    except Exception as exc:
        raise SetupError(f"硬件探测失败（需要 PowerShell 与 nvidia-smi）：{exc}") from exc


def describe_host(host) -> str:
    parts = [f"CPU {getattr(host, 'cpu', '') or '未知'}"]
    ram_mib = getattr(host, "ram_mib", 0) or 0
    if ram_mib:
        parts.append(f"内存 {ram_mib / 1024:.0f} GiB")
    gpu = getattr(host, "gpu", "") or ""
    if gpu:
        parts.append(f"显卡 {gpu}")
    total_mib = getattr(host, "total_mib", 0) or 0
    if total_mib:
        parts.append(f"显存 {total_mib} MiB")
    driver = getattr(host, "driver", "") or ""
    if driver:
        parts.append(f"驱动 {driver}")
    architecture = getattr(host, "architecture", "") or ""
    if architecture:
        parts.append(f"计算能力 {architecture}")
    return "，".join(parts)


def is_cuda_host(host) -> bool:
    total_mib = getattr(host, "total_mib", 0) or 0
    architecture = str(getattr(host, "architecture", "") or "")
    return supports_cuda(total_mib, architecture)


def choose_backend(host, *, vulkan_available: bool) -> str:
    return choose(
        str(getattr(host, "gpu", "") or ""),
        getattr(host, "total_mib", 0) or 0,
        str(getattr(host, "architecture", "") or ""),
        vulkan_available,
    )


def vulkan_loader_available(*, windows: bool | None = None, sysroot: Path | None = None) -> bool:
    windows = os.name == "nt" if windows is None else windows
    if not windows:
        return False
    root = sysroot or Path(os.environ.get("SystemRoot", r"C:\Windows"))
    return (root / "System32" / "vulkan-1.dll").is_file()


def driver_major(driver: str) -> int | None:
    match = re.match(r"\s*(\d+)", driver or "")
    return int(match.group(1)) if match else None


def read_plan(root: Path) -> dict:
    path = root / ".runtime" / "plan.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise SetupError(
            f"无法读取运行计划 {path}：{exc}。请修正 JSON 或手动移走该文件后重试（不会覆盖你的修改）。"
        ) from exc
    if not isinstance(data, dict):
        raise SetupError(f"运行计划 {path} 必须是 JSON 对象。")
    return data


def write_default_plan(root: Path, backend: str) -> bool:
    """Create .runtime/plan.json with the selected backend only when absent."""
    path = root / ".runtime" / "plan.json"
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    payload_data = {"backend": backend}
    if os.name == "nt":
        payload_data.update(context=262144, concurrency=1)
    payload = json.dumps(payload_data, ensure_ascii=False, indent=2) + "\n"
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(payload)
    except FileExistsError:
        return False
    return True


def plan_selection(
    root: Path,
    host,
    *,
    vulkan_available: bool | None = None,
    build_native: bool | None = None,
) -> Selection:
    from inference.placement.plan import recommend
    from inference.placement.settings import checked, configure, require_stock_compatible
    from models.qwen4_35b_a3b.assets import MANIFEST

    plan_path = root / ".runtime" / "plan.json"
    plan_exists = plan_path.is_file()
    try:
        plan = checked(read_plan(root))
    except (ValueError, TypeError) as exc:
        raise SetupError(f".runtime/plan.json 的运行参数无效，{exc}") from exc
    backend_override = plan.get("backend")
    if backend_override is not None and backend_override not in BACKENDS:
        raise SetupError(
            f".runtime/plan.json 的 backend 无效：{backend_override!r}；"
            f"可选值：{', '.join(BACKENDS)}。"
        )
    vulkan = vulkan_loader_available() if vulkan_available is None else vulkan_available
    recommended = choose_backend(host, vulkan_available=True)
    automatic = choose_backend(host, vulkan_available=vulkan)
    if backend_override:
        backend = str(backend_override)
    elif plan_exists:
        backend = recommended
    else:
        backend = automatic
    note = ""
    if plan_exists and not backend_override and automatic != recommended:
        note = (
            f"已有 plan.json 未指定 backend，运行时仍将默认选择 {recommended}；"
            f'如需使用 {automatic}，请在 plan.json 中加 "backend": "{automatic}"'
        )
    elif not plan_exists and automatic != recommended:
        note = f"未检测到 Vulkan 运行库，默认写入 backend={automatic}"
    context = plan.get("context", 32768)
    concurrency = plan.get("concurrency", 1)
    native = has_program(root / "build/native/strata-poly.exe")
    stock = has_program(root / "build/upstream/strata-poly.exe")
    # A saved stock install can still be upgraded in place by running setup.
    use_native = native or (not stock if build_native is None else build_native)
    try:
        base = recommend(host, context, concurrency, backend, native_storage=use_native)
    except (TypeError, ValueError) as exc:
        raise SetupError(f".runtime/plan.json 的运行参数无效，{exc}") from exc
    draft = plan.get("draft", base.draft)
    drafter = plan.get("drafter", base.drafter)
    quantization = plan.get("quantization", base.quantization)
    if draft not in DRAFTS:
        raise SetupError(f".runtime/plan.json 的 draft 无效：{draft!r}；可选值：{', '.join(DRAFTS)}。")
    if drafter not in DRAFTERS:
        raise SetupError(
            f".runtime/plan.json 的 drafter 无效：{drafter!r}；可选值：{', '.join(DRAFTERS)}。"
        )
    if quantization not in QUANTIZATIONS:
        raise SetupError(
            f".runtime/plan.json 的 quantization 无效：{quantization!r}；"
            f"可选值：{', '.join(QUANTIZATIONS)}。"
        )
    if backend != "poly" and draft != "off":
        raise SetupError(
            f"{backend} 后端不支持投机草稿；请把 .runtime/plan.json 中的 draft 设为 off 或删除该字段。"
        )
    try:
        resolved = configure(base, plan)
        if backend == "poly" and not use_native:
            require_stock_compatible(resolved)
    except (TypeError, ValueError) as exc:
        raise SetupError(f".runtime/plan.json 的运行参数无效，{exc}") from exc
    weights_group = resolved.weights
    groups: list[str] = ["encoder", weights_group, "vision"]
    if backend == "poly" and draft == "dflash2" and drafter not in groups:
        groups.append(str(drafter))
    available = set(MANIFEST.get("assets", {}))
    missing = [group for group in groups if group not in available]
    if missing:
        raise SetupError(f"模型清单缺少资产组：{', '.join(missing)}；请检查 models/qwen4_35b_a3b/manifest.json。")
    return Selection(
        backend=backend,
        explicit_backend=backend_override is not None,
        recommended_backend=recommended,
        plan_exists=plan_exists,
        plan=plan,
        draft=str(draft),
        drafter=str(drafter),
        quantization=str(quantization),
        weights_group=weights_group,
        asset_groups=tuple(groups),
        note=note,
    )
