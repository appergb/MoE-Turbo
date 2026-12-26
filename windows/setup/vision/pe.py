"""Pure-Python PE inspection for the CPU-only vision executable.

The reader must start on an ordinary Windows 10/11 x64 machine without CUDA,
cuBLAS or a separately installed C++ runtime.  This module reads the PE import
table (and delay-import table, when present) without executing the binary and
checks that the temporal-video patch markers are compiled into it.
"""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path

from .models import ExeReport

IMAGE_FILE_MACHINE_AMD64 = 0x8664
_PE32_PLUS_MAGIC = 0x20B
_PE32_MAGIC = 0x10B
TEMPORAL_MARKERS = (
    b"invalid Qwen video tubelet",
    b"inconsistent video patch geometry",
    b"missing temporal patch projection",
    b"video pairs require the CPU tower with two temporal taps",
)

_GPU_PREFIXES = (
    "cublas",
    "cudart",
    "cufft",
    "curand",
    "cusparse",
    "cusolver",
    "nvrtc",
    "nvcuda",
    "nvml",
    "hipblas",
    "rocblas",
    "rocsolver",
    "hiprtc",
    "amdhip",
    "hsa-runtime",
    "ggml-cuda",
    "ggml-hip",
    "ggml-vulkan",
    "ggml-sycl",
)
_RUNTIME_PREFIXES = (
    "vcruntime",
    "msvcp",
    "concrt",
    "vcomp",
    "mfc",
    "libc++",
    "libstdc++",
    "libgcc",
    "libwinpthread",
    "libunwind",
)
_MACHINE_NAMES = {
    0x8664: "x86-64",
    0x014C: "i386",
    0xAA64: "arm64",
    0x01C4: "arm",
}


class PEError(ValueError):
    """The file is not a structurally valid PE image."""


def is_forbidden_import(name: str) -> bool:
    """True for GPU libraries and for C/C++ runtimes that must be static."""
    lowered = name.strip().lower()
    return lowered.startswith(_GPU_PREFIXES) or lowered.startswith(_RUNTIME_PREFIXES)


def _u16(data: bytes, offset: int) -> int:
    if offset < 0 or offset + 2 > len(data):
        raise PEError("PE 文件被截断")
    return struct.unpack_from("<H", data, offset)[0]


def _u32(data: bytes, offset: int) -> int:
    if offset < 0 or offset + 4 > len(data):
        raise PEError("PE 文件被截断")
    return struct.unpack_from("<I", data, offset)[0]


def _cstring(data: bytes, offset: int, limit: int = 512) -> str:
    if offset < 0 or offset >= len(data):
        raise PEError("PE 字符串偏移无效")
    end = data.find(b"\0", offset, min(len(data), offset + limit))
    if end < 0:
        raise PEError("PE 导入表字符串未终止")
    raw = data[offset:end]
    try:
        return raw.decode("ascii")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _parse(data: bytes) -> dict:
    if len(data) < 0x40 or data[:2] != b"MZ":
        raise PEError("不是 PE 文件（缺少 MZ 头）")
    pe_off = _u32(data, 0x3C)
    if pe_off < 0x40 or pe_off + 24 > len(data) or data[pe_off : pe_off + 4] != b"PE\0\0":
        raise PEError("不是 PE 文件（缺少 PE 签名）")
    machine = _u16(data, pe_off + 4)
    sections = _u16(data, pe_off + 6)
    opt_size = _u16(data, pe_off + 20)
    opt_off = pe_off + 24
    if opt_size < 2 or opt_off + opt_size > len(data):
        raise PEError("PE 可选头不完整")
    magic = _u16(data, opt_off)
    if magic not in (_PE32_PLUS_MAGIC, _PE32_MAGIC):
        raise PEError(f"未知 PE 可选头魔数 0x{magic:04x}")
    pe32plus = magic == _PE32_PLUS_MAGIC
    dirs_off_in_opt = 112 if pe32plus else 96
    count_off_in_opt = 108 if pe32plus else 92
    if opt_size < dirs_off_in_opt:
        raise PEError("PE 可选头过短")
    count = _u32(data, opt_off + count_off_in_opt)
    count = min(count, max(0, (opt_size - dirs_off_in_opt) // 8), 16)
    directories: list[tuple[int, int]] = []
    for index in range(count):
        base = opt_off + dirs_off_in_opt + index * 8
        directories.append((_u32(data, base), _u32(data, base + 4)))

    image_base = (
        struct.unpack_from("<Q", data, opt_off + 24)[0] if pe32plus else _u32(data, opt_off + 28)
    )
    section_table = opt_off + opt_size
    if section_table + sections * 40 > len(data):
        raise PEError("PE 节表不完整")
    section_list: list[tuple[int, int, int, int]] = []
    for index in range(sections):
        base = section_table + index * 40
        section_list.append(
            (
                _u32(data, base + 12),
                _u32(data, base + 8),
                _u32(data, base + 20),
                _u32(data, base + 16),
            )
        )
    first_raw = min(
        (raw_ptr for _, _, raw_ptr, _ in section_list if raw_ptr > 0), default=len(data)
    )

    def rva_to_offset(rva: int, need: int = 1) -> int:
        if rva < 0 or need < 0:
            raise PEError("PE RVA 无效")
        if rva + need <= first_raw:
            return rva
        for vaddr, vsize, raw_ptr, raw_size in section_list:
            span = max(vsize, raw_size)
            if vaddr <= rva < vaddr + span:
                delta = rva - vaddr
                if delta + need > raw_size:
                    raise PEError("PE RVA 超出节数据")
                offset = raw_ptr + delta
                if offset + need > len(data):
                    raise PEError("PE 文件被截断")
                return offset
        raise PEError(f"PE RVA 0x{rva:x} 不在任何节中")

    def read_cstr_rva(rva: int) -> str:
        return _cstring(data, rva_to_offset(rva, 1))

    imports: list[str] = []

    def parse_imports(rva: int, size: int) -> None:
        if not rva:
            return
        offset = rva_to_offset(rva, 20)
        for _ in range(512):
            if offset + 20 > len(data):
                raise PEError("PE 导入目录被截断")
            entry = struct.unpack_from("<IIIII", data, offset)
            if not any(entry):
                break
            name_rva = entry[3]
            if name_rva == 0:
                raise PEError("PE 导入目录缺少 DLL 名称")
            imports.append(read_cstr_rva(name_rva))
            offset += 20
        else:
            raise PEError("PE 导入目录项过多")

    def parse_delay_imports(rva: int, size: int) -> None:
        if not rva:
            return
        offset = rva_to_offset(rva, 32)
        for _ in range(256):
            if offset + 32 > len(data):
                break
            attributes, name_ref = struct.unpack_from("<II", data, offset)
            if attributes == 0 and name_ref == 0:
                break
            if name_ref:
                if attributes & 1:
                    name_rva = name_ref
                else:
                    name_rva = name_ref - image_base if name_ref >= image_base else name_ref
                imports.append(read_cstr_rva(name_rva))
            offset += 32

    if len(directories) > 1:
        parse_imports(*directories[1])
    if len(directories) > 13:
        parse_delay_imports(*directories[13])
    return {
        "machine": machine,
        "pe32plus": pe32plus,
        "imports": tuple(dict.fromkeys(imports)),
    }


def verify_vision_exe(path: Path) -> ExeReport:
    """Inspect a vision executable without running it."""
    path = Path(path)
    if not path.exists():
        return ExeReport(False, False, reason=f"文件不存在：{path}")
    if not path.is_file():
        return ExeReport(False, False, reason=f"不是普通文件：{path}")
    try:
        data = path.read_bytes()
    except OSError as exc:
        return ExeReport(False, False, reason=f"无法读取：{exc}")
    digest = hashlib.sha256(data).hexdigest()
    size = len(data)
    try:
        parsed = _parse(data)
    except PEError as exc:
        return ExeReport(False, False, reason=str(exc), size=size, sha256=digest)
    machine = parsed["machine"]
    machine_name = _MACHINE_NAMES.get(machine, f"0x{machine:04x}")
    pe_ok = bool(parsed["pe32plus"]) and machine == IMAGE_FILE_MACHINE_AMD64
    imports = parsed["imports"]
    forbidden = tuple(name for name in imports if is_forbidden_import(name))
    temporal_video = any(marker in data for marker in TEMPORAL_MARKERS)
    reason = ""
    if not pe_ok:
        if not parsed["pe32plus"]:
            reason = "不是 PE32+ 64 位可执行文件"
        else:
            reason = f"不是 x64 PE（machine=0x{machine:04x} {machine_name}）"
    elif forbidden:
        reason = "依赖不允许的动态库：" + "、".join(forbidden)
    elif not temporal_video:
        reason = "缺少 temporal-video 补丁标记（不是带视频支持的构建）"
    return ExeReport(
        ok=pe_ok and not forbidden and temporal_video,
        pe_ok=pe_ok,
        reason=reason,
        machine=machine,
        machine_name=machine_name,
        pe32plus=parsed["pe32plus"],
        imports=imports,
        forbidden_imports=forbidden,
        temporal_video=temporal_video,
        size=size,
        sha256=digest,
    )
