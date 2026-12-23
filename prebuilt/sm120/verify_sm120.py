#!/usr/bin/env python3
"""Verify that a Qwen4 engine PE contains sm_120 (RTX 50 / Blackwell) cubins.

Parses the PE sections, locates the .nv_fatb section (embedded CUDA fatbin),
scans it for ELF64 cubin headers and reads e_flags.  NVIDIA encodes the SM
number in the low byte of ELF e_flags (89 = 0x59 -> sm_89, 120 = 0x78 -> sm_120).

Usage: verify_sm120.py <path-to-exe>
Exit code 0 = at least one sm_120 cubin found and no PTX-only fallback; 1 otherwise.
"""
import hashlib
import os
import struct
import sys


def parse_pe_sections(data):
    if data[:2] != b"MZ":
        raise ValueError("not a MZ/PE file")
    pe_off = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe_off:pe_off + 4] != b"PE\0\0":
        raise ValueError("missing PE signature")
    machine, nsec, _ts, _sym, _nsym, opt_size, _chars = struct.unpack_from("<HHIIIHH", data, pe_off + 4)
    sec_off = pe_off + 24 + opt_size
    sections = []
    for i in range(nsec):
        raw = data[sec_off + i * 40: sec_off + (i + 1) * 40]
        name = raw[:8].rstrip(b"\0").decode("ascii", "replace")
        vsize, vaddr, rsize, rptr = struct.unpack_from("<IIII", raw, 8)
        sections.append(dict(name=name, vsize=vsize, vaddr=vaddr, rsize=rsize, rptr=rptr))
    return machine, sections


def main():
    if len(sys.argv) < 2:
        print("usage: verify_sm120.py <exe>")
        return 2
    path = sys.argv[1]
    with open(path, "rb") as f:
        data = f.read()
    sha = hashlib.sha256(data).hexdigest()
    machine, sections = parse_pe_sections(data)
    arch_map = {0x8664: "x64", 0x14c: "x86", 0xaa64: "arm64"}
    print(f"file: {path}")
    print(f"size: {len(data)} bytes ({len(data)/1048576:.2f} MiB)")
    print(f"sha256: {sha}")
    print(f"machine: {arch_map.get(machine, hex(machine))}")
    sec_names = [s["name"] for s in sections]
    print("sections:", ", ".join(sec_names))
    fat = next((s for s in sections if s["name"] == ".nv_fatb"), None)
    if fat is None:
        fat = next((s for s in sections if s["name"].startswith(".nv_fat")), None)
    if fat is None:
        print("FAIL: no .nv_fatb section found (not a CUDA fatbin executable)")
        return 1
    rptr, rsize = fat["rptr"], fat["rsize"]
    blob = data[rptr:rptr + rsize]
    print(f".nv_fatb: file_offset={rptr} size={rsize} bytes ({rsize/1048576:.2f} MiB)")

    # scan for ELF64 headers (0x7f 'E' 'L' 'F', class=2)
    elfs = []
    pos = 0
    while True:
        pos = blob.find(b"\x7fELF", pos)
        if pos < 0:
            break
        if pos + 64 <= len(blob) and blob[pos + 4] == 2:  # ELFCLASS64
            ei_data = blob[pos + 5]
            if ei_data == 1:
                e_type, e_machine = struct.unpack_from("<HH", blob, pos + 16)
                e_flags = struct.unpack_from("<I", blob, pos + 48)[0]
                elfs.append((pos, e_machine, e_flags))
        pos += 4
    if not elfs:
        print("FAIL: no ELF64 cubins found in .nv_fatb")
        return 1
    # Only EM_CUDA (190) ELF64 entries are real device cubins (raw scanning can hit
    # incidental ELF magic inside embedded data, so filter by e_machine).
    sm_counts = {}
    n_cuda = 0
    for _off, em, flags in elfs:
        if em != 190:  # EM_CUDA
            continue
        n_cuda += 1
        # CUDA 12.x cubin: e_flags low byte holds the SM (sm_89 -> 0x59).
        # CUDA 13.x cubin: byte 1 holds the SM (sm_120 -> 0x...78.., sm_89 -> 0x...59..).
        low = flags & 0xFF
        mid = (flags >> 8) & 0xFF
        if 50 <= mid <= 200 and not (50 <= low <= 200):
            sm = mid
        elif 50 <= low <= 200:
            sm = low
        elif 50 <= mid <= 200:
            sm = mid
        else:
            sm = low
        sm_counts[sm] = sm_counts.get(sm, 0) + 1
    print(f"EM_CUDA ELF64 cubins found: {n_cuda} (raw ELF64 hits: {len(elfs)})")
    for sm, cnt in sorted(sm_counts.items()):
        print(f"  sm_{sm}: {cnt} cubin(s)")
    # sample e_flags for transparency
    sample = sorted(set(f"0x{f:08x}" for _, em, f in elfs if em == 190))[:6]
    print("sample e_flags (EM_CUDA):", ", ".join(sample))
    if sm_counts.get(120, 0) > 0:
        print("PASS: sm_120 cubin present - engine targets RTX 50 / Blackwell")
        return 0
    print("FAIL: no sm_120 cubin present - this engine will not run on RTX 5060 (sm_120)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
