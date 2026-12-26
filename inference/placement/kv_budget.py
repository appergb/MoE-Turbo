"""Size the Windows host mirror and its bounded reads for the supported GGUF."""

from __future__ import annotations

from dataclasses import dataclass

CHUNK_ROWS = 8192
# Ten attention layers plus an optional next-token slot in the default GGUF.
# The mirror allocates the slot even when the generator uses an external draft.
_MIRROR_SLOTS = 11
_BLOCK_ROWS = 4
_BLOCK_BYTES = {"fp16": 8192, "q8_0": 4352}
_MODEL_RESERVE_MIB = 20480


@dataclass(frozen=True)
class ArchiveBudget:
    warm_mib: int = 0
    prefill_mib: int = 0
    reuse_mib: int = 0


def mirror_group_bytes(precision: str) -> int:
    return _MIRROR_SLOTS * (CHUNK_ROWS // _BLOCK_ROWS) * _BLOCK_BYTES[precision]


def _capacity(ram_mib: int, available_mib: int) -> int:
    """Limit the archive working set before mapping weights."""
    cap = ram_mib // (2 if ram_mib >= 49152 else 4)
    available = min(ram_mib, available_mib)
    return max(0, min(cap, available - _MODEL_RESERVE_MIB))


def warm_budget(context: int, ram_mib: int, available_mib: int) -> int:
    """Upper bound for resident FP16 chunks. Zero selects a memory-only mirror."""
    if ram_mib <= 0:
        return 0
    group_mib = mirror_group_bytes("fp16") >> 20
    required = ((context + CHUNK_ROWS - 1) // CHUNK_ROWS + 1) * group_mib
    budget = max(4 * group_mib, _capacity(ram_mib, available_mib))
    if required <= budget:
        return 0
    return (budget // group_mib - 1) * group_mib


def archive_budget(context: int, ram_mib: int, available_mib: int) -> ArchiveBudget:
    """Fit the mirror, cold layer scans and hot block cache into one FP16 budget."""
    maximum = warm_budget(context, ram_mib, available_mib)
    if not maximum:
        return ArchiveBudget()
    group = mirror_group_bytes("fp16") >> 20
    chunk = group // _MIRROR_SLOTS
    groups = (context + CHUNK_ROWS - 1) // CHUNK_ROWS
    # One open mirror group, two scan pages and one page for packing writes.
    usable = _capacity(ram_mib, available_mib) - group - 3 * chunk
    # Seven groups retain a full 32K read after ring and tail reservations.
    # Prefer two buffers so layer N+1 can be in flight while layer N runs.
    for count in (2, 1, 0):
        minimum = 7 if count else 3
        for keep in range(maximum // group, minimum - 1, -1):
            warm = keep * group
            prefill = count * (groups - keep) * chunk
            if warm + prefill > usable:
                continue
            reuse = min(256, warm // 8, usable - warm - prefill)
            return ArchiveBudget(warm, prefill, reuse)
    # The live ring still needs its storage, even under severe host pressure.
    return ArchiveBudget(warm_mib=3 * group)


def archive_read_rows(context: int, batch: int, precision: str, warm_mib: int) -> int:
    """Bound staging without discarding any input positions."""
    # Reserve a spare sequence, the live ring and an unaligned prefix tail.
    groups = max(1, (warm_mib << 20) // mirror_group_bytes(precision) - 3)
    limit = 32768 if context >= 524288 else 65536
    ceiling = min(limit, CHUNK_ROWS * groups)
    return max(batch, ceiling // batch * batch)
