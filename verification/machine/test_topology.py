import struct

import pytest

from windows.machine.topology import decode_sets


def cpu(group, thread, core, cache, efficiency, flags=0):
    return struct.pack(
        "<IIIH6B12x", 32, 0, thread + 40, group, thread, core, cache, 0, efficiency, flags
    )


def test_smt_threads_and_reserved_cpu_sets_are_not_counted_as_extra_cores():
    raw = cpu(0, 0, 0, 0, 8) + cpu(0, 1, 0, 0, 8) + cpu(0, 2, 1, 0, 0) + cpu(0, 3, 2, 0, 0, 2)
    raw += struct.pack("<II", 8, 1)
    raw += cpu(1, 0, 0, 0, 8, 6)
    result = decode_sets(raw)
    assert result.efficiency == ((0, 1), (8, 2))
    assert (result.last_level_caches, result.numa_nodes, result.usable_processors) == (2, 2, 4)


@pytest.mark.parametrize(
    "buf", [b"\x00", bytes(8), struct.pack("<II", 40, 0), struct.pack("<II", 8, 0)]
)
def test_malformed_topology_cannot_spin_or_read_another_record(buf):
    with pytest.raises(ValueError):
        decode_sets(buf)
