from dataclasses import replace

from verification.state_probe.capture import Section, load_capture
from verification.state_probe.row_location import locate

from .fixtures import write_capture


def test_first_difference_maps_to_the_native_plane_and_absolute_position(tmp_path):
    capture = load_capture(write_capture(tmp_path / "ref"))
    tails = tuple(Section("qsa_index_tail", 0, 1536, layer, 0) for layer in range(3, 40, 4))
    fp16 = replace(
        capture,
        extra_sections=tails,
        position=19463,
        rows_bytes=19463 * 25600,
        row_bytes=25600,
        row_piece_rows=256,
        row_format_tag="",
        kv_format=0,
    )
    assert locate(fp16, 28890112) == {
        "layer": 23,
        "plane": "key",
        "position": 1077,
        "byte_in_row": 0,
    }
    assert locate(fp16, fp16.rows_bytes - 1) == {"plane": "index_pool"}
    q8 = replace(fp16, rows_bytes=19463 * 16000, row_bytes=16000, kv_format=1)
    # The final seven rows occupy a shorter piece with shorter plane strides.
    offset = 19456 * 16000 + 7 * (9 * 1088 + 512 + 32 + 512) + 6 * 32 + 1
    assert locate(q8, offset) == {
        "layer": 39,
        "plane": "value_scale",
        "position": 19462,
        "byte_in_row": 1,
    }
    assert not locate(q8, -1) and not locate(q8, q8.rows_bytes)
    assert not locate(replace(q8, extra_sections=tails[:2]), offset)
    assert not locate(replace(q8, row_format_tag="custom"), offset)
