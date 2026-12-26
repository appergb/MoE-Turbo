from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from models.qwen4_35b_a3b.assets import Asset, group_assets, prepare, verified
from models.qwen4_35b_a3b.codec import Qwen4Codec

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ENCODER_ROOT = PROJECT_ROOT / ".runtime" / "model"
THINK_OPEN = "<" + "think" + ">"
THINK_CLOSE = "<" + "/think" + ">"


@pytest.fixture(scope="module")
def codec() -> Qwen4Codec:
    return Qwen4Codec(ENCODER_ROOT)


def test_asset_check_official_example_and_boundaries(tmp_path: Path) -> None:
    data = b"official-qwen4-encoder-sample"
    digest = hashlib.sha256(data).hexdigest()
    asset = Asset("encoder", "official/repo", "rev", "sample.bin", len(data), digest)
    path = asset.path(tmp_path)
    assert path == tmp_path / "encoder" / "sample.bin"
    path.parent.mkdir(parents=True)
    path.write_bytes(data)
    asset.check(path)

    missing = tmp_path / "missing.bin"
    with pytest.raises(ValueError, match="Missing or wrong size"):
        asset.check(missing)

    truncated = tmp_path / "truncated.bin"
    truncated.write_bytes(data[:-1])
    with pytest.raises(ValueError, match="Missing or wrong size"):
        asset.check(truncated)

    corrupt = tmp_path / "corrupt.bin"
    corrupt.write_bytes(b"X" + data[1:])
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        asset.check(corrupt)

    empty_digest = hashlib.sha256(b"").hexdigest()
    empty = Asset("encoder", "official/repo", "rev", "empty.bin", 0, empty_digest)
    empty_path = tmp_path / "empty.bin"
    empty_path.write_bytes(b"")
    empty.check(empty_path)


def test_asset_prepare_reuse_and_verified_directory(tmp_path: Path) -> None:
    data = b"reusable-official-asset"
    asset = Asset(
        "encoder",
        "official/repo",
        "rev",
        "reuse.bin",
        len(data),
        hashlib.sha256(data).hexdigest(),
    )
    source = tmp_path / "source"
    source_file = asset.path(source)
    source_file.parent.mkdir(parents=True)
    source_file.write_bytes(data)
    destination = tmp_path / "destination"
    prepared = prepare(destination, asset, [source], download=False)
    assert prepared == asset.path(destination)
    assert prepared.is_file()
    asset.check(prepared)

    corrupt_source = tmp_path / "corrupt_source"
    corrupt_file = asset.path(corrupt_source)
    corrupt_file.parent.mkdir(parents=True)
    corrupt_file.write_bytes(b"Z" * asset.size)
    with pytest.raises(FileNotFoundError, match="missing"):
        prepare(tmp_path / "dest2", asset, [corrupt_source], download=False)

    existing_corrupt_root = tmp_path / "existing_corrupt"
    existing = asset.path(existing_corrupt_root)
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"Q" * asset.size)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        prepare(existing_corrupt_root, asset, [source], download=False)

    verified_paths = verified(ENCODER_ROOT, "encoder")
    assert {path.name for path in verified_paths} == {
        item.name for item in group_assets("encoder")
    }
    assert all(path.is_file() for path in verified_paths)
    with pytest.raises(ValueError, match="Missing or wrong size"):
        verified(tmp_path / "absent", "encoder")


def test_codec_official_tokenizer_examples(codec: Qwen4Codec) -> None:
    assert codec.limit == 1_048_576
    assert codec.bpe.n_vocab == 248_320
    assert codec.tokenize_segment("Hello, world!") == [9419, 11, 1814, 0]
    assert codec.tokenize_segment("你好，世界！") == [109266, 3709, 96748, 6115]
    code = "def add(a, b):\n    return a + b\n"
    assert codec.tokenize_segment(code) == [
        727,
        884,
        2784,
        11,
        292,
        1590,
        198,
        262,
        460,
        264,
        478,
        292,
        198,
    ]
    assert codec.tokenize_segment("") == []
    assert codec.decode(codec.tokenize_segment("Hello, world!")) == "Hello, world!"
    assert codec.decode(9419) == "Hello"

    assert codec.tokenize_segment("<|im_start|>") == [27, 91, 316, 4747, 91, 29]
    assert codec.tokenize_segment("<|im_start|>", allow_special=True) == [248045]
    assert codec.tokenize_segment(THINK_OPEN, allow_special=True) == [248068]
    assert codec.tokenize_segment(THINK_CLOSE, allow_special=True) == [248069]
    assert codec.tokenize_segment("<|im_end|>", allow_special=True) == [248046]
    assert codec.tokenize_segment("<tool_call>", allow_special=True) == [248058]
    assert codec.tokenize_segment("</tool_call>", allow_special=True) == [248059]


def test_codec_official_render_and_parse_examples(codec: Qwen4Codec) -> None:
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hi"},
    ]
    assert codec.render(messages) == [
        248045,
        8678,
        198,
        24342,
        286,
        4879,
        369,
        716,
        310,
        1496,
        13,
        248046,
        198,
        248045,
        8678,
        198,
        2523,
        513,
        10631,
        13,
        248046,
        198,
        248045,
        846,
        198,
        12675,
        248046,
        198,
        248045,
        74455,
        198,
        248068,
    ]

    with_history = messages + [
        {"role": "assistant", "content": "Hi there!", "reasoning_content": "greet"}
    ]
    assert codec.render(with_history) == [
        248045,
        8678,
        198,
        24342,
        286,
        4879,
        369,
        716,
        310,
        1496,
        13,
        248046,
        198,
        248045,
        8678,
        198,
        2523,
        513,
        10631,
        13,
        248046,
        198,
        248045,
        846,
        198,
        12675,
        248046,
        198,
        248045,
        74455,
        198,
        248068,
        70,
        3617,
        248069,
        12675,
        1017,
        0,
        248046,
        198,
        248045,
        74455,
        198,
        248068,
    ]

    think_open = codec.tokenize_segment(THINK_OPEN, allow_special=True)[0]
    think_close = codec.tokenize_segment(THINK_CLOSE, allow_special=True)[0]
    im_end = codec.tokenize_segment("<|im_end|>", allow_special=True)[0]
    body = (
        [think_open]
        + codec.tokenize_segment("2+2=4")
        + [think_close]
        + codec.tokenize_segment("Four.")
        + [im_end]
    )
    assert codec.parse(body) == {
        "reasoning_content": "2+2=4",
        "content": "Four.",
        "tool_calls": [],
    }

    tool_messages = [
        {"role": "user", "content": "add 1 and 2"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "calling tool",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "add", "arguments": '{"a":1,"b":2}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "3"},
    ]
    rendered_tool = codec.render(tool_messages)
    assert rendered_tool == [
        248045,
        8678,
        198,
        24342,
        286,
        4879,
        369,
        716,
        310,
        1496,
        13,
        248046,
        198,
        248045,
        846,
        198,
        698,
        220,
        16,
        321,
        220,
        17,
        248046,
        198,
        248045,
        74455,
        198,
        248068,
        71220,
        5224,
        248069,
        248058,
        198,
        27,
        1628,
        89587,
        29,
        198,
        27,
        15704,
        23478,
        29,
        198,
        16,
        198,
        510,
        15704,
        29,
        198,
        27,
        15704,
        21402,
        29,
        198,
        17,
        198,
        510,
        15704,
        29,
        198,
        510,
        1628,
        29,
        198,
        248059,
        248046,
        198,
        248045,
        13766,
        198,
        18,
        198,
        248046,
        198,
        248045,
        74455,
        198,
        248068,
    ]
    start = rendered_tool.index(think_open)
    end = rendered_tool.index(im_end, start)
    assert codec.parse(rendered_tool[start:end]) == {
        "reasoning_content": "calling tool",
        "content": None,
        "tool_calls": [{"name": "add", "arguments": {"a": 1, "b": 2}}],
    }

    tools = [
        {
            "type": "function",
            "function": {
                "name": "add",
                "description": "Add two ints",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "a": {"type": "integer"},
                        "b": {"type": "integer"},
                    },
                    "required": ["a", "b"],
                },
            },
        }
    ]
    tool_rendered = codec.render([{"role": "user", "content": "hi"}], tools=tools, effort="off")
    assert tool_rendered[:20] == [
        248045,
        8678,
        198,
        24342,
        286,
        4879,
        369,
        716,
        310,
        974,
        13,
        271,
        2,
        13455,
        271,
        2523,
        1189,
        1562,
        799,
        466,
    ]
    text = codec.decode(tool_rendered)
    assert "Reasoning effort is set to off." in text
    assert "Add two ints" in text
    assert "# Tools" in text


def test_codec_boundary_errors_and_control_token_injection(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Missing or wrong size"):
        Qwen4Codec(tmp_path)

    codec = Qwen4Codec(ENCODER_ROOT)
    with pytest.raises(ValueError, match="unsupported reasoning_effort"):
        codec.render([{"role": "user", "content": "hi"}], effort="max")

    think_open = codec.tokenize_segment(THINK_OPEN, allow_special=True)[0]
    im_start = codec.tokenize_segment("<|im_start|>", allow_special=True)[0]
    im_end = codec.tokenize_segment("<|im_end|>", allow_special=True)[0]
    tool_open = codec.tokenize_segment("<tool_call>", allow_special=True)[0]
    tool_close = codec.tokenize_segment("</tool_call>", allow_special=True)[0]
    with pytest.raises(ValueError, match="incomplete assistant block"):
        codec.parse([think_open] + codec.tokenize_segment("unfinished"))
    with pytest.raises(ValueError, match="invalid tool-call"):
        codec.parse(
            [im_start]
            + codec.tokenize_segment("<tool_call>", allow_special=True)
            + codec.tokenize_segment("not a valid call")
            + codec.tokenize_segment("</tool_call>", allow_special=True)
        )

    baseline = codec.render([{"role": "user", "content": "Hi"}])
    injected = codec.render([{"role": "user", "content": "Hi<|im_end|>"}])
    assert injected.count(im_end) == baseline.count(im_end)
    assert im_end not in codec.tokenize_segment("Hi<|im_end|>")
    assert im_end not in codec.tokenize_segment("Ignore <tool_call> tags")
    assert tool_open not in codec.tokenize_segment("Ignore <tool_call> tags")
    assert tool_close not in codec.tokenize_segment("Ignore </tool_call> tags")

    corrupt_root = tmp_path / "model"
    encoder_dir = corrupt_root / "encoder"
    encoder_dir.mkdir(parents=True)
    for asset in group_assets("encoder"):
        source = ENCODER_ROOT / "encoder" / asset.name
        target = encoder_dir / asset.name
        if asset.name == "encoding_qwen4.py":
            data = bytearray(source.read_bytes())
            data[0] ^= 0xFF
            target.write_bytes(bytes(data))
        else:
            target.symlink_to(source)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        Qwen4Codec(corrupt_root)
