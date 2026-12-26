"""Project-local environment, no disk cache for verified BPE and multi-source hard links."""

import errno
import hashlib
import os
import shutil
import tempfile
from pathlib import Path

import pytest

from models.qwen4_35b_a3b.assets import Asset, prepare
from windows.setup import environment


def test_cache_overrides_and_tempdir_remain_inside_installation(tmp_path, monkeypatch):
    root = tmp_path / "project"
    old = tmp_path / "other"
    old.mkdir()
    keys = (
        "TMPDIR",
        "HF_HUB_CACHE",
        "HF_XET_CACHE",
        "HF_ASSETS_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "HUGGINGFACE_ASSETS_CACHE",
    )
    original = {name.lower(): str(old) for name in keys}
    original["PATH"] = str(tmp_path / "nothing")
    env = environment.localized_environment(root, original, windows=True)
    for name in keys:
        assert Path(env[name]).is_relative_to(root / ".work")
        assert name.lower() not in env
        assert original[name.lower()] == str(old)
    with monkeypatch.context() as local:
        local.setattr(os, "environ", dict(original))
        local.setattr(tempfile, "tempdir", str(old))
        environment.apply_environment(root)
        assert Path(tempfile.gettempdir()) == root / ".work/tmp"


def test_local_encoder_preserves_ranks_and_does_not_write_to_inherited_cache(tmp_path, monkeypatch):
    from tiktoken.load import load_tiktoken_bpe

    from models.qwen4_35b_a3b.codec import Qwen4Codec

    root = (
        next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
        / ".runtime/model"
    )
    if not (root / "encoder/tiktoken.model").is_file():
        pytest.skip("Requires the pinned Qwen encoder")
    model = tmp_path / "model"
    shutil.copytree(root / "encoder", model / "encoder")
    bpe = model / "encoder/tiktoken.model"
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", "")
    expected = load_tiktoken_bpe(str(bpe))
    elsewhere = tmp_path / "other-cache"
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(elsewhere))
    codec = Qwen4Codec(model)
    assert codec.bpe._mergeable_ranks == expected
    assert codec.decode(codec.tokenize_segment("中文 007 and café")) == "中文 007 and café"
    assert not elsewhere.exists()
    assert os.environ["TIKTOKEN_CACHE_DIR"] == str(elsewhere)
    raw = bpe.read_bytes()
    bpe.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
    with pytest.raises(ValueError, match="SHA-256"):
        Qwen4Codec(model)


def test_hardlink_continues_after_cross_volume_without_copying_or_downloading(
    tmp_path, monkeypatch
):
    raw = b"verified local asset"
    item = Asset("group", "repo", "rev", "file.bin", len(raw), hashlib.sha256(raw).hexdigest())
    other = tmp_path / "other"
    same = tmp_path / "same"
    for source in (other, same):
        path = item.path(source)
        path.parent.mkdir(parents=True)
        path.write_bytes(raw)
    link = os.link

    def link_checked(source, dest):
        if source == item.path(other):
            raise OSError(errno.EXDEV, "cross volume")
        return link(source, dest)

    monkeypatch.setattr(os, "link", link_checked)
    dest = prepare(tmp_path / "model", item, [other, same], False)
    assert dest.samefile(item.path(same))
    with pytest.raises(ValueError, match="same volume"):
        prepare(tmp_path / "only-other", item, [other], False)
    assert not item.path(tmp_path / "only-other").exists()
