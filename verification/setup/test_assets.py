"""Asset verification cache and existing assets CLI delegation tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from models.qwen4_35b_a3b.assets import Asset
from windows.setup import assets as setup_assets


def fake_asset(group: str, name: str, data: bytes, *, repo: str = "repo") -> Asset:
    return Asset(group, repo, "rev", name, len(data), hashlib.sha256(data).hexdigest())


def metadata(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def test_asset_report_states_and_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    good_data = b"good-model-file"
    corrupt_data = b"bad"
    missing_data = b"missing-file"
    good = fake_asset("g", "good.bin", good_data)
    corrupt = fake_asset("g", "corrupt.bin", b"expected-longer-content")
    missing = fake_asset("g", "missing.bin", missing_data)
    monkeypatch.setattr(
        setup_assets, "group_assets", lambda group: (good, corrupt, missing)
    )
    model_root = tmp_path / ".runtime" / "model"
    (model_root / "g").mkdir(parents=True)
    good_path = model_root / "g" / "good.bin"
    good_path.write_bytes(good_data)
    corrupt_path = model_root / "g" / "corrupt.bin"
    corrupt_path.write_bytes(corrupt_data)
    report = {item.asset.name: item for item in setup_assets.asset_report(tmp_path, ["g"])}
    assert report["good.bin"].state == "unverified"
    assert report["corrupt.bin"].state == "corrupt"
    assert report["missing.bin"].state == "missing"

    state_path = tmp_path / ".runtime" / "setup-assets.json"
    state_path.write_text(
        json.dumps({f"g/{good.sha256}": metadata(good_path)}),
        encoding="utf-8",
    )
    report = {item.asset.name: item for item in setup_assets.asset_report(tmp_path, ["g"])}
    assert report["good.bin"].state == "valid-cached"
    assert setup_assets.missing_asset_bytes(tmp_path, ["g"]) == missing.size


def test_ensure_assets_skips_when_cached_and_invokes_existing_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = b"asset-content"
    asset = fake_asset("g", "file.bin", data)
    monkeypatch.setattr(setup_assets, "group_assets", lambda group: (asset,))
    model_root = tmp_path / ".runtime" / "model"
    (model_root / "g").mkdir(parents=True)
    path = model_root / "g" / "file.bin"
    path.write_bytes(data)

    def unexpected_runner(*args, **kwargs):
        raise AssertionError("runner must not be called on valid cached assets")

    state = {f"g/{asset.sha256}": metadata(path)}
    (tmp_path / ".runtime" / "setup-assets.json").write_text(
        json.dumps(state), encoding="utf-8"
    )
    logs: list[str] = []
    setup_assets.ensure_assets(
        tmp_path, ["g"], runner=unexpected_runner, log=logs.append
    )
    assert any("跳过重复下载" in line for line in logs)

    other = tmp_path / "fresh"
    reuse = tmp_path / "reuse-models"
    reuse.mkdir()
    commands: list[list[str]] = []

    def runner(command, *, cwd, env):
        commands.append(list(command))
        target = other / ".runtime" / "model" / "g" / "file.bin"
        target.parent.mkdir(parents=True)
        target.write_bytes(data)
        return SimpleNamespace(returncode=0)

    logs.clear()
    setup_assets.ensure_assets(
        other,
        ["g"],
        download=True,
        reuse=[str(reuse)],
        python=Path("python.exe"),
        env={"X": "1"},
        log=logs.append,
        runner=runner,
    )
    assert len(commands) == 1
    command = commands[0]
    assert command[:4] == ["python.exe", "-m", "models.qwen4_35b_a3b.assets", "--root"]
    assert command[4] == str(other / ".runtime" / "model")
    assert command[command.index("--reuse") + 1] == str(reuse.resolve())
    assert "--download" in command and command[-1] == "g"
    assert (other / ".runtime" / "setup-assets.json").is_file()
    after = setup_assets.asset_report(other, ["g"])
    assert after[0].state == "valid-cached"
    setup_assets.ensure_assets(
        other, ["g"], runner=unexpected_runner, log=logs.append
    )


def test_ensure_assets_failures_are_actionable_and_preserve_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = b"locked-content"
    asset = fake_asset("g", "file.bin", data, repo="repo")
    monkeypatch.setattr(setup_assets, "group_assets", lambda group: (asset,))

    missing_root = tmp_path / "missing"
    commands: list[list[str]] = []

    def failing(command, *, cwd, env):
        commands.append(list(command))
        return SimpleNamespace(returncode=1)

    with pytest.raises(setup_assets.SetupError, match="禁用下载"):
        setup_assets.ensure_assets(
            missing_root, ["g"], download=False, runner=failing, log=lambda *_: None
        )
    assert "--download" not in commands[0]

    with pytest.raises(setup_assets.SetupError, match="网络"):
        setup_assets.ensure_assets(
            missing_root, ["g"], download=True, runner=failing, log=lambda *_: None
        )

    corrupt_root = tmp_path / "corrupt"
    corrupt_path = corrupt_root / ".runtime" / "model" / "g" / "file.bin"
    corrupt_path.parent.mkdir(parents=True)
    corrupt_path.write_bytes(b"short")
    with pytest.raises(setup_assets.SetupError, match="大小与清单不符"):
        setup_assets.ensure_assets(
            corrupt_root, ["g"], download=True, runner=failing, log=lambda *_: None
        )
    assert corrupt_path.read_bytes() == b"short"

    unverified_root = tmp_path / "unverified"
    unverified_path = unverified_root / ".runtime" / "model" / "g" / "file.bin"
    unverified_path.parent.mkdir(parents=True)
    unverified_path.write_bytes(data)
    with pytest.raises(setup_assets.SetupError, match="摘要不一致"):
        setup_assets.ensure_assets(
            unverified_root, ["g"], download=True, runner=failing, log=lambda *_: None
        )
    assert unverified_path.read_bytes() == data

    local_asset = fake_asset("cal", "meta.bin", b"local", repo="local")
    monkeypatch.setattr(setup_assets, "group_assets", lambda group: (local_asset,))
    called = False

    def never(*args, **kwargs):
        nonlocal called
        called = True
        return SimpleNamespace(returncode=0)

    with pytest.raises(setup_assets.SetupError, match="本地参考文件"):
        setup_assets.ensure_assets(
            tmp_path / "local", ["cal"], runner=never, log=lambda *_: None
        )
    assert not called

    with pytest.raises(setup_assets.SetupError, match="--reuse 目录不存在"):
        setup_assets.ensure_assets(
            missing_root,
            ["g"],
            reuse=[str(tmp_path / "nope")],
            runner=never,
            log=lambda *_: None,
        )
    assert not called
