import hashlib
import shutil
from pathlib import Path

import pytest

from windows.setup.cli import run_cli
from windows.setup.environment import SetupError, prepare_work_dirs
from windows.setup.rebuild import rebuild


def installation(root: Path):
    prepare_work_dirs(root)
    source = root / ".work/upstream/polystrata"
    (source / "engine").mkdir(parents=True)
    (source / "engine/CMakeLists.txt").touch()
    native = root / "build/native"
    (native / "profiles").mkdir(parents=True)
    (native / "strata-poly.exe").write_bytes(b"prior")
    (native / "strata-vision.exe").write_bytes(b"vision")
    (root / ".runtime/plan.json").write_text('{"context":65536}', "utf-8")
    return source, native


def test_rebuild_always_stages_current_source_and_does_not_reinstall(tmp_path):
    source, native = installation(tmp_path)
    staged = []

    def compile_engine():
        assert staged == [source]
        (native / "strata-poly.exe").write_bytes(b"new")
        (native / "profiles/qwen4exp-40x256.prof").write_bytes(b"fresh")
        return native

    assert rebuild(tmp_path, source, stage=staged.append, compile_engine=compile_engine) == native
    assert (native / "strata-poly.exe").read_bytes() == b"new"
    assert (tmp_path / ".runtime/plan.json").read_text("utf-8") == '{"context":65536}'
    assert not list((tmp_path / ".work/tmp").iterdir())


@pytest.mark.parametrize("interrupt", [True, False])
@pytest.mark.parametrize("had_exporter", [True, False])
def test_incomplete_or_cancelled_link_restores_installed_programs(
    tmp_path, interrupt, had_exporter
):
    source, native = installation(tmp_path)
    exporter = native / "poly_logits_dump.exe"
    if had_exporter:
        exporter.write_bytes(b"reference exporter")

    def compile_engine():
        (native / "strata-poly.exe").write_bytes(b"partial")
        (native / "strata-vision.exe").unlink()
        exporter.write_bytes(b"new exporter")
        (native / "profiles/qwen4exp-40x256.prof").write_bytes(b"partial")
        if interrupt:
            raise KeyboardInterrupt
        return native

    with pytest.raises(KeyboardInterrupt if interrupt else SetupError):
        rebuild(tmp_path, source, stage=lambda _: None, compile_engine=compile_engine)
    if had_exporter:
        assert exporter.read_bytes() == b"reference exporter"
    else:
        assert not exporter.exists()
    assert (native / "strata-poly.exe").read_bytes() == b"prior"
    assert (native / "strata-vision.exe").read_bytes() == b"vision"
    assert not (native / "profiles/qwen4exp-40x256.prof").exists()


def test_rebuild_rejects_missing_source_and_arguments(tmp_path):
    with pytest.raises(SetupError, match="setup"):
        rebuild(tmp_path, tmp_path, stage=lambda _: pytest.fail(), compile_engine=pytest.fail)
    with pytest.raises(SetupError, match="rebuild"):
        run_cli(["rebuild", "--stock"], tmp_path)


@pytest.mark.parametrize("existing", [True, False])
@pytest.mark.parametrize("failure", ["empty", "missing"])
def test_requested_exporter_must_be_complete_even_after_successful_link(
    tmp_path, existing, failure
):
    source, native = installation(tmp_path)
    exporter = native / "poly_logits_dump.exe"
    if existing:
        exporter.write_bytes(b"reference")

    def link():
        (native / "strata-poly.exe").write_bytes(b"new")
        (native / "profiles/qwen4exp-40x256.prof").write_bytes(b"fresh")
        if failure == "empty":
            exporter.write_bytes(b"")
        else:
            exporter.unlink(missing_ok=True)
        return native

    with pytest.raises(SetupError, match="poly_logits_dump"):
        rebuild(tmp_path, source, stage=lambda _: None, compile_engine=link, require_logits=True)
    assert (native / "strata-poly.exe").read_bytes() == b"prior"
    assert (exporter.read_bytes() if exporter.exists() else None) == (
        b"reference" if existing else None
    )


def test_locked_output_keeps_full_backup_and_restores_other_programs(tmp_path, monkeypatch):
    source, native = installation(tmp_path)
    original = Path.replace

    def locked(path, target):
        if target == native / "strata-poly.exe":
            raise PermissionError("in use")
        return original(path, target)

    def compile_engine():
        (native / "strata-poly.exe").write_bytes(b"new")
        (native / "strata-vision.exe").write_bytes(b"")
        (native / "profiles/qwen4exp-40x256.prof").write_bytes(b"new")
        return native

    monkeypatch.setattr(Path, "replace", locked)
    with pytest.raises(SetupError, match="strata-poly.exe"):
        rebuild(tmp_path, source, stage=lambda _: None, compile_engine=compile_engine)
    (backup,) = (tmp_path / ".work/tmp").glob("before-rebuild-*")
    assert (backup / "strata-poly.exe").read_bytes() == b"prior"
    assert (backup / "strata-vision.exe").read_bytes() == b"vision"
    assert (native / "strata-vision.exe").read_bytes() == b"vision"
    assert not (native / "profiles/qwen4exp-40x256.prof").exists()


def test_interrupted_native_build_restores_copies_of_all_installed_artifacts(tmp_path):
    installed = Path(__file__).resolve().parents[2] / "build/native"
    names = (
        "strata-poly.exe",
        "strata-vision.exe",
        "profiles/qwen4exp-40x256.prof",
        "poly_logits_dump.exe",
    )
    if not all((installed / name).is_file() for name in names):
        pytest.skip("Requires Windows native build with MOE_LOGITS=ON")
    source, sandbox = installation(tmp_path)
    for name in names:
        shutil.copy2(installed / name, sandbox / name)

    def digests(folder):
        return {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in names}

    expected = digests(installed)

    def interrupt_after_partial_link():
        for name in names:
            (sandbox / name).write_bytes(b"partial")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        rebuild(tmp_path, source, stage=lambda _: None, compile_engine=interrupt_after_partial_link)
    assert digests(sandbox) == expected == digests(installed)
    assert not list((tmp_path / ".work/tmp").iterdir())
