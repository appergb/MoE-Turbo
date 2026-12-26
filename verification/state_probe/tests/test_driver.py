from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from inference.verification.driver import (
    PROBE_DIR_ENV,
    PROBE_EVENTS_ENV,
    PROBE_MAX_EVENTS_ENV,
    ProbeConfig,
    logits_dump_command,
    probe_environment,
    run_logits_dump,
    run_session_save,
    serve_command,
    tokens_command,
)
from verification.state_probe.live import branch_capture


def test_branch_round_limit_matches_native_recorder():
    for rounds in (1, 64, 192, 256):
        env = {}
        branch_capture(env, "diagnose", 16384, rounds)
        assert env["MOE_TURBO_BRANCH_DIVERGE"].endswith(f"max_rounds={rounds}")
    for rounds in (0, 257, 512):
        with pytest.raises(ValueError, match="1 to 256"):
            branch_capture({}, "diagnose", 16384, rounds)


def test_branch_writer_failure_cannot_publish_a_partial_capture(tmp_path):
    from verification.state_probe.live import verify_branch_file

    log = tmp_path / "engine.log"
    log.write_bytes(b"ordinary engine messages\n")
    with pytest.raises(RuntimeError, match="No layer"):
        verify_branch_file(tmp_path)
    trace = tmp_path / "branches.jsonl"
    trace.write_text('{"run":0,"round":1,"win_n":1,"win_row":0}\n', encoding="utf-8")
    verify_branch_file(tmp_path)
    log.write_bytes(b"\xff\nmoe-turbo: branch-diverge: ERROR sink write_line failed\n")
    with pytest.raises(RuntimeError, match="write"):
        verify_branch_file(tmp_path)
    log.write_bytes(b"")
    trace.write_bytes(b'{"run":0,"round":1,"win_n":2,"win_row":0}\n')
    with pytest.raises(RuntimeError, match="partial"):
        verify_branch_file(tmp_path)
    trace.write_bytes(b'{"win_n":1,"win_row":0}')
    with pytest.raises(RuntimeError, match="partial"):
        verify_branch_file(tmp_path)


def test_logits_hook_uses_the_full_vocabulary_before_any_fused_draft_reuse():
    from verification.setup.pinned_sources import check_roundtrip

    patch = Path(__file__).resolve().parents[3] / "upstream/patches/branch-logits.patch"
    check_roundtrip(patch, ("engine/src/poly/engine.cpp",))
    body = patch.read_text("utf-8")
    assert "finish_logits(wlogits_, t)" in body
    assert "diverge_guard.logits.data(), wlogits_" in body
    assert "row_l[tok]" in body
    assert "h_picks_[u].prob" not in "\n".join(
        line for line in body.splitlines() if line.startswith("+")
    )


def test_probe_environment_cleans_previous_probe_vars(tmp_path: Path) -> None:
    env = {
        "MOE_TURBO_STATE_PROBE_DIR": "/old",
        "MOE_TURBO_STATE_PROBE_EVENTS": "1",
        "MOE_TURBO_STATE_PROBE_MAX_EVENTS": "12",
        "MOE_TURBO_KV_AHEAD": "32",
        "PATH": "/bin",
    }
    config = ProbeConfig(tmp_path / "cap", events=False)
    out = probe_environment(config, env)
    assert out[PROBE_DIR_ENV] == str(tmp_path / "cap")
    assert out[PROBE_EVENTS_ENV] == "0"
    assert PROBE_MAX_EVENTS_ENV not in out
    assert out["MOE_TURBO_KV_AHEAD"] == "32"
    assert env[PROBE_DIR_ENV] == "/old"

    out = probe_environment(ProbeConfig(tmp_path / "cap2", events=True, max_events=100), env)
    assert out[PROBE_EVENTS_ENV] == "1"
    assert out[PROBE_MAX_EVENTS_ENV] == "100"

    with pytest.raises(ValueError):
        probe_environment(ProbeConfig(tmp_path / "x", max_events=0), env)


def test_logits_dump_command_defaults_and_modes(tmp_path: Path) -> None:
    cmd = logits_dump_command(
        "poly_logits_dump",
        "model.gguf",
        [1, 2, 3],
        out_dir=tmp_path / "out",
        kv="q8_0",
        prompt_batch=512,
    )
    assert cmd[0] == "poly_logits_dump"
    assert "--format" in cmd and cmd[cmd.index("--format") + 1] == "raw"
    assert cmd[cmd.index("--tokens") + 1] == "1,2,3"
    assert cmd[cmd.index("--kv") + 1] == "q8_0"
    assert "--eval-from" in cmd and cmd[cmd.index("--eval-count") + 1] == "3"
    assert "--no-graphs" not in cmd

    cmd = logits_dump_command(
        "poly_logits_dump",
        "model.gguf",
        [1, 2, 3],
        out_dir=tmp_path / "out2",
        decode=[7, 8],
        greedy=4,
        kv="fp16",
        events=True,
    )
    assert cmd[cmd.index("--decode") + 1] == "7,8"
    assert cmd[cmd.index("--greedy") + 1] == "4"
    assert "--eval-count" not in cmd
    assert "--no-graphs" in cmd

    with pytest.raises(ValueError):
        logits_dump_command("x", "m", [], out_dir=tmp_path)
    with pytest.raises(ValueError):
        logits_dump_command("x", "m", [1], out_dir=tmp_path, greedy=-1)
    with pytest.raises(ValueError):
        logits_dump_command("x", "m", [1, 2], out_dir=tmp_path, decode=[3], max_context=2)


def test_tokens_and_serve_commands() -> None:
    cmd = tokens_command("strata-poly", "m.gguf", [1, 2], max_new=3, kv="q8_0", events=True)
    assert "--no-draft" in cmd and "--window" in cmd
    assert cmd[cmd.index("--checkpoint-dtype") + 1] == "f32"
    assert cmd[cmd.index("--snap-dtype") + 1] == "f32"
    assert "--no-graphs" in cmd
    assert cmd[cmd.index("--max-context") + 1] == "4096"

    cmd = serve_command("strata-poly", "m.gguf", kv="fp16", max_context=8192)
    assert "--serve" in cmd
    assert cmd[cmd.index("--max-context") + 1] == "8192"
    assert "--no-draft" in cmd


def _write_executable(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


@pytest.mark.skipif(os.name != "posix", reason="fake engine executable uses a POSIX shebang")
def test_run_logits_dump_with_fake_engine(tmp_path: Path) -> None:
    fake = _write_executable(
        tmp_path / "fake_logits.py",
        f"""#!{os.sys.executable}
import json, os, pathlib, sys
out = pathlib.Path(os.environ[{PROBE_DIR_ENV!r}])
out.mkdir(parents=True, exist_ok=True)
layout = {{
    "arch": "qwen4", "n_layer": 1, "n_embd": 8, "n_vocab": 16,
    "state_n_floats": 4, "rec_n_floats": 4, "draft_h_floats": 0,
    "extra_bytes": 0, "gdn_state_bf16": False,
    "sections": [{{"kind": "gdn_recurrent", "layer": 0, "pass": 0, "offset_floats": 0, "floats": 4}}],
    "extra_sections": [],
}}
(out / "state.bin").write_bytes(bytes(16))
(out / "rows.bin").write_bytes(bytes(4 * 8))
events = os.environ.get({PROBE_EVENTS_ENV!r}) == "1"
meta = {{
    "format": "moe-turbo-state-probe", "version": 1, "emission": 1, "position": 4,
    "state_bytes": 16, "rows_bytes": 32, "row_bytes": 8, "row_piece_rows": 256,
    "kv_format": 1, "row_format_tag": "", "checkpoint_dtype": "f32", "checkpoint_packed": False,
    "events_enabled": events, "event_count": 0, "event_overflow": False, "layout": layout,
}}
(out / "meta.json").write_text(json.dumps(meta))
(out / "events.jsonl").write_text("")
(out / "argv.json").write_text(json.dumps(sys.argv[1:]))
""",
    )
    config = ProbeConfig(tmp_path / "cap", events=True)
    run = run_logits_dump(
        fake,
        tmp_path / "model.gguf",
        [1, 2, 3],
        config=config,
        out_dir=tmp_path / "logits",
        timeout=30,
    )
    assert run.returncode == 0
    assert run.meta_path.is_file()
    assert run.logits_path is not None and run.logits_path.parent.is_dir()
    argv = json.loads((tmp_path / "cap" / "argv.json").read_text())
    assert "--no-graphs" in argv
    assert argv[argv.index("--eval-count") + 1] == "3"


@pytest.mark.skipif(os.name != "posix", reason="fake engine executable uses a POSIX shebang")
def test_run_session_save_with_fake_server(tmp_path: Path) -> None:
    fake = _write_executable(
        tmp_path / "fake_serve.py",
        f"""#!{os.sys.executable}
import pathlib, sys
print("READY 4096 stop", flush=True)
for raw in sys.stdin:
    line = raw.strip()
    if line.startswith("GEN "):
        print("T 42", flush=True)
        print("T 43", flush=True)
        print("DONE 2 3 1.0 1.0 length 0 0 0 0 0 0 0 0 0", flush=True)
    elif line.startswith("SAVE "):
        pathlib.Path(line.split(" ", 1)[1]).write_bytes(b"fake-session")
        print("SAVED 2 12 1.0", flush=True)
    elif line == "QUIT":
        break
""",
    )
    result = run_session_save(
        fake,
        tmp_path / "model.gguf",
        [1, 2, 3],
        max_new=2,
        session_path=tmp_path / "out.poly",
        ready_timeout=30,
        request_timeout=30,
        save_timeout=30,
    )
    assert result.tokens == (42, 43)
    assert result.session_path.read_bytes() == b"fake-session"
    assert result.returncode == 0
