"""Tests for strict source whitelist, real 16k corpora, live repo parity, and logic uniqueness."""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest

from models.qwen4_35b_a3b.codec import Qwen4Codec
from verification.ability.corpus.builder import ALL_CORPORA, build_corpus, format_corpus_prompt
from verification.ability.corpus.whitelist import (
    ALLOWED_REPO_FILES,
    SafeRepoSourceReader,
    WhitelistViolationError,
)
from verification.ability.tasks.repo_cross_file import (
    CODE16K_ACCEPTANCE_ENGINE,
    CODE16K_MONITORING_AND_WINDOWS_OPS,
    CODE16K_RUNTIME_AND_LAUNCH,
    CODE16K_SERVING_STACK,
    REPO_CROSS_FILE_TASKS,
)
from verification.ability.tasks.zh_reasoning import (
    ZH_LOGIC_BUDGET_INVARIANT,
    ZH_LOGIC_FAULT_DIAGNOSIS,
    ZH_LOGIC_SCHEDULE,
)
from verification.workloads.run import token_digest

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    "forbidden",
    [
        "Windows.md",
        "windows.md",
        "WINDOWS.MD",
        ".runtime/accounts.json",
        ".runtime/model/encoder/config.json",
        ".work/polystrata/README.md",
        ".git/HEAD",
        ".env",
        "../Windows.md",
        "/etc/passwd",
        "serving\\generation\\ports.py",
        "serving/generation/secret_keys.py",
        "keys/server.pem",
        "weights/model.gguf",
        "AGENTS.md",  # not in explicit source whitelist
        "pyproject.toml",  # not in explicit source whitelist
    ],
)
def test_whitelist_strictly_rejects_private_secret_and_non_whitelisted_paths(forbidden: str):
    reader = SafeRepoSourceReader(ROOT)
    with pytest.raises(WhitelistViolationError):
        reader.read_whitelisted(forbidden)


def test_whitelist_rejects_symlinks_and_private_key_material(tmp_path: Path):
    target = tmp_path / "real.py"
    target.write_text("x = 1\n", encoding="utf-8")
    link_dir = tmp_path / "pkg"
    link_dir.mkdir()
    symlink = link_dir / "link.py"
    symlink.symlink_to(target)

    reader = SafeRepoSourceReader(tmp_path, allowed=frozenset({"pkg/link.py", "pkg/keyed.py"}))
    with pytest.raises(WhitelistViolationError, match="Symlink"):
        reader.read_whitelisted("pkg/link.py")

    keyed = link_dir / "keyed.py"
    keyed.write_text("-----BEGIN RSA PRIVATE KEY-----\nabc\n", encoding="utf-8")
    with pytest.raises(WhitelistViolationError, match="Private key"):
        reader.read_whitelisted("pkg/keyed.py")


def test_all_four_16k_corpora_are_disjoint_whole_files_and_valid_whitelist():
    reader = SafeRepoSourceReader(ROOT)
    seen: dict[str, str] = {}
    for spec in ALL_CORPORA:
        assert len(spec.files) == len(set(spec.files))
        manifest, text = build_corpus(spec, reader)
        assert len(manifest.corpus_sha256) == 64
        for snap in manifest.files:
            assert snap.rel_path in ALLOWED_REPO_FILES
            assert snap.rel_path not in seen, f"Duplicate file {snap.rel_path} across corpora"
            seen[snap.rel_path] = spec.id
            # Verify whole-file verbatim inclusion (zero truncation).
            on_disk = (ROOT / snap.rel_path).read_text(encoding="utf-8")
            assert snap.content == on_disk
            assert snap.content in text


def test_real_qwen4_codec_16k_natural_corpora_meet_16384_floor_and_unique_hashes():
    if not (ROOT / ".runtime" / "model" / "encoder" / "tiktoken.model").is_file():
        pytest.skip("Qwen4 encoder assets not present")

    codec = Qwen4Codec(ROOT / ".runtime" / "model")
    reader = SafeRepoSourceReader(ROOT)
    digests: set[str] = set()

    for task in REPO_CROSS_FILE_TASKS:
        assert task.corpus is not None
        assert task.benchmark_eligible is True
        manifest, prompt_text = format_corpus_prompt(
            task.corpus, reader, task.turns[0].user_prompt or ""
        )
        ids = codec.render([{"role": "user", "content": prompt_text}], None, "off")
        assert len(ids) >= 16384, f"{task.id} only {len(ids)} tokens (< 16384)"
        assert len(ids) + task.turns[0].max_tokens <= 32768, (
            f"{task.id} ({len(ids)} + {task.turns[0].max_tokens}) should fit default 32k context"
        )
        digest = token_digest(ids)
        assert digest not in digests
        digests.add(digest)
        assert manifest.corpus_id == task.corpus.id


def test_repo_cross_file_ground_truth_matches_live_refactored_codebase():
    """Verify every factual answer in the 4 code16k tasks matches the actual refactored code."""
    import inspect

    from inference.placement.plan import Plan
    from monitoring.health.meters import HISTORY_SECONDS
    from monitoring.health.trace import TRACE_FIELDS
    from serving.generation.turn import CapacityError, InvalidAnswer, LocalModel
    from serving.resources.store import Resources
    from serving.transport.http import Busy
    from serving.transport.http import error as http_error
    from verification.acceptance.domain.models import (
        EXIT_CODES,
        STATIC_HARDWARE_FIELDS,
        UPSTREAM_TRACE_DEQUE_MAXLEN,
        AcceptanceOptions,
    )
    from verification.acceptance.domain.policy import RATE_REL_TOL, TTFT_PREFILL_TOL_MS
    from windows.machine.observe import HISTORY_SAMPLES, SAMPLE_SECONDS
    from windows.maintenance.operator import ACTIONS
    from windows.setup.selection import MIN_CUDA_DRIVER

    # Slice 1: serving_stack
    exp1 = CODE16K_SERVING_STACK.turns[0].expected_json
    assert exp1 is not None
    cap_code, cap_body = http_error("openai", CapacityError("too long"))
    assert exp1["capacity_error_http_status"] == cap_code
    assert exp1["capacity_error_openai_code"] == cap_body["error"]["code"]
    assert exp1["busy_http_status"] == http_error("openai", Busy("full"))[0]
    assert exp1["invalid_answer_http_status"] == http_error("openai", InvalidAnswer("bad"))[0]
    assert exp1["default_queue_size"] == inspect.signature(LocalModel.__init__).parameters["queue_size"].default
    assert exp1["default_store_max_bytes_mib"] == (
        inspect.signature(Resources.__init__).parameters["max_bytes"].default >> 20
    )

    # Slice 2: runtime_and_launch
    exp2 = CODE16K_RUNTIME_AND_LAUNCH.turns[0].expected_json
    assert exp2 is not None
    assert exp2["default_plan_context"] == Plan().context
    assert exp2["q4_k_pure_weights_group"] == Plan(quantization="q4-k-pure").weights

    # Slice 3: acceptance_engine
    exp3 = CODE16K_ACCEPTANCE_ENGINE.turns[0].expected_json
    assert exp3 is not None
    assert exp3["exit_code_pass"] == EXIT_CODES["pass"]
    assert exp3["exit_code_fail"] == EXIT_CODES["fail"]
    assert exp3["exit_code_incomplete"] == EXIT_CODES["incomplete"]
    assert exp3["upstream_trace_maxlen"] == UPSTREAM_TRACE_DEQUE_MAXLEN
    assert exp3["ttft_prefill_tol_ms"] == TTFT_PREFILL_TOL_MS
    assert exp3["rate_rel_tol"] == RATE_REL_TOL
    opts = AcceptanceOptions()
    assert exp3["default_min_output_tokens"] == opts.min_output_tokens
    assert exp3["default_min_repeats"] == opts.min_repeats
    assert exp3["default_min_warmup"] == opts.min_warmup
    assert exp3["static_hardware_field_count"] == len(STATIC_HARDWARE_FIELDS)

    # Slice 4: monitoring_and_windows_ops
    exp4 = CODE16K_MONITORING_AND_WINDOWS_OPS.turns[0].expected_json
    assert exp4 is not None
    assert exp4["trace_allowlist_fields"] == list(TRACE_FIELDS)
    assert exp4["meters_history_seconds"] == HISTORY_SECONDS
    assert exp4["sensors_sample_seconds"] == SAMPLE_SECONDS
    assert exp4["sensors_history_samples"] == HISTORY_SAMPLES
    assert exp4["operator_actions"] == list(ACTIONS)
    assert exp4["min_cuda_driver_major"] == MIN_CUDA_DRIVER


def test_chinese_logic_puzzles_have_provably_unique_ground_truth():
    # Puzzle 1: exhaustive check over all 5! * 5! = 14,400 schedules
    people = ["甲", "乙", "丙", "丁", "戊"]
    tasks = ["路由验证", "冷前缀", "长上下文", "工具约束", "持续压测"]
    solutions = []
    for p_perm in itertools.permutations(people):
        p_slot = {p: i + 1 for i, p in enumerate(p_perm)}
        if p_slot["丙"] != 3 or p_slot["丁"] - p_slot["乙"] != 3:
            continue
        if p_slot["戊"] != p_slot["乙"] + 1 or p_slot["甲"] == 1:
            continue
        for t_perm in itertools.permutations(tasks):
            t_slot = {t: i + 1 for i, t in enumerate(t_perm)}
            if t_slot["长上下文"] != p_slot["丙"] or t_slot["路由验证"] != p_slot["戊"]:
                continue
            if t_slot["工具约束"] != t_slot["冷前缀"] + 1:
                continue
            if t_slot["冷前缀"] == p_slot["甲"] or t_slot["持续压测"] in (2, 5):
                continue
            solutions.append(
                {str(i + 1): {"person": p_perm[i], "task": t_perm[i]} for i in range(5)}
            )
    assert len(solutions) == 1
    assert ZH_LOGIC_SCHEDULE.turns[0].expected_json["slots"] == solutions[0]

    # Puzzle 2: exhaustive check over all 2^5 = 32 truth assignments
    nodes = ["A", "B", "C", "D", "E"]
    fault_solutions = []
    for k in range(6):
        for comb in itertools.combinations(nodes, k):
            faulty = set(comb)
            stmts = {
                "A": ("B" in faulty) != ("C" in faulty),
                "B": ("A" in faulty) or ("D" in faulty),
                "C": ("E" in faulty) and ("A" not in faulty),
                "D": ("C" not in faulty) or ("B" not in faulty),
                "E": ("C" in faulty) and ("D" not in faulty),
            }
            if all(stmts[n] == (n not in faulty) for n in nodes):
                fault_solutions.append(sorted(faulty))
    assert fault_solutions == [["B", "E"]]
    assert ZH_LOGIC_FAULT_DIAGNOSIS.turns[0].expected_json["faulty"] == ["B", "E"]

    # Puzzle 3: exact engineering budget math
    exp3 = ZH_LOGIC_BUDGET_INVARIANT.turns[0].expected_json
    assert exp3 is not None
    kv = (65536 // 8192) * 80
    pool = 8192 - 512 - 1408 - kv
    assert exp3["kv_budget_mib"] == kv
    assert exp3["expert_pool_mib"] == pool
    assert exp3["max_hot_experts"] == pool // 45
    assert exp3["unallocated_vram_mib"] == pool % 45
    assert exp3["prefix_utilization_pct"] == (4158 + 5742) * 100.0 / (4200 + 5800)
    assert exp3["overall_saving_pct"] == (4158 + 5742) * 100.0 / (4000 + 5200 + 6800)
