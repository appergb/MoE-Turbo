#!/usr/bin/env python3
"""Repository lint: turns previously-prose rules into deterministic checks.

Run: python3 tools/lint_repo.py [--workspace PATH]
Exit code 0 = clean, 1 = violations printed one per line.
"""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "runtime", "__pycache__", "node_modules", "assets", "lowbit"}
TEXT_EXT = {".py", ".md", ".sh", ".ps1", ".yml", ".yaml", ".json", ".txt", ".conf", ".service", ".cfg"}
SECRET_PATTERNS = [
    re.compile(r"sk-qwen4-[A-Za-z0-9_-]{8,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)\b(password|passwd)\s*[:=]\s*['\"]?[^\s'\"<]{6,}"),
]
STALE_DOC_PATTERNS = [
    (re.compile(r"默认\s*effort\s*=\s*xhigh"), "stale default xhigh claim"),
    (re.compile(r"默认已全局设为\s*\*\*?`?xhigh"), "stale default xhigh claim"),
    (re.compile(r"默认即为\s*xhigh"), "stale default xhigh claim"),
    (re.compile(r"默认推理强度\*\*：`xhigh`"), "stale default xhigh claim"),
]


def iter_files(root: Path):
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.relative_to(root).parts):
            continue
        if path.suffix.lower() in TEXT_EXT or path.name in {".gitignore", "Makefile"}:
            yield path


def lint_secrets(root: Path, problems: list[str]):
    # The configured API-key file is an intentional host secret (gitignored);
    # lint only source/docs so a live deployment can still pass `make check`.
    secret_files = {Path("config/api_keys.txt"), Path("config/api_keys.txt".replace("/", "\\"))}
    for path in iter_files(root):
        rel = path.relative_to(root)
        if rel in secret_files or path.resolve() == Path(__file__).resolve():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for pattern in SECRET_PATTERNS:
            for match in pattern.finditer(text):
                line = text.count("\n", 0, match.start()) + 1
                problems.append(f"{path.relative_to(root)}:{line}: credential-like literal")


def lint_config(root: Path, problems: list[str]):
    config = root / "config.md"
    if not config.is_file():
        problems.append("config.md missing")
        return
    text = config.read_text(encoding="utf-8")
    blocks = re.findall(r"```json\s*(.*?)\s*```", text, re.S)
    if len(blocks) != 1:
        problems.append("config.md must contain exactly one JSON block")
        return
    try:
        cfg = json.loads(blocks[0])
    except json.JSONDecodeError as exc:
        problems.append(f"config.md invalid JSON: {exc}")
        return
    expected = {
        "server.warm": True,
        "model.context_default": 262144,
        "model.max_context": 1048576,
        "model.ple": "q8_0",
        "model.default_reasoning_effort": None,
        "native.dense_requant": "q6_k",
        "native.snap_dtype": "f32",
        "native.kv_format": "q8_0",
        "native.checkpoint_dtype": "q8_0",
        "native.kv_block_cache_threshold": 65536,
        "native.kv_block_cache_size": 4096,
        "native.kv_block_stage_above": 0,
    }
    for dotted, want in expected.items():
        node = cfg
        for key in dotted.split("."):
            node = node.get(key) if isinstance(node, dict) else None
        if node != want:
            problems.append(f"config.md {dotted}={node!r}, expected {want!r}")
    env = cfg.get("native", {}).get("environment_defaults", {})
    for key, want in (
        ("STRATA_POLY_HC_NATIVE", "1"),
        ("QWEN_KV_INDEX_BF16", "1"),
        ("STRATA_POLY_DF2_SCREEN_VOCAB", "0"),
        ("STRATA_POLY_DF2_TIER_EN", "65536"),
        ("STRATA_POLY_OMNI_TREE", "1"),
        ("STRATA_POLY_HYBRID_MEGA", "1"),
        ("STRATA_POLY_CPU_SPIN_US", "500"),
    ):
        if env.get(key) != want:
            problems.append(f"config.md environment_defaults.{key}={env.get(key)!r}, expected {want!r}")
    context = root / "config" / "context.txt"
    if context.is_file():
        values = [ln.split("#", 1)[0].strip() for ln in context.read_text(encoding="utf-8-sig").splitlines()]
        values = [v for v in values if v]
        if values != ["262144"]:
            problems.append(f"config/context.txt must pin 262144, got {values!r}")


def lint_powershell(root: Path, problems: list[str]):
    for path in sorted((root / "deploy").glob("*.ps1")):
        text = path.read_text(encoding="utf-8-sig")
        for bad in ("Set-Content -Encoding UTF8", "Add-Content -Encoding UTF8"):
            if bad in text:
                problems.append(f"{path.relative_to(root)}: BOM-producing write ({bad}); use UTF8Encoding($false)")
    keys = root / "deploy" / "Manage-ApiKeys.ps1"
    if keys.is_file() and "UTF8Encoding($false)" not in keys.read_text(encoding="utf-8-sig"):
        problems.append("deploy/Manage-ApiKeys.ps1 must write api_keys.txt without BOM")


def lint_python_imports(root: Path, problems: list[str]):
    import ast

    local_roots = {"qwen_local", "setup_tools", "tests", "tools", "serve", "local", "benchmarks"}
    for path in sorted(root.rglob("*.py")):
        if any(part in SKIP_DIRS for part in path.relative_to(root).parts):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError as exc:
            problems.append(f"{path.relative_to(root)}: syntax error: {exc}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                top = name.split(".")[0]
                if top not in local_roots:
                    continue
                target = root.joinpath(*name.split("."))
                if not (target.with_suffix(".py").is_file() or (target / "__init__.py").is_file()):
                    problems.append(f"{path.relative_to(root)}:{node.lineno}: unresolved local import {name}")


def lint_docs(root: Path, workspace: Path | None, problems: list[str]):
    docs = [p for p in iter_files(root) if p.suffix.lower() == ".md"]
    for path in docs:
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pattern, message in STALE_DOC_PATTERNS:
            if pattern.search(text):
                problems.append(f"{path.relative_to(root)}: {message}")
    push = root / "deploy" / "push_to_windows.sh"
    if push.is_file():
        text = push.read_text(encoding="utf-8")
        if "COPYFILE_DISABLE=1" not in text:
            problems.append("deploy/push_to_windows.sh must set COPYFILE_DISABLE=1")
        if not re.search(r"python\\+python\.exe", text):
            problems.append("deploy/push_to_windows.sh must prefer install dirs containing python\\python.exe")
    install = root / "deploy" / "Install-WindowsProduction.ps1"
    if install.is_file():
        text = install.read_text(encoding="utf-8-sig")
        for token in ('$ServiceName = "Qwen4ResponsesAPI"', "powercfg /change standby-timeout-ac 0", "powercfg /change hibernate-timeout-ac 0"):
            if token not in text:
                problems.append(f"deploy/Install-WindowsProduction.ps1 missing invariant: {token}")
    for path in sorted((root / "tests").glob("test_*.py")):
        if re.search(r"(?m)^\s*(?:from|import)\s+evals\b", path.read_text(encoding="utf-8")):
            problems.append(f"{path.relative_to(root)}: tests must not depend on external evals package")
    agents = (workspace / "AGENTS.md") if workspace else None
    if agents and agents.is_file():
        raw = agents.read_bytes()
        if len(raw) > 4096:
            problems.append(f"AGENTS.md is {len(raw)} bytes (budget 4096); move enforceable rules into tests/lints")
        ignore = workspace / ".gitignore"
        if ignore.is_file():
            ignored = ignore.read_text(encoding="utf-8")
            for secret_file in ("Windows.md", "Linux.md"):
                if (workspace / secret_file).exists() and secret_file not in ignored:
                    problems.append(f"workspace .gitignore must ignore {secret_file}")


def run(root: Path, workspace: Path | None = None) -> list[str]:
    problems: list[str] = []
    lint_secrets(root, problems)
    lint_config(root, problems)
    lint_powershell(root, problems)
    lint_python_imports(root, problems)
    lint_docs(root, workspace, problems)
    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default=str(ROOT.parent))
    args = parser.parse_args(argv)
    problems = run(ROOT, Path(args.workspace) if args.workspace else None)
    for problem in problems:
        print(problem)
    print(f"lint_repo: {len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
