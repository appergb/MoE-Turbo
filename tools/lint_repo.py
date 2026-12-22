#!/usr/bin/env python3
"""Repository lint: turns previously-prose rules into deterministic checks.

Run: python3 tools/lint_repo.py [--workspace PATH]
Exit code 0 = clean, 1 = violations printed one per line.
"""

import argparse
import datetime
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "runtime", "__pycache__", "node_modules", "assets", "lowbit"}
ASSET_SKIP_DIRS = {".git", ".venv", "runtime", "__pycache__", "node_modules", "lowbit"}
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
    (re.compile(r"(?i)(?:deploy/)?push_to_windows\.sh"), "reference to removed deployment script"),
    (re.compile(r"(?i)\bQwen4\.cmd\b"), "reference to removed portable launcher"),
    (re.compile(r"(?i)\bUPDATE_AGENT\.md\b"), "reference to removed update agent"),
    (re.compile(r"(?i)setup_tools(?:[./])deploy(?:\.py)?"), "reference to removed portable deployment tool"),
]
FORBIDDEN_SUFFIXES = {
    ".gguf",
    ".safetensors",
    ".exe",
    ".dll",
    ".so",
    ".dylib",
    ".bin",
    ".prof",
    ".zip",
    ".7z",
    ".tar",
    ".tgz",
    ".gz",
    ".xz",
    ".pem",
    ".key",
    ".p12",
    ".pfx",
}
MAX_REPO_FILE_BYTES = 5 * 1024 * 1024
COMMUNITY_REQUIRED_TOP = (
    "schema_version",
    "id",
    "display_name",
    "builder",
    "platform",
    "architecture",
    "gpu_architecture",
    "submitted_at",
    "source",
    "toolchain",
    "artifacts",
    "verification",
    "license",
)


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
    scripts = sorted((root / "deploy").glob("*.ps1"))
    windows = root / "deploy" / "windows"
    if windows.is_dir():
        scripts.extend(sorted(windows.glob("*.ps1")))
        for name in ("prepare-source.ps1", "build-engine.ps1"):
            if not (windows / name).is_file():
                problems.append(f"deploy/windows/{name} missing")
    for path in scripts:
        text = path.read_text(encoding="utf-8-sig")
        rel = path.relative_to(root)
        for bad in ("Set-Content -Encoding UTF8", "Add-Content -Encoding UTF8"):
            if bad in text:
                problems.append(f"{rel}: BOM-producing write ({bad}); use UTF8Encoding($false)")
    keys = root / "deploy" / "Manage-ApiKeys.ps1"
    if keys.is_file() and "UTF8Encoding($false)" not in keys.read_text(encoding="utf-8-sig"):
        problems.append("deploy/Manage-ApiKeys.ps1 must write api_keys.txt without BOM")
    prepare = windows / "prepare-source.ps1"
    if prepare.is_file():
        text = prepare.read_text(encoding="utf-8-sig")
        for token in ("build-info.json", "patch_sha256", "upstream_repo", "patched_tree", "git apply"):
            if token not in text:
                problems.append(f"deploy/windows/prepare-source.ps1 missing invariant: {token}")
    build = windows / "build-engine.ps1"
    if build.is_file():
        text = build.read_text(encoding="utf-8-sig")
        for token in (
            "strata-poly",
            "strata-vision",
            "CMAKE_CUDA_ARCHITECTURES",
            "qwen4-sm",
            "build-info-windows.json",
            "installed_sha256",
            "UTF8Encoding($false)",
        ):
            if token not in text:
                problems.append(f"deploy/windows/build-engine.ps1 missing invariant: {token}")
    linux_build = root / "deploy" / "linux" / "build-engine.sh"
    if linux_build.is_file():
        text = linux_build.read_text(encoding="utf-8")
        for token in (
            "strata-poly",
            "strata-vision",
            "CMAKE_CUDA_ARCHITECTURES",
            "qwen4-sm",
            "build-info.json",
            "build-info-linux.json",
            "SCRIPT_REPO",
            "installed_sha256",
            "vision_sha256",
            "upstream_repo",
            "patch_path",
            "patch_sha256",
            "patched_tree",
        ):
            if token not in text:
                problems.append(f"deploy/linux/build-engine.sh missing invariant: {token}")
        if "5d1dc8a09b4fb8dacd18886c2c6e1a72d9dd0c30" in text:
            problems.append("deploy/linux/build-engine.sh must read source metadata instead of hardcoding upstream commit")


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


def _is_https_url(value) -> bool:
    if not isinstance(value, str) or not value.startswith("https://"):
        return False
    parsed = urlparse(value)
    return parsed.scheme == "https" and bool(parsed.netloc)


def _is_hex(value, length: int) -> bool:
    return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{length}}}", value) is not None


def _nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def community_manifest_problems(payload, *, filename: str | None = None, template: bool = False) -> list[str]:
    """Validate a community build manifest against the documented submission schema."""
    where = f"community-builds/{filename}" if filename else "community-builds template"
    problems: list[str] = []
    if not isinstance(payload, dict):
        return [f"{where}: manifest must be a JSON object"]
    for key in COMMUNITY_REQUIRED_TOP:
        if key not in payload:
            problems.append(f"{where}: missing field {key}")
    if problems:
        return problems
    if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
        problems.append(f"{where}: schema_version must be 1")
    ident = payload["id"]
    if not isinstance(ident, str) or re.fullmatch(r"[a-z0-9][a-z0-9._-]{2,63}", ident) is None:
        problems.append(f"{where}: id must use lowercase letters, digits, '.', '_' or '-'")
    elif not template and filename and Path(filename).stem != ident:
        problems.append(f"{where}: filename must match id '{ident}'")
    if not _nonempty_str(payload["display_name"]):
        problems.append(f"{where}: display_name must be a non-empty string")
    if not _nonempty_str(payload["builder"]):
        problems.append(f"{where}: builder must be a non-empty string")
    if payload["platform"] not in ("linux", "windows"):
        problems.append(f"{where}: platform must be 'linux' or 'windows'")
    if not _nonempty_str(payload["architecture"]):
        problems.append(f"{where}: architecture must be a non-empty string")
    gpu = payload["gpu_architecture"]
    if not isinstance(gpu, str) or re.fullmatch(r"sm_?\d{2,3}[a-z]?", gpu) is None:
        problems.append(f"{where}: gpu_architecture must look like 'sm_89'")
    submitted = payload["submitted_at"]
    try:
        if not isinstance(submitted, str) or re.fullmatch(r"\d{4}-\d{2}-\d{2}", submitted) is None:
            raise ValueError
        datetime.date.fromisoformat(submitted)
    except ValueError:
        problems.append(f"{where}: submitted_at must be an ISO date (YYYY-MM-DD)")
    source = payload["source"]
    if not isinstance(source, dict):
        problems.append(f"{where}: source must be an object")
        source = {}
    for key in ("repository", "upstream_repository"):
        if not _is_https_url(source.get(key)):
            problems.append(f"{where}: source.{key} must be a public https URL")
    for key in ("commit", "upstream_commit"):
        if not _is_hex(source.get(key), 40):
            problems.append(f"{where}: source.{key} must be a 40-character hex commit")
    if not _is_hex(source.get("patch_sha256"), 64):
        problems.append(f"{where}: source.patch_sha256 must be a 64-character hex SHA-256")
    if not isinstance(source.get("local_modifications"), str):
        problems.append(f"{where}: source.local_modifications must be a string")
    toolchain = payload["toolchain"]
    if not isinstance(toolchain, dict):
        problems.append(f"{where}: toolchain must be an object")
        toolchain = {}
    for key in ("os", "gpu", "driver", "cuda", "compiler", "cmake", "generator"):
        if not _nonempty_str(toolchain.get(key)):
            problems.append(f"{where}: toolchain.{key} must be a non-empty string")
    flags = toolchain.get("build_flags")
    if not isinstance(flags, list) or not flags or not all(_nonempty_str(item) for item in flags):
        problems.append(f"{where}: toolchain.build_flags must be a non-empty list of strings")
    artifacts = payload["artifacts"]
    if not isinstance(artifacts, dict):
        problems.append(f"{where}: artifacts must be an object")
        artifacts = {}
    for kind in ("engine", "vision_encoder"):
        artifact = artifacts.get(kind)
        if not isinstance(artifact, dict):
            problems.append(f"{where}: artifacts.{kind} must be an object")
            continue
        if not _nonempty_str(artifact.get("filename")):
            problems.append(f"{where}: artifacts.{kind}.filename must be a non-empty string")
        size = artifact.get("size_bytes")
        if type(size) is not int or size <= 0:
            problems.append(f"{where}: artifacts.{kind}.size_bytes must be a positive integer")
        digest = artifact.get("sha256")
        if not _is_hex(digest, 64):
            problems.append(f"{where}: artifacts.{kind}.sha256 must be a 64-character hex SHA-256")
        url = artifact.get("url")
        if not _is_https_url(url):
            problems.append(f"{where}: artifacts.{kind}.url must be a public https URL")
        elif not template and urlparse(url).hostname and urlparse(url).hostname.endswith(".invalid"):
            problems.append(f"{where}: artifacts.{kind}.url still uses a placeholder host")
    verification = payload["verification"]
    if not isinstance(verification, dict):
        problems.append(f"{where}: verification must be an object")
        verification = {}
    for key in ("local_check_full", "verify_production"):
        if not isinstance(verification.get(key), bool):
            problems.append(f"{where}: verification.{key} must be true or false")
    if not isinstance(verification.get("notes"), str):
        problems.append(f"{where}: verification.notes must be a string")
    if not _nonempty_str(payload["license"]):
        problems.append(f"{where}: license must be a non-empty string")
    return problems


def lint_community_builds(root: Path, problems: list[str]):
    community = root / "community-builds"
    if not community.is_dir():
        problems.append("community-builds directory missing")
        return
    for name in ("README.md", "TEMPLATE.json"):
        if not (community / name).is_file():
            problems.append(f"community-builds/{name} missing")
    readme = community / "README.md"
    if readme.is_file():
        text = readme.read_text(encoding="utf-8", errors="ignore")
        for token in ("TEMPLATE.json", "lint_repo.py", "SHA-256", "HTTPS"):
            if token not in text:
                problems.append(f"community-builds/README.md missing invariant: {token}")
    for path in sorted(community.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f"community-builds/{path.name}: invalid JSON: {exc}")
            continue
        template = path.name == "TEMPLATE.json"
        problems.extend(community_manifest_problems(payload, filename=path.name, template=template))


def lint_forbidden_assets(root: Path, problems: list[str]):
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in ASSET_SKIP_DIRS for part in rel.parts):
            continue
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            problems.append(f"{rel}: forbidden binary, weight or credential file")
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size > MAX_REPO_FILE_BYTES:
            problems.append(f"{rel}: file is {size} bytes (limit {MAX_REPO_FILE_BYTES}); host large artifacts externally")


def lint_docs(root: Path, workspace: Path | None, problems: list[str]):
    docs = [p for p in iter_files(root) if p.suffix.lower() == ".md"]
    for path in docs:
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pattern, message in STALE_DOC_PATTERNS:
            if pattern.search(text):
                problems.append(f"{path.relative_to(root)}: {message}")
    for name in ("README.md", "README_EN.md", "DEPLOYMENT.md"):
        path = root / name
        if not path.is_file():
            problems.append(f"{name} missing")
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for token in (
            "fetch_lowbit.py",
            "prepare-source.sh",
            "build-engine.sh",
            "prepare-source.ps1",
            "build-engine.ps1",
            "community-builds",
            "SHA-256",
            "check --full",
            "local.py ask",
            "client_example.py",
        ):
            if token not in text:
                problems.append(f"{name} missing required workflow reference: {token}")
    tunnel = root / "deploy" / "cloudflared-config.yml"
    if tunnel.is_file():
        text = tunnel.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"C:\\Users\\(?!<)", text):
            problems.append("deploy/cloudflared-config.yml contains a personal Windows user path; use <YOUR_USER>")
        if "<YOUR_USER>" not in text:
            problems.append("deploy/cloudflared-config.yml must use the <YOUR_USER> placeholder")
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
    lint_community_builds(root, problems)
    lint_forbidden_assets(root, problems)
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
