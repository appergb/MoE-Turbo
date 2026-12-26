"""Pure static Python AST verification (NEVER executes or compiles-to-run model code).

Only uses `ast.parse` and structural tree inspection. No `exec`, `eval`, `import`,
or subprocess execution of model-generated code ever occurs here.
"""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass
from typing import Any

from .models import StaticCodeCheck

_PYTHON_FENCE_RE = re.compile(
    r"```(?:python|py)\s*\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)

FORBIDDEN_CALL_NAMES = frozenset({"eval", "exec", "compile", "__import__"})
FORBIDDEN_MODULE_PREFIXES = frozenset({"subprocess", "ctypes", "shutil", "socket", "urllib", "http"})
FORBIDDEN_ATTR_CALLS = frozenset({"system", "popen", "spawn", "fork", "unlink", "rmtree"})


@dataclass(frozen=True)
class StaticVerifyOutcome:
    passed: bool
    code_sha256: str | None
    failures: tuple[str, ...]
    details: dict[str, Any]


def extract_python_block(text: str) -> str | None:
    """Extract the largest fenced ```python block from model output."""
    matches = [m.group(1).strip() for m in _PYTHON_FENCE_RE.finditer(text)]
    nonempty = [m for m in matches if m]
    if not nonempty:
        return None
    # Pick the longest Python block when prose includes a tiny snippet before the full module.
    return max(nonempty, key=len)


def _name_of(node: ast.AST | None) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _name_of(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    if isinstance(node, ast.Call):
        return _name_of(node.func)
    return ""


def _arg_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[str, ...]:
    args = fn.args
    names = [a.arg for a in args.posonlyargs]
    names.extend(a.arg for a in args.args)
    names.extend(a.arg for a in args.kwonlyargs)
    return tuple(names)


def _has_decorator(fn: ast.FunctionDef | ast.AsyncFunctionDef, decorator_name: str) -> bool:
    for dec in fn.decorator_list:
        name = _name_of(dec)
        if name == decorator_name or name.endswith("." + decorator_name):
            return True
    return False


def _raised_exceptions(node: ast.AST) -> set[str]:
    found: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Raise) and sub.exc is not None:
            name = _name_of(sub.exc)
            if name:
                found.add(name)
                found.add(name.rsplit(".", 1)[-1])
    return found


def _called_names(node: ast.AST) -> set[str]:
    found: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            full = _name_of(sub.func)
            if full:
                found.add(full)
                found.add(full.rsplit(".", 1)[-1])
    return found


def _has_bool_isinstance_guard(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and _name_of(sub.func) == "isinstance" and len(sub.args) >= 2:
            target = sub.args[1]
            if isinstance(target, ast.Name) and target.id == "bool":
                return True
            if isinstance(target, ast.Tuple) and any(
                isinstance(el, ast.Name) and el.id == "bool" for el in target.elts
            ):
                return True
        if isinstance(sub, ast.Compare):
            comparators = [sub.left, *sub.comparators]
            has_type_call = any(
                isinstance(c, ast.Call) and _name_of(c.func) == "type" for c in comparators
            )
            has_bool = any(isinstance(c, ast.Name) and c.id == "bool" for c in comparators)
            if has_type_call and has_bool:
                return True
    return False


def _dict_literal_keys(node: ast.AST) -> set[str]:
    keys: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Dict):
            for k in sub.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    keys.add(k.value)
    return keys


def _find_forbidden_constructs(tree: ast.AST) -> list[str]:
    bad: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top in FORBIDDEN_MODULE_PREFIXES:
                    bad.append(f"forbidden_import:{alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".", 1)[0]
            if top in FORBIDDEN_MODULE_PREFIXES:
                bad.append(f"forbidden_import:{node.module}")
        elif isinstance(node, ast.Call):
            full = _name_of(node.func)
            if full in FORBIDDEN_CALL_NAMES or (
                full.startswith("builtins.") and full.split(".", 1)[1] in FORBIDDEN_CALL_NAMES
            ):
                bad.append(f"forbidden_call:{full}")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_ATTR_CALLS:
                bad.append(f"forbidden_attr_call:{full}")
    return sorted(set(bad))


def _all_referenced_names(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.asname or alias.name.split(".")[-1])
                names.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                names.add(alias.asname or alias.name)
                names.add(alias.name)
    return names


def verify_python_static(
    text: str,
    spec: StaticCodeCheck,
    *,
    previous_code_sha256: str | None = None,
) -> StaticVerifyOutcome:
    """Parse and statically verify Python source code without executing it."""
    code = extract_python_block(text)
    if code is None:
        return StaticVerifyOutcome(
            passed=False,
            code_sha256=None,
            failures=("missing_python_code_block",),
            details={"extracted": False},
        )
    digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return StaticVerifyOutcome(
            passed=False,
            code_sha256=digest,
            failures=(f"syntax_error:line={exc.lineno}:{exc.msg}",),
            details={"extracted": True, "syntax_ok": False},
        )

    failures: list[str] = []
    if (
        spec.require_changed_from_prev_turn
        and previous_code_sha256 is not None
        and digest == previous_code_sha256
    ):
        failures.append("code_unchanged_from_previous_turn")

    forbidden = _find_forbidden_constructs(tree)
    failures.extend(forbidden)

    classes: dict[str, ast.ClassDef] = {}
    top_functions: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    all_callables: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}

    for stmt in tree.body:
        if isinstance(stmt, ast.ClassDef):
            classes[stmt.name] = stmt
            for member in stmt.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    all_callables[f"{stmt.name}.{member.name}"] = member
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            top_functions[stmt.name] = stmt
            all_callables[stmt.name] = stmt

    for cls_name in spec.required_classes:
        if cls_name not in classes:
            failures.append(f"missing_class:{cls_name}")

    for fn_name in spec.required_functions:
        if fn_name not in top_functions:
            failures.append(f"missing_function:{fn_name}")

    for cls_name, expected_base in spec.required_bases.items():
        cls = classes.get(cls_name)
        if cls is None:
            failures.append(f"missing_class_for_base:{cls_name}")
            continue
        bases = {_name_of(b).rsplit(".", 1)[-1] for b in cls.bases}
        if expected_base not in bases:
            failures.append(f"wrong_base:{cls_name}:expected={expected_base}:got={sorted(bases)}")

    for cls_name, methods in spec.required_methods.items():
        cls = classes.get(cls_name)
        if cls is None:
            continue
        present = {
            m.name for m in cls.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for mname in methods:
            if mname not in present:
                failures.append(f"missing_method:{cls_name}.{mname}")

    for cls_name, props in spec.required_properties.items():
        cls = classes.get(cls_name)
        if cls is None:
            continue
        for pname in props:
            member = all_callables.get(f"{cls_name}.{pname}")
            if member is None:
                failures.append(f"missing_property:{cls_name}.{pname}")
            elif not _has_decorator(member, "property"):
                failures.append(f"not_a_property:{cls_name}.{pname}")

    for target, expected_params in spec.required_params.items():
        fn = all_callables.get(target)
        if fn is None:
            failures.append(f"missing_callable_for_params:{target}")
            continue
        actual_params = _arg_names(fn)
        for p in expected_params:
            if p not in actual_params:
                failures.append(f"missing_param:{target}:{p}:got={list(actual_params)}")

    for target, exc_names in spec.required_raises_in.items():
        node: ast.AST | None = all_callables.get(target) or classes.get(target)
        if node is None:
            failures.append(f"missing_target_for_raise:{target}")
            continue
        raised = _raised_exceptions(node)
        for exc_name in exc_names:
            if exc_name not in raised:
                failures.append(f"missing_raise:{target}:{exc_name}")

    for target, calls in spec.required_calls_in.items():
        node = all_callables.get(target) or classes.get(target)
        if node is None:
            failures.append(f"missing_target_for_call:{target}")
            continue
        present_calls = _called_names(node)
        for call_name in calls:
            if call_name not in present_calls:
                failures.append(f"missing_call:{target}:{call_name}")

    for target in spec.required_with_in:
        fn = all_callables.get(target)
        if fn is None:
            failures.append(f"missing_target_for_with:{target}")
            continue
        has_with = any(isinstance(sub, (ast.With, ast.AsyncWith)) for sub in ast.walk(fn))
        if not has_with:
            failures.append(f"missing_context_lock_with:{target}")

    for target in spec.required_generators:
        fn = all_callables.get(target)
        if fn is None:
            failures.append(f"missing_generator:{target}")
            continue
        has_yield = any(isinstance(sub, (ast.Yield, ast.YieldFrom)) for sub in ast.walk(fn))
        if not has_yield:
            failures.append(f"not_a_generator:{target}")

    for target, req_keys in spec.required_dict_keys_in.items():
        fn = all_callables.get(target)
        if fn is None:
            failures.append(f"missing_target_for_keys:{target}")
            continue
        present_keys = _dict_literal_keys(fn)
        for k in req_keys:
            if k not in present_keys:
                failures.append(f"missing_dict_key:{target}:{k}")

    referenced = _all_referenced_names(tree)
    for name in spec.required_names_referenced:
        if name not in referenced:
            failures.append(f"missing_reference:{name}")

    for target in spec.require_bool_guard_in:
        node = all_callables.get(target) or classes.get(target) or tree
        if not _has_bool_isinstance_guard(node):
            failures.append(f"missing_bool_guard:{target}")

    return StaticVerifyOutcome(
        passed=not failures,
        code_sha256=digest,
        failures=tuple(failures),
        details={
            "extracted": True,
            "syntax_ok": True,
            "code_sha256": digest,
            "classes": sorted(classes),
            "functions": sorted(top_functions),
            "line_count": len(code.splitlines()),
        },
    )
