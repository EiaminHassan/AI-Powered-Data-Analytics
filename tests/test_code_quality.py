"""Phase 9 code-quality gate: docstrings and type hints across src/ and scripts/ (ast only, nothing imported).

Rules: every module has a docstring; every public class has a docstring; every public function or method (top
level or in a class, name not starting with "_") has a docstring, a return annotation and an annotation on every
argument except self/cls. Exceptions go in ALLOW_LIST with a written reason.
"""

from __future__ import annotations

import ast
from pathlib import Path

from src.config import PROJECT_ROOT

TREES = ("src", "scripts")
# "path:qualified_name" -> reason. Keep this empty unless a finding cannot reasonably be fixed.
ALLOW_LIST: dict[str, str] = {}
MAX_LINES = 350  # hard limit for this gate; CLAUDE.md asks to split above about 300


def python_files() -> list[Path]:
    """Every .py file under src/ and scripts/."""
    return [p for tree in TREES for p in sorted((PROJECT_ROOT / tree).rglob("*.py"))]


def _function_findings(node: ast.FunctionDef | ast.AsyncFunctionDef, owner: str) -> list[str]:
    """Docstring / annotation problems of one public function or method."""
    name = f"{owner}{node.name}"
    found = []
    if ast.get_docstring(node) is None:
        found.append(f"{name}: missing docstring")
    if node.returns is None:
        found.append(f"{name}: missing return type hint")
    args = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
    args += [a for a in (node.args.vararg, node.args.kwarg) if a is not None]
    for arg in args:
        if arg.annotation is None and arg.arg not in ("self", "cls"):
            found.append(f"{name}: argument '{arg.arg}' has no type hint")
    return found


def module_findings(path: Path) -> list[str]:
    """All docstring/type-hint findings of one module, as "relative/path.py: <qualname>: <problem>".

    Args:
        path: A Python source file.

    Returns:
        The findings not covered by ALLOW_LIST.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    rel = path.relative_to(PROJECT_ROOT).as_posix()
    found = [] if ast.get_docstring(tree) else ["<module>: missing module docstring"]
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
            found += _function_findings(node, "")
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            if ast.get_docstring(node) is None:
                found.append(f"{node.name}: missing class docstring")
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and not item.name.startswith("_"):
                    found += _function_findings(item, f"{node.name}.")
    return [f"{rel}: {f}" for f in found if f"{rel}:{f.split(':')[0]}" not in ALLOW_LIST]


def test_docstrings_and_type_hints() -> None:
    """No module, public class or public function in src/ or scripts/ lacks a docstring or type hints."""
    findings = [f for path in python_files() for f in module_findings(path)]
    assert findings == [], "\n".join(findings)


def test_allow_list_entries_have_reasons() -> None:
    """Every allow-list entry carries a written reason."""
    assert all(reason.strip() for reason in ALLOW_LIST.values())


def test_no_module_above_hard_line_limit() -> None:
    """No source file in src/ or scripts/ is longer than MAX_LINES lines."""
    long = {p.relative_to(PROJECT_ROOT).as_posix(): n for p in python_files()
            if (n := len(p.read_text(encoding="utf-8").splitlines())) > MAX_LINES}
    assert long == {}
