"""Validate and run LLM-generated pandas code in a restricted, in-process sandbox.

Defence layers:
1. AST check (validate_code): the code is parsed and every node is inspected. Imports,
   global/nonlocal, while loops, async code, class definitions, dunder names/attributes/strings,
   dangerous builtins (open, eval, exec, getattr, type, ...), module names (os, sys, socket, ...)
   and file I/O or string-evaluation attributes (read_*, to_csv, query, eval, format, np.save, ...)
   are all rejected, with every violation listed. Code over 4,000 characters is rejected.
2. No builtins: exec runs with an explicit SAFE_BUILTINS allowlist (no __import__, open, etc.).
3. Data-only namespace: only a copy of the DataFrame (`df`), `pd` and `np` are visible, so the
   caller's DataFrame cannot be modified.
4. Timeout: the code runs in a daemon thread that is joined with a timeout.

Honest limits: in-process Python cannot be fully sandboxed. A denylist can miss an escape
route through pandas/numpy internals that a determined attacker finds; the timeout only stops
waiting (Python cannot kill a thread, so runaway code keeps using CPU until it finishes or the
process exits); and memory use is not capped. The layers make accidental or casual misuse by
the LLM fail safely; they are not a security boundary for hostile multi-tenant use.
"""

from __future__ import annotations

import ast
import threading
from typing import Any

import numpy as np
import pandas as pd

MAX_CODE_CHARS = 4_000
DEFAULT_TIMEOUT_S = 10.0

FORBIDDEN_NODES: dict[type, str] = {
    ast.Import: "import statement",
    ast.ImportFrom: "import statement",
    ast.Global: "global statement",
    ast.Nonlocal: "nonlocal statement",
    ast.While: "while loop",
    ast.AsyncFunctionDef: "async function",
    ast.Await: "await expression",
    ast.ClassDef: "class definition",
}
FORBIDDEN_CALL_NAMES: frozenset[str] = frozenset({
    "open", "exec", "eval", "compile", "getattr", "setattr", "delattr", "globals", "locals", "vars",
    "input", "breakpoint", "help", "dir", "type", "super", "memoryview", "__import__", "exit", "quit",
})
FORBIDDEN_MODULE_NAMES: frozenset[str] = frozenset({
    "os", "sys", "subprocess", "socket", "requests", "urllib", "pathlib", "shutil", "importlib",
    "builtins", "io", "ctypes", "pickle", "http",
})
FORBIDDEN_ATTRIBUTES: frozenset[str] = frozenset({
    "to_csv", "to_pickle", "to_parquet", "to_excel", "to_json", "to_html", "to_sql", "to_feather",
    "to_hdf", "to_clipboard", "to_markdown", "to_latex", "to_stata", "to_xml",
    "query", "eval", "format", "format_map",
    "load", "save", "savez", "savetxt", "loadtxt", "genfromtxt", "fromfile", "tofile", "memmap",
    "lib", "ctypeslib",
})


class UnsafeCodeError(Exception):
    """The code failed the AST safety check; the message lists every violation."""


class SandboxExecutionError(Exception):
    """The code raised an exception or did not produce `result`."""


class SandboxTimeoutError(Exception):
    """The code did not finish within the time limit."""


def _noop_print(*args: Any, **kwargs: Any) -> None:
    """Replacement for print inside the sandbox: discards output.

    Args:
        *args: Ignored.
        **kwargs: Ignored.
    """


SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict, "enumerate": enumerate,
    "float": float, "int": int, "len": len, "list": list, "max": max, "min": min, "range": range,
    "round": round, "set": set, "sorted": sorted, "str": str, "sum": sum, "tuple": tuple, "zip": zip,
    "isinstance": isinstance, "print": _noop_print,
}


def _name_violations(name: str, lineno: int, kind: str) -> list[str]:
    """Check one identifier (a Name id or an Attribute attr) against the deny lists.

    Args:
        name: The identifier.
        lineno: Source line for the message.
        kind: "name" or "attribute".

    Returns:
        Violation messages (empty when the identifier is allowed).
    """
    found = []
    if "__" in name:
        found.append(f"line {lineno}: dunder {kind} '{name}'")
    if name in FORBIDDEN_CALL_NAMES and kind == "name":
        found.append(f"line {lineno}: forbidden builtin '{name}'")
    if name in FORBIDDEN_MODULE_NAMES:
        found.append(f"line {lineno}: forbidden module {kind} '{name}'")
    if kind == "attribute" and (name.startswith("read_") or name in FORBIDDEN_ATTRIBUTES):
        found.append(f"line {lineno}: forbidden attribute '.{name}'")
    return found


def _node_violations(node: ast.AST) -> list[str]:
    """Check a single AST node.

    Args:
        node: Any AST node.

    Returns:
        Violation messages for this node only.
    """
    lineno = getattr(node, "lineno", 0)
    for node_type, label in FORBIDDEN_NODES.items():
        if isinstance(node, node_type):
            return [f"line {lineno}: {label}"]
    if isinstance(node, ast.Name):
        return _name_violations(node.id, lineno, "name")
    if isinstance(node, ast.Attribute):
        return _name_violations(node.attr, lineno, "attribute")
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and "__" in node.value:
        return [f"line {lineno}: string containing '__'"]
    if isinstance(node, ast.arg) and "__" in node.arg:
        return [f"line {lineno}: dunder argument '{node.arg}'"]
    return []


def validate_code(code: str) -> None:
    """Statically check generated code and reject anything unsafe.

    Args:
        code: Python source produced by the LLM.

    Raises:
        UnsafeCodeError: Listing every violation found (or the syntax error).
    """
    if len(code) > MAX_CODE_CHARS:
        raise UnsafeCodeError(f"Unsafe code rejected: code is {len(code):,} characters (limit {MAX_CODE_CHARS:,}).")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise UnsafeCodeError(f"Unsafe code rejected: SyntaxError: {exc.msg} (line {exc.lineno}).") from exc
    violations: list[str] = []
    for node in ast.walk(tree):
        for message in _node_violations(node):
            if message not in violations:
                violations.append(message)
    if violations:
        raise UnsafeCodeError("Unsafe code rejected: " + "; ".join(violations))


def _flatten_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Join MultiIndex column labels with "_" (e.g. ("Revenue", "sum") -> "Revenue_sum").

    Args:
        frame: Any DataFrame.

    Returns:
        The same frame with flat string column labels where needed.
    """
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = ["_".join(str(part) for part in col if str(part)) for col in frame.columns]
    return frame


def _reset_index(frame: pd.DataFrame) -> pd.DataFrame:
    """Turn a meaningful index into columns; drop a plain unnamed row-number index.

    Args:
        frame: Any DataFrame.

    Returns:
        A DataFrame with a default RangeIndex.
    """
    index = frame.index
    if isinstance(index, pd.RangeIndex) and index.start == 0 and index.step == 1 and index.name is None:
        return frame
    unnamed = all(name is None for name in index.names)
    if unnamed and pd.api.types.is_integer_dtype(index.dtype):
        return frame.reset_index(drop=True)
    names = [name if name is not None else f"level_{i}" for i, name in enumerate(index.names)]
    clashes = [name for name in names if name in frame.columns]
    if clashes:
        frame = frame.rename(columns={name: f"{name}_value" for name in clashes})
    return frame.reset_index()


def normalise_result(value: Any) -> pd.DataFrame:
    """Convert whatever the code stored in `result` into a tidy DataFrame.

    Args:
        value: A DataFrame, Series, Index, list/dict or scalar.

    Returns:
        A DataFrame: scalars become a 1x1 frame with column "value"; Series and indexed frames
        are reset so group labels become columns.

    Raises:
        SandboxExecutionError: When the value cannot be turned into a table.
    """
    if isinstance(value, pd.Index):
        value = value.to_series(index=None)
    if isinstance(value, pd.Series):
        name = value.name if value.name is not None else "value"
        value = value.to_frame(name=name)
    elif isinstance(value, (list, tuple, dict)):
        try:
            value = pd.DataFrame(value) if not isinstance(value, dict) else pd.Series(value).to_frame("value")
        except (ValueError, TypeError) as exc:
            raise SandboxExecutionError(f"{type(exc).__name__}: result could not be shown as a table") from exc
    elif not isinstance(value, pd.DataFrame):
        value = pd.DataFrame({"value": [value]})
    return _reset_index(_flatten_columns(value.copy()))


def _run(code: str, namespace: dict[str, Any], outcome: dict[str, Any]) -> None:
    """Thread target: exec the code and record either the namespace or the exception.

    Args:
        code: Validated source code.
        namespace: The restricted globals.
        outcome: Shared dict that receives "error" when exec raises.
    """
    try:
        exec(compile(code, "<llm-code>", "exec"), namespace)  # noqa: S102 - validated, restricted namespace
    except BaseException as exc:  # noqa: BLE001 - report any failure to the caller
        outcome["error"] = exc


def execute_code(code: str, df: pd.DataFrame, timeout_s: float = DEFAULT_TIMEOUT_S) -> pd.DataFrame:
    """Validate and run generated code against a copy of the DataFrame.

    Args:
        code: Python source that assigns its answer to `result`.
        df: The (filtered) dataset; it is copied, never modified.
        timeout_s: Seconds to wait before giving up. The worker thread cannot be killed and is
            left running as a daemon thread.

    Returns:
        The normalised result as a DataFrame.

    Raises:
        UnsafeCodeError: The code failed validation (nothing was executed).
        SandboxTimeoutError: The code did not finish in time.
        SandboxExecutionError: The code raised, or did not assign `result`.
    """
    validate_code(code)
    namespace: dict[str, Any] = {"__builtins__": SAFE_BUILTINS, "df": df.copy(), "pd": pd, "np": np}
    outcome: dict[str, Any] = {}
    worker = threading.Thread(target=_run, args=(code, namespace, outcome), daemon=True)
    worker.start()
    worker.join(timeout_s)
    if worker.is_alive():
        raise SandboxTimeoutError(f"Code did not finish within {timeout_s:g} s.")
    if "error" in outcome:
        exc = outcome["error"]
        raise SandboxExecutionError(f"{type(exc).__name__}: {exc}") from exc
    if "result" not in namespace:
        raise SandboxExecutionError("NameError: the code did not assign a variable named result")
    return normalise_result(namespace["result"])
