"""Generate docs/security.md (NFR-17) from the sandbox's own rule constants, so the document cannot drift.

Run from the project root: python -m scripts.build_security_doc
tests/test_security_doc.py fails when the file differs from what this script renders, when the document names a
rule that src/llm/sandbox.py does not have, or when any single rule fails to reject its sample construct.
"""

from __future__ import annotations

from src.config import DOCS_DIR
from src.llm.call_policy import MAX_CALLS_PER_QUESTION
from src.llm.question_guard import MAX_QUESTION_CHARS
from src.llm.sandbox import (
    DEFAULT_TIMEOUT_S, FORBIDDEN_ATTRIBUTES, FORBIDDEN_CALL_NAMES, FORBIDDEN_MODULE_NAMES, FORBIDDEN_NODES,
    MAX_CODE_CHARS, SAFE_BUILTINS,
)

OUTPUT_PATH = DOCS_DIR / "security.md"

NODE_WHY = {
    "import statement": "Imports are the front door to the file system, processes and network (os, subprocess, "
                        "socket). Everything the code may use (df, pd, np) is already in the namespace.",
    "global statement": "Code could rebind names outside its own scope.",
    "nonlocal statement": "Same as global, for enclosing scopes.",
    "while loop": "An unbounded loop is the easiest way to hang the worker; for-loops over data are bounded.",
    "async function": "No legitimate use in a pandas calculation; async code can outlive the timeout.",
    "await expression": "As above.",
    "class definition": "Classes enable metaclass and dunder tricks that walk back to object internals.",
}
CALL_WHY = {
    "open": "File I/O.", "exec": "Runs arbitrary strings as code (escapes the AST check).",
    "eval": "Runs arbitrary strings as code.", "compile": "Builds code objects from strings.",
    "getattr": "Reaches any attribute by a computed string, bypassing the attribute deny list.",
    "setattr": "Changes attributes by string.", "delattr": "Deletes attributes by string.",
    "globals": "Exposes and edits the namespace.", "locals": "Exposes the namespace.", "vars": "Exposes __dict__.",
    "input": "Would block the worker waiting for a terminal.", "breakpoint": "Starts a debugger.",
    "help": "Interactive pager; can read files.", "dir": "Discovery of internals to attack.",
    "type": "type(...) with 3 arguments creates classes; also leads to __subclasses__ walks.",
    "super": "Reaches parent-class internals.", "memoryview": "Raw memory access.",
    "__import__": "Imports modules without an import statement.", "exit": "Stops the server process.",
    "quit": "Stops the server process.",
}
ATTRIBUTE_GROUPS = (
    ("to_* writers", lambda a: a.startswith("to_"), "Write files (or the clipboard/SQL) from a DataFrame."),
    ("String evaluation", lambda a: a in {"query", "eval", "format", "format_map"},
     "DataFrame.query/eval run expression strings that the AST check never sees; str.format can read attributes "
     "such as '{0.__class__}'."),
    ("NumPy file I/O", lambda a: a in {"load", "save", "savez", "savetxt", "loadtxt", "genfromtxt", "fromfile",
                                       "tofile", "memmap"}, "Read or write files through NumPy."),
    ("NumPy internals", lambda a: a in {"lib", "ctypeslib"}, "np.lib / np.ctypeslib reach C-level and file helpers."),
)
TESTS = (
    ("Each listed attack is rejected by the AST check", "tests/test_sandbox.py::test_attacks_rejected"),
    ("No attack is ever executed", "tests/test_sandbox.py::test_attacks_not_executed"),
    ("Further constructs (while, class, global, ...)", "tests/test_sandbox.py::test_more_forbidden_constructs"),
    ("Every violation is listed, not just the first", "tests/test_sandbox.py::test_all_violations_listed"),
    (f"Code over {MAX_CODE_CHARS:,} characters", "tests/test_sandbox.py::test_code_too_long"),
    ("Syntax errors count as unsafe", "tests/test_sandbox.py::test_syntax_error_is_unsafe"),
    ("SAFE_BUILTINS is exactly the allow-list", "tests/test_sandbox.py::test_safe_builtins_allowlist"),
    ("Builtins outside the list fail at run time too", "tests/test_sandbox.py::test_builtins_unavailable_at_runtime"),
    ("The caller's DataFrame is never modified", "tests/test_sandbox.py::test_original_df_not_modified"),
    ("print is a no-op", "tests/test_sandbox.py::test_print_is_noop"),
    ("Slow code hits the timeout", "tests/test_sandbox.py::test_slow_code_times_out"),
    ("EVERY rule in the tables below rejects a sample that uses it",
     "tests/test_security_doc.py::test_every_rule_rejects_its_construct"),
    ("This document matches the code and names only real rules", "tests/test_security_doc.py"),
)


def _table(headers: tuple[str, ...], rows: list[tuple[str, ...]]) -> list[str]:
    """Markdown table lines."""
    return [f"| {' | '.join(headers)} |", f"| {' | '.join('---' for _ in headers)} |",
            *(f"| {' | '.join(row)} |" for row in rows), ""]


def _attribute_rows() -> list[tuple[str, str]]:
    """(rule, why) rows for the attribute deny list, grouped; every attribute appears exactly once."""
    rows, done = [], set()
    for title, test, why in ATTRIBUTE_GROUPS:
        names = sorted(a for a in FORBIDDEN_ATTRIBUTES if test(a))
        done |= set(names)
        rows.append((", ".join(f"`{n}`" for n in names), f"{title}: {why}"))
    rest = sorted(FORBIDDEN_ATTRIBUTES - done)
    if rest:
        rows.append((", ".join(f"`{n}`" for n in rest), "Other file or evaluation helpers."))
    rows.append(("`read_*` (any attribute starting with read_)", "pandas readers open files and URLs "
                 "(pd.read_csv('http://...') would also be a network call)."))
    return rows


def render_security_doc() -> str:
    """The full Markdown text of docs/security.md, built from the sandbox constants.

    Returns:
        The document text (ends with a newline).
    """
    builtins = ", ".join(f"`{name}`" for name in sorted(SAFE_BUILTINS))
    lines = [
        "# Security: the code sandbox (NFR-17)", "",
        "Generated by `python -m scripts.build_security_doc` from `src/llm/sandbox.py`; do not edit by hand.", "",
        "The LLM writes pandas code; the app runs it. `src/llm/sandbox.py` applies four layers before and during "
        "execution: an AST check, an explicit builtins allow-list, a data-only namespace and a timeout.", "",
        "## 1. What the code can see (the namespace)", "",
        "- `df`: a **copy** of the sidebar-filtered DataFrame (`df.copy()`), so the app's cached data cannot be "
        "changed.",
        "- `pd` (pandas) and `np` (NumPy) modules.",
        f"- `__builtins__` = `SAFE_BUILTINS`, exactly these {len(SAFE_BUILTINS)} names: {builtins}. "
        "`print` is replaced by a no-op. Nothing else: no `open`, no `__import__`, no `getattr`.",
        "- The answer is read from the variable `result` and normalised to a DataFrame.", "",
        "## 2. AST rules (checked before anything runs)", "",
        f"The code is parsed with `ast` and every node is inspected; all violations are listed in one error and "
        f"the LLM gets one retry with that message. Code longer than {MAX_CODE_CHARS:,} characters or with a "
        "syntax error is rejected outright.", "",
        "### 2.1 Forbidden statements and expressions (`FORBIDDEN_NODES`)", "",
        *_table(("Node", "Why"), [(f"`{node.__name__}` ({label})", NODE_WHY.get(label, ""))
                                  for node, label in FORBIDDEN_NODES.items()]),
        "### 2.2 Dunder access", "",
        "Any name, attribute, argument or string constant containing `__` is rejected. Why: every classic Python "
        "sandbox escape walks dunders (`().__class__.__bases__[0].__subclasses__()`, `__globals__`, `__builtins__`), "
        "and a string such as `'{0.__class__}'` can do the same through formatting.", "",
        "### 2.3 Forbidden builtin calls (`FORBIDDEN_CALL_NAMES`)", "",
        "These names are rejected wherever they appear as a name (they are also absent from `SAFE_BUILTINS`, "
        "so this is two layers).", "",
        *_table(("Name", "Why"), [(f"`{n}`", CALL_WHY.get(n, "Not needed for analysis; risky."))
                                  for n in sorted(FORBIDDEN_CALL_NAMES)]),
        "### 2.4 Forbidden module names (`FORBIDDEN_MODULE_NAMES`)", "",
        "Rejected as a name or an attribute, so `np.os` or a smuggled reference cannot reach them. Why: process "
        "control, file system, network, serialisation and raw memory.", "",
        *_table(("Module",), [(f"`{m}`",) for m in sorted(FORBIDDEN_MODULE_NAMES)]),
        "### 2.5 Forbidden attribute calls (`FORBIDDEN_ATTRIBUTES` and `read_*`)", "",
        *_table(("Attributes", "Why"), _attribute_rows()),
        "## 3. Timeout and its limitation", "",
        f"The validated code runs in a daemon thread that is joined for `DEFAULT_TIMEOUT_S` = {DEFAULT_TIMEOUT_S:g} s. "
        "If it has not finished, the user gets \"The generated code took too long to run\".", "",
        "**Honest limitation:** Python cannot force-kill a thread. After a timeout the app stops *waiting*, but the "
        "thread keeps running (and using one CPU core) until its computation ends or the server process restarts. "
        "Memory use is not capped either.", "",
        "## 4. What an attacker could still do, and what limits it", "",
        "- **Slow but bounded computation** (e.g. a large cross join or a long `for` loop over `range`): no `while`; "
        "recursion stops at Python's recursion limit, and the data is 10,000 rows, so the work is finite; the timeout returns "
        "control to the user. Each question makes at most "
        f"{MAX_CALLS_PER_QUESTION} LLM calls (src/llm/call_policy.py), so a question cannot loop on the LLM either.",
        "- **Memory pressure** from a huge intermediate result: not capped; Streamlit Cloud restarts the app if it "
        "runs out of memory.",
        "- **An unknown escape through pandas/NumPy internals**: a deny list can miss one. The dunder, `getattr`, "
        "`type` and `format` rules close the known routes; the namespace holds no secrets (the API key lives in "
        "the client object, which the code cannot reach), and the data is synthetic.",
        f"- **Prompt injection through the question**: questions over {MAX_QUESTION_CHARS:,} characters, non-English "
        "and off-topic requests are refused before any LLM call (src/llm/question_guard.py); whatever code the LLM "
        "returns still passes the same AST check.",
        "- The sandbox is meant to make accidental or casual misuse by the LLM fail safely; it is **not** a security "
        "boundary for hostile multi-tenant use. That would need a separate process or container with OS limits.", "",
        "## 5. How each rule is tested", "",
        *_table(("What", "Test"), [(what, f"`{test}`") for what, test in TESTS]),
    ]
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    """Write docs/security.md.

    Returns:
        None.
    """
    OUTPUT_PATH.write_text(render_security_doc(), encoding="utf-8")
    print(f"Security document written to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
