"""docs/security.md matches the code: it is freshly generated, names only real rules, and every rule is enforced."""

from __future__ import annotations

import re

import pytest

from scripts.build_security_doc import OUTPUT_PATH, render_security_doc
from src.llm.sandbox import (
    FORBIDDEN_ATTRIBUTES, FORBIDDEN_CALL_NAMES, FORBIDDEN_MODULE_NAMES, FORBIDDEN_NODES, SAFE_BUILTINS,
    UnsafeCodeError, validate_code,
)

NODE_SAMPLES = {
    "Import": "import math", "ImportFrom": "from math import pi", "Global": "def f():\n    global x",
    "Nonlocal": "def f():\n    x = 1\n    def g():\n        nonlocal x", "While": "while False:\n    pass",
    "AsyncFunctionDef": "async def f():\n    pass", "Await": "async def f():\n    await g()",
    "ClassDef": "class A:\n    pass",
}


def _section(text: str, heading: str) -> str:
    """The text of one "### ..." section of the document."""
    start = text.index(heading)
    end = text.find("\n##", start + len(heading))
    return text[start:end if end != -1 else None]


def _names(section: str) -> set[str]:
    """Every `backticked` identifier in the first column of the section's table rows."""
    found: set[str] = set()
    for line in section.splitlines():
        if line.startswith("| `"):
            found |= set(re.findall(r"`([A-Za-z_][\w]*)`", line.split(" | ")[0]))
    return found


def test_document_is_up_to_date() -> None:
    """The committed docs/security.md equals what scripts.build_security_doc renders now."""
    assert OUTPUT_PATH.read_text(encoding="utf-8") == render_security_doc()


def test_every_rule_named_in_the_doc_exists_in_the_sandbox() -> None:
    """Each table names exactly the rules of the matching sandbox constant (no invented, no missing rules)."""
    text = OUTPUT_PATH.read_text(encoding="utf-8")
    assert _names(_section(text, "### 2.1")) == {node.__name__ for node in FORBIDDEN_NODES}
    assert _names(_section(text, "### 2.3")) == set(FORBIDDEN_CALL_NAMES)
    assert _names(_section(text, "### 2.4")) == set(FORBIDDEN_MODULE_NAMES)
    assert _names(_section(text, "### 2.5")) == set(FORBIDDEN_ATTRIBUTES)
    for name in SAFE_BUILTINS:
        assert f"`{name}`" in _section(text, "## 1.")


def _rule_samples() -> list[tuple[str, str]]:
    """(rule, code) pairs: one sample construct for every single rule in the sandbox."""
    samples = [(f"node {node.__name__}", NODE_SAMPLES[node.__name__]) for node in FORBIDDEN_NODES]
    samples += [(f"call {name}", f"result = {name}('x')") for name in sorted(FORBIDDEN_CALL_NAMES)]
    samples += [(f"module {name}", f"result = {name}") for name in sorted(FORBIDDEN_MODULE_NAMES)]
    samples += [(f"module attr {name}", f"result = np.{name}") for name in sorted(FORBIDDEN_MODULE_NAMES)]
    samples += [(f"attribute {name}", f"result = df.{name}('x')") for name in sorted(FORBIDDEN_ATTRIBUTES)]
    samples += [("read_*", "result = pd.read_parquet('x')"), ("dunder", "result = df.__class__"),
                ("dunder string", "result = '{0.__class__}'")]
    return samples


@pytest.mark.parametrize("rule, code", _rule_samples(), ids=[r for r, _ in _rule_samples()])
def test_every_rule_rejects_its_construct(rule: str, code: str) -> None:
    """Every documented rule rejects a minimal sample that uses it."""
    with pytest.raises(UnsafeCodeError):
        validate_code(code)
