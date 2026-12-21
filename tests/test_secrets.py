"""Phase 9 secret safety: keys are masked in repr/str, never formatted into print/log calls, and never committed.

The checks look only at presence and length of a key, never at its value.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from src.config import PROJECT_ROOT, LLMSettings, get_groq_settings, get_llm_settings, mask_secret
from src.llm.llm_client import LLMClient

SECRET = "gsk-UNIT-TEST-SECRET-9f8e7d6c5b4a"
SETTINGS = LLMSettings("groq", "https://api.groq.com/openai/v1", "m", SECRET, 30.0, fallback_model="f")
OUTPUT_CALLS = frozenset({"print", "debug", "info", "warning", "error", "exception", "critical", "log", "write",
                          "caption", "markdown", "text", "info_", "success"})
SECRET_NAMES = re.compile(r"api_key|API_KEY|secret|token_value", re.IGNORECASE)


def _python_files() -> list[Path]:
    """Every .py file under src/ and scripts/ plus app.py."""
    return [*sorted((PROJECT_ROOT / "src").rglob("*.py")), *sorted((PROJECT_ROOT / "scripts").rglob("*.py")),
            PROJECT_ROOT / "app.py"]


def test_settings_repr_and_str_mask_the_key() -> None:
    """repr() and str() show only presence and length of the key."""
    for text in (repr(SETTINGS), str(SETTINGS), f"{SETTINGS}"):
        assert SECRET not in text and SECRET[:6] not in text
        assert f"<set, {len(SECRET)} chars>" in text and "fallback_model='f'" in text


def test_client_repr_masks_the_key() -> None:
    """LLMClient's repr names provider and model, never the key."""
    client = LLMClient(SETTINGS, client=object())
    assert SECRET not in repr(client) and SECRET not in str(client) and "provider='groq'" in repr(client)


def test_mask_secret() -> None:
    """Blank -> "<not set>"; set -> length only."""
    assert mask_secret("") == "<not set>" and mask_secret(None) == "<not set>"
    assert mask_secret("abcd") == "<set, 4 chars>"


def test_env_settings_mask_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Settings built from the environment mask LLM_API_KEY and GROQ_API_KEY too."""
    monkeypatch.setenv("LLM_API_KEY", SECRET)
    monkeypatch.setenv("GROQ_API_KEY", SECRET)
    assert SECRET not in repr(get_llm_settings())
    assert SECRET not in repr(get_groq_settings())


def _formats_secret(node: ast.Call) -> bool:
    """Whether a call's arguments mention an api_key / secret name (in an f-string, attribute or name)."""
    for arg in [*node.args, *(k.value for k in node.keywords)]:
        for sub in ast.walk(arg):
            name = sub.attr if isinstance(sub, ast.Attribute) else sub.id if isinstance(sub, ast.Name) else None
            if name and SECRET_NAMES.search(name) and name != "mask_secret":
                return True
    return False


def test_no_print_or_log_call_formats_a_key() -> None:
    """No print/log/st.* output call in src/, scripts/ or app.py takes an api_key or secret value.

    mask_secret(settings.api_key) is allowed: it only reports presence and length.
    """
    offenders = []
    for path in _python_files():
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
            if name in OUTPUT_CALLS and _formats_secret(node) and "mask_secret" not in ast.unparse(node):
                offenders.append(f"{path.relative_to(PROJECT_ROOT)}:{node.lineno}: {ast.unparse(node)[:80]}")
    assert offenders == []


def test_gitignore_covers_secret_files() -> None:
    """.env and .streamlit/secrets.toml are git-ignored."""
    lines = {line.strip() for line in (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()}
    assert ".env" in lines and ".streamlit/secrets.toml" in lines


def test_env_example_lists_every_variable_with_placeholders() -> None:
    """.env.example names every variable the code reads, and no real-looking key."""
    text = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    used = set()
    pattern = re.compile(r"""(?:_env|getenv)\(\s*["']([A-Z][A-Z0-9_]+)["']""")
    for path in _python_files():
        used |= set(pattern.findall(path.read_text(encoding="utf-8")))
    assert used >= {"LLM_PROVIDER", "LLM_API_KEY", "LLM_FALLBACK_MODEL"}
    assert sorted(name for name in used if name not in text) == []
    assert not re.search(r"(?:gsk|sk)-[A-Za-z0-9]{16,}", text)  # placeholders only


def test_claude_md_rule_present() -> None:
    """CLAUDE.md carries the secret-handling rule (local-only file, absent in a fresh clone)."""
    path = PROJECT_ROOT / "CLAUDE.md"
    if not path.exists():
        pytest.skip("CLAUDE.md is a local-only working doc")
    text = path.read_text(encoding="utf-8")
    assert "Never print, log or paste secret values; reviewers verify keys by presence/length only." in text
