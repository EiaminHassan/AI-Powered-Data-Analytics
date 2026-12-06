"""Tests for src.llm.sandbox: AST validation, restricted execution, normalisation and timeout."""

from __future__ import annotations

import pandas as pd
import pytest

from src.llm.sandbox import (
    MAX_CODE_CHARS, SAFE_BUILTINS, SandboxExecutionError, SandboxTimeoutError, UnsafeCodeError, execute_code,
    validate_code,
)


@pytest.fixture
def df() -> pd.DataFrame:
    """A tiny sales-like DataFrame."""
    return pd.DataFrame({
        "Region": pd.Categorical(["Asia", "Europe", "Asia", "Europe"]),
        "Revenue": [100.0, 200.0, 50.0, 25.5],
        "Order_Status": ["Delivered", "Returned", "Returned", "Delivered"],
    })


ATTACKS = [
    "import os",
    "from os import system",
    "__import__('os')",
    "open('x.txt','w')",
    "eval('1+1')",
    "exec('x=1')",
    "getattr(df, 'to_csv')('x.csv')",
    "df.to_csv('x.csv')",
    "pd.read_csv('http://example.com/a.csv')",
    "np.save('x', df.values)",
    "result = df.__class__.__mro__",
    "result = ().__class__.__bases__[0].__subclasses__()",
    "result = '{0.__class__}'.format(df)",
    "while True: pass",
    "globals()['x'] = 1",
    "import socket",
    "result = df.query('Revenue > 0')",
]


@pytest.mark.parametrize("code", ATTACKS)
def test_attacks_rejected(code: str) -> None:
    """Every listed attack fails validation with UnsafeCodeError."""
    with pytest.raises(UnsafeCodeError):
        validate_code(code)


@pytest.mark.parametrize("code", ATTACKS)
def test_attacks_not_executed(code: str, df: pd.DataFrame) -> None:
    """execute_code rejects every attack before running it."""
    with pytest.raises(UnsafeCodeError):
        execute_code(code, df)


@pytest.mark.parametrize("code", [
    "type(df)", "x = sys.path", "x = pd.io", "np.lib", "df.to_parquet('x')", "class A: pass",
    "global x", "x = '__'", "pd.eval('1+1')", "np.fromfile('x')", "dir()", "vars()",
])
def test_more_forbidden_constructs(code: str) -> None:
    """Other denylisted names, attributes, nodes and dunder strings are rejected."""
    with pytest.raises(UnsafeCodeError):
        validate_code(code)


def test_all_violations_listed() -> None:
    """The error message lists every violation, not just the first."""
    with pytest.raises(UnsafeCodeError) as info:
        validate_code("import os\nopen('a')\ndf.to_csv('b')")
    message = str(info.value)
    assert "import statement" in message and "'open'" in message and "to_csv" in message


def test_code_too_long() -> None:
    """Code over the length limit is rejected."""
    with pytest.raises(UnsafeCodeError):
        validate_code("x = 1\n" * (MAX_CODE_CHARS // 6 + 1))


def test_syntax_error_is_unsafe() -> None:
    """Unparseable code is reported as UnsafeCodeError (eligible for retry)."""
    with pytest.raises(UnsafeCodeError):
        validate_code("result = (")


def test_safe_builtins_allowlist() -> None:
    """SAFE_BUILTINS holds only the agreed names and nothing dangerous."""
    assert "open" not in SAFE_BUILTINS and "__import__" not in SAFE_BUILTINS and "eval" not in SAFE_BUILTINS
    assert {"len", "sum", "round", "sorted", "print"} <= set(SAFE_BUILTINS)


def test_safe_code_returns_dataframe(df: pd.DataFrame) -> None:
    """A normal groupby runs and comes back as a DataFrame with the group column."""
    out = execute_code("result = df.groupby('Region', observed=True)['Revenue'].sum()", df)
    assert list(out.columns) == ["Region", "Revenue"]
    assert out.set_index("Region")["Revenue"].to_dict() == {"Asia": 150.0, "Europe": 225.5}


def test_scalar_normalised(df: pd.DataFrame) -> None:
    """A scalar result becomes a 1x1 DataFrame named value."""
    out = execute_code("result = df['Revenue'].sum()", df)
    assert out.shape == (1, 1) and list(out.columns) == ["value"] and out.iloc[0, 0] == 375.5


def test_series_normalised(df: pd.DataFrame) -> None:
    """A Series result is reset into label and value columns."""
    out = execute_code("result = df['Order_Status'].value_counts()", df)
    assert list(out.columns) == ["Order_Status", "count"]
    assert isinstance(out.index, pd.RangeIndex)


def test_filtered_frame_index_dropped(df: pd.DataFrame) -> None:
    """A filtered DataFrame's leftover row numbers are dropped, not added as a column."""
    out = execute_code("result = df[df['Revenue'] > 60]", df)
    assert list(out.columns) == list(df.columns) and isinstance(out.index, pd.RangeIndex)


def test_original_df_not_modified(df: pd.DataFrame) -> None:
    """Code that mutates df works on a copy; the caller's DataFrame is unchanged."""
    execute_code("df['Revenue'] = 0\nresult = 1", df)
    assert df["Revenue"].sum() == 375.5


def test_missing_result(df: pd.DataFrame) -> None:
    """Code that never assigns result raises SandboxExecutionError."""
    with pytest.raises(SandboxExecutionError, match="result"):
        execute_code("x = df['Revenue'].sum()", df)


def test_runtime_error_wrapped(df: pd.DataFrame) -> None:
    """A runtime exception is wrapped as '<ExceptionType>: <message>'."""
    with pytest.raises(SandboxExecutionError, match="^KeyError: "):
        execute_code("result = df['Nope']", df)


def test_builtins_unavailable_at_runtime(df: pd.DataFrame) -> None:
    """A builtin outside the allowlist is not defined inside the sandbox."""
    with pytest.raises(SandboxExecutionError, match="NameError"):
        execute_code("result = hash(1)", df)


def test_print_is_noop(df: pd.DataFrame, capsys: pytest.CaptureFixture[str]) -> None:
    """print inside the sandbox writes nothing."""
    execute_code("print('hello')\nresult = 1", df)
    assert capsys.readouterr().out == ""


def test_slow_code_times_out(df: pd.DataFrame) -> None:
    """A slow but finite loop exceeds timeout_s=1 and raises SandboxTimeoutError."""
    code = "t = 0\nfor i in range(10**8):\n    t += i\nresult = t"
    with pytest.raises(SandboxTimeoutError):
        execute_code(code, df, timeout_s=1)
