"""Detect a bare 1x1 label answer to a ranking question and build the one corrective codegen re-ask.

Benchmark finding (v3): the 3B model sometimes answers "Which region has the highest profit?" with only
"North America" (via idxmax), so the answer cannot quote the measured value. The pipeline re-asks the code step
once with LABEL_RETRY_MESSAGE, using the existing retry slot.
"""

from __future__ import annotations

import re

import pandas as pd

LABEL_RETRY_MESSAGE = ("Return a small DataFrame with the label column and the measured value column "
                       "(top rows sorted), not just the label.")
RANKING_RE = re.compile(
    r"\b(?:highest|lowest|top|most|least|best|worst|largest|smallest|biggest|max(?:imum)?|min(?:imum)?|which)\b",
    re.IGNORECASE,
)


def is_bare_label(result: pd.DataFrame | None) -> bool:
    """Whether the sandbox result is a single non-numeric value (a label without its measure).

    A string result is normalised by the sandbox to a 1x1 frame, so a 1x1 frame (or Series) holding a non-numeric,
    non-boolean value counts as a bare label.

    Args:
        result: The normalised sandbox result.

    Returns:
        True for a 1x1 non-numeric result.
    """
    if isinstance(result, pd.Series):
        result = result.to_frame()
    if not isinstance(result, pd.DataFrame) or result.shape != (1, 1):
        return False
    value = result.iat[0, 0]
    if isinstance(value, (bool, int, float)) or pd.api.types.is_number(value):
        return False
    return not pd.api.types.is_numeric_dtype(result.dtypes.iloc[0])


def asks_for_ranking(question: str) -> bool:
    """Whether the question asks for a highest/lowest/top/most/least/which entity.

    Args:
        question: The user's question.

    Returns:
        True when a ranking word is present.
    """
    return bool(RANKING_RE.search(question))


def build_label_retry_messages(messages: list[dict[str, str]], reply: str) -> list[dict[str, str]]:
    """The codegen conversation plus the model's reply and the bare-label correction.

    Args:
        messages: The codegen messages that produced `reply`.
        reply: The model's JSON reply (its code returned only a label).

    Returns:
        A new message list (the input is not modified).
    """
    return [*messages, {"role": "assistant", "content": reply},
            {"role": "user", "content": f"{LABEL_RETRY_MESSAGE} Reply with the same JSON format."}]
