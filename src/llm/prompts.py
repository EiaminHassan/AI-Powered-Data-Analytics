"""Prompt builders for the three LLM calls: code generation, one retry, and the Markdown answer.

The code-generation system prompt is schema-aware: it lists every column with its dtype,
description and samples (or min-max), the business rules, the synonym map, strict code
rules that match the sandbox, the JSON output format and two worked examples.
"""

from __future__ import annotations

import json

from src.data.schema import ColumnInfo, DatasetSchema
from src.llm.synonyms import synonyms_as_text

MAX_SAMPLES_IN_PROMPT = 5
IS_REALISED_LINE = (
    "Is_Realised | bool | True when Order_Status is Delivered or Processing (realised orders) | True, False"
)

CODE_RULES = """\
- Use only df, pd and np; they are already available. NO import statements.
- Never read or write files. Do not use df.query or df.eval.
- Assign the final answer to a variable named result (a DataFrame, Series or single number).
- Use groupby(..., observed=True) for categorical columns.
- Keep results small: top 20 rows unless asked otherwise.
- Round money to 2 dp; keep rates and ratios to 4 dp (or as a percentage with 2 dp).
- For 'which / most / highest / lowest' questions, return the top rows with their values
  (sort_values + head), never only a label from idxmax/idxmin.
- For group margins use total Profit / total Revenue * 100 (not the mean of Profit_Margin_%).
- If the question says nothing about order status, use all orders and say so in the explanation
  (filter on Is_Realised only when the user asks for realised or completed figures)."""

FOLLOWUP_RULE = (
    "- The user may refer to earlier questions ('that', 'the same', 'now for 2024'); reuse the earlier "
    "question's logic and change only what the new question changes."
)

EXAMPLES: list[tuple[str, dict[str, object]]] = [
    (
        "Which region has the highest realised revenue?",
        {
            "columns_used": ["Revenue", "Region", "Is_Realised"],
            "code": (
                "d = df[df['Is_Realised']]\n"
                "result = d.groupby('Region', observed=True)['Revenue'].sum()"
                ".round(2).sort_values(ascending=False)"
            ),
            "explanation": "Realised (Delivered + Processing) Revenue per Region, highest first.",
        },
    ),
    (
        "Profit margin by category in 2023",
        {
            "columns_used": ["Profit", "Revenue", "Category", "Year"],
            "code": (
                "d = df[df['Year'] == 2023]\n"
                "g = d.groupby('Category', observed=True)[['Profit', 'Revenue']].sum()\n"
                "g['Profit_Margin_%'] = g['Profit'] / g['Revenue'] * 100\n"
                "result = g.round(2).sort_values('Profit_Margin_%', ascending=False)"
            ),
            "explanation": "Total Profit / total Revenue * 100 per Category for 2023, all orders.",
        },
    ),
]


def _column_line(column: ColumnInfo) -> str:
    """Describe one column as "name | dtype | description | samples or min-max".

    Args:
        column: Column metadata from the schema.

    Returns:
        A single prompt line.
    """
    if column.min is not None and column.max is not None:
        values = f"{column.min} to {column.max}"
    elif column.role == "identifier":
        values = f"e.g. {column.samples[0]}" if column.samples else ""
    else:
        values = ", ".join(column.samples[:MAX_SAMPLES_IN_PROMPT])
        if column.n_unique > MAX_SAMPLES_IN_PROMPT:
            values += f" ... ({column.n_unique} values)"
    return f"{column.name} | {column.dtype} | {column.description} | {values}"


def _examples_text() -> str:
    """Render the worked examples as "Q: ..." followed by the JSON answer.

    Returns:
        The examples block.
    """
    return "\n".join(f"Q: {question}\n{json.dumps(answer)}" for question, answer in EXAMPLES)


def build_system_prompt(schema: DatasetSchema, with_history: bool = False) -> str:
    """Build the code-generation system prompt.

    Args:
        schema: Dataset schema (see src.data.schema).
        with_history: Add the follow-up rule (earlier turns are included in the messages).

    Returns:
        The system prompt text.
    """
    columns = "\n".join(_column_line(c) for c in schema.columns)
    rules = "\n".join(f"- {rule}" for rule in schema.business_rules)
    code_rules = f"{CODE_RULES}\n{FOLLOWUP_RULE}" if with_history else CODE_RULES
    return (
        "You are a pandas data analyst for a synthetic global e-commerce sales dataset (2021-2024).\n\n"
        f"DATA: df is a pandas DataFrame of {schema.n_rows:,} orders (one row per order). Columns "
        "(name | dtype | description | values):\n"
        f"{columns}\n{IS_REALISED_LINE}\n\n"
        f"BUSINESS RULES:\n{rules}\n\n"
        f"SYNONYMS (user word -> column):\n{synonyms_as_text()}\n\n"
        f"CODE RULES:\n{code_rules}\n\n"
        "OUTPUT: reply with ONLY a JSON object, no other text:\n"
        '{"columns_used": ["..."], "code": "...", "explanation": "one sentence"}\n\n'
        f"EXAMPLES:\n{_examples_text()}"
    )


def build_codegen_messages(question: str, schema: DatasetSchema,
                           history: list[dict[str, str]] | None = None) -> list[dict[str, str]]:
    """Build the messages for the code-generation call.

    Args:
        question: The user's question in plain English.
        schema: Dataset schema.
        history: Earlier turns as chat messages (ConversationMemory.to_messages()), or None.

    Returns:
        [system, *history, user] chat messages.
    """
    return [
        {"role": "system", "content": build_system_prompt(schema, with_history=bool(history))},
        *(history or []),
        {"role": "user", "content": f"Q: {question.strip()}"},
    ]


def build_retry_messages(previous_messages: list[dict[str, str]], previous_output: str,
                         error_text: str) -> list[dict[str, str]]:
    """Append the failed output and the error so the model can correct itself once.

    Args:
        previous_messages: Messages sent in the failed call.
        previous_output: The model's raw reply to those messages.
        error_text: What went wrong (parse error, unsafe code or execution error).

    Returns:
        A new message list (the input list is not modified).
    """
    feedback = (
        f"That failed with this error:\n{error_text}\n"
        "Fix the code while following every CODE RULE (no imports, no file access, assign result). "
        "Return corrected JSON only."
    )
    return [
        *previous_messages,
        {"role": "assistant", "content": previous_output},
        {"role": "user", "content": feedback},
    ]


ANSWER_SYSTEM = """\
You are a business analyst explaining a pandas result to a manager. Write Markdown, 80-200 words,
in exactly this layout (replace the <...> parts, keep no angle brackets):
**<one-sentence direct answer>**
- <key fact with a number copied exactly from the result table>
- <3 to 5 bullets in total>
**Why it matters:** <one short line>
Use at least 3 bullets, each containing a number from the table.
When comparing the top two values, state the % gap; call a difference small only if it is under 5%.
Use ONLY numbers that appear in the result table. Never invent or estimate numbers; the only
calculation allowed is the % gap between the top two values.
If the table has no numbers, give none. Do not show code."""


def build_answer_messages(question: str, code: str, result_markdown: str, n_rows: int,
                          previous_question: str | None = None) -> list[dict[str, str]]:
    """Build the messages for the Markdown answer call.

    Args:
        question: The user's question.
        code: The pandas code that produced the result.
        result_markdown: The result table as Markdown (see src.llm.formatting).
        n_rows: Number of rows in the full result.
        previous_question: The previous question in the conversation (context for follow-ups), or None.

    Returns:
        [system, user] chat messages.
    """
    context = f"Previous question (context only): {previous_question.strip()}\n" if previous_question else ""
    user = (
        f"{context}Question: {question.strip()}\n\n"
        f"Code that was run:\n```python\n{code}\n```\n\n"
        f"Result table ({n_rows} rows):\n{result_markdown}\n\n"
        "Write the answer now."
    )
    return [{"role": "system", "content": ANSWER_SYSTEM}, {"role": "user", "content": user}]
