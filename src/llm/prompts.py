"""Prompt builders for the three LLM calls: code generation, one retry, and the Markdown answer.

The code-generation system prompt is schema-aware: it lists every column with its dtype,
description and samples (or min-max), the business rules, the synonym map, strict code
rules that match the sandbox, the JSON output format and two worked examples.
With a DataScope it also says which sidebar filters are already applied to df.
The answer prompt can carry a chart description and then asks for a final "Caption:" line; it always lists
FACTS computed from the result by code (the only numbers besides table values the model may use).
build_answer_correction_messages() is the single corrective re-ask after a failed grounding check.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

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

FILTERS_CHANGED_NOTE = "(filters changed since the last question)"
REALISED_SCOPE_LINE = (
    "df contains only realised orders (Delivered + Processing); do not filter on Order_Status or "
    "Is_Realised again."
)


@dataclass(frozen=True)
class DataScope:
    """The sidebar filters already applied to df: a one-line description and the status policy."""

    description: str
    realised_only: bool
    n_rows: int | None = None


def scope_text(scope: DataScope) -> str:
    """Describe the applied filters for the code-generation prompt.

    Args:
        scope: The filters applied to df before it reaches the LLM.

    Returns:
        "DATA SCOPE: The data you are given is already filtered to: ... Do not re-apply these filters."
        plus the realised-orders line when only realised orders are in df.
    """
    rows = f" ({scope.n_rows:,} orders)" if scope.n_rows is not None else ""
    text = (f"DATA SCOPE: The data you are given is already filtered to: {scope.description}{rows}. "
            "Do not re-apply these filters.")
    return f"{text}\n{REALISED_SCOPE_LINE}" if scope.realised_only else text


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


def build_system_prompt(schema: DatasetSchema, with_history: bool = False, scope: DataScope | None = None) -> str:
    """Build the code-generation system prompt.

    Args:
        schema: Dataset schema (see src.data.schema).
        with_history: Add the follow-up rule (earlier turns are included in the messages).
        scope: Filters already applied to df; None leaves the prompt exactly as before Phase 7.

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
        f"{scope_text(scope) + chr(10) * 2 if scope else ''}"
        f"BUSINESS RULES:\n{rules}\n\n"
        f"SYNONYMS (user word -> column):\n{synonyms_as_text()}\n\n"
        f"CODE RULES:\n{code_rules}\n\n"
        "OUTPUT: reply with ONLY a JSON object, no other text:\n"
        '{"columns_used": ["..."], "code": "...", "explanation": "one sentence"}\n\n'
        f"EXAMPLES:\n{_examples_text()}"
    )


def build_codegen_messages(question: str, schema: DatasetSchema, history: list[dict[str, str]] | None = None,
                           scope: DataScope | None = None, filters_changed: bool = False) -> list[dict[str, str]]:
    """Build the messages for the code-generation call.

    Args:
        question: The user's question in plain English.
        schema: Dataset schema.
        history: Earlier turns as chat messages (ConversationMemory.to_messages()), or None.
        scope: Filters already applied to df, or None.
        filters_changed: The filters differ from the previous turn's; a note is added to the question.

    Returns:
        [system, *history, user] chat messages.
    """
    note = f" {FILTERS_CHANGED_NOTE}" if filters_changed else ""
    return [
        {"role": "system", "content": build_system_prompt(schema, with_history=bool(history), scope=scope)},
        *(history or []),
        {"role": "user", "content": f"Q: {question.strip()}{note}"},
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
- <key fact with a number copied exactly from the result table or FACTS>
- <3 to 5 bullets in total>
**Why it matters:** <one or two sentences>
Always write 3 to 5 bullets and at least 80 words. Put a number from the result table or FACTS in each
bullet when there is one; when the table and FACTS give fewer numbers, use the other bullets to say what
the result covers (the measure and how it is calculated, the period, the filters or order statuses used),
without adding numbers.
NUMBERS: use ONLY numbers that appear in the result table or in FACTS, copied exactly as written there.
Never compute percentages, gaps, shares or totals yourself; if a fact you want is not listed, leave it out.
NAMES: never name a region, country, category, segment, month or other entity that is not in the result
table or the question.
SCOPE: Describe the scope only from DATA SCOPE and the code of THIS question; do not carry over years, regions
or other conditions from earlier turns unless the code applies them.
Call a difference small only if FACTS show a gap under 5%.
If the table has no numbers, give none. Do not show code.

Example for a single-number result (question "Total profit in 2023?", result 1,234.56; the format only):
**Total profit in 2023 was 1,234.56.**
- The result is the total Profit of every 2023 order in the data scope: 1,234.56.
- It covers only the orders allowed by the active filters and order statuses, so other orders are not counted.
- Shipping_Cost is not part of Profit in this dataset, so profit after shipping would be lower.
**Why it matters:** Profit shows how much of the year's sales the business keeps, which matters more than
revenue alone when judging growth."""

FACTS_HEADER = "FACTS (computed by code — the only numbers you may use besides values in the result table):"

CAPTION_RULE = """\
After the answer, end with exactly one final line in this form:
Caption: <one sentence, max 25 words, states the main takeaway of the chart with one number from the result>"""


def build_answer_messages(question: str, code: str, result_markdown: str, n_rows: int,
                          previous_question: str | None = None, chart_description: str | None = None,
                          filters_text: str | None = None, facts: list[str] | None = None) -> list[dict[str, str]]:
    """Build the messages for the Markdown answer call.

    Args:
        question: The user's question.
        code: The pandas code that produced the result.
        result_markdown: The result table as Markdown (see src.llm.formatting).
        n_rows: Number of rows in the full result.
        previous_question: The previous question in the conversation (context for follow-ups), or None.
        chart_description: The auto-chosen chart (e.g. "bar chart of Revenue by Region, 4 bars"); when given
            the model is asked for a final "Caption:" line.
        filters_text: The applied sidebar filters, or None.
        facts: Fact strings computed from the result (src.llm.facts.compute_facts); None or empty gives "(none)".

    Returns:
        [system, user] chat messages.
    """
    context = f"Previous question (context only): {previous_question.strip()}\n" if previous_question else ""
    scope = f"DATA SCOPE (filters already applied): {filters_text}\n" if filters_text else ""
    chart = f"Chart shown under your answer: {chart_description}\n\n" if chart_description else ""
    fact_lines = "\n".join(f"- {fact}" for fact in facts) if facts else "(none)"
    user = (
        f"{context}{scope}Question: {question.strip()}\n\n"
        f"Code that was run:\n```python\n{code}\n```\n\n"
        f"Result table ({n_rows} rows):\n{result_markdown}\n\n"
        f"{FACTS_HEADER}\n{fact_lines}\n\n"
        f"{chart}Write the answer now."
    )
    system = f"{ANSWER_SYSTEM}\n{CAPTION_RULE}" if chart_description else ANSWER_SYSTEM
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_answer_correction_messages(previous_messages: list[dict[str, str]], previous_output: str,
                                     unsupported: list[str]) -> list[dict[str, str]]:
    """Ask once more for the answer, naming the items the grounding check could not support.

    Args:
        previous_messages: Messages sent in the answer call.
        previous_output: The model's answer (with its Caption line, if any).
        unsupported: Numbers and entity names that are not in the result, FACTS, the question or the filters.

    Returns:
        A new message list (the input list is not modified).
    """
    feedback = (
        "These items in your answer are not in the result table, FACTS, the question or the filters: "
        f"{'; '.join(unsupported)}.\n"
        "Rewrite the whole answer without them, using only numbers from the result table or FACTS and only "
        "names from the result table or the question. Keep the same layout (and the final Caption line if "
        "one was asked for)."
    )
    return [
        *previous_messages,
        {"role": "assistant", "content": previous_output},
        {"role": "user", "content": feedback},
    ]
