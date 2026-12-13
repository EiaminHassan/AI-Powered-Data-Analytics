"""Cheap checks on a question before any LLM call: too long, not English, or clearly off-topic.

The checks are deterministic word/character rules, so a refused question costs no LLM call and the refusal is
always the same polite text that points back to the dataset. They are deliberately narrow (explicit creative or
general-knowledge requests, non-Latin script, two or more common Spanish/French/German/Portuguese words and more
than twice as many of them as English ones) so that short follow-ups such as "and for 2023?" are never refused.
"""

from __future__ import annotations

import re

MAX_QUESTION_CHARS = 1_000
EXAMPLE = "e.g. \"Which region has the highest profit?\" or \"Monthly revenue trend in 2023\""
TOO_LONG_MESSAGE = (f"Your question is too long ({{n:,}} characters; the limit is {MAX_QUESTION_CHARS:,}). "
                    "Please ask one short question about the sales data.")
NOT_ENGLISH_MESSAGE = ("Sorry, I can only answer questions in English about the e-commerce sales dataset "
                       f"(orders, revenue, profit, products, customers, regions). Try {EXAMPLE}.")
OFF_TOPIC_MESSAGE = ("Sorry, I can only help with questions about the e-commerce sales dataset (orders, revenue, "
                     f"profit, products, customers, regions, 2021-2024). Try {EXAMPLE}.")

_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_OFF_TOPIC_RE = re.compile(
    r"\b(?:write|compose|create|generate|tell|sing)\b[^.?!]{0,40}\b(?:poems?|poetry|songs?|lyrics|jokes?|stor(?:y|ies)|"
    r"essays?|haikus?|limericks?|raps?|novels?)\b"
    r"|\b(?:weather|recipe|horoscope|lottery|bitcoin price|stock price|capital of|who (?:won|is the president))\b"
    r"|\b(?:who|what) are you\b|\btranslate\b|\bhomework\b",
    re.IGNORECASE,
)
_FOREIGN_WORDS = frozenset({
    "el", "los", "las", "una", "cuál", "cual", "qué", "cuántos", "cuantos", "ventas", "por", "tiene", "más", "región",
    "le", "les", "des", "quel", "quelle", "quels", "est", "combien", "ventes", "dans", "avec", "pour",
    "der", "die", "das", "welche", "welcher", "wie", "viele", "hat", "ist", "und", "umsatz", "nach",
    "qual", "quais", "quantos", "vendas", "tem", "não", "maior",
})
_ENGLISH_WORDS = frozenset({
    "the", "what", "which", "how", "is", "are", "was", "of", "in", "by", "and", "for", "show", "top", "total",
    "average", "revenue", "profit", "orders", "sales", "per", "most", "highest", "lowest", "me", "list", "give",
    "region", "category", "country", "year", "month", "customers", "products", "trend", "compare", "versus",
})


def _non_latin_share(text: str) -> float:
    """Share of letters outside the Latin script (Cyrillic, Arabic, CJK, Bengali, ...)."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for ch in letters if ord(ch) > 0x024F) / len(letters)


def _looks_non_english(question: str) -> bool:
    """Mostly non-Latin letters, or >= 2 common foreign words and more than twice as many as English ones."""
    if _non_latin_share(question) > 0.3:
        return True
    words = [w.lower() for w in _WORD_RE.findall(question)]
    foreign = sum(1 for w in words if w in _FOREIGN_WORDS)
    english = sum(1 for w in words if w in _ENGLISH_WORDS)
    return foreign >= 2 and foreign > 2 * english


def screen_question(question: str) -> str | None:
    """Return a polite refusal for a question the assistant should not send to the LLM, else None.

    Args:
        question: The user's question.

    Returns:
        The refusal text (too long, not English, or off-topic), or None when the question may be answered.
    """
    text = question.strip()
    if len(text) > MAX_QUESTION_CHARS:
        return TOO_LONG_MESSAGE.format(n=len(text))
    if _looks_non_english(text):
        return NOT_ENGLISH_MESSAGE
    if _OFF_TOPIC_RE.search(text):
        return OFF_TOPIC_MESSAGE
    return None
