# AI-Powered E-Commerce Analytics

A Streamlit web app for exploring a synthetic Global E-Commerce Sales dataset (10,000 orders, 2021–2024).
Users ask questions in plain English; a language model writes pandas code, the code runs in a restricted
sandbox, and the app shows the answer as text, an automatically chosen chart and exportable PDF/Word reports.
It also offers comparative analysis and data storytelling.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

## Run

```bash
streamlit run app.py
```

## Test

```bash
pytest -q
```

## LLM configuration

All LLM settings come from environment variables (`.env` locally, Streamlit Secrets when deployed);
the code talks to any OpenAI-compatible endpoint and never assumes a provider.

| Variable | Purpose |
| --- | --- |
| `LLM_PROVIDER` | `ollama` (default) or `groq`; used for friendly error hints and reporting |
| `LLM_BASE_URL` | Endpoint, default `http://localhost:11434/v1` (Ollama) |
| `LLM_MODEL` | Model id, default `qwen2.5-coder:3b` |
| `LLM_API_KEY` | API key (any text for Ollama); never logged or printed |
| `LLM_TIMEOUT_SECONDS` | Per-call timeout, default 120 |
| `LLM_CONTEXT_TOKENS` | Context size used to warn when a prompt passes 85% of it, default 8192 |
| `GROQ_API_KEY`, `GROQ_MODEL` | Optional second provider for `scripts.compare_models` and `--provider groq` |
| `LLM_REASONING_EFFORT` | Optional, unset by default. For reasoning models only: sent as `extra_body={"reasoning_effort": ...}` (e.g. `low`) |
| `LLM_MIN_MAX_TOKENS` | Optional, unset by default. Raises every request's `max_tokens` to at least this value (hidden reasoning tokens count against it) |
| `GROQ_REASONING_EFFORT` | Reasoning effort for the `GROQ_*` provider, default `low`; the `GROQ_*` provider also uses a 2,000 max-token floor |

- **Ollama (default, local):** `ollama serve`, then `ollama pull qwen2.5-coder:3b`. The code-generation
  prompt is about 1,800 tokens; Ollama's context window must be larger than prompt + 700 output tokens
  (recent Ollama defaults to 4,096; raise `OLLAMA_CONTEXT_LENGTH` if prompts are cut).
- **Groq (deployed):** set `LLM_PROVIDER=groq`, `LLM_BASE_URL=https://api.groq.com/openai/v1`,
  `LLM_MODEL` and `LLM_API_KEY` in Streamlit Secrets (or `.env` locally). Never commit a real key.
  For the reasoning model `openai/gpt-oss-120b` also set `LLM_REASONING_EFFORT=low` and `LLM_MIN_MAX_TOKENS=2000`,
  otherwise hidden reasoning can use up the 700-token budget and the answer is cut off. Leave both unset for
  Ollama and for non-reasoning models (they may reject `reasoning_effort`).

Try it: `python -m scripts.ask "Which region has the highest total profit?"`.

## Sandbox security

LLM-generated pandas code runs in `src/llm/sandbox.py` behind four layers:

1. **AST check:** rejects imports, `global`/`nonlocal`, `while`, async code, classes, any name/attribute/string
   containing `__`, dangerous builtins (`open`, `eval`, `exec`, `getattr`, `type`, `globals`, ...), module names
   (`os`, `sys`, `subprocess`, `socket`, `io`, `pickle`, ...), file I/O and string-evaluation attributes
   (`read_*`, `to_csv`/`to_parquet`/..., `query`, `eval`, `format`, `np.save`/`load`/`fromfile`, `np.lib`, ...)
   and code over 4,000 characters. Every violation is listed.
2. **No builtins:** `exec` gets a small explicit allowlist (`len`, `sum`, `round`, `sorted`, ...; `print` is a no-op).
3. **Data-only namespace:** only a copy of the DataFrame (`df`), `pd` and `np`.
4. **Timeout:** code runs in a daemon thread joined with a 10 s timeout.

Tested attacks (`tests/test_sandbox.py`, all rejected before execution): `import os`, `from os import system`,
`__import__('os')`, `open(...)`, `eval(...)`, `exec(...)`, `getattr(df, 'to_csv')`, `df.to_csv(...)`,
`pd.read_csv(url)`, `np.save(...)`, `df.__class__.__mro__`, `().__class__.__bases__[0].__subclasses__()`,
`'{0.__class__}'.format(df)`, `while True: pass`, `globals()[...]`, `import socket`, `df.query(...)`.

**Honest limits:** in-process Python cannot be fully sandboxed. A denylist may miss an escape route through
pandas/numpy internals; the timeout stops waiting but cannot kill the thread (it runs until it finishes or
the process exits); memory is not capped. The layers make mistakes or casual misuse by the LLM fail safely;
they are not a boundary for hostile multi-user code execution.
