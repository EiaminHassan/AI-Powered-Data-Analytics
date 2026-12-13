# CLAUDE.md: AI-Powered Data Analytics

Permanent guide for Claude Code. Keep it short and stable. Progress goes in CURRENT_STATUS.md, not here.

## Start of every session
1. Read this file.
2. Read `CURRENT_STATUS.md` and work only on the phase and task it names.
3. Read `HANDOFF.md` if it exists and is newer than CURRENT_STATUS.md.
4. Do not read or analyse `PROJECT_CONTEXT.md` unless the owner explicitly asks.

## Project purpose
A Streamlit web app for the capstone "AI-Powered Data Analytics & Visualization Platform" (13 marks).
It loads the synthetic Global E-Commerce Sales dataset (`data/raw/ecommerce_sales_dataset.csv`, 10,000 rows x 26 columns, 2021-2024;
18 countries, 5 categories, 14 sub-categories, 70 products, no nulls or duplicates; verified facts in `docs/data_facts.md`),
lets users ask questions in plain English, has an LLM generate pandas code, runs that code in a sandbox,
and shows the answer as Markdown, an auto-selected chart and exportable PDF/Word reports.
Advanced features: D5 Comparative Analysis and D6 Data Storytelling.

## Stack (do not add to this without the owner's approval)
- Python 3.14 locally (3.10+ required); select the same version in Streamlit Cloud Advanced settings at deploy time. Virtual env in `.venv/`
- Streamlit (UI), pandas + pyarrow (data), Plotly (interactive charts), Matplotlib (static images for exports)
- `openai` client pointed at an OpenAI-compatible endpoint, configured only via environment variables:
  local dev = Ollama 3B model (`LLM_PROVIDER=ollama`, `LLM_BASE_URL=http://localhost:11434/v1`; no 7B+, WSL has 5.8 GiB RAM), deployed = Groq free tier (`LLM_PROVIDER=groq`, key in Streamlit Secrets).
  Code must work identically with both; never assume a specific provider in business logic.
- fpdf2 (PDF), python-docx (Word), pytest (tests)
- Forbidden: LangChain, LlamaIndex, Vanna, PandasAI or any chatbot/agent framework; dashboard templates; DuckDB or any database server; GPU-only models; paid services.

## Architecture
- `app.py`: entry point, page config, sidebar filters, tabs. No business logic.
- `src/config.py`: paths, env settings, revenue policy.
- `src/data/`: loader, schema, cleaning, quality, query_engine. Must not import Streamlit.
- `src/llm/`: llm_client, prompts, synonyms, sandbox, pipeline, insights, memory. Must not draw charts.
- `src/viz/`: theme, charts, geo, auto_chart, static_charts.
- `src/export/`: pdf_report, docx_report.
- `src/features/`: comparison (D5), storytelling (D6).
- `src/ui/`: filters and one module per tab (overview, explore, assistant, advanced).
- `tests/`, `scripts/`, `benchmarks/`, `docs/` as named.

Question flow: prompt (schema + synonyms + business rules + last 5 turns + question) -> LLM returns JSON {columns_used, code}
-> AST safety check -> exec in restricted namespace (df copy, pd, np, safe builtins; answer stored in `result`)
-> on error, one retry with the error message -> LLM writes Markdown answer + one-sentence caption -> auto chart -> memory.

## Sandbox rules (security-critical, never weaken)
- Reject any Import/ImportFrom, names or attributes starting with `__`, calls to open, eval, exec, compile, getattr, setattr, delattr, globals, locals, vars, input, breakpoint, `__import__`.
- Reject attribute calls named `read_*`, `to_csv`, `to_pickle`, `to_parquet`, `to_excel`, `to_json`, `to_html`, `to_sql`, `eval`, `query` and any reference to os, sys, subprocess, socket, requests, urllib, pathlib, shutil.
- `__builtins__` is an explicit small allowlist. The namespace holds only a copy of the filtered DataFrame `df`, `pd` and `np`.
- Every new rule gets a test in `tests/test_sandbox.py`.

## Coding conventions
- Every module starts with a docstring; every public function has a docstring with Args/Returns.
- Small focused functions; type hints; no duplicated logic; no giant files (split above about 300 lines).
- Use the real CSV header names exactly as recorded in `docs/data_facts.md`.
- Business rules: Profit = Revenue - Cost (Shipping_Cost is NOT included); Quarter = calendar quarter; Season = northern-hemisphere months.
  Cancelled and Returned orders carry Revenue/Profit; KPIs follow the revenue policy in `src/config.py`.
- pandas 3.x: text columns load as the `str` dtype; convert low-cardinality columns to `category` explicitly.
- Never hardcode API keys. Read from environment / `st.secrets`. `.env` is git-ignored; keep `.env.example` current.
- Never hardcode or cache LLM answers in the app. Mocks are allowed only in tests.
- All charts use `src/viz/theme.py`: title, axis labels, tooltips, consistent colours.

## Commands
```bash
cd "/home/eiamin/projects/AI Powered Data Analytics"
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
pytest -q
python -m scripts.build_schema      # regenerate data/schema.json
python -m scripts.inspect_dataset   # regenerate docs/data_facts.md
python -m scripts.run_sample_queries     # run the 5 M2 queries, write docs/sample_queries.md
python -m scripts.benchmark_performance  # timing + CSV vs Parquet, write docs/performance.md
python -m scripts.ask "question" [--provider ollama|groq] [--region R] [--year Y] [--all-statuses] [--export DIR]  # one live question end to end (filters as in the app; --export writes sample PDF/DOCX/PNG/SVG)
python -m scripts.check_column_mapping [--provider ...]  # 12 synonym phrasings, write docs/column_mapping.md
python -m scripts.compare_models         # 5 known-answer questions per provider, write docs/model_comparison.md
python -m scripts.run_benchmark [--provider ollama|groq|all]  # 10-question scored benchmark, write benchmarks/results.md
```

## Testing and verification
- Write or update tests for every module you change; LLM calls are mocked in unit tests.
- Live LLM checks live in `scripts/` and are run on request.
- Report real command output. Never claim a test passed without running it. Mark anything not run as UNVERIFIED.

## Rules for each phase
- Work only on the current phase in CURRENT_STATUS.md. Do not build future phases or refactor unrelated code.
- Do not add dependencies beyond the stack without asking.
- Never run `git commit` or `git push`. The owner does all Git operations.
- Never print, log or paste secret values; reviewers verify keys by presence/length only.
- At the end of a phase: run tests, update CURRENT_STATUS.md (completed work, test results, known issues, next task), and summarise changed files.
- If something is ambiguous, stop and ask rather than guess.

## HANDOFF.md procedure
When the owner says the session is long, a limit is near, "prepare a handoff" or "continue in a new session":
create or update `HANDOFF.md` with exactly these sections:
1. The Goal  2. Where Things Stand  3. Files Involved  4. What Changed  5. What Failed and Why  6. Next Step.
Separate verified work, unverified work, in-progress work, not-started work and known failures.
Update CURRENT_STATUS.md in the same step, and end with a one-paragraph prompt the owner can paste into a new session.
