# CURRENT_STATUS.md

Last updated: 2026-12-05 (Phase 1 verified)

## Objective
Build a deployed Streamlit app that meets every marking criterion of the AI-Powered Data Analytics capstone
(Tasks A-D, 8 marks) and supports the report, demo and Q&A (5 marks). See CLAUDE.md for the stack and rules.

## Overall status
Plan approved by owner on 2026-12-05. Phase 1 scaffold built and verified on 2026-12-05 (PASS WITH MINOR ISSUES).

## Current phase
Phase 2: Dataset loading, inspection and schema (NOT STARTED).

## Phase tracker
| Phase | Name | Status | Verdict |
|---|---|---|---|
| 1 | Project setup and documentation | Completed — verified PASS WITH MINOR ISSUES (2026-12-05) | PASS WITH MINOR ISSUES |
| 2 | Dataset loading, inspection and schema | Not started | - |
| 3 | Data quality, query engine and performance (M2) | Not started | - |
| 4 | LLM client, prompt design and safe text-to-code | Not started | - |
| 5 | Insights, conversation memory and benchmark (M3) | Not started | - |
| 6 | Dashboard, filters and chart suite | Not started | - |
| 7 | AI-driven charts and exports | Not started | - |
| 8 | Advanced features: Compare (D5) and Data Story (D6) | Not started | - |
| 9 | Hardening, full testing and deployment (M4) | Not started | - |
| 10 | Report, demo and submission (M5, M6) | Not started | - |

## Decisions and rationale
- Streamlit + pandas + Plotly: least code, free deployment from GitHub, enough speed for 10,000 rows.
- LLM via OpenAI-compatible API: Ollama `qwen2.5-coder:3b` for local development (WSL 5.8 GiB RAM, 5.3 free idle), Groq free tier for the deployed app. Phase 4 measures speed and accuracy; switch dev to Groq if answers exceed ~60 s or accuracy is clearly worse.
- Task D: D5 Comparative Analysis + D6 Data Storytelling (reuse existing engine and charts; strongest for insight marks). Fallback: D3.
- Benchmark uses 10 questions (satisfies both the "5" in B5 and the "10" in M3 and the report).
- Country map uses our own 18-entry country -> ISO-3 dictionary.
- Hosting: Streamlit Community Cloud.
- Report chart images are made with Matplotlib (Plotly image export needs Chrome on the server).

## Open items (to confirm)
- CSV pre-checked during planning (2026-12-05): 10,000 x 26, no nulls/duplicates, formulas hold; 18 countries, 14 sub-categories, 70 products (PDF said 20/13/65). Phase 2 must reproduce this in `scripts/inspect_dataset.py`.
- Revenue policy (approved with plan): realised revenue (Delivered + Processing) by default, with an all-orders toggle.

## Phase 1: files created
- `app.py` (page config, title, sidebar "Filters" placeholder, 4 placeholder tabs; no logic)
- `src/__init__.py`, `src/config.py` (paths, `.env` loading, frozen `LLMSettings`, `get_llm_settings()`; key excluded from repr)
- `tests/__init__.py`, `tests/test_config.py` (11 tests; CSV not opened)
- `requirements.txt` (11 top-level packages, pinned from `pip freeze`)
- `.env.example`, `.env` (local copy, git-ignored), `.gitignore`, `.streamlit/config.toml`, `README.md` (stub)
- `data/processed/` (empty, git-ignored), `.venv/` (Python 3.14.4)
- Git repo initialised on branch `main`; nothing committed.
- CLAUDE.md: stack line changed from "Python 3.12" to "Python 3.14 locally" (3.14.4 is the only interpreter installed).

Pinned versions: streamlit 1.68.0, pandas 3.1.2, numpy 2.5.5, pyarrow 26.0.1, plotly 7.2.0, matplotlib 3.11.2,
openai 3.65.0, python-dotenv 1.2.4, fpdf2 2.9.0, python-docx 1.2.0, pytest 9.2.0.

## Known issues
- Python 3.14 is used locally. Streamlit Community Cloud must be set to the same version in Advanced settings; confirm it is offered.

## Deferred items (from Phase 1 review, 2026-12-05)
- README: add the Python 3.10+ requirement and Ollama setup notes (Phase 9).
- requirements: pin transitive dependencies for reproducible installs (Phase 9).
- Streamlit Cloud Python version check (Phase 6 smoke deploy).
- Decided: `data/raw/ecommerce_sales_dataset.csv` is committed intentionally (not git-ignored).

## Tests and verification
Phase 1 checks run on 2026-12-05:
- `python --version` -> Python 3.14.4
- `pip install -r requirements.txt` -> exit 0, no errors
- `pytest -q` -> `11 passed in 0.02s`
- Headless app: `/_stcore/health` -> `ok`; `/` -> HTTP 200; process stopped by `timeout` (exit 124), port 8501 free afterwards
- Streamlit AppTest run of `app.py`: no exceptions; 4 tabs Overview/Explore/AI Assistant/Advanced; sidebar header "Filters"
- `git check-ignore .env .venv data/processed` -> all three printed

## Next tasks
1. Owner makes the first commit of Phase 1.
2. Phase 2: dataset loading, inspection and schema (the CSV is already in `data/raw/`).
