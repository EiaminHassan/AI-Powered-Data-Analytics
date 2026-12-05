# CURRENT_STATUS.md

Last updated: 2026-12-05 (Phase 2 verified PASS WITH MINOR ISSUES; review fixes applied)

## Objective
Build a deployed Streamlit app that meets every marking criterion of the AI-Powered Data Analytics capstone
(Tasks A-D, 8 marks) and supports the report, demo and Q&A (5 marks). See CLAUDE.md for the stack and rules.

## Overall status
Plan approved by owner on 2026-12-05. Phase 1 scaffold built and verified on 2026-12-05 (PASS WITH MINOR ISSUES). Phase 2 built and verified on 2026-12-05 (PASS WITH MINOR ISSUES); review fixes applied the same day.

## Current phase
Phase 3: Data quality, query engine and performance (NOT STARTED).

## Phase tracker
| Phase | Name | Status | Verdict |
|---|---|---|---|
| 1 | Project setup and documentation | Completed — verified PASS WITH MINOR ISSUES (2026-12-05) | PASS WITH MINOR ISSUES |
| 2 | Dataset loading, inspection and schema | Completed — verified PASS WITH MINOR ISSUES (2026-12-05) | PASS WITH MINOR ISSUES |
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
- CSV pre-checked during planning (2026-12-05): 10,000 x 26, no nulls/duplicates, formulas hold; 18 countries, 14 sub-categories, 70 products (PDF said 20/13/65). Reproduced in Phase 2 by `scripts/inspect_dataset.py` (see `docs/data_facts.md`).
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

## Phase 2: files created / changed (2026-12-05)
- `src/config.py`: added `DOCS_DIR` and `REALISED_STATUSES = ("Delivered", "Processing")`.
- `src/data/__init__.py`, `src/data/loader.py`: `EXPECTED_COLUMNS`, `CATEGORICAL_COLUMNS`, `load_dataset()`
  (explicit dtypes, Order_Date -> datetime64, header validation, 12 category columns, one INFO log line; no cleaning).
- `src/data/schema.py`: `ColumnInfo`, `DatasetSchema`, `COLUMN_DESCRIPTIONS`, `BUSINESS_RULES` (verbatim from the Phase 2 brief),
  `build_schema`, `schema_to_dict`, `save_schema`, `load_schema`; samples = top-5 most frequent, ties sorted by text.
- `scripts/__init__.py`, `scripts/build_schema.py`, `scripts/inspect_dataset.py`.
- `tests/test_loader.py` (9 tests after review fixes), `tests/test_schema.py` (6 tests).
- Generated: `data/schema.json`, `docs/data_facts.md`.
- CLAUDE.md: two script commands added to the Commands section.

### Key facts (from docs/data_facts.md)
- 10,000 rows x 26 columns; 0 nulls, 0 duplicate rows, 0 duplicate Order_IDs; Order_Date 2021-01-05 to 2024-12-24.
- 18 countries (4 regions), 5 categories, 14 sub-categories, 70 products; 5,348 customers (1-9 orders, median 2).
- Order_Status: Delivered 6,273; Returned 1,857; Processing 962; Cancelled 908.
  Cancelled + Returned (2,765 orders) still carry revenue 1,438,776.62 and profit 377,787.99.
- Formulas hold for every row (Revenue, Profit = Revenue - Cost, margin); Shipping_Cost is not in Profit.
- Year/Month/Quarter all match Order_Date (calendar quarters); Season: Winter Dec-Feb, Spring Mar-May, Summer Jun-Aug, Fall Sep-Nov.

### Phase 2 checks run on 2026-12-05
- `pytest -q` -> `24 passed in 1.13s` (11 config + 7 loader + 6 schema)
- `python -m scripts.build_schema` -> `Schema written to .../data/schema.json (26 columns, 10000 rows)`
- `python -m scripts.inspect_dataset` -> `Data facts written to .../docs/data_facts.md`
- Determinism: two runs of build_schema give the same sha256 (a188bfc4...); two runs of inspect_dataset also identical.
  `git diff --stat data/schema.json` prints nothing, but the file is untracked, so the hash comparison is the real check.

### Phase 2 review fixes (2026-12-05, after the PASS WITH MINOR ISSUES verdict)
- `scripts/inspect_dataset.py`: generation date removed from `docs/data_facts.md` (reruns are byte-identical);
  integer counts use thousands separators (e.g. 2,687) and money uses 2 dp with separators (describe count is an
  integer; Year stats have no separator); Season summary in calendar order from the season start
  (Winter: Dec, Jan, Feb; Spring: Mar, Apr, May; Summer: Jun, Jul, Aug; Fall: Sep, Oct, Nov). `docs/data_facts.md` regenerated.
- `tests/test_loader.py`: added `test_wrong_column_order_raises` and `test_values_unchanged`
  (Revenue, Profit, Quantity sums equal a plain `pd.read_csv` of the same file).
- `src/data/schema.py`: COLUMN_DESCRIPTIONS (26) and BUSINESS_RULES (7) compared character by character with the
  agreed text: 0 differences, no change made. `data/schema.json` unchanged (sha256 a188bfc4...).
- Fix checks run: `pytest -q` -> `26 passed in 0.96s`; `python -m scripts.inspect_dataset` run twice ->
  sha256 `5aa645f8...` both times (second run leaves the file unchanged).

### Phase 2 known issues
- `scripts/inspect_dataset.py` is 355 lines (over the ~300 guide). Accepted by the owner: it is a single report
  script made of small functions.
- Resolved 2026-12-05: `data/raw/` removed from `.gitignore` so the CSV will be committed (not yet committed; owner does Git).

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
1. Owner reviews the Phase 2 fixes and commits Phase 2.
2. Phase 3: data quality, query engine and performance (not started).
