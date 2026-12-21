# AI-Powered E-Commerce Analytics

A Streamlit web app for the capstone "AI-Powered Data Analytics & Visualization Platform". It loads a synthetic
Global E-Commerce Sales dataset (10,000 orders, 2021-2024), shows a filterable dashboard, and lets you ask
questions in plain English: a language model writes pandas code, the code runs in a restricted sandbox, and the
app answers with checked Markdown, an automatically chosen chart and PDF/Word/PNG/SVG exports. Two advanced
features compare any two slices of the data (D5) and write a four-part data story (D6).

**Live app:** https://ai-powered-data-analytics-fyv2oqz4m4nhpv6au2v3og.streamlit.app/

![Overview tab](docs/screenshots/overview.png)
![AI Assistant tab](docs/screenshots/assistant.png)
![Data Story (Advanced tab)](docs/screenshots/data_story.png)

_More chart screenshots: `docs/screenshots/monthly_trend.png`, `grouped_bar.png`, `distribution_box.png`,
`scatter_margin_discount.png`._

## System architecture

![System architecture](docs/architecture_diagram.png)

The raw CSV is loaded and cleaned by the data layer, and the sidebar filters reduce it to one filtered DataFrame.
For each question the LLM generates pandas code, the sandbox checks it and runs it on that data, and the answer is
written and checked against the result before the Streamlit UI shows it.

## Features

- **Task A, data:** validated CSV loading with explicit dtypes, cleaning and a data-quality card (nulls,
  duplicates, formula checks, outliers), a filter/aggregation query engine, and a performance benchmark.
- **Task B, natural-language questions:** plain-English questions become pandas code (LLM), run in a sandbox,
  answered in Markdown with every number checked against the result; 5-turn conversation memory; three preset
  insight reports; a scored 10-question benchmark.
- **Task C, visualisation:** dashboard KPIs, trend, country map, heatmap, distributions, sunburst, scatter and
  drill-down; an auto-selected chart per answer (with override and caption); PDF, Word, PNG and SVG exports.
- **Task D5, comparative analysis:** compare two years, regions, categories, segments and more: KPI table with
  differences, revenue mix, aligned monthly trend, top movers and a checked narrative.
- **Task D6, data storytelling:** a four-section story (overview, trend, drivers, recommendations) built from
  pandas facts, with a chart per section and PDF/Word export.

## Architecture

How one question is answered:

1. **Prompt:** schema, column synonyms, business rules, the sidebar filters, the last 5 turns and the question.
2. **Code generation:** the LLM returns JSON `{columns_used, code}`.
3. **Safety check:** the code's AST is checked against the sandbox rules (no imports, dunders, file or network
   access; see [docs/security.md](docs/security.md)).
4. **Execution:** the code runs on a copy of the filtered DataFrame with only `pd`, `np` and a few safe builtins;
   on an error, or when a "which/highest" question got only a bare label, the LLM gets one retry.
5. **Answer:** the LLM writes Markdown using only numbers from the result table or computed FACTS; every number
   and name is checked, with one corrective re-ask, then unsupported lines are trimmed.
6. **Chart and memory:** a chart is chosen by rules from the result's shape, a caption is checked, and the turn is
   stored in memory and available for export.

One question makes at most 4 LLM calls in total, retries included.

```
app.py                 entry point: page config, sidebar filters, tabs (no business logic)
src/config.py          paths, environment settings, revenue policy
src/data/              loader, schema, cleaning, quality, query_engine (no Streamlit)
src/llm/               llm_client, call_policy, prompts, sandbox, pipeline, answer_step, facts, grounding,
                       label_retry, question_guard, insights, memory
src/viz/               theme, charts, auto_chart, geo, static (Matplotlib) charts for exports
src/export/            PDF (fpdf2) and Word (python-docx) reports
src/features/          comparison (D5), storytelling (D6), shared grounded-narrative check
src/ui/                filters, state, one module per tab
scripts/               data inspection, benchmarks, live checks, doc generators
tests/                 pytest suite (LLM always mocked)
docs/                  data facts, performance, benchmarks, security, samples, screenshots
benchmarks/            10-question benchmark questions, results and history (v1-v3)
```

## Requirements

- Python 3.10 or newer. Tested on Python 3.14.4 locally (WSL2, CPU only). Tested on Streamlit Community Cloud
  (2026-12-13, two full demo runs).
- No GPU needed. An LLM endpoint: a free Groq API key (recommended) or a local Ollama install.

## Setup

```bash
git clone https://github.com/EiaminHassan/AI-Powered-Data-Analytics
cd AI-Powered-Data-Analytics
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then edit .env (see below)
```

`requirements.txt` holds the 11 top-level packages with exact pins; it is what Streamlit Cloud installs and what
a normal install needs. `requirements-lock.txt` pins every package, transitive ones included, as resolved in a
fresh Python 3.14.4 environment: use `pip install -r requirements-lock.txt` for an exact reproduction.

## LLM configuration

All LLM settings come from environment variables: `.env` locally, Streamlit Secrets when deployed. The code
talks to any OpenAI-compatible endpoint and never assumes a provider. Without these settings the app still
loads; the Overview and Explore tabs work and the AI tabs show a setup hint.

### Option A: Groq (recommended)

A free key from <https://console.groq.com/keys>; answers take about 2 s. Set these 7 variables:

```ini
LLM_PROVIDER=groq
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=openai/gpt-oss-120b
LLM_API_KEY=<your-groq-key>
LLM_TIMEOUT_SECONDS=60
LLM_REASONING_EFFORT=low
LLM_MIN_MAX_TOKENS=2000
```

`openai/gpt-oss-120b` is a reasoning model: `LLM_REASONING_EFFORT=low` and `LLM_MIN_MAX_TOKENS=2000` stop hidden
reasoning from using up the answer's token budget. Leave both unset for non-reasoning models.

**Rate limits and the optional fallback model.** On HTTP 429 the app reads the wait time Groq asks for; if it is
20 s or less it shows "Groq rate limit reached — retrying in N s…", waits and retries once. If that fails too and
`LLM_FALLBACK_MODEL` is set, it asks that model once and labels the answer "Answered by fallback model <name>";
otherwise it says "The free Groq tier is busy (rate limit). Wait about a minute and ask again." To choose a
fallback, pick another chat model from <https://console.groq.com/docs/models>. Each model has its own free-tier
limits, so a second model usually still has quota when the first is busy. No fallback model is built in.

### Option B: Ollama (local, no key)

```bash
# install Ollama from https://ollama.com, then:
ollama pull qwen2.5-coder:3b
OLLAMA_CONTEXT_LENGTH=8192 OLLAMA_KEEP_ALIVE=30m ollama serve
```

```ini
LLM_PROVIDER=ollama
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=qwen2.5-coder:3b
LLM_API_KEY=ollama
LLM_TIMEOUT_SECONDS=120
```

- `OLLAMA_CONTEXT_LENGTH=8192`: the code-generation prompt is about 1,800 tokens and a data story about 1,500
  prompt plus up to 1,800 output tokens. Ollama's default context (4,096) can silently cut prompts.
- `OLLAMA_KEEP_ALIVE` keeps the model in memory between questions and avoids the ~60 s cold load.
- Measured on a CPU-only laptop (WSL2, 8 logical CPUs): 25 s median per question in benchmark v3 (36.7 s in v4,
  which ran while other jobs used the CPU), about 50-100 s for a full answer in the app; accuracy 9/10 in v4
  (8/10 in v3) versus 10/10 for Groq in v4 (`benchmarks/results.md`). Use a 3B model at most on 8 GB RAM.

| Variable | Purpose |
| --- | --- |
| `LLM_PROVIDER` | `groq` or `ollama` (used for hints and reporting) |
| `LLM_BASE_URL` | OpenAI-compatible endpoint |
| `LLM_MODEL` | Model id |
| `LLM_API_KEY` | API key (any text for Ollama); never logged, masked in every repr |
| `LLM_TIMEOUT_SECONDS` | Per-call timeout, default 120 |
| `LLM_REASONING_EFFORT`, `LLM_MIN_MAX_TOKENS` | Reasoning models only (see Option A) |
| `LLM_FALLBACK_MODEL` | Optional second model used once after a rate limit; empty = none |
| `LLM_CONTEXT_TOKENS` | Context size for the "prompt close to the limit" warning, default 8192 |
| `GROQ_API_KEY`, `GROQ_MODEL`, `GROQ_REASONING_EFFORT` | Optional, for the scripts' `--provider groq`; when unset and `LLM_PROVIDER=groq`, `LLM_API_KEY` / `LLM_MODEL` are used |

## Run

```bash
streamlit run app.py
```

## Tests and benchmarks

```bash
pytest -q                                     # full suite, LLM mocked, no network
python -m scripts.run_benchmark --provider groq     # 10-question scored benchmark -> benchmarks/results.md
python -m scripts.benchmark_performance       # query timing, CSV vs Parquet -> docs/performance.md
python -m scripts.compare_models              # 5 known-answer questions per provider -> docs/model_comparison.md
python -m scripts.check_column_mapping        # 12 synonym phrasings -> docs/column_mapping.md
python -m scripts.ask "Which region has the highest total profit?"   # one live question end to end
python -m scripts.build_security_doc          # regenerate docs/security.md from the sandbox rules
```

## Dataset

- File: [`data/raw/ecommerce_sales_dataset.csv`](data/raw/ecommerce_sales_dataset.csv), 10,000 rows x 26 columns,
  orders from 2021-01-05 to 2024-12-24; 18 countries in 4 regions, 5 categories, 14 sub-categories, 70 products;
  no nulls or duplicates. Verified facts: [docs/data_facts.md](docs/data_facts.md).
- Source: the course-provided synthetic Global E-Commerce Sales dataset. Licence: not stated.
- **Realised-revenue rule:** cancelled and returned orders still carry Revenue and Profit in the file. By default
  the KPIs and the assistant count only realised orders (Delivered and Processing: 7,235 orders, revenue
  3,845,611.08); the sidebar toggle "Include cancelled & returned orders" switches to all 10,000 orders.
  Profit = Revenue - Cost (shipping cost not included).
- 2024 data thins out sharply after mid-year, so year-over-year comparisons with 2024 mostly reflect coverage.

## Privacy

The data is synthetic: it describes no real persons. `Customer_ID` is a synthetic code, and the dataset holds no
names, contact details or payment data. Only the question, the schema and small result tables are sent to the LLM.

## Security

LLM-generated code runs in a restricted in-process sandbox: AST rules, a builtins allow-list, a data-only
namespace and a timeout. [docs/security.md](docs/security.md) lists every rule, why it exists, its tests and
its honest limits (a timed-out thread cannot be killed). API keys come only from `.env` / Streamlit Secrets, are
never logged and are masked in every repr.

## Deployment (Streamlit Community Cloud)

1. Push the repository to GitHub (`.env` is git-ignored and must never be committed).
2. At <https://share.streamlit.io> choose **Create app**, pick the repository, branch `main` and main file `app.py`.
3. Under **Advanced settings** select **Python 3.14** and paste the secrets in TOML form:
   ```toml
   LLM_PROVIDER = "groq"
   LLM_BASE_URL = "https://api.groq.com/openai/v1"
   LLM_MODEL = "openai/gpt-oss-120b"
   LLM_API_KEY = "<your-groq-key>"
   LLM_TIMEOUT_SECONDS = "60"
   LLM_REASONING_EFFORT = "low"
   LLM_MIN_MAX_TOKENS = "2000"
   # LLM_FALLBACK_MODEL = "<another Groq model id>"
   ```
4. Deploy. Secrets can be changed later under App settings -> Secrets (the app restarts).
5. Free apps sleep after a period without visitors. Open the URL and click the wake-up button a few minutes
   **before** a demo.

## Limitations

- In-process sandbox: it makes LLM mistakes fail safely but is not a boundary for hostile multi-user code; a
  timed-out computation keeps running in its thread.
- The narrative check verifies numbers, names, currency symbols and headings, not meaning. Causal words are
  rewritten as "associated with" clauses (word rules, so an unusual sentence can still read stiffly).
- The Groq free tier rate-limits bursts of questions; the app waits once, can use a fallback model, then asks
  you to wait.
- The local 3B model is slower (tens of seconds) and less accurate (9/10 in benchmark v4) than Groq.
- The off-topic and language checks are simple word rules; unusual phrasing can slip through or, rarely, be
  refused.
- The dataset is synthetic and small; regions and categories differ little, so many comparisons are "similar".

## AI-assisted development

This project was built with Claude Code (an AI coding assistant) working phase by phase under the owner's review:
the owner set the plan, reviewed and verified each phase, and made every Git commit. No chatbot or agent
framework (LangChain, LlamaIndex, PandasAI, Vanna) is used in the app: it calls an OpenAI-compatible API
directly. All AI answers in the app are generated live from the data; none are hard-coded or cached.
