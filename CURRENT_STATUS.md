# CURRENT_STATUS.md

Last updated: 2026-12-13 (Phase 9 completed and live verified; milestone M4 reached; next: Phase 10; 593 passed, 1 skipped)

## Objective
Build a deployed Streamlit app that meets every marking criterion of the AI-Powered Data Analytics capstone
(Tasks A-D, 8 marks) and supports the report, demo and Q&A (5 marks). See CLAUDE.md for the stack and rules.

## Overall status
Plan approved by owner on 2026-12-05. Phase 1 scaffold built and verified on 2026-12-05 (PASS WITH MINOR ISSUES). Phase 2 built and verified on 2026-12-05 (PASS WITH MINOR ISSUES); review fixes applied the same day. Phase 3 built and verified on 2026-12-06 (PASS WITH MINOR ISSUES); Task A complete, milestone M2 reached. Phase 4 built and verified on 2026-12-06 (PASS WITH MINOR ISSUES); review fixes applied the same day. Phase 5 built and verified on 2026-12-06 (PASS WITH MINOR ISSUES); review fixes applied 2026-12-07; Task B complete, milestone M3 reached. Phase 6 built and verified on 2026-12-07 (PASS WITH MINOR ISSUES); chart polish fixes applied the same day. Phase 7 built on 2026-12-07 (C3, C4), verified PASS WITH MINOR ISSUES and committed; review fixes applied the same day, awaiting owner verification. Phase 8 (D5 Comparative Analysis, D6 Data Storytelling) built on 2026-12-07 and verified PASS WITH MINOR ISSUES (commit 90cc849); cleanup fixes applied 2026-12-13. Phase 9 (hardening, full testing, deployment readiness, M4) built on 2026-12-13 and verified PASS WITH MINOR ISSUES; review fixes applied the same day; live verified on Streamlit Community Cloud the same day (two full demo runs); milestone M4 reached.

## Current phase
Phase 10: Report, demo and Q&A (M5, M6). Not started.
Previous: Phase 9 completed and live verified on Streamlit Community Cloud (2026-12-13, two full demo runs); milestone M4 reached.

## Phase tracker
| Phase | Name | Status | Verdict |
|---|---|---|---|
| 1 | Project setup and documentation | Completed — verified PASS WITH MINOR ISSUES (2026-12-05) | PASS WITH MINOR ISSUES |
| 2 | Dataset loading, inspection and schema | Completed — verified PASS WITH MINOR ISSUES (2026-12-05) | PASS WITH MINOR ISSUES |
| 3 | Data quality, query engine and performance (M2) | Completed — verified PASS WITH MINOR ISSUES (2026-12-06) | PASS WITH MINOR ISSUES |
| 4 | LLM client, prompt design and safe text-to-code | Completed — verified PASS WITH MINOR ISSUES (2026-12-06) | PASS WITH MINOR ISSUES |
| 5 | Insights, conversation memory and benchmark (M3) | Completed — verified PASS WITH MINOR ISSUES (2026-12-06) | PASS WITH MINOR ISSUES |
| 6 | Dashboard, filters and chart suite | Completed — verified PASS WITH MINOR ISSUES (2026-12-07) | PASS WITH MINOR ISSUES |
| 7 | AI-driven charts and exports | Completed — verified PASS WITH MINOR ISSUES; review fixes applied, awaiting verification (2026-12-07) | PASS WITH MINOR ISSUES |
| 8 | Advanced features: Compare (D5) and Data Story (D6) | Verified: PASS WITH MINOR ISSUES (commit 90cc849) | PASS WITH MINOR ISSUES |
| 9 | Hardening, full testing and deployment (M4) | Completed — live verified (2026-12-13); M4 reached | PASS WITH MINOR ISSUES |
| 10 | Report, demo and submission (M5, M6) | Not started | - |

## Decisions and rationale
- Streamlit + pandas + Plotly: least code, free deployment from GitHub, enough speed for 10,000 rows.
- LLM via OpenAI-compatible API: Ollama `qwen2.5-coder:3b` for local development (WSL 5.8 GiB RAM, 5.3 free idle), Groq free tier for the deployed app. Phase 4 measures speed and accuracy; switch dev to Groq if answers exceed ~60 s or accuracy is clearly worse.
- Model decision (2026-12-06, after Phase 4 review): Dev: Ollama qwen2.5-coder:3b (5/5, 11.4 s median). Deployed: Groq openai/gpt-oss-120b with reasoning_effort=low.
- Task D: D5 Comparative Analysis + D6 Data Storytelling (reuse existing engine and charts; strongest for insight marks). Fallback: D3.
- Benchmark uses 10 questions (satisfies both the "5" in B5 and the "10" in M3 and the report).
- Country map uses our own 18-entry country -> ISO-3 dictionary.
- Hosting: Streamlit Community Cloud.
- Report chart images are made with Matplotlib (Plotly image export needs Chrome on the server).
- Phase 7 (owner decision, 2026-12-07): the AI Assistant uses exactly the dashboard's filtered frame (same apply_filters).
  By default that is realised orders only, so unqualified questions ("total revenue") now answer on realised orders, matching
  the dashboard KPIs. Questions that already ask for realised figures give the same answer as before (regression test).

## Open items (to confirm)
- CSV pre-checked during planning (2026-12-05): 10,000 x 26, no nulls/duplicates, formulas hold; 18 countries, 14 sub-categories, 70 products (PDF said 20/13/65). Reproduced in Phase 2 by `scripts/inspect_dataset.py` (see `docs/data_facts.md`).
- Revenue policy (approved with plan): realised revenue (Delivered + Processing) by default, with an all-orders toggle.
- Closed 2026-12-07: "all-orders default for the LLM" — the assistant now follows the sidebar toggle (see Decisions).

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

## Phase 3: files created / changed (2026-12-06)
- `src/config.py` (constants only): `FORMULA_TOLERANCE = 0.02`, `IQR_MULTIPLIER = 1.5`, `LARGE_DATASET_ROWS = 1_000_000`,
  `CSV_CHUNK_SIZE = 200_000`, `QUERY_TARGET_MS = 500.0`.
- `src/data/cleaning.py`: `CleaningStep`, `CleaningReport.to_dict()`, `clean_dataset(df)` (works on a copy) with 5 steps:
  standardise_text, validate_dates (re-derives Year/Month/Quarter/Season from Order_Date on mismatch),
  validate_formulas (adds `Formula_OK`, never overwrites), flag_outliers (adds `Is_Outlier`: Revenue or Profit IQR outlier),
  add_policy_flag (adds `Is_Realised`). Shared helpers `iqr_bounds`, `iqr_outlier_mask`.
- `src/data/quality.py`: `QualityReport`, `profile_dataset`, `quality_summary`, `report_to_dict`; IQR outliers on 9 measures.
- `src/data/query_engine.py`: `aggregate` (mode a), `filtered_aggregate` (mode b), `apply_filters`; metrics count/sum/mean/min/max;
  ValueError on unknown columns/metrics, empty group_by, sum/mean on non-numeric; empty result keeps the columns;
  INFO log `query=<mode> rows_in=.. rows_out=.. elapsed_ms=..` and `attrs["elapsed_ms"]`.
- `src/data/loader.py`: `count_data_rows` (byte scan) and `load_dataset(path, large_threshold, chunk_size)`; above the threshold
  the CSV is read with `chunksize` and concatenated (same dtypes). Default behaviour unchanged; log line now says single/chunked read.
- `scripts/run_sample_queries.py` (defines `SAMPLE_QUERIES` Q1-Q5, writes `docs/sample_queries.md`, no run date).
- `scripts/benchmark_performance.py` (writes `docs/performance.md`; Parquet to `data/processed/ecommerce_sales.parquet`).
- `tests/test_cleaning.py` (9), `tests/test_quality.py` (6), `tests/test_query_engine.py` (14).
- Generated: `docs/sample_queries.md`, `docs/performance.md`. CLAUDE.md: two script commands added.

### Phase 3 checks run on 2026-12-06
- `pytest -q` -> `55 passed in 3.55s` (26 earlier + 29 new).
- `python -m scripts.run_sample_queries` -> all 5 queries ran; elapsed 4.72 / 5.61 / 5.48 / 5.02 / 5.44 ms;
  Q1-Q5 values match the hand-checked numbers (also asserted in tests).
- `python -m scripts.benchmark_performance` (final run) -> Q3 cold 6.22 ms; warm min 4.45, **median 5.01**, p95 6.43, max 8.81 ms
  -> PASS against the 500 ms target. CSV 1.86 MB / 33.39 ms load; Parquet 0.52 MB / 9.40 ms load; both 1.12 MB in memory.
  Memory with category dtypes 1.12 MB vs str 2.83 MB vs object 7.53 MB.
- `git check-ignore data/processed/*.parquet` -> `data/processed/ecommerce_sales.parquet` (ignored).
- Cleaning on the real file: text 0, dates 0, formula failures 0 rows; Is_Outlier 1,536 rows (Revenue 1,177, Profit 1,351);
  Is_Realised 7,235. Quality: 0 missing, 0 duplicates; outliers Unit_Price 1,327, Quantity 223, Discount 0, Revenue 1,177,
  Cost 1,213, Profit 1,351, Profit_Margin_% 395, Shipping_Cost 0, Shipping_Days 0 (6 columns, 5,686 flags).

### Phase 3 notes and known issues
- Timings vary between runs (a few ms); docs/performance.md and docs/sample_queries.md change on every rerun for that reason only.
- PASS/FAIL is judged on warm p95 (stricter than median).
- `load_dataset` gained a `chunk_size` argument (not in the brief) so the test can force several chunks on the 10k-row file.
- `count_data_rows` counts physical lines; a quoted field containing a newline would be over-counted (only affects the threshold choice).
- The data-quality card UI is Phase 6 (not built).

### Phase 6 notes
- Quality card: profile the raw (pre-cleaning) frame so it shows 26 columns; show the cleaning steps separately;
  compute total missing % from raw null counts, not rounded per-column values.

## Phase 6: files created / changed (2026-12-07) — criteria C1, C2, A3.3
- New `src/viz/`: `theme.py` (Plotly Safe palette, "Blues" sequential, RdBu only for correlations; fixed REGION_COLORS /
  CATEGORY_COLORS; `style_figure()` used by every chart; money hover `,.2f`, percentages `.1f`; `empty_figure()`),
  `geo.py` (COUNTRY_TO_ISO3, 18 countries; `to_iso3()` raises ValueError listing unmapped names), `stats.py`
  (`margin_pct()`, `fit_ols()` with polyfit + 95% mean-prediction band), `charts.py` (a-e) and `charts_extra.py` (f-h,
  re-exported by `charts.py`; split to stay under ~300 lines).
- Chart suite (all pure, all handle an empty frame with "No data for these filters"):
  a. `trend_dual_axis` monthly Revenue bars + margin % line on a secondary axis;
  b. `country_map` choropleth (ISO-3, Blues) + scatter_geo bubble layer; metric Revenue / Profit / Orders; hover: country,
     revenue, profit, orders, margin;
  c. `correlation_heatmap` Pearson r of 9 measures, RdBu centred on 0, -1..1, values 2 dp;
  d. `distribution` box or histogram, optional split;
  e. `sunburst` Region > Country or Category > Sub_Category > Product_Name, size = Revenue, colour = margin %;
  f. `scatter_regression` sample of 2,000 points (random_state=42), OLS line + 95% band on all rows, slope/intercept/r/n in
     the legend and title (full data: slope -110.43, intercept 43.17, r -0.83, n 10,000);
  g. `drilldown_bar` Category -> Sub_Category -> top 15 products, split by a column, group/stack;
  h. `animated_region_bar` Region revenue per Year-Quarter, 16 frames 2021-Q1..2024-Q4, fixed y-range, zero-filled.
- New `src/ui/filters.py` (FilterState; empty list = all; `apply_filters` reuses `query_engine.apply_filters`; `describe_filters`;
  sidebar: Years, Regions, Countries (limited to selected regions; stale picks dropped), Categories, Customer segments,
  toggle "Include cancelled & returned orders" (default off), "Reset filters"; "Showing N of 10,000 orders").
- New `src/ui/quality_card.py` (`build_quality_card` profiles the RAW 26-column frame; missing % = raw null cells / all cells;
  rows, columns, missing %, duplicate rows, duplicate Order_IDs, outlier table, cleaning-steps expander).
- New `src/ui/tab_overview.py` (6 KPIs labelled "realised"/"all orders", `compute_kpis()`, quality card, charts a and b) and
  `src/ui/tab_explore.py` (charts c-h with controls).
- `src/ui/state.py`: cached `load_raw_data()`, `load_clean_data()`, `get_quality_card()`; `load_app_data()` now reuses them
  (same output, AI Assistant unchanged); secrets bridge `copy_secrets_to_env()` + cached `bridge_secrets()` (root string secrets
  -> os.environ, existing variables win, only the count is logged).
- `get_llm_settings()` already read LLM_REASONING_EFFORT and LLM_MIN_MAX_TOKENS (Phase 5); no code change, test added.
- `app.py`: secrets bridge, sidebar filters, filtered frame computed once per rerun, Overview / Explore / AI Assistant / Advanced.
- Tests: new `test_charts.py` (37), `test_filters.py` (9), `test_geo.py` (3), `test_quality_card.py` (3, beyond the brief:
  quality card + secrets bridge); `test_config.py` +1 (reasoning settings from env).
- Streamlit API: `st.plotly_chart(use_container_width=...)` is deprecated in 1.68; `width="stretch"` used everywhere.
- CLAUDE.md unchanged (no new command).

### Phase 6 checks run on 2026-12-07
- `pytest -q` -> `253 passed in 11.64s` (196 earlier + 57 new).
- Streamlit AppTest of `app.py` with interactions (Region Europe, all-statuses toggle, country cleared when region changes,
  drill-down to Laptops, stack, histogram, map metric, scatter X, category filter that removes the drill selection, Reset,
  1-row filter): no exceptions; 8 Plotly charts; defaults show 7,235 orders, revenue 3,845,611.08, margin 27.56%,
  4,513 customers; Europe all orders 2,446.
- `timeout 25 streamlit run app.py --server.headless true --server.port 8503` -> `/_stcore/health` `ok`, `/` HTTP 200; log has
  no errors, tracebacks or deprecation warnings; port free afterwards. (The health check does not execute the script; the
  AppTest run covers that.)
- Smoke deployment: pending owner.

### Phase 6 known issues
- Visual checks in a browser (map bubbles, animation play button, legend overlap) are UNVERIFIED by me; see the owner checklist.
- Money values carry no currency symbol (the dataset does not state a currency).

### Phase 6 polish fixes (2026-12-07, after the PASS WITH MINOR ISSUES verdict)
- `src/viz/theme.py`: `LABELS` (friendly name for every chart column, e.g. `Profit_Margin_%` -> "Profit margin (%)",
  `Unit_Price` -> "Unit price (USD)", `Sub_Category` -> "Sub-category", `Product_Name` -> "Product"), `label(col)` (falls back
  to underscores -> spaces), `short_label(col)` (unit removed, for titles); `style_figure(..., legend_title=)`.
  Labels are used for titles, axis titles, legend titles, hover labels, colour-bar titles and heatmap tick labels in every chart.
- `src/viz/charts.py` `distribution()`: default `kind="box"`; histogram is overlaid (opacity 0.55, 50 bins), x-axis cut at the
  99th percentile with the note "x-axis cut at the 99th percentile (n rows beyond)"; new `log_x` parameter (50 log-spaced bins
  drawn as overlaid bars, because Plotly bins linearly even on a log axis; rows <= 0 left out and counted in the note).
  Discount axes show percentages.
- `trend_dual_axis()`: margin axis `rangemode="tozero"`, `dtick=10`, `ticksuffix="%"`, no decimals; revenue axis `,.0f`;
  x-range from the first to the last month with data (padded half a month so the edge bars are not cut).
- `scatter_regression()` (lives in `src/viz/charts_extra.py`, re-exported by charts.py): horizontal legend below the plot;
  Discount axis `tickformat=".0%"`; equation, r and n rounded to 2 dp ("OLS: y = a - b·x · r = … · n = …").
  `drilldown_bar()` and `animated_region_bar()` also use the labels.
- `src/ui/tab_explore.py`: "Log scale" checkbox (enabled only for histograms); `_safe_select(container: DeltaGenerator, ...)`.
- `src/ui/filters.py`: full Args/Returns docstring for `reset_filters`.
- `tests/test_charts.py`: +18 tests (label names and fallback, heatmap tick labels, box default, histogram clipping note /
  overlay / opacity / 50 bins, log histogram, dual-axis formats including `ticksuffix="%"`, scatter legend and % axis);
  the existing secondary-axis title assertion changed from "Margin (%)" to "Profit margin (%)".

### Phase 6 polish checks run on 2026-12-07
- `pytest -q` -> `271 passed in 11.54s` (253 earlier + 18 new).
- Smoke run of `distribution()` for all 9 numeric columns x {no split, Region, Customer_Segment} x {box, histogram, log
  histogram}: no exceptions.
- `streamlit run app.py --server.headless true --server.port 8599` -> `/_stcore/health` `ok`; log has no errors or tracebacks.
- Streamlit AppTest: default run, then histogram + Log scale: no exceptions; the checkbox is disabled while "box" is selected.
- Visual look in a browser (legend below scatter, clip note placement, log bars): UNVERIFIED by me.

### Phase 6 known issues (after polish)
- (Resolved in the final touch-up: `src/viz/charts.py` was 318 lines; now 211 after moving the distribution chart out.)
- With 2 dp rounding a very small slope shows as 0.00 (e.g. Discount vs Profit: "y = 0.19 - 0.00·x"); r and the line are correct.
- Column pickers in the Explore tab still show raw column names (labels were applied to charts only, as scoped).

### Phase 6 final touch-up (2026-12-07) — charts only; LLM pipeline untouched
- New `src/viz/distribution.py` (moved out of charts.py, re-exported by it; `NUMERIC_COLUMNS` now lives here and
  `charts.CORRELATION_COLUMNS` points to it): box plots of the right-skewed money measures (`LOG_DEFAULT_COLUMNS` = Revenue,
  Cost, Shipping_Cost, Unit_Price) default to a log y-axis (`distribution(..., log_y=None)`; `default_log_scale()`), with the
  caption "Log scale: <measure> is right-skewed" (Revenue: "Log scale: revenue is right-skewed") and "(log scale)" in the
  axis title. Profit is not in the list, and `can_use_log()` keeps ANY column with values <= 0 linear even if log is
  requested. `layout.meta["log_y"]` records the scale used.
- `src/ui/tab_explore.py`: the "Log scale" checkbox now works for both kinds. Box: key per column
  (`dist_log_box_<column>`), default from `default_log_scale()`, disabled when the column has values <= 0 (Profit,
  Discount, Profit margin). Histogram: unchanged (`dist_log`, default off). Changing column resets the box toggle to that
  column's default (Streamlit drops the state of undrawn widgets).
- `src/viz/theme.py`: `style_figure()` lost its `legend_title` parameter; every horizontal legend has an empty title, so
  "Region" no longer collides with the chart title (box, histogram, grouped/stacked bars, trend; the scatter keeps its
  legend below the plot). Callers in distribution.py and charts_extra.py updated.
- `src/viz/charts.py` `trend_dual_axis()`: monthly order count (`Order_ID` count) in each bar's customdata and hover
  ("Orders: n"); new `low_order_note()` + `LOW_ORDER_THRESHOLD = 30`: annotation under the chart naming the MOST RECENT
  month below 30 orders, computed from the data (default filters: "Months with fewer than 30 orders have noisy margins
  (e.g. Dec 2024: 9 orders)"); no note when every month has 30+. `layout.meta["low_order_months"]` = number of such months
  (5 with default filters: Jan, Feb, Mar 2021 and Nov, Dec 2024). The most recent month is named rather than the smallest
  (Jan 2021, 7 orders) because the end-of-chart dip is the one that looks alarming.
- `src/viz/charts_extra.py` `scatter_regression()`: `PERCENT_POINT_COLUMNS = ("Profit_Margin_%",)` gets `ticksuffix="%"`
  on whichever axis it is on, and a "%" after the hover value (`_hover_value()` replaces `_hover_fmt()`).
- Tests (`tests/test_charts.py`, +18): log default for the 4 money measures, exact Revenue caption, log switched off, Profit
  stays linear (default and forced), no histogram log default, no legend title on 6 charts, order count in monthly hover,
  low-order note from data (realised: Dec 2024, 9 orders), note absent / singular, scatter % suffix. One existing assertion
  changed: the box y-axis title is now "Revenue (USD) (log scale)" and the legend title is empty.
- Screenshots (new folder `docs/screenshots/`): `distribution_box.png`, `grouped_bar.png`, `monthly_trend.png`,
  `scatter_margin_discount.png`. Rendered from the same chart functions with the app's default filters (realised orders,
  7,235 rows) via Plotly HTML + headless Windows Chrome (`--screenshot`); not captured from the running Streamlit page, which
  headless Chrome cannot click through to the Explore tab. No new dependency.

### Phase 6 final touch-up checks run on 2026-12-07
- `pytest -q` -> `289 passed in 12.36s` (271 earlier + 18 new).
- Streamlit AppTest: Revenue box log toggle defaults on and enabled; unchecking works; Profit box toggle off and disabled;
  histogram toggle off and enabled; checking it works; no exceptions; 8 Plotly charts.
- App restarted: two stale instances (ports 8501 and 8502) did not stop on SIGTERM and were killed with SIGKILL; one
  instance now runs on port 8501 (`/_stcore/health` `ok`, `/` HTTP 200, log has no errors).
- Screenshots inspected by me: boxes readable on the log axis with the caption; no legend title on box or grouped bar;
  monthly note present under the chart; scatter y-axis ticks read "60% ... -40%".
- Hover text in a real browser (order count, % suffix): checked through the trace templates in tests; not hovered by hand
  (UNVERIFIED visually).

## Phase 7: files created / changed (2026-12-07) — criteria C3, C4
Created:
- `src/viz/auto_chart.py` (317 lines): ChartSpec (kind, x, y, color, reason, note, horizontal, hover); normalise_result
  (Series -> 2 columns, meaningful index reset, integer Year + Month/Quarter merged into "2024-01"/"2024-Q1"); choose_chart rules
  a-f in order (metric; time column + 1-3 measures -> line, optional one category as colour; 2 numeric -> scatter (or >= 20
  rows with a label); 1 category + 1 measure -> bar, top 15 + note above 15 rows, horizontal when labels average > 12 chars;
  1 category + 2-3 same-unit measures -> grouped bar; else table); allowed_overrides; spec_for (override spec); chart_frame (rows
  shared by Plotly and Matplotlib); unit_of (money/percent/count from name tokens); build_figure (dispatches to auto_figures).
- `src/viz/auto_figures.py` (new, not in the brief's list; split to keep auto_chart near 300 lines): Plotly bar/grouped bar,
  line, scatter with theme.style_figure, fixed Region/Category colours, money (",.2f") / percent (".1f%") hovers.
- `src/viz/chart_text.py` (new, not in the brief's list; same reason): format_number, describe_chart ("bar chart of Revenue by
  Region, 4 bars"), fallback_caption ("North America has the highest Revenue (981,620.66 USD) of 4 regions."), chart_title.
- `src/viz/static_charts.py`: Matplotlib (Agg, object API, 150 dpi) bar/line/scatter, table image (first 15 rows), metric
  card; palette from theme via new `theme.mpl_color()`; thousands separators / "%" ticks; to_png_bytes/to_svg_bytes close the figure.
- `src/export/__init__.py`, `src/export/report_content.py` (ReportContent, DatasetMetadata computed from the data,
  ReportSection, build_report_content, filters_summary, markdown_to_blocks, table_cells), `src/export/pdf_report.py` (fpdf2, A4,
  15 mm, header title + date, footer Page X/Y, DejaVu Sans regular/bold/oblique from matplotlib's font folder;
  build_pdf_with_outline returns the parts written), `src/export/docx_report.py` (Heading 1/2, "Light Grid Accent 1" tables
  with bold repeated header row, right-aligned numbers, chart 16 cm, italic caption, Page X of Y fields).
- `src/ui/assistant_widgets.py`: chart area (Chart type selectbox per turn, st.metric / st.dataframe / plotly, italic caption,
  "Auto: <reason>"), per-answer downloads (PDF, Word, Chart PNG, Chart SVG; deferred callables + per-session byte cache;
  answer_<n>_<yyyymmdd-hhmm>.<ext>), "Export whole conversation" (memory turns, max 5).
- Tests: `tests/test_auto_chart.py` (20), `tests/test_static_charts.py` (9), `tests/test_exports.py` (9, 1 skipped without
  pypdf), `tests/test_pipeline_filters.py` (12); +2 in `tests/test_formatting.py`.
- `docs/samples/`: sample_answer.pdf, sample_answer.docx, sample_chart.png, sample_chart.svg (live Ollama answer, default filters).
Changed:
- `src/llm/pipeline.py`: DataScope argument; empty frame -> "No orders match the current filters." without an LLM call;
  after the sandbox: choose_chart + describe_chart passed to the answer prompt; "Caption:" line parsed and stripped; fallback
  caption (caption_source "fallback") when missing, > 40 words, or quoting no number from the result; PipelineResult gains
  chart_spec, caption, caption_source, filters_text, n_rows_in_scope.
- `src/llm/prompts.py`: DataScope, scope_text ("DATA SCOPE: The data you are given is already filtered to: ... Do not re-apply
  these filters." + realised-only line when the toggle is off), FILTERS_CHANGED_NOTE on the question, CAPTION_RULE and chart
  line in the answer prompt. Without a scope the code-generation prompt is unchanged.
- `src/llm/formatting.py`: parse_caption, caption_matches_result. `src/llm/memory.py`: Turn keeps filters_text, caption,
  caption_source, chart_spec, result, n_rows_in_scope; last_filters; history messages show "Filters: ...".
- `src/viz/theme.py`: TEXT_COLOR, MUTED_COLOR, mpl_color(), rgb255(), LABELS["Year_Month"].
- `src/ui/tab_assistant.py` (223 lines): takes the filtered frame + FilterState from app.py, builds the DataScope, shows
  filters under each answer, chart area and downloads, caption source and chart reason in "Code and data". `app.py`: passes them.
- `scripts/ask.py`: --region/--year/--all-statuses (same apply_filters/describe_filters as the app), --export DIR, prints
  chart kind, caption and filters. `CLAUDE.md`: ask command line updated.
- Decision beyond the brief: an LLM caption must quote a number that appears in the result, otherwise the fallback is used.
  Reason: in the live check the 3B model's caption repeated a wrong claim ("June highest ... 82.4% gap").

### Phase 7 checks run on 2026-12-07
- `pytest -q` -> `340 passed, 1 skipped in 22.16s` (289 before + 52 new = 341 collected; the skip is the optional pypdf text test).
- Streamlit AppTest of app.py with a scripted fake LLM: no exceptions; "Chart type" selectbox [Bar, Table]; caption, "Auto: Bar:
  compares 4 regions" and "Filters: All data · realised orders" shown; 6 download buttons; switching to Table made 0 LLM calls;
  a second question with Region=Europe shows its own filters; "Export whole conversation (2 answers, PDF / Word)".
- AppTest with Year 2021 + Canada + Books & Media + VIP (0 realised orders): sidebar "Showing 0 of 10,000 orders", the answer is
  "No orders match the current filters.", 0 LLM calls, no exceptions.
- Export builders called directly (the deferred callables run only on a real click): PDF 53 KB, DOCX 58 KB, PNG, SVG; cache hit.
- Headless app (port 8599): `/_stcore/health` -> ok, `/` -> 200, no errors in the log; stopped afterwards.
- Live checks (Ollama qwen2.5-coder:3b):
  1. "Which region has the highest realised revenue?" -> North America 981,620.66; chart bar; caption (llm) "North America has the
     highest realised revenue, at $981,620.66". With default filters + --export: same answer, 7,235 orders, samples saved.
  2. "Show monthly revenue for 2024" -> line chart. The 3B narrative is wrong (says June highest; January 216,708.74 is). First
     run kept the wrong LLM caption; after the grounding rule the caption is the fallback "Revenue peaks at 216,708.74 USD in Jan
     across 12 month values."
  3. "Relationship between discount and profit margin" -> scatter: the code returned mean margin per discount level (9 rows,
     2 numeric columns, no time column), so rule c applies; Discount is not time-like, so line is not offered.
  4. --region Europe "Which country has the highest revenue?" -> Italy 213,350.05 (pandas check: Italy 213,350.05, France
     198,277.57). Filters line "Region: Europe · realised orders (1,771 orders)". The 3B answer invented Germany/France figures
     not in the 1-row result.
- Visually inspected (PNG): bar, horizontal top-15 bar, line (month names), scatter, table image, metric card, sample_chart.png.
- UNVERIFIED: the PDF layout by eye (no PDF renderer in WSL; structure checked by the outline test and the DOCX by python-docx);
  clicking the download buttons in a real browser; hover formats in the browser.

### Phase 7 known issues
- The 3B model sometimes writes wrong or invented numbers in the narrative (checks 2 and 4, and "85.3%" in the sample "Why it
  matters"). Captions are protected by the grounding rule; narratives are not. Groq was not run in this phase.
- The 3B model usually writes the caption line, but ungrounded captions fall back to the data caption (shown as "caption source:
  fallback" in "Code and data").
- Conversation export uses each turn's auto chart (per-answer overrides apply to the per-answer downloads only).
- A one-row category result is drawn as a single bar (rule d); a one-row result such as "top 1 country" is a thin chart.
- `src/viz/auto_chart.py` is 317 lines and `src/llm/pipeline.py` 302 (slightly above the ~300 guide).
- Code is kept in ReportSection.code but is not printed in the PDF/Word reports.

### Phase 7 review fixes (2026-12-07, after the PASS WITH MINOR ISSUES verdict)
Created:
- `src/llm/facts.py`: compute_facts(result, question) (pure pandas, result only). Category + value: count, top, runner-up,
  gap (absolute and % of the runner-up; percentage points for % measures), bottom, total, top share, top-3 share (shares only
  for non-negative money/count measures), highest of up to 2 other measures. Time series: count, first/last, highest/lowest,
  change first -> last, largest consecutive change, total. Scalar: the value. Money 2 dp with separators, % 1 dp; each fact
  names its scope ("... of the 5 countries in this result"). verify_narrative(md, result, facts, question, filters_text).
- `src/llm/grounding.py`: number/entity extraction and matching used by verify_narrative, the trimmer and the caption check.
  Numbers (with $, USD, %) match a result cell, a fact number or a question number after rounding to the shown precision
  (% numbers may also match a 0-1 ratio x 100); years 2021-2024 and bare counts <= 31 are always accepted. Entities =
  Region, Country, Category, Sub_Category, Customer_Segment, Order_Status values from schema.json + month names; OK when in
  the result, question or filters (statuses also OK when the scope says realised orders; months OK when the result has them).
- `src/llm/narrative_trim.py`: drops unsupported bullets and sentences, replaces an unsupported headline with the data
  caption, appends "_Some statements were removed because they could not be checked against the result table._".
- `src/llm/answer_step.py` (moved out of pipeline.py): chart choice, FACTS in the prompt, check, ONE corrective re-ask of
  the answer step only, trim; check_status "verified" / "corrected" / "trimmed"; caption kept only if short, quoting a result
  number AND passing the number/entity check, else the fallback caption. timed_call() records step, prompt_tokens,
  completion_tokens (API usage field) and seconds for every LLM call (codegen, codegen retry, answer, answer re-ask).
- `src/viz/units.py` (moved out of auto_chart.py): unit_of, plural and the unit word sets (re-exported by auto_chart).
- `benchmarks/history/v2/`: copy of the v2 results; the report now compares v2 -> v3.
- Tests: `tests/test_facts.py` (9), `tests/test_grounded_pipeline.py` (9).
Changed:
- `src/llm/prompts.py`: answer prompt lists "FACTS (computed by code — the only numbers you may use besides values in the
  result table)"; rules: never compute percentages, gaps, shares or totals; never name an entity not in the table or
  question; leave out facts that are not listed; 3-5 bullets and 80+ words, extra bullets describe scope without numbers;
  one worked example answer (format only). build_answer_correction_messages() for the re-ask.
- `src/llm/pipeline.py` (235 lines): PipelineResult gains facts, check_status, check_issues, llm_calls; uses answer_step.
- `src/llm/formatting.py`: column_kind / format_cell / format_table / streamlit_number_formats. Year, Month, Quarter, Week,
  Day, *_ID and integer columns all in 1900-2100 or 1-12 -> no separators ("2024"); money 2 dp with separators; % 1 dp;
  counts with separators. Used by the PDF/Word tables (table_cells), the table image, and st.dataframe via
  `assistant_widgets.show_dataframe` (NumberColumn "%d", "%,.2f", "%.1f%%", "%,d"). The Markdown table sent to the LLM
  no longer shows Year as "2,024" (other cells unchanged).
- `src/data/schema.py` + `data/schema.json`: new `values` list per categorical column with <= 20 values (all 18 countries,
  14 sub-categories...); nothing else in schema.json changed; prompts still use the 5 samples.
- `src/llm/memory.py` (Turn.check_status), `src/export/report_content.py` (method note: "Narrative check: Q1 verified ..."),
  `src/ui/tab_assistant.py` ("Code and data": narrative check + first-answer issues + LLM calls line; formatted tables).
- Nits: `scripts/ask.py` always runs on the app's filters (default realised orders; --region/--year/--all-statuses) and
  prints the check status and LLM calls; `auto_figures.hover_format` Args; `docx_report._repeat_header(row: _Row)`;
  `auto_chart.py` 317 -> 286 lines, `pipeline.py` 302 -> 235 lines (helpers moved, behaviour unchanged).
- `scripts/run_benchmark.py`: baseline v2, records check_status/check_issues/llm_calls per question.

### Phase 7 review-fix checks run on 2026-12-07
- `pytest -q` -> `358 passed, 1 skipped` (340 before + 18 new; skip = optional pypdf test).
- Streamlit AppTest of app.py with a scripted fake OpenAI client: no exceptions; an ungrounded answer re-asked once then
  trimmed ("Narrative check: trimmed (first answer had unsupported: 77.7%, Germany)"), headline kept, note shown; LLM calls
  line shown; a Year/Revenue result rendered; all scripted replies used (no extra call).
- Benchmark v3 (final code, live): `python -m scripts.run_benchmark --provider ollama` and `--provider groq`:

| Provider | Accuracy v2 -> v3 | Completeness v2 -> v3 | Format v2 -> v3 | Median s v2 -> v3 |
| --- | --- | --- | --- | --- |
| groq / openai/gpt-oss-120b | 10/10 -> 10/10 | 20/20 -> 20/20 | 14/20 -> 20/20 | 1.6 -> 1.8 |
| ollama / qwen2.5-coder:3b | 8/10 -> 8/10 | 19/20 -> 19/20 | 17/20 -> 20/20 | 20.4 -> 25.2 |

  Check status: Ollama 9 verified, 1 trimmed (Q6); Groq 8 verified, 1 corrected (Q6), 1 trimmed (Q9). The first v3 attempt (FACTS
  rules only) dropped format to 11/20 on both providers (answers of 26-59 words, below the scorer's 60); the 3-5 bullets /
  80-words rule and the worked example fixed it (intermediate runs: Groq 20/20, Ollama 12/20, then 20/20 both).
- Ollama timing, 3 questions as one app conversation (default filters, memory on), `qwen2.5-coder:3b`, tokens from the API
  usage field:

| Question | Run | Codegen prompt + completion tokens, s | Answer prompt + completion tokens, s | Re-ask | Total s |
| --- | --- | --- | --- | --- | --- |
| Which region has the highest realised revenue? | before | 1,879 + 76, 85.1 (model cold) | 391 + 168, 24.7 | - | 110.0 |
| | after | 1,879 + 80, 27.9 | 856 + 254, 27.6 | - | 55.5 |
| Show monthly revenue for 2024 | before | 2,190 + 75, 25.1 | 621 + 161, 27.5 | - | 52.7 |
| | after | 2,152 + 73, 19.9 | 1,108 + 235, 32.5 | - | 52.5 |
| Which country has the highest revenue in Europe? | before | 2,643 + 78, 25.1 | 423 + 152, 18.5 | - | 43.9 |
| | after | 2,621 + 78, 23.4 | 879 + 359, 41.3 | 1,338 + 359, 37.8 | 102.7 |

  Findings: the largest prompt is 2,643 tokens (32% of OLLAMA_CONTEXT_LENGTH=8192, confirmed in the Ollama service
  environment and /api/ps): nothing is truncated. No section is duplicated (schema sent once; history = at most 5 turns of
  code + 10-row preview + 400-char answer, about 250-450 tokens per turn), so nothing was trimmed. Native /api/chat timings
  (warm): codegen prompt eval 1,879 tokens in 5.3 s (0.1 s when the prefix is cached, also after an answer call), generation
  about 10 tokens/s. The slow cases are (1) a cold model load (85 s on the first call; Ollama unloads after 5 idle minutes),
  (2) generation length: the answer step now writes 235-360 tokens (80+ words + FACTS) instead of 150-170, and (3) a re-ask
  doubles the answer step. Run-to-run variation is large on this machine (5.9 GB RAM, ~300 MB free with the 2.4 GB model
  mmapped). The Europe answer (before) also showed the old bug: "top three ... 77.1%" (real 63.0%).

### Phase 7 narrative year-scope fix (2026-12-07)
Bug: after "Show monthly revenue for 2024", the follow-up "Which country has the highest revenue?" (Region = Europe, all
years) was answered with "The analysis considered all months of 2024" although the code used all years; the check let any
year 2021-2024 through.
- `src/llm/grounding.py`: removed the blanket year allowance (`ALWAYS_OK_YEARS` -> `DATASET_YEARS`). A bare year 2021-2024
  is accepted only when it appears in the current question, the active filters, the result (cell values, column names,
  datetime columns) or the facts (`GroundingContext.years`, `_years_in`). A year inside a non-integer value (e.g. 2024.87)
  does not count. Month names are now also accepted from the facts and result column names (question, filters and result
  values as before). A bare number that rounds to a result value still passes as a number (unchanged).
- `src/llm/prompts.py`: answer prompt rule "SCOPE: Describe the scope only from DATA SCOPE and the code of THIS question; do
  not carry over years, regions or other conditions from earlier turns unless the code applies them." The answer prompt's
  filter line is now labelled "DATA SCOPE (filters already applied): ..." to match the rule.
- `src/llm/facts.py`: verify_narrative docstring updated.
- Tests: `tests/test_facts.py` (+3: the Q3 narrative flags exactly "2024"; years allowed from question / filters / Year
  column / dates, a year not in any of them flagged; a year inside 2024.87 does not count; the old
  `test_accepts_correct_narratives` line "Germany is lowest ... in 2024" on the all-years Europe table encoded the bug
  and was changed). New `tests/test_year_scope.py` (6, mocked LLM, real data): the Q3 case is corrected after one re-ask,
  or trimmed (headline kept, note added) when the re-ask repeats 2024; the answer prompt carries the rule; benchmark Q3,
  Q7 and Q10b (the questions naming a year) with answers using their own year are "verified" with no re-ask.

### Phase 7 narrative year-scope checks run on 2026-12-07
- `pytest -q` -> `367 passed, 1 skipped` (358 before + 9 new).
- `python -m scripts.run_benchmark --provider groq` -> `Skipping groq: GROQ_API_KEY is not set.` (no key in `.env` or the
  shell). Benchmark v4 vs v3 (10/10, 20/20, 20/20) is **UNVERIFIED**; `benchmarks/results*.{md,json}` are unchanged.
- Re-check 2026-12-13 (owner re-requested the same fix): the fix is already in commit 9da4cf9 (no blanket year
  allowance in `src/llm/grounding.py`, SCOPE rule in `src/llm/prompts.py`, tests in `tests/test_facts.py` and
  `tests/test_year_scope.py`); no code changed. `pytest -q` -> `418 passed, 1 skipped in 35.20s`.
  `python -m scripts.run_benchmark --provider groq` -> `Skipping groq: GROQ_API_KEY is not set.` (`.env` has no key,
  none in the shell); `benchmarks/` unchanged (git status clean). Benchmark v4 vs v3 is still **UNVERIFIED**.

### Phase 7 known issues (after review fixes)
- The check covers numbers and entity names, not meaning: the 3B model can still write a wrong sentence without new numbers
  (e.g. an earlier run said "Revenue is calculated as Revenue minus Cost"; the worked example was changed to stop that, but
  this class of error is not detectable by the check). Product names and payment/shipping methods are not checked.
- Ambiguous segment names "New" and "Regular" are not checked (ordinary English words). "May" as a word at the start of a
  sentence would be read as a month.
- A narrative number written in another form (e.g. "0.98 million", "981.6K") is flagged as unsupported.
- Ollama answers are longer (80+ words) and a re-ask costs a second answer call: median 25.2 s vs 20.4 s in v2. Groq is
  unaffected (1.8 s). Keeping the model loaded (OLLAMA_KEEP_ALIVE on the Ollama service) would remove the cold-load case;
  not changed (server setting, owner decision).
- The 3B model often copies the example's scope sentence word for word ("It covers only the orders allowed by ...").
- Ollama Q4/Q5 accuracy failures from v2 remain (code step; out of scope for this fix).

## Phase 8: files created / changed (2026-12-07) — criteria D5, D6
Created:
- `src/features/__init__.py`, `src/features/slices.py` (SliceSpec, 10 dimensions incl. Year-Quarter, `comparison_frame` =
  sidebar-filtered ALL-STATUS frame with the compared dimension's own filter ignored, `kpis()`),
  `src/features/comparison.py` (`compare()`, KPI / mix / aligned trend / top-3 movers, refusals and small-sample warning,
  `comparison_facts()`, presets, `run_comparison_narrative()`), `src/features/grounded.py` (shared check -> one re-ask ->
  trim loop; also flags foreign currency symbols), `src/features/storytelling.py` (4 fact packs, JSON story, per-section
  check, fallback), `src/features/story_charts.py` (CHART_MENU of 9 ids, allowed ids per section),
  `src/llm/feature_prompts.py`, `src/viz/compare_charts.py` (Plotly + Matplotlib; A = palette[0], B = palette[1]),
  `src/export/feature_reports.py` (comparison and story ReportContent builders, file stems), `src/ui/tab_advanced.py`,
  `src/ui/advanced_widgets.py`, `scripts/check_advanced.py` (live check, writes the samples),
  `tests/test_comparison.py` (29 tests), `tests/test_storytelling.py` (22 tests),
  `docs/samples/compare_2023_vs_2024.{pdf,docx}`, `docs/samples/story_all_data.{pdf,docx}`.
Changed:
- `app.py`: Advanced tab renders `render_advanced_tab` (placeholder removed).
- `src/export/report_content.py`: `ReportContent` gains `sections_heading`, `section_prefix`, `method_text` and
  `section_heading()`; defaults keep assistant reports exactly as before. The comparison/story builders live in
  `src/export/feature_reports.py` because report_content.py was already 287 lines (~300-line rule).
- `src/export/pdf_report.py`, `src/export/docx_report.py`: section heading and "3. ..." heading come from the content.
- `src/llm/pipeline.py`: JSON extraction moved into public `extract_json_object()` (used by `parse_codegen_reply`, same
  behaviour, and by the story parser).
- Sandbox untouched; no new dependencies.

Design notes:
- Comparison data = sidebar filters except the compared dimension (Region also ignores Country, Country ignores Region,
  Sub_Category ignores Category, Year-Quarter ignores Year). The UI says "Sidebar filters apply, except <X>." only when X
  is set in the sidebar (e.g. "except Region and Country."); otherwise "Sidebar filters apply." (since 2026-12-13).
- KPIs follow the revenue policy: revenue-based KPIs use realised orders, or all orders when the toggle is on (labels say
  which); the return rate always uses all statuses. % difference is relative to B.
- Narrative facts (the only numbers allowed) use the assistant's formats (money 2 dp with separators, % 1 dp); gaps under 5%
  are marked "small difference". The story recommendations come from a "levers" pack (discount band loss rates, margin and
  return-rate gaps, shipping cost vs days).
- 40-50% discount band loss rate: **84.96% on realised orders (625 orders)**, **85.48% on all orders (868 orders)**. The
  task text quoted 85.48% for realised data; pandas shows that figure is the all-orders one. Both are tested.

### Phase 8 checks run on 2026-12-07
- `pytest -q` -> `418 passed, 1 skipped` (367 before + 51 new; the skip is the existing pypdf one).
- Headless app: `/_stcore/health` -> `ok`, `/` -> HTTP 200.
- Streamlit AppTest (mocked LLM): no exceptions; Advanced tab shows Compare / Data story; preset "2023 vs 2024" sets
  A = 2023, B = 2024 and renders the KPI table, 4 charts and the narrative ("Narrative check: verified"); "Generate story"
  renders 4 sections; a rerun makes no further LLM calls (session cache).
- Live check `python -m scripts.check_advanced` (Groq `openai/gpt-oss-120b`, from `.env`). KPI numbers match the truth table
  in `tests/test_comparison.py` exactly (e.g. 2023 revenue 1,641,073.51 vs 2024 849,607.41, +93.2%; Europe 939,584.46 vs
  North America 981,620.66, -4.3%; Electronics 2,473,554.93 vs Home & Kitchen 647,606.13, +282.0%).

| Live run | Result | Check status | LLM time |
|---|---|---|---|
| Compare 2023 vs 2024 | KPIs = truth table | verified (no re-ask) | 1.7 s (1,218 + 427 tokens) |
| Compare Europe vs North America | KPIs = truth table | verified (no re-ask) | 1.2 s (1,137 + 355 tokens) |
| Compare Electronics vs Home & Kitchen | KPIs = truth table | verified (no re-ask) | 1.1 s (1,142 + 346 tokens) |
| Story, all data (7,235 realised orders) | "E-commerce Sales Snapshot"; charts monthly_trend, revenue_by_category, discount_vs_margin, discount_band_loss_rate | verified, all 4 sections | 2.2 s (1,535 + 664 tokens); 3.0 s incl. charts |
| Story, Region = Europe + Year = 2024 (356 orders) | "Europe 2024 E-commerce Sales Snapshot"; same chart ids | verified, all 4 sections | 1.9 s (1,444 + 660 tokens); 2.6 s incl. charts |

- Recommendations were tied to facts, e.g. "Cap discounts at 20% or less: orders above this level see loss rates up to
  85.0%" and "Shift low-value shipments to Economy: it costs 6.09 versus 75.26 for Overnight with no delivery time gain".
- Samples saved from this run: `docs/samples/compare_2023_vs_2024.{pdf,docx}`, `docs/samples/story_all_data.{pdf,docx}`.

- Earlier live runs the same day found two problems, both fixed and tested: the model wrote "€187,789.33" in the Europe story
  (dataset is USD; now a currency symbol triggers the re-ask and is stripped if it stays) and a trivial "Europe accounted
  for 100.0% of revenue" fact (top-region/category facts are now skipped when only one group is in scope). A third run hit
  the Groq free-tier rate limit on the stories: both fell back to fact bullets with "Narrative unavailable: ... rate limit
  reached" and no traceback (fallback path confirmed live).

### Phase 8 cleanup fixes (2026-12-13)
- `src/features/grounded.py`: problems are re-checked after the re-ask, headings included. A text that still has
  problems trimming cannot fix (a missing heading, or a failed re-ask) is now "unverified" instead of "verified" /
  "corrected"; unsupported numbers/names are still "trimmed". New `strip_internal_labels()` removes fact-pack labels
  ("(Discount lever)", "[Returns lever]", a leading "Margin lever:").
- `src/features/storytelling.py`: story title, section text and captions go through `strip_internal_labels()`, so the
  labels never reach the app or the PDF/Word exports.
- `src/features/slices.py`: `ignored_filters_note()` names only ignored filters that are set in the sidebar.
- Tests: `tests/test_comparison.py` (+3: missing heading after re-ask, failed re-ask, filters note),
  `tests/test_storytelling.py` (+1: labels stripped in the story and its Word export).
- `pytest -q` -> `422 passed, 1 skipped` (418 + 4 new; the skip is the existing pypdf one). No live LLM run for these fixes.

### Phase 8 known issues and limitations
Verdict: PASS WITH MINOR ISSUES. Known limitations:
- Narrative causality is not checked: the check covers numbers, entity names, currency symbols and required headings,
  not meaning (e.g. the model may call a driver "consistent with" a fact that does not really support it).
- Groq free-tier rate limit: rapid reruns (several stories/comparisons within a few minutes) can trigger the fallback
  ("Narrative unavailable: ... rate limit reached" with fact bullets).
- Ollama was not tested for Phase 8 (UNVERIFIED).

- The data are synthetic and regions/categories differ little (e.g. Europe vs North America revenue -4.3%, margin 26.5% vs
  27.4%), so comparison narratives often say "similar" or "small". That is the honest result, not a bug.
- 2024 looks incomplete: orders drop sharply from mid-2024 (Nov 2024 revenue 9,578.44, Dec 3,543.11), so "2023 vs 2024"
  shows a 48.2% fall that is mostly a data-coverage effect. The narrative states the numbers; it does not explain coverage.
- All shipping methods average about 11.3-11.5 shipping days, so "Overnight" buys no speed in this dataset; the story's
  shipping lever reflects that.
- As in Phase 7, the check covers numbers, entity names and (now) currency symbols, not meaning: e.g. the model may call a
  driver "consistent with" a fact that does not really support it. Fact labels such as "(Discount lever)" that the model
  copies are now stripped before display and export (2026-12-13).
- Groq free tier: three full live runs within a few minutes hit the rate limit (fallback shown). In the app each story or
  comparison is cached per filters/slices, so normal use makes one call per new selection.
- Ollama (3B) was not run for Phase 8 (UNVERIFIED): the story JSON is about 1,500 prompt tokens + up to 1,800 completion
  tokens, so expect tens of seconds locally.

## Phase 9: hardening, full testing and deployment readiness (2026-12-13) — milestone M4
Status: Completed — verified (PASS WITH MINOR ISSUES) and live verified on Streamlit Community Cloud (2026-12-13, two full demo runs); milestone M4 reached. No new features, chart types or dependencies; no commits.

### Phase 9 checklist
| # | Item | Result | Evidence |
|---|---|---|---|
| 1a | D5/D6 check never "verified" with a missing heading; re-check after re-ask | Already present | `src/features/grounded.py:140` (`_problems` re-run -> "unverified"); `tests/test_comparison.py::test_missing_heading_after_reask_is_not_verified`, `::test_failed_reask_is_not_verified` |
| 1b | Causal wording flagged or rewritten | **Was missing (prompt only) — fixed** | `soften_causal_wording()` / `clean_display_text()` in `src/features/grounded.py`, used by `write_grounded` and the story sections/captions/title; `tests/test_app_states.py::test_causal_wording_rewritten` (6 cases) |
| 1c | Internal labels stripped before display and export | Already present | `src/features/storytelling.py:229,232,300`; `tests/test_storytelling.py::test_internal_lever_labels_are_stripped` |
| 1d | "except <dimension>" only for active sidebar filters | Already present | `src/features/slices.py:133` `ignored_filters_note`; `tests/test_comparison.py::test_filters_note_names_only_active_sidebar_filters` |
| 1e | Phase 8 shown as verified | Done | Phase tracker row 8 -> "Verified: PASS WITH MINOR ISSUES (commit 90cc849)" |
| 2 | Groq 429 / transient errors / fallback model / 4-call cap | Done | `src/llm/llm_client.py`, `src/llm/call_policy.py`, `src/llm/llm_errors.py`; `tests/test_llm_resilience.py` (19 tests) |
| 3 | Bare 1x1 label re-ask (existing retry slot) | Done; benchmark v4 run | `src/llm/label_retry.py`, `src/llm/pipeline.py`; `tests/test_label_retry_and_guard.py` |
| 4 | Error-path sweep | Done | empty reply, truncation retry, timeout with elapsed time, 401, Ollama unreachable, no LLM settings, empty filters (5 places), >1,000 chars, non-English / off-topic: `tests/test_llm_resilience.py`, `tests/test_label_retry_and_guard.py`, `tests/test_app_states.py` |
| 5 | Secret safety | Done | masking `__repr__` on `LLMSettings` and `LLMClient`; `tests/test_secrets.py` (AST scan of print/log/st calls); `.env.example` lists all 12 variables; CLAUDE.md rule added |
| 6 | Docstring / type-hint sweep | Done (0 findings) | `tests/test_code_quality.py`; `scripts/inspect_dataset.py` 355 -> 209 lines (split into `scripts/dataset_checks.py`; `docs/data_facts.md` md5 unchanged) |
| 7 | docs/security.md (NFR-17) | Done | generated by `scripts/build_security_doc.py` from the sandbox constants; `tests/test_security_doc.py` (doc up to date, names only real rules, every rule rejects a sample: 89 cases) |
| 8 | requirements (NFR-18) | Done | all 11 pins equal the installed versions; `requirements-lock.txt` (59 packages) from a fresh /tmp venv |
| 9 | README rewrite (NFR-19) | Done | live URL is `<LIVE_URL>` (owner to supply); screenshot placeholders `docs/screenshots/app_{overview,assistant,advanced}.png` |
| 10 | Performance re-check (A4.1) | PASS | `docs/performance.md` (see below) |
| 11 | Fresh-clone test | PASS | see below |
| 12 | Docs and status | Done | this section, HANDOFF.md |
| 13 | Final summary | Done | owner actions in "Next tasks" |

### Phase 9 files
Created: `src/llm/call_policy.py` (per-action call budget, status hook, Retry-After parsing), `src/llm/llm_errors.py`
(error classes moved from llm_client, re-exported there; + LLMAuthError, LLMServerError, LLMBudgetError),
`src/llm/label_retry.py`, `src/llm/question_guard.py`, `scripts/build_security_doc.py`, `scripts/dataset_checks.py`,
`scripts/perf_app.py`, `docs/security.md`, `requirements-lock.txt`, `benchmarks/history/v3/` (copy of the v3 results),
`tests/test_llm_resilience.py`, `tests/test_label_retry_and_guard.py`, `tests/test_app_states.py`, `tests/test_secrets.py`,
`tests/test_code_quality.py`, `tests/test_security_doc.py`.
Changed: `src/config.py` (`fallback_model`, masked `__repr__`, `mask_secret`, `llm_setup_hint`), `src/llm/llm_client.py`
(retries, fallback, budget, 401/5xx/timeout messages), `src/llm/pipeline.py` (`@with_call_budget`, question guard,
bare-label re-ask, `label_retried`), `src/llm/answer_step.py` (re-ask only within budget; `fallback_note`; model/fallback
recorded per call), `src/llm/insights.py`, `src/features/comparison.py`, `src/features/storytelling.py`,
`src/features/grounded.py`, `src/ui/tab_assistant.py` (status line, setup hint, empty state, fallback label),
`src/ui/tab_advanced.py`, `src/ui/advanced_widgets.py`, `src/ui/tab_overview.py`, `src/ui/tab_explore.py`, `src/ui/filters.py`
(`show_empty_state`), `scripts/inspect_dataset.py`, `scripts/run_benchmark.py` (baseline v3; marks a provider that was not
re-run), `scripts/benchmark_performance.py`, `tests/test_llm_client.py` (no-op sleep), `.env.example`, `CLAUDE.md`, `README.md`,
`benchmarks/results.md`, `benchmarks/results_ollama.json`, `docs/performance.md`.

Design notes:
- Budget: every HTTP attempt counts; one question / preset report / comparison narrative / story makes at most 4 calls.
  The codegen retry and the bare-label re-ask need room for themselves plus the answer (`can_afford(2)`); the answer re-ask
  needs 1 (otherwise the first answer is trimmed). After the fallback model answered once, later calls of the same action
  go straight to it.
- 429: wait = Retry-After header, else "try again in 7.66s" in the message; waited only when <= 20 s. Unknown wait -> no
  wait-retry (straight to the fallback / friendly message). Connection errors and 5xx: one retry after 2 s. Truncated
  reply: one retry with twice the max tokens. Timeouts and 401 are not retried.
- Setup hint: the LLM counts as configured when LLM_PROVIDER is set and, for non-Ollama providers, LLM_API_KEY too.
  Without it: Overview/Explore work, Assistant shows the hint (no chat input), Compare shows KPIs/charts without a
  narrative, Story shows the hint.
- Question guard (no LLM call): > 1,000 chars; > 30% non-Latin letters or >= 2 common es/fr/de/pt words outnumbering
  English ones 2:1; explicit creative / general-knowledge requests ("write me a poem", "weather").

### Phase 9 checks run on 2026-12-13
- `pytest -q` -> `581 passed, 1 skipped` (422 before + 159 new; the skip is the existing pypdf one).
- Benchmark v4 (`python -m scripts.run_benchmark --provider all`): **Groq skipped — GROQ_API_KEY was not set in the
  environment** (the report now says "not re-run (results below are still v3)" instead of comparing v3 with itself).
  Ollama qwen2.5-coder:3b: accuracy 8/10 -> **9/10**, completeness 19/20 -> 20/20, format 20/20 -> 20/20, median
  25.2 s -> 36.7 s. Q5 ("Which payment method is used most often?") was a bare "Debit Card" in v3 and is now fixed by
  the "codegen label retry" (Debit Card, 1,486 orders). Q4 (average VIP discount) still fails as in v3. The slower
  median is not a regression measurement: the run shared the CPU with pytest runs, and Q1 included the ~60 s cold
  model load (89.3 s).
- Performance (`python -m scripts.benchmark_performance`): filtered aggregation warm median 4.50 ms, p95 5.51 ms
  (target < 500 ms: PASS); CSV load 29.5 ms, Parquet 8.3 ms; cold start: server healthy after 0.87 s, first full
  script run in a fresh process 2.94 s; Compare presets 12.4 / 16.6 / 14.8 ms; story facts 41.2 ms; LLM-free story
  (facts + 4 charts) 764.2 ms.
- Fresh clone (`git clone` of the local repo into /tmp/fresh_clone, then the uncommitted Phase 9 working tree applied
  on top because nothing is committed yet; no `.env`, LLM variables unset): new venv (Python 3.14.4),
  `pip install -r requirements.txt` exit 0, `pytest -q` -> `581 passed, 1 skipped in 33.36s`; headless
  `streamlit run app.py`: `/_stcore/health` -> `ok`, `/` -> HTTP 200, no traceback in the log; AppTest: no exceptions,
  tabs Overview/Explore/AI Assistant/Advanced, 11 metrics, setup hint shown, no chat input. /tmp/fresh_clone deleted.
- requirements-lock.txt: a fresh resolve picks 8 transitive packages slightly newer than the dev `.venv` (altair 6.4.0,
  httpcore2/httpx2 2.18.1, idna 3.22, narwhals 2.31.0, protobuf 7.37.0, pydeck 0.9.4, uvicorn 0.56.0); the fresh-clone
  run above used exactly those and passed.

### Phase 9 known issues
- Resolved in the review fixes: Groq benchmark v4 was not run (GROQ_API_KEY unset; the key was in LLM_API_KEY).
  Now run (10/10, 20/20, 20/20) and the live 429 wait-and-retry path was exercised 14 times.
- The 3B model followed the label re-ask literally once, renaming `Payment_Method` to `Label` in Q5's result (answer
  correct). The re-ask text is the one specified for Phase 9; adding "keep the dataset's column names" is an option.
- Causal rewrite is word-based: "Discounts led to losses" -> "Discounts is associated with losses" (grammar not adjusted).
- The question guard is a small word list: unusual off-topic or non-English phrasing can pass; it never blocks the
  benchmark questions or short follow-ups (tested).
- The status line ("Groq rate limit reached — retrying in N s…") was tested through the status hook with mocks; it was
  not seen live in a browser (UNVERIFIED).
- File sizes over 300 lines (all <= 350, no split required): `src/features/storytelling.py` 306,
  `src/export/report_content.py` 304, `tests/test_charts.py` 327.

### Phase 9 review fixes (2026-12-13, after the PASS WITH MINOR ISSUES verdict)
- Groq benchmark key: `get_groq_settings()` (`src/config.py`) now falls back to LLM_API_KEY / LLM_MODEL /
  LLM_REASONING_EFFORT when GROQ_API_KEY is unset and LLM_PROVIDER=groq (GROQ_* still win; an Ollama app key is
  never used). `scripts/run_benchmark.py` skip message and docstring, README variable table and `.env.example`
  comment updated. Test: `tests/test_llm_client.py::test_groq_settings_fall_back_to_app_settings`;
  `test_groq_settings` now clears LLM_PROVIDER first (the local .env sets it to groq).
- Benchmark v4, Groq (`python -m scripts.run_benchmark --provider groq`, openai/gpt-oss-120b): accuracy **10/10**,
  completeness **20/20**, format **20/20**, median **6.6 s** (v3: 10/10, 20/20, 20/20, 1.8 s) — no score regression.
  The slower median is rate-limit waiting, not the pipeline: the run hit 14 live Groq 429s; the client waited the
  Retry-After (5-14 s) and retried (this time is now inside the question, whereas v3 rerun rate-limited questions
  after 60 s and did not count the wait); Q4 still needed the script's 60 s rerun once. This is also the first live
  check of the 429 wait-and-retry path. `benchmarks/results.md` now has v3 -> v4 for both models; v3 kept in
  `benchmarks/history/v3/` (unchanged).
- Causal wording (`src/features/grounded.py`): whole-clause rewrite instead of word swaps. The verb agrees with its
  subject and keeps its tense ("Discounts led to losses." -> "Discounts were associated with losses."; "The drop was
  due to X." -> "The drop was associated with X."; "This has caused a gap." -> "This has been associated with a gap.");
  after a verb, "due to" becomes ", which is associated with" ("Revenue fell, which is associated with coverage.");
  after a noun, "due to" / "caused by" become "associated with". "causes of" (a noun) is left alone.
  `tests/test_app_states.py::test_causal_wording_rewritten` now asserts 17 corrected sentences.
- README: live URL and repository URL set (clone folder `AI-Powered-Data-Analytics`); Streamlit Cloud line says
  "pending live check"; Ollama score 9/10 (v4) everywhere; Groq "10/10 in v4"; screenshot placeholders kept.
- Checks: `pytest -q` -> `593 passed, 1 skipped` (581 + 1 new fallback test + 11 new causal cases).

### Phase 9 known issues after the review fixes
- Live check: done 2026-12-13 (two full demo runs on Streamlit Community Cloud); README line updated.
- App screenshots: README now points to `docs/screenshots/overview.png`, `assistant.png`, `data_story.png` (owner adds the files).
- Causal rewrite is rule-based: subject number is guessed from the head noun (e.g. "Electronics" reads as
  singular); "Due to X, ..." at a sentence start becomes "Associated with X, ...".

## Phase 4: files created / changed (2026-12-06)
- `src/config.py`: `DEFAULT_CONTEXT_TOKENS = 8192`, `CONTEXT_WARNING_RATIO = 0.85`, `GROQ_BASE_URL`, `DEFAULT_GROQ_MODEL`,
  `get_context_tokens()` (LLM_CONTEXT_TOKENS), `get_groq_settings()` (None without GROQ_API_KEY). `get_llm_settings()` unchanged.
- `src/llm/__init__.py`, `llm_client.py` (LLMError family with user_message, LLMResponse, LLMClient.chat; one INFO line per call;
  WARNING above 85% of the context), `synonyms.py` (58 terms at review; 60 after the review fixes, `synonyms_as_text()`), `prompts.py` (codegen system prompt
  6,428 chars at review / ~1,785 tokens measured by Ollama; 6,530 chars after the review-fix synonyms; retry and answer messages), `sandbox.py` (AST check, SAFE_BUILTINS, threaded
  timeout, result normalisation), `formatting.py` (Markdown tables), `pipeline.py` (PipelineResult, run_question, one retry,
  prepare_dataframe_for_llm).
- `scripts/ask.py` (also shared helpers `make_client`, `load_inputs`), `scripts/check_column_mapping.py`, `scripts/compare_models.py`.
- `tests/test_llm_client.py` (13), `tests/test_sandbox.py` (60), `tests/test_prompts.py` (9), `tests/test_pipeline.py` (10).
- Generated: `docs/column_mapping.md`, `docs/model_comparison.md`. `.env.example` (LLM_CONTEXT_TOKENS, GROQ_API_KEY=, GROQ_MODEL=),
  README ("LLM configuration", "Sandbox security"), CLAUDE.md (3 commands).
- Beyond the brief (hardening/robustness): sandbox also rejects `class` definitions and syntax errors (as UnsafeCodeError, so
  they get the retry); MultiIndex result columns are flattened ("Revenue_sum"); compare_models waits 60 s and reruns a question
  once after a rate-limit error.

### Phase 4 checks run on 2026-12-06
- `pytest -q` -> `147 passed in 8.78s` (55 earlier + 92 new; parametrised cases counted individually).
- `python -m scripts.ask "Which region has the highest total profit?"` (Ollama qwen2.5-coder:3b) -> code
  `df.groupby('Region', observed=True)['Profit'].sum().round(2).sort_values(ascending=False)`; Middle East 384,522.85 first;
  no retry; codegen 20.6 s, execute 0.01 s, answer 34.9 s, total 55.5 s.
- `python -m scripts.check_column_mapping` (Ollama) -> **11 / 12**. Miss: #4 "How profitable is each product type?" returned
  Profit, Product_Name, Sub_Category (no Profit_Margin_% or Revenue).
- `python -m scripts.compare_models` (final run):

| Provider | Model | Correct | Median seconds |
| --- | --- | --- | --- |
| ollama | qwen2.5-coder:3b | 5 / 5 | 11.4 |
| groq | openai/gpt-oss-120b | 4 / 5 | 2.2 |

- No prompt-size WARNING was logged (largest prompt 1,785 tokens vs 85% of 8,192).

### Phase 4 notes and known issues
- Prompt tuning after the first live run: qwen 3B answered "which region" with `idxmax()` (label only) and the answer call then
  invented numbers ("$1,234,567.89"). Fixed by a code rule + worked example returning sorted groups with values, and a strict
  answer layout ("numbers copied exactly from the table; if none, give none"). There is still no automatic check that answer
  numbers appear in the table: the 3B model can still invent numbers when a result has none (candidate for Phase 5 insights).
- Groq `openai/gpt-oss-120b` is a reasoning model: hidden reasoning tokens count against the fixed max_tokens=700, so the answer
  phase is sometimes truncated (LLMTruncatedError; Groq Q4 failed this way although its code/result were correct).
  Resolved in the review fixes: reasoning_effort=low and a 2,000 max-token floor (see below).
- Groq free tier hit its tokens-per-minute limit after ~3 questions (each question ~2 calls, ~2k prompt tokens); the app will
  need friendly handling (already: LLMRateLimitError message).
- Ollama speed varies a lot (first codegen call 86 s cold, later 9-21 s per question). Below the ~60 s switch threshold once warm.
- Business rule "default revenue policy = realised" vs code rule "no status mentioned -> all orders": the prompt follows the
  Phase 4 brief (all orders, say so; filter Is_Realised only when asked). Owner to confirm this is the intended default for the LLM.
- The sandbox timeout cannot kill a runaway thread (documented); test_slow_code_times_out leaves a finite loop running ~5 s.

### Phase 4 review fixes (2026-12-06, after the PASS WITH MINOR ISSUES verdict)
- `src/config.py`: LLMSettings gained optional `reasoning_effort` and `min_max_tokens` (read from LLM_REASONING_EFFORT and
  LLM_MIN_MAX_TOKENS, both unset by default); `get_groq_settings()` sets reasoning_effort "low" (GROQ_REASONING_EFFORT overrides)
  and min_max_tokens 2000.
- `src/llm/llm_client.py`: sends `extra_body={"reasoning_effort": ...}` only when set; max_tokens = max(requested, floor) only when
  a floor is set. Ollama requests are unchanged (tested).
- `src/llm/synonyms.py`: "profitable", "profitability", "how profitable" -> Profit_Margin_% computed as total Profit / total
  Revenue * 100 per group. len(SYNONYMS) = 60; prompt 6,530 chars.
- `scripts/ask.py`: exit status 1 when result.error is set, 0 on success (checked: closed-port run exits 1).
- Tests: 4 new in `tests/test_llm_client.py` (+ Groq defaults in test_groq_settings), 1 new in `tests/test_prompts.py`.
- README "LLM configuration" and `.env.example` document LLM_REASONING_EFFORT, LLM_MIN_MAX_TOKENS, GROQ_REASONING_EFFORT.
- Checks run: `pytest -q` -> `152 passed in 8.70s`.
  `python -m scripts.check_column_mapping` (Ollama) -> **10 / 12**. Misses: #4 "How profitable is each product type?" still
  returned Profit, Product_Name, Sub_Category (the new synonym did not change the 3B model's choice); #12 "payment types ... in
  Asia" returned Country instead of Region (passed in the two earlier runs, so run-to-run variance).
  `python -m scripts.compare_models` -> ollama qwen2.5-coder:3b **5 / 5, median 16.5 s**; groq openai/gpt-oss-120b **5 / 5,
  median 1.5 s** (Q4 now answered in full: 75.07; Q5 hit the rate limit once and passed on the rerun after 60 s).
- Note: for the deployed app (which uses get_llm_settings) set LLM_REASONING_EFFORT=low and LLM_MIN_MAX_TOKENS=2000 in Streamlit
  Secrets. DEFAULT_GROQ_MODEL is still llama-3.3-70b-versatile, a non-reasoning model that may reject reasoning_effort; set
  GROQ_MODEL=openai/gpt-oss-120b (as in the local .env) or GROQ_REASONING_EFFORT accordingly.

## Phase 5: files created / changed (2026-12-06)
- `src/llm/memory.py`: `Turn` (question, code, result_preview, answer), `ConversationMemory(max_turns=5)` (add drops oldest,
  clear, read-only `turns` tuple, `__len__`, `last_question`, `to_messages()` with the answer cut to 400 chars),
  `turn_from_result(PipelineResult)` (10-row preview; None on error).
- `src/llm/prompts.py` (history only): `FOLLOWUP_RULE`; `build_system_prompt(schema, with_history=False)`;
  `build_codegen_messages(question, schema, history=None)` -> [system, *history, user];
  `build_answer_messages(..., previous_question=None)` adds "Previous question (context only)".
- `src/llm/pipeline.py` (history only): `run_question(..., history: ConversationMemory | None = None)`; empty memory = no history.
- `src/llm/insight_tables.py` (split from insights to stay under ~300 lines): `build_overview_context`, `build_trend_context`,
  `build_anomaly_context`, `reference_year` (latest year that has a later year = 2023). Discount bands right-closed
  (0 | 0-10% | ... | 40-50%; 0.1 falls in 0-10%). Margins = total profit / total revenue. Monthly z-scores: the 5 most extreme
  months with an "Unusual" flag (no month has |z| > 2 on the full data; max 1.97 for 2023-10).
- `src/llm/insights.py`: `BUILDERS`, `INSIGHT_SYSTEM`, `InsightResult`, `build_insight_messages`, `run_insight` (max_tokens 1200,
  LLMError -> .error, tables kept; empty df -> friendly error; unknown kind -> ValueError).
- `src/ui/__init__.py`, `src/ui/state.py` (`load_app_data`, `get_client` cached; `get_memory`, `get_chat_history`,
  `reset_conversation`), `src/ui/tab_assistant.py` (provider caption, Reset, 3 preset buttons, chat history with
  "Code and data" / "Tables used for this report" expanders, "Context: n/5 previous turns", st.chat_input; LLM work in a
  threading.Thread, placeholder updated every 0.5 s "Thinking... N s", then "Answered in N s"; unexpected exceptions become a
  friendly st.error). `app.py`: AI Assistant tab calls `render_assistant_tab()`; other tabs unchanged.
- `benchmarks/questions.json` (10 items; values re-checked with plain pandas before writing), `scripts/benchmark_scoring.py`
  (scoring, split out for size), `scripts/run_benchmark.py`. Generated: `benchmarks/results_ollama.json`,
  `benchmarks/results_groq.json`, `benchmarks/results.md` (rebuilt from every results_*.json present).
- Tests: `tests/test_memory.py` (7), `tests/test_followup.py` (3), `tests/test_insights.py` (6), `tests/test_benchmark.py` (7).
- CLAUDE.md: benchmark command added to Commands.

### Phase 5 checks run on 2026-12-06
- `pytest -q` -> `175 passed` (152 earlier, unchanged + 23 new).
- `python -m scripts.run_benchmark --provider ollama` (qwen2.5-coder:3b): accuracy **8/10**, completeness **19/20**,
  format **14/20**, median **18.4 s** (Q1 71.7 s cold start). Misses: Q4 code rounded the mean discount to 0.19 (2.6% off
  0.1852); Q5 returned only `idxmax()` (no count) and the answer invented "100% of payments".
- `python -m scripts.run_benchmark --provider groq` (openai/gpt-oss-120b): accuracy **9/10**, completeness **20/20**,
  format **10/20**, median **1.6 s**; rate limit hit 3 times (each rerun once after 60 s). Miss: Q4 (same 0.19 rounding).
  Every Groq answer was 33-54 words (below the 60-word format threshold), so each lost the length point.
- Q10 follow-up ("And in 2024 only?" after the region question) correct on both providers (Asia 90,236.94).
- Streamlit AppTest with the real app: no exceptions; 4 tabs; buttons Reset / 3 presets; chat input present.
  AppTest with a fake LLM client: question -> "Answered in 3.2 s", "Context: 1/5"; follow-up sent [system, user, assistant, user];
  rate-limit error shown with st.error, memory not incremented; preset report rendered; Reset -> 0 messages, "Context: 0/5".
- `streamlit run app.py --server.headless true` -> `/_stcore/health` ok, `/` HTTP 200, no errors in the log.
- UNVERIFIED: a manual browser session against the live Ollama/Groq model (owner to click through).

### Phase 5 notes and known issues
- Q4 rounding: the code rule "Round money to 2 dp" makes both models round rates such as Discount to 2 dp. Candidate fix (not
  made, outside the history-only prompt change allowed in Phase 5): "round money to 2 dp; keep rates/shares to 4 dp".
- Groq answers are shorter than the answer prompt asks (80-200 words); format scores reflect that.
- The 3B model can still use `idxmax()` without values and invent numbers in the answer (Q5); no automatic number check yet.
- Preset insight reports are not added to conversation memory (only questions are).
- In the follow-up history the assistant turns are plain text (code, preview, answer), not the JSON reply format; json_mode
  and the retry keep the reply format correct in the runs above.
- The UI shows the full dataset; global filters are Phase 6.

### Phase 5 review fixes (2026-12-07, after the PASS WITH MINOR ISSUES verdict) — Task B complete, milestone M3 reached
- Evidence kept: v1 `benchmarks/results.md`, `results_ollama.json`, `results_groq.json` copied to `benchmarks/history/v1/` (to be committed).
- `src/llm/insights.py`: `OUTLINES` gives each preset a fixed list of "###" sections in table order (overview: Key figures,
  Category share, Order status mix, Top products, Bottom products; trend: Yearly trend, Monthly revenue, Best and worst month,
  Region comparison, Customer segment comparison; anomaly: Outlier counts, Largest orders and losses (2 tables), Discounts and
  losses, Unusual months, Shipping cost vs speed). The prompt lists them and says "Write every section, no extra sections";
  each table is labelled with its section. 250-450 words and numbers-only-from-tables kept. New `section_for_tables()`.
- `src/llm/prompts.py`: code rules "Round money to 2 dp; keep rates and ratios to 4 dp (or as a percentage with 2 dp)." and
  "For 'which / most / highest / lowest' questions, return the top rows with their values (sort_values + head), never only a label
  from idxmax/idxmin."; answer rules "Use at least 3 bullets, each containing a number from the table." and "When comparing the top
  two values, state the % gap; call a difference small only if it is under 5%." (layout now 3-5 bullets; the old "Note: the
  differences are small" line removed; the % gap is named as the only calculation allowed, since the no-new-numbers rule forbade it).
- `src/llm/formatting.py`: `normalize_markdown()` inserts a blank line between a list item and a following non-list line (skips
  indented continuations and code fences; idempotent). Applied in `pipeline.run_question` (answer) and `insights.run_insight`
  (report), so both display and memory get the normalised text.
- `scripts/run_benchmark.py`: `PREVIEW_ROWS = 50` result rows per question in the JSON (was 5); `comparison_section()` adds a
  "v1 -> v2" table to `benchmarks/results.md` from `benchmarks/history/v1/` (kept on every rebuild).
- `src/ui/tab_assistant.py`: docstring for the nested `target()`.
- Tests: new `tests/test_formatting.py` (11), +6 in test_insights (incl. 3 parametrised), +2 test_prompts, +1 test_pipeline, +1 test_benchmark.

### Phase 5 review-fix checks run on 2026-12-07
- `pytest -q` -> `196 passed in 8.92s` (175 earlier + 21 new).
- `python -m scripts.run_benchmark --provider ollama` -> accuracy **8/10**, completeness **19/20**, format **17/20**, median **20.4 s**.
  Misses unchanged: Q4 code still `.mean().round(2)` (0.19); Q5 still `value_counts().idxmax()` and the answer invents "100%".
- `python -m scripts.run_benchmark --provider groq` -> accuracy **10/10**, completeness **20/20**, format **14/20**, median **1.6 s**
  (rate limit hit 3 times, each rerun once after 60 s). Q4 now `.round(4)` -> correct.
- Benchmark totals v1 -> v2: Ollama 8/10, 19/20, 14/20, 18.4 s -> 8/10, 19/20, 17/20, 20.4 s;
  Groq 9/10, 20/20, 10/20, 1.6 s -> 10/10, 20/20, 14/20, 1.6 s.
- Anomaly preset, Groq (default settings): all 5 sections present in order, 387 words, 2.1 s.
- Anomaly preset, Ollama: FAILED with default settings — timed out at 120 s twice; with `LLM_TIMEOUT_SECONDS=300` it was cut off
  at `INSIGHT_MAX_TOKENS = 1200` (135.7 s). Diagnostic call with max_tokens 3000: all 5 sections present in order, but 504 words
  (lists every table row) and one wrong claim ("Overnight being the fastest").

### Phase 5 known issues (after review fixes)
- Ollama 3B cannot finish a preset report within the default 120 s timeout / 1,200 max tokens. Options for the owner: raise
  INSIGHT_MAX_TOKENS (e.g. 2,000) and LLM_TIMEOUT_SECONDS locally, or accept presets as Groq-quality only. Not changed (outside the brief).
- `formatting.format_value` shows every float to 2 dp, so the answer LLM still sees 0.19 even when code keeps 0.1852 (Groq Q4 answer
  says "0.19 %"). The 4 dp code rule only helps the accuracy check until the display formatting is changed. Not changed.
- The % gap is computed by the LLM; the 3B model produced a meaningless gap for a one-row result (Q5). A code-computed gap passed
  to the answer prompt would be more reliable.
- Groq answers still often below 60 words (format 14/20). Groq anomaly report mislabelled the "0" discount band as "0-10%".

## Known issues
- Python 3.14 is used locally. Streamlit Community Cloud must be set to the same version in Advanced settings; confirm it is offered.

## Deferred items (from Phase 1 review, 2026-12-05)
- README: add the Python 3.10+ requirement and Ollama setup notes (Phase 9). Done 2026-12-13.
- requirements: pin transitive dependencies for reproducible installs (Phase 9). Done 2026-12-13: `requirements-lock.txt`.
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
1. Owner reviews the Phase 5 review fixes and commits (including `benchmarks/history/v1/`); still to confirm: the all-orders default for the LLM.
2. Owner decides on the Ollama preset limit (INSIGHT_MAX_TOKENS / timeout) and the 2 dp display of rates in `format_value`.
3. Owner reviews the Phase 6 polish fixes and the final touch-up (see `docs/screenshots/`) in a browser, commits, and runs the Streamlit Cloud smoke deployment (Python version, secrets).
4. Owner verifies the Phase 7 review fixes (grounded narrative, "Code and data" check/LLM-call lines, Table override showing
   981,620.66 and Year 2024, PDF/Word tables), reviews the benchmark v3 and Ollama timing tables, and commits
   (including `benchmarks/history/v2/`). Owner decision: OLLAMA_KEEP_ALIVE for local demos.
5. Owner sets GROQ_API_KEY and runs `python -m scripts.run_benchmark --provider groq` to verify the year-scope fix
   against v3 (10/10, 20/20, 20/20); then reviews and commits the fix.
6. Phase 8 verified PASS WITH MINOR ISSUES (commit 90cc849).
7. Phase 9 completed and live verified (2026-12-13, two full demo runs); milestone M4 reached. Optional: set
   LLM_FALLBACK_MODEL in Streamlit secrets.
8. NEXT: Phase 10: report, demo and Q&A (NOT STARTED).
