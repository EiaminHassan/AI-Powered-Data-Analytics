# HANDOFF.md

Written 2026-12-07, after building Phase 7 (AI-driven charts and exports). CURRENT_STATUS.md was updated in the same step.

## 1. The Goal
Phase 7 only (criteria C3 and C4):
- C3: AI-driven chart selection. Each answer gets an automatically chosen chart (metric, bar, line, scatter or table),
  a one-sentence caption and a chart-type override that does not call the LLM again.
- The AI Assistant answers on the sidebar-filtered data.
- C4: PDF, Word, PNG and SVG exports.
No Phase 8 work. Sandbox unchanged. No commits.

## 2. Where Things Stand
Owner decision (2026-12-07): the assistant uses exactly the dashboard's filtered frame. By default that is realised orders
only, so unqualified questions now answer on realised orders.

Verified (run by me on 2026-12-07):
- `pytest -q` -> `340 passed, 1 skipped in 22.16s` (289 before + 52 new; the skip is the optional pypdf test, as briefed).
- Streamlit AppTest of `app.py` with a scripted fake LLM: no exceptions.
  - The chart type selector, caption, "Auto: ..." reason and "Filters: ..." line render.
  - All 6 download buttons render.
  - Overriding to Table makes 0 LLM calls.
  - A second question under Region=Europe shows its own filters.
- Headless app: health `ok`, HTTP 200, no log errors (port 8599, stopped afterwards).
- Live checks (Ollama qwen2.5-coder:3b):
  1. North America 981,620.66, bar chart, LLM caption.
  2. Monthly revenue 2024 gives a line chart.
  3. Discount vs margin gives a scatter of the 9 discount levels.
  4. Europe filter gives Italy 213,350.05; pandas confirms this.
- `docs/samples/` holds sample_answer.pdf/.docx and sample_chart.png/.svg from live check 1. The DOCX structure was checked
  with python-docx and the PNG by eye.

Unverified:
- The PDF layout by eye. WSL has no PDF renderer; structure is tested through `build_pdf_with_outline`.
- Real browser clicks on the download buttons (the deferred callables run only on a click; the same builders were called
  directly and work).
- Plotly hovers in the browser.

In progress: nothing. Not started: Phase 8, 9, 10.

Known failures/limitations:
- The 3B model writes wrong or invented numbers in some narratives (check 2 says June is highest; check 4 invents
  Germany/France values; the sample's "85.3%").
- Captions are protected: an LLM caption must quote a number from the result, otherwise the data fallback is used.
  Narratives are not protected.
- Groq was not run in this phase.

## 3. Files Involved
New:
- `src/viz/auto_chart.py`, `src/viz/auto_figures.py`*, `src/viz/chart_text.py`*, `src/viz/static_charts.py`
- `src/export/__init__.py`, `report_content.py`, `pdf_report.py`, `docx_report.py`
- `src/ui/assistant_widgets.py`
- `tests/test_auto_chart.py`, `test_static_charts.py`, `test_exports.py`, `test_pipeline_filters.py`
- `docs/samples/*`

(*) Extra files not in the brief's list. They keep `auto_chart.py` near the ~300-line guide.

Changed:
- `src/llm/pipeline.py`, `prompts.py`, `memory.py`, `formatting.py`
- `src/viz/theme.py`, `src/ui/tab_assistant.py`, `app.py`
- `scripts/ask.py`, `tests/test_formatting.py`
- `CLAUDE.md` (ask command line), `CURRENT_STATUS.md`, `HANDOFF.md`

No new dependencies. matplotlib, fpdf2 and python-docx were already pinned in requirements.txt. No fonts are committed;
DejaVu Sans comes from matplotlib.

## 4. What Changed
- Pipeline steps after the sandbox:
  - `choose_chart` picks the chart, and `describe_chart` passes it to the answer prompt.
  - The answer prompt asks for a final "Caption:" line, which is parsed and stripped.
  - The fallback caption is used when the caption is missing, over 40 words or quotes no result number (caption_source
    shows in "Code and data").
- Filters:
  - The prompt gets a "DATA SCOPE: ... already filtered to: <filters> (N orders). Do not re-apply these filters." block.
  - The realised-only line is added when the status toggle is off.
  - An empty frame gives "No orders match the current filters." with no LLM call.
  - Turns store their filters, and a changed filter adds "(filters changed since the last question)" to the follow-up.
- Exports:
  - Each export uses the filters stored with its turn.
  - The per-answer PNG/SVG/PDF/Word follow the chart override; the conversation export uses each turn's auto chart.

## 5. What Failed and Why
- The first export smoke test printed a placeholder stub I had left in report_content.py. It was removed before the tests.
- The PDF could not be viewed (`pdftoppm` is missing), so the PDF layout stays unverified.
- Static images on first look had three problems:
  - The table image had empty space; it is now fitted to the axes.
  - The line chart skipped month labels; tick thinning now applies only above 12 points.
  - The metric card showed "Result" twice.
- Live check 2 (first run) kept a wrong LLM caption. I added the caption grounding rule; on the rerun the caption was the
  correct fallback.
- `scripts.ask` printed many fontTools INFO lines (fpdf2 subsetting). That logger is now set to WARNING in the script.
- A test-count typo in CURRENT_STATUS (21/10 instead of 20/9) was corrected after recounting.

## 6. Next Step
Owner checks in the browser (`streamlit run app.py`, then the **AI Assistant** tab):
1. Ask "Which region has the highest realised revenue?". Expect a bar chart with the four regions in fixed colours, an
   italic caption, "Auto: Bar: compares 4 regions" and "Filters: All data · realised orders".
2. Change **Chart type** to Table and back to Bar. The chart redraws instantly with no "Thinking..." indicator.
3. Click **Download PDF**, **Download Word**, **Chart PNG** and **Chart SVG**. Open each file. The PNG/SVG should match
   the selected chart type.
4. Ask "Show monthly revenue for 2024". Expect a line chart with month names.
5. In the sidebar pick Region = Europe and ask "Which country has the highest revenue?". Expect a European country only,
   and "Filters: Region: Europe · realised orders" under the answer, while the first answer still shows its old filters.
6. Click **Reset filters**, then pick Year = 2021, Country = Canada, Category = Books & Media and Customer segment = VIP.
   This combination has 0 realised orders (checked with pandas). The sidebar should show "Showing 0 of 10,000 orders", and
   any question should give "No orders match the current filters." at once, with no "Thinking..." indicator.
7. Open **Export whole conversation** and download the PDF and Word. Every answer should appear with its own filters.
8. Open `docs/samples/sample_answer.pdf` and `.docx` and check the layout.

Then commit, and start Phase 8 when ready.

Prompt to paste into a new session:

> Read CLAUDE.md, then CURRENT_STATUS.md and HANDOFF.md. Phase 7 (AI-driven charts, sidebar filters in the AI Assistant,
> PDF/Word/PNG/SVG exports) was built on 2026-12-07: 340 tests pass (1 optional pypdf test skipped), live checks done with
> Ollama, samples in docs/samples/. I have checked it in the browser and committed it. Confirm `pytest -q` still passes,
> then wait for my go-ahead before starting Phase 8 (Compare D5 and Data Story D6). Do not git commit or push.
