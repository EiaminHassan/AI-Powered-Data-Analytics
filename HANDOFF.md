# HANDOFF.md

Written 2026-12-13, after building Phase 9 (hardening, full testing, deployment readiness, milestone M4).
CURRENT_STATUS.md was updated in the same step (section "Phase 9" has the full checklist and numbers).

## 1. The Goal
Phase 9 only: harden the app and make it deployment-ready. Groq rate-limit / transient-error handling with an optional
fallback model and a 4-call cap per question; the bare-label retry; an error-path sweep; secret safety; docstring and
type-hint gate; docs/security.md; requirements lock; README rewrite; performance re-check; fresh-clone test.
No new features, chart types or dependencies. No commits.

## 2. Where Things Stand
Verified (run on 2026-12-13):
- `pytest -q` -> `581 passed, 1 skipped` (422 before + 159 new; skip = existing pypdf test).
- Fresh clone of the local repo + the uncommitted Phase 9 working tree, new venv, no `.env`: install exit 0,
  `581 passed, 1 skipped`; headless health `ok`, `/` HTTP 200; AppTest: no exceptions, setup hint shown.
- Benchmark v4, Ollama qwen2.5-coder:3b: accuracy 8/10 -> 9/10 (Q5 fixed by the label re-ask), completeness 20/20,
  format 20/20, median 36.7 s (CPU shared with pytest; not a clean speed comparison).
- Performance: filtered aggregation warm median 4.50 ms (< 500 ms PASS); server ready 0.87 s; first full run 2.94 s;
  Compare 12-17 ms; story facts 41 ms.
- Phase 8 cleanup items (a), (c), (d), (e) were present; (b) causal wording was only a prompt instruction and is now
  rewritten in code (`soften_causal_wording`).

Unverified:
- Groq benchmark v4 (GROQ_API_KEY not set in the environment; the report says "not re-run").
- Live Groq 429 handling and the UI status line (tested with mocks only).
- Streamlit Cloud deployment with Python 3.14 (not deployed in this phase).

In progress: none. Not started: Phase 10 (report, demo, submission).

## 3. Files Involved
New: `src/llm/call_policy.py`, `src/llm/llm_errors.py`, `src/llm/label_retry.py`, `src/llm/question_guard.py`,
`scripts/build_security_doc.py`, `scripts/dataset_checks.py`, `scripts/perf_app.py`, `docs/security.md`,
`requirements-lock.txt`, `benchmarks/history/v3/`, six test files (`test_llm_resilience`, `test_label_retry_and_guard`,
`test_app_states`, `test_secrets`, `test_code_quality`, `test_security_doc`).
Changed: `src/config.py`, `src/llm/{llm_client,pipeline,answer_step,insights}.py`, `src/features/{grounded,comparison,storytelling}.py`,
`src/ui/{tab_assistant,tab_advanced,advanced_widgets,tab_overview,tab_explore,filters}.py`,
`scripts/{inspect_dataset,run_benchmark,benchmark_performance}.py`, `tests/test_llm_client.py`, `.env.example`, `CLAUDE.md`,
`README.md`, `benchmarks/results.md`, `benchmarks/results_ollama.json`, `docs/performance.md`, `CURRENT_STATUS.md`.

## 4. What Changed
- LLM client: 429 waits for Retry-After (<= 20 s) and retries once with a UI status line; then LLM_FALLBACK_MODEL once
  (answer labelled) or "The free Groq tier is busy (rate limit). Wait about a minute and ask again."; connection/5xx one
  retry after 2 s; truncated reply one retry with double tokens; 401 -> key message; timeout message with elapsed time.
  Every HTTP attempt counts in a per-action budget of 4 calls.
- Pipeline: bare 1x1 label for a ranking question -> one codegen re-ask in the existing retry slot; question guard
  (> 1,000 chars, non-English, off-topic) before any LLM call.
- UI: setup hint when the LLM is not configured; friendly empty state in Overview, Explore, Assistant, Compare, Story.
- Secrets: masked repr on settings and client; AST scan test; `.env.example` complete; CLAUDE.md rule.
- Quality gate, generated security doc, lock file, README rewrite, `inspect_dataset.py` split (output byte-identical).

## 5. What Failed and Why
- First `pkill` of the fresh-clone server matched its own shell (exit 144); the server was confirmed stopped afterwards.
- Groq was skipped by the benchmark because GROQ_API_KEY was not exported; the first report then compared v3 with itself,
  so `run_benchmark.py` now marks such a provider as "not re-run".
- Known quality issues: the 3B model renamed a column to "Label" after the re-ask (answer still correct); the causal
  rewrite does not fix verb agreement; the question guard is a short word list.

## 6. Next Step
Owner: review the diff; export GROQ_API_KEY and run `python -m scripts.run_benchmark --provider groq` for v4 Groq; supply
the live URL for README `<LIVE_URL>` and add the three app screenshots; optionally set LLM_FALLBACK_MODEL in Streamlit
secrets; deploy to Streamlit Cloud with Python 3.14 and the 7 secrets; verify Phase 9 and commit.

Prompt for a new session:
"Read CLAUDE.md and CURRENT_STATUS.md first (HANDOFF.md only if newer). Phase 9 (hardening, M4) is completed and awaiting
my verification; do not redo it. Do not read PROJECT_CONTEXT.md or any secrets file. Wait for my Phase 9 verdict, then
apply only the fixes I list, or start Phase 10 (report, demo and submission) if I say so. Never commit or push."
