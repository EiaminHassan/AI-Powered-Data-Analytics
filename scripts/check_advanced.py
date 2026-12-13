"""Live check of the Advanced tab (Phase 8): the three comparison presets and two data stories with a real LLM.

Usage:
    python -m scripts.check_advanced [--provider ollama|groq] [--no-samples]

Prints each comparison's KPIs (A, B, % difference vs B), its narrative check status, issues and LLM calls, then
each story's title, per-section chart and check status. Writes docs/samples/compare_2023_vs_2024.{pdf,docx} and
docs/samples/story_all_data.{pdf,docx} unless --no-samples is given.
"""

from __future__ import annotations

import argparse
import time

from src.config import DOCS_DIR
from src.data.cleaning import clean_dataset
from src.data.loader import load_dataset
from src.export.docx_report import build_docx
from src.export.feature_reports import build_comparison_report, build_story_report
from src.export.pdf_report import build_pdf
from src.features.comparison import PRESETS, compare, kpi_display_table, run_comparison_narrative
from src.features.slices import comparison_frame, ignored_filters_note
from src.features.storytelling import run_story
from src.llm.answer_step import calls_summary
from scripts.ask import PROVIDERS, make_client

SAMPLES_DIR = DOCS_DIR / "samples"


def _save(content, stem: str) -> None:  # noqa: ANN001 - ReportContent
    """Write a ReportContent as PDF and DOCX into docs/samples."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    (SAMPLES_DIR / f"{stem}.pdf").write_bytes(build_pdf(content))
    (SAMPLES_DIR / f"{stem}.docx").write_bytes(build_docx(content))
    print(f"  saved docs/samples/{stem}.pdf and .docx")


def main() -> None:
    """Run the comparisons and stories and print the results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=PROVIDERS, default=None)
    parser.add_argument("--no-samples", action="store_true")
    args = parser.parse_args()
    client = make_client(args.provider)
    print(f"Provider/model: {client.provider} / {client.model}")
    raw = load_dataset()
    data = clean_dataset(raw)[0]
    for name, (a, b) in PRESETS.items():
        filters_text = f"All data · realised orders; {ignored_filters_note(a.dimension, {})}"
        start = time.perf_counter()
        result = compare(comparison_frame(data, {}, a.dimension), a, b)
        narrative = run_comparison_narrative(result, client, filters_text)
        print(f"\n=== Compare {name} ({time.perf_counter() - start:.1f} s)")
        print(kpi_display_table(result).to_string(index=False))
        print(f"  narrative check: {narrative.check_status or '-'}; issues in first draft: {narrative.issues or 'none'}")
        print(f"  error: {narrative.error}" if narrative.error else f"  LLM calls: {calls_summary(narrative.llm_calls)}")
        print("  --- narrative ---\n" + "\n".join(f"  {line}" for line in (narrative.markdown or "").splitlines()))
        if name == "2023 vs 2024" and not args.no_samples:
            _save(build_comparison_report(result, raw, filters_text, client.settings), "compare_2023_vs_2024")
    realised = data[data["Is_Realised"]]
    europe = data[(data["Region"] == "Europe") & (data["Year"] == 2024)]
    stories = (("All data · realised orders", realised, data, "story_all_data"),
               ("Year: 2024 · Region: Europe · realised orders", europe[europe["Is_Realised"]], europe, None))
    for filters_text, df, all_df, stem in stories:
        story = run_story(df, all_df, client, filters_text)
        print(f"\n=== Story: {filters_text} ({story.elapsed_s:.1f} s, {len(df):,} orders)")
        print(f"  title: {story.title}\n  check: {story.check_status}; note: {story.note or '-'}")
        print(f"  LLM calls: {calls_summary(story.llm_calls)}")
        for section in story.sections:
            print(f"  [{section.title}] chart={section.chart_id} check={section.check_status}")
            print("\n".join(f"    {line}" for line in section.markdown.splitlines()))
            print(f"    caption: {section.caption}")
        if stem and not args.no_samples:
            _save(build_story_report(story, raw, client.settings), stem)


if __name__ == "__main__":
    main()
