"""App-level timings for docs/performance.md: cold start and the D5/D6 computations without any LLM call.

Used by scripts.benchmark_performance. Cold start is measured in fresh processes:
1. `streamlit run app.py` headless until /_stcore/health answers "ok" (server ready);
2. Streamlit AppTest running app.py once in a new Python process (data load + every tab drawn), which is what the
   first visitor waits for after the server is up.
The Compare and Story numbers time only pandas work (and the story's fallback charts); the LLM is never called.
"""

from __future__ import annotations

import os
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable

import pandas as pd

from src.config import PROJECT_ROOT
from src.features.comparison import PRESETS, compare, comparison_facts
from src.features.slices import comparison_frame
from src.features.storytelling import build_story_facts, run_story
from src.llm.llm_client import LLMConnectionError, LLMResponse

RUNS = 5
HEALTH_TIMEOUT_S = 90.0
FIRST_RUN_CODE = ("import time; s = time.perf_counter(); from streamlit.testing.v1 import AppTest; "
                  "at = AppTest.from_file('app.py', default_timeout=120).run(); "
                  "assert not at.exception, at.exception; print(f'{time.perf_counter() - s:.3f}')")


class _NoLLM:
    """A client whose every call fails at once, so run_story builds its LLM-free fallback (facts + charts)."""

    provider, model = "none", "none"

    def chat(self, messages: list[dict[str, str]], max_tokens: int, temperature: float = 0.0,
             json_mode: bool = False) -> LLMResponse:
        """Always raise; no network."""
        raise LLMConnectionError("no LLM in the performance benchmark")


def _median_ms(func: Callable[[], object], runs: int = RUNS) -> float:
    """Median wall time of `runs` calls, in ms."""
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        func()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


def feature_timings(clean: pd.DataFrame) -> dict[str, float]:
    """Median ms of each Compare preset (frame + KPIs/mix/trend + facts) and of the story facts and fallback story.

    Args:
        clean: The cleaned dataset (all statuses).

    Returns:
        {label: median ms}.
    """
    out: dict[str, float] = {}
    for name, (a, b) in PRESETS.items():
        def run(a=a, b=b) -> None:
            """One comparison without the narrative."""
            comparison_facts(compare(comparison_frame(clean, {}, a.dimension), a, b))
        out[f"Compare {name} (KPIs, mix, trend, facts)"] = _median_ms(run)
    realised = clean[clean["Is_Realised"]]
    out["Story facts, all data (4 fact packs)"] = _median_ms(lambda: build_story_facts(realised, clean, "All data"))
    out["Story without LLM, all data (facts + 4 charts)"] = _median_ms(
        lambda: run_story(realised, clean, _NoLLM(), "All data"), runs=3)
    return out


def _free_port() -> int:
    """An unused local TCP port."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def server_ready_seconds() -> float:
    """Seconds from `streamlit run app.py` (headless) to /_stcore/health == "ok"; the server is then stopped.

    Returns:
        The seconds, or float("nan") when the server did not become healthy within HEALTH_TIMEOUT_S.
    """
    port = _free_port()
    cmd = [sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true",
           "--server.port", str(port), "--browser.gatherUsageStats", "false"]
    start = time.perf_counter()
    proc = subprocess.Popen(cmd, cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        while time.perf_counter() - start < HEALTH_TIMEOUT_S:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=1) as reply:
                    if reply.read().decode().strip() == "ok":
                        return time.perf_counter() - start
            except OSError:
                time.sleep(0.1)
        return float("nan")
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def first_run_seconds() -> float:
    """Seconds for the first full script run of app.py (AppTest) in a fresh Python process.

    Returns:
        The seconds reported by the child process.
    """
    env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT)}
    done = subprocess.run([sys.executable, "-c", FIRST_RUN_CODE], cwd=PROJECT_ROOT, env=env, check=True,
                          capture_output=True, text=True, timeout=300)
    return float(done.stdout.strip().splitlines()[-1])


def app_section(features: dict[str, float], ready_s: float, first_run_s: float) -> str:
    """Markdown section with the cold-start and D5/D6 timings.

    Args:
        features: Output of feature_timings().
        ready_s: Output of server_ready_seconds().
        first_run_s: Output of first_run_seconds().

    Returns:
        The section text.
    """
    rows = "\n".join(f"| {label} | {ms:,.1f} |" for label, ms in features.items())
    return f"""
## App cold start (headless)

| Measure | Seconds |
|---|---:|
| `streamlit run app.py` until `/_stcore/health` is "ok" | {ready_s:.2f} |
| First full script run of `app.py` in a fresh process (AppTest: load + clean data, draw every tab) | {first_run_s:.2f} |

The first number is server start-up; the second is what the first visitor waits for (later reruns reuse the
cached data). Streamlit Cloud adds container start-up when a sleeping app is woken.

## Compare (D5) and Story (D6) computations without the LLM

Median of {RUNS} runs (3 for the fallback story) on the full cleaned dataset; the LLM is never called.

| Computation | ms |
|---|---:|
{rows}
"""
