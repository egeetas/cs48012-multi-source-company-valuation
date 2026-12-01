"""
Live tests: the real model investigates real filings.

Skipped unless RUN_LIVE_TESTS=1. They call the OpenAI API with the model set in
.env (OPENAI_MODEL) and cost money on every run. SEC data comes from committed
snapshots (data/*_edgar_cache.json, data/filings/), so only the model varies.

    RUN_LIVE_TESTS=1 venv/bin/python -m pytest tests/test_live_agent.py -v -s
    RUN_LIVE_TESTS=1 RECORD_CASSETTE=1 ...   # also re-records the offline replays

Ground truth per company is in tests/agent_cases.py.
"""

import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

from src.agents import node_investigate_anomalies, run_valuation
from tests.agent_cases import CASES, CONTROLS, grade, passed
from tests.agent_cassette import Recorder, cassette_path, pinned_state

load_dotenv(Path(__file__).parents[1] / ".env")

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_LIVE_TESTS") != "1" or not os.environ.get("OPENAI_API_KEY"),
    reason="Live model tests run only with RUN_LIVE_TESTS=1 and an OPENAI_API_KEY.",
)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.ticker)
def test_live_agent_matches_ground_truth(case, monkeypatch):
    recorder = Recorder(monkeypatch) if os.environ.get("RECORD_CASSETTE") == "1" else None
    investigation = node_investigate_anomalies({**pinned_state(case.ticker), "demo_mode": False})["investigation"]
    assert sorted(s["kind"] for s in investigation["signals"]) == sorted(e.kind for e in case.expectations)

    rows = grade(case, investigation)
    usage = investigation.get("usage", {})
    print(f"\n{case.ticker}: {investigation['tool_calls']} tool calls, "
          f"{usage.get('input_tokens', 0):,} input / {usage.get('output_tokens', 0):,} output tokens")
    for row in rows:
        print(f"  {row['signal_id']} {row['kind']:<26} {row['grade']:<9} {row['reason']}")
    for rejection in investigation["rejected"]:
        print(f"  GE rejected {rejection['signal_id']}: {rejection['reason']}")
    if recorder:
        recorder.save(cassette_path(case.ticker), f"{case.ticker} {case.period}", investigation, rows)
    assert passed(rows), rows


@pytest.mark.parametrize("ticker", CONTROLS)
def test_live_companies_without_signals_never_call_the_model(ticker, monkeypatch):
    from src import anomaly_investigator

    def no_calls(*args, **kwargs):
        raise AssertionError("A company without signals must not call the model.")

    monkeypatch.setattr(anomaly_investigator, "chat_step", no_calls)
    investigation = node_investigate_anomalies({**pinned_state(ticker), "demo_mode": False})["investigation"]
    assert investigation["status"] == "no_signals" and investigation["tool_calls"] == 0


def test_live_pipeline_reports_adjusted_valuation_for_meta(monkeypatch):
    import src.agents as agents
    from src import tools
    monkeypatch.setattr(agents, "fetch_edgar_data", lambda t, demo_mode=None: tools.fetch_edgar_data(t, demo_mode=True))
    state = run_valuation("META", demo_mode=False)

    applied = {a["metric"]: a for a in state["normalized_valuation"].get("applied", [])}
    reported_income = state["financials"]["financials"]["net_income"]["value"]
    assert abs(applied["net_income"]["after"] - reported_income - 15.93e9) <= 0.005 * 15.93e9
    assert any(line.startswith("[DONE] ReAct") for line in state["trace"]), "Filing analyst did not finish ReAct"
    assert "15.93" in state["report"]
    assert state["g3_violations"] == []
