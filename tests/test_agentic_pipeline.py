"""
Offline evidence that the agentic pipeline works on real companies.

Uses the committed SEC snapshots and 10-K texts, and replays the model turns
recorded by tests/test_live_agent.py. No network, no API key, no cost.

  1. Signal detection on real data matches the ground truth for every case, and
     companies without signals never reach the model.
  2. Replaying each recorded investigation through the current tools and gate
     reproduces the recorded findings, and they meet the ground truth.
  3. Without the agent, signals stay unresolved and no adjusted valuation exists.
  4. Tampered agent output is rejected by the evidence gate before it can change a figure.
"""

import json

import pytest

from src import anomaly_investigator
from src.agents import node_baseline_fallback, node_investigate_anomalies, node_valuation_engine
from src.evidence_gate import verify_findings
from src.filing_text import load_annual_report
from src.investigation_signals import detect_investigation_signals
from tests.agent_cases import CASES, CONTROLS, case_by_ticker, grade, passed
from tests.agent_cassette import Replayer, cassette_path, pinned_state

RECORDED = [case for case in CASES if cassette_path(case.ticker).exists()]


def _investigate(ticker, monkeypatch, edit=None):
    replayer = Replayer(monkeypatch, cassette_path(ticker), edit)
    state = {**pinned_state(ticker), "demo_mode": False}
    monkeypatch.setattr("src.agents._get_llm", lambda demo: type("Model", (), {"model_name": replayer.model})())
    return state, node_investigate_anomalies(state)["investigation"], replayer


# 1. Signals ────────────────────────────────────────────────

@pytest.mark.parametrize("case", CASES, ids=lambda case: case.ticker)
def test_signals_on_real_filings_match_ground_truth(case):
    state = pinned_state(case.ticker)
    kinds = sorted(s["kind"] for s in detect_investigation_signals(state["financials"], state["historical"],
                                                                   state["raw_edgar_data"]))
    assert kinds == sorted(e.kind for e in case.expectations)


@pytest.mark.parametrize("ticker", CONTROLS)
def test_companies_without_signals_never_reach_the_model(ticker, monkeypatch):
    def no_calls(*args, **kwargs):
        raise AssertionError("The model was called for a company without signals.")

    monkeypatch.setattr(anomaly_investigator, "chat_step", no_calls)
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    investigation = node_investigate_anomalies({**pinned_state(ticker), "demo_mode": False})["investigation"]
    assert investigation["status"] == "no_signals" and investigation["signals"] == []


# 2. Replay ─────────────────────────────────────────────────

def test_every_case_has_a_recorded_investigation():
    assert [case.ticker for case in RECORDED] == [case.ticker for case in CASES]


@pytest.mark.parametrize("case", RECORDED, ids=lambda case: case.ticker)
def test_replayed_investigation_reproduces_and_meets_ground_truth(case, monkeypatch):
    _, investigation, replayer = _investigate(case.ticker, monkeypatch)
    recorded = replayer.cassette["outcome"]

    assert replayer.turn == len(replayer.cassette["steps"])
    assert investigation["tool_calls"] == recorded["tool_calls"]
    assert [{"signal_id": f["signal_id"], "status": f["status"], "cause": f.get("cause", ""),
             "adjustment": f.get("adjustment"), "evidence": [e["paragraph_id"] for e in f["evidence"]]}
            for f in investigation["findings"]] == recorded["findings"]

    rows = grade(case, investigation)
    assert rows == recorded["grades"]
    assert passed(rows), rows


def test_replayed_meta_findings_change_the_valuation(monkeypatch):
    state, investigation, _ = _investigate("META", monkeypatch)
    state = {**state, "investigation": investigation, "plan": {"methods": ["pe_ratio", "dcf"]},
             "assumptions": {"growth_rate": 0.10, "discount_rate": 0.095, "terminal_growth_rate": 0.025}}
    update = node_valuation_engine(state)
    normalized = update["normalized_valuation"]
    applied = {a["metric"]: a for a in normalized["applied"]}

    assert applied["net_income"]["after"] - applied["net_income"]["before"] == 15.93e9
    assert applied["shares_outstanding"]["after"] == 2.53e9
    reported_eps = update["valuation"]["pe_ratio"]["basis_value"]
    assert normalized["results"]["pe_ratio"]["basis_value"] > reported_eps


def test_replayed_disney_trap_changes_no_figure(monkeypatch):
    state, investigation, _ = _investigate("DIS", monkeypatch)
    finding = investigation["findings"][0]
    assert finding["status"] == "explained" and finding["adjustment"] is None
    assert "hulu" in " ".join(e["quote"] for e in finding["evidence"]).lower()
    update = node_valuation_engine({**state, "investigation": investigation, "plan": {"methods": ["pe_ratio"]},
                                    "assumptions": {}})
    assert update["normalized_valuation"] == {}


def test_g2_fallback_preserves_meta_filing_adjustments(monkeypatch):
    state, investigation, _ = _investigate("META", monkeypatch)
    update = node_baseline_fallback({**state, "investigation": investigation})
    adjusted = update["normalized_valuation"]

    assert {item["metric"] for item in adjusted["applied"]} == {"net_income", "shares_outstanding"}
    assert adjusted["results"]["dcf"]["assumptions_used"]["shares_outstanding"] == 2.53e9
    assert adjusted["results"]["dcf"]["assumptions_used"]["growth_rate"] == (
        update["valuation"]["dcf"]["assumptions_used"]["growth_rate"]
    )


# 3. Without the agent ──────────────────────────────────────

def test_without_a_model_signals_stay_unresolved_and_no_adjusted_valuation(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    state = {**pinned_state("META"), "demo_mode": True}
    investigation = node_investigate_anomalies(state)["investigation"]
    assert investigation["status"] == "skipped"
    assert investigation["unresolved"] == ["S1", "S2", "S3"]
    update = node_valuation_engine({**state, "investigation": investigation, "plan": {"methods": ["pe_ratio"]},
                                    "assumptions": {}})
    assert update["normalized_valuation"] == {}


# 4. Tampered agent output ──────────────────────────────────

def _meta_submission():
    replayer_cassette = json.loads(cassette_path("META").read_text(encoding="utf-8"))
    last = next(c for step in reversed(replayer_cassette["steps"]) for c in step["tool_calls"]
                if c["name"] == "submit_findings")
    findings = json.loads(last["arguments"])["findings"]
    state = pinned_state("META")
    document, _ = load_annual_report(state["raw_edgar_data"], state["financials"], demo_mode=True)
    signals = detect_investigation_signals(state["financials"], state["historical"], state["raw_edgar_data"])
    retrieved = {e["paragraph_id"] for f in findings for e in f.get("evidence") or []}
    return findings, signals, document, retrieved


def test_recorded_meta_submission_passes_the_gate_unchanged():
    findings, signals, document, retrieved = _meta_submission()
    accepted, rejected = verify_findings(findings, signals, document, retrieved)
    assert rejected == [] and len(accepted) == 3


def _alter_charge_quote(finding):
    item = next(e for e in finding["evidence"] if "15.93" in e["quote"])
    item["quote"] = item["quote"].replace("15.93", "19.93")


@pytest.mark.parametrize(("tamper", "reason"), [
    (lambda f: f[0]["adjustment"].update(amount=20e9), "not stated in the quoted text"),
    (lambda f: _alter_charge_quote(f[0]), "verbatim"),
    (lambda f: f[0].update(recurring=True), "non-recurring"),
    (lambda f: f[1]["adjustment"].update(amount=3.1e9), "share count"),
], ids=["inflated_amount", "altered_quote", "recurring_item", "wrong_share_count"])
def test_tampered_agent_output_is_rejected(tamper, reason):
    findings, signals, document, retrieved = _meta_submission()
    by_signal = {f["signal_id"]: f for f in findings}
    ordered = [by_signal["S1"], by_signal["S2"]]
    tamper(ordered)
    accepted, rejected = verify_findings(ordered, signals, document, retrieved)
    assert reason in rejected[0]["reason"]
    assert all(f["signal_id"] != rejected[0]["signal_id"] for f in accepted)


def test_quotes_from_unread_paragraphs_are_rejected():
    findings, signals, document, _ = _meta_submission()
    _, rejected = verify_findings(findings, signals, document, retrieved_ids=set())
    assert {r["signal_id"] for r in rejected} == {"S1", "S2", "S3"}
    assert all("retriev" in r["reason"] for r in rejected)
