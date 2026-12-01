import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import agents
from src.filing_evidence import FILING_INDEX, search_evidence
from src.tools import baseline_valuation


@pytest.fixture
def valuation_state():
    return {
        "financials": {"financials": {
            "free_cash_flow": {"value": 120},
            "operating_cash_flow": {"value": 200},
            "capital_expenditures": {"value": 70},
            "shares_outstanding": {"value": 10},
            "eps_basic": {"value": 2},
        }},
        "historical": {"revenue": [
            {"period_end": "2024-12-31", "value": 100},
            {"period_end": "2025-12-31", "value": 110},
        ]},
        "assumptions": {"growth_rate": 0.08, "discount_rate": 0.10, "terminal_growth_rate": 0.025},
    }


def test_plan_changes_computed_methods_without_changing_baseline(valuation_state):
    dcf_run = agents.node_valuation_engine({**valuation_state, "plan": {"methods": ["dcf"]}})
    pe_run = agents.node_valuation_engine({**valuation_state, "plan": {"methods": ["pe_ratio", "ev_ebitda"]}})

    assert set(dcf_run["valuation"]) == {"dcf", "ratios"}
    assert set(pe_run["valuation"]) == {"pe_ratio", "ratios"}
    assert pe_run["trace"][0] == "[VALUATION] Computed 1 valuation methods"
    assert "ev_ebitda" in pe_run["valuation_method_errors"]
    assert dcf_run["baseline"] == pe_run["baseline"]
    for side in (dcf_run["valuation"]["dcf"], dcf_run["baseline"]):
        assert side["assumptions_used"]["base_fcf"] == 120
        assert side["assumptions_used"]["shares_outstanding"] == 10
    assert dcf_run["baseline"]["assumptions"]["growth_rate"] == pytest.approx(0.07)


def test_g2_fallback_uses_computed_baseline_assumptions(valuation_state):
    fallback = agents.node_baseline_fallback(valuation_state)
    assert fallback["assumptions"]["is_baseline_fallback"]
    assert fallback["assumptions"]["growth_rate"] == pytest.approx(0.07)
    assert fallback["valuation"]["dcf"] == fallback["baseline"]


def test_run_valuation_compares_both_paths_from_one_edgar_read(monkeypatch):
    cache = Path(__file__).resolve().parents[1] / "data" / "aapl_edgar_cache.json"
    with cache.open(encoding="utf-8") as file:
        raw_data = json.load(file)
    calls = []

    def fetch(ticker, *, demo_mode):
        calls.append((ticker, demo_mode))
        return raw_data

    monkeypatch.setenv("DEMO_MODE", "false")
    monkeypatch.setattr(agents, "fetch_edgar_data", fetch)
    result = agents.run_valuation("AAPL", demo_mode=True)

    assert calls == [("AAPL", True)]
    assert result["assumptions"]["source"] == "Mock LLM"
    assert result["baseline"] == baseline_valuation(result["financials"], result["historical"])
    assert result["valuation"]["dcf"]["assumptions_used"]["base_fcf"] == result["baseline"]["assumptions_used"]["base_fcf"]


def test_fixed_tool_control_uses_reference_inputs_without_fetching_again(monkeypatch, valuation_state):
    messages_seen = []

    def invoke(messages):
        prompt = messages[-1].content
        messages_seen.append(prompt)
        if "Quantitative Analysis Results" in prompt:
            return SimpleNamespace(content='{"archetype":"mature_stable","methods":["dcf"]}')
        assert "Required output (JSON)" in prompt
        return SimpleNamespace(content='{"growth_rate":0.08,"discount_rate":0.10,"terminal_growth_rate":0.025}')

    def unexpected_fetch(*args, **kwargs):
        pytest.fail("The fixed-tool control must reuse the reference SEC inputs.")

    monkeypatch.setattr(agents, "_get_llm", lambda demo: SimpleNamespace(invoke=invoke))
    monkeypatch.setattr(agents, "fetch_edgar_data", unexpected_fetch)
    reference = {
        **valuation_state,
        "ticker": "AAPL",
        "demo_mode": False,
        "anomalies": [],
        "trace": ["[DONE] ReAct plan after 1 tool calls"],
    }
    fixed = agents.run_fixed_tool_comparison(reference)

    assert len(messages_seen) == 2
    assert fixed["plan"]["fixed_tool_calls_used"] == 2
    assert fixed["plan"]["tool_calls_used"] == 0
    assert fixed["valuation"]["dcf"]["assumptions_used"]["base_fcf"] == 120
    assert fixed["baseline"] == baseline_valuation(reference["financials"], reference["historical"])
    assert fixed["assumptions"]["source"] == "OpenAI"
    assert "[DONE] LLM-assisted plan produced" in fixed["trace"]
    assert reference["trace"] == ["[DONE] ReAct plan after 1 tool calls"]


@pytest.mark.parametrize("repaired", [True, False])
def test_g2_rechecks_the_current_proposal(monkeypatch, valuation_state, repaired):
    repair_prompts = []

    def invoke(messages):
        prompt = messages[-1].content
        if "Quantitative Analysis Results" in prompt:
            return SimpleNamespace(content='{"archetype":"mature_stable","methods":["dcf"]}')
        discount_rate = 0.02
        if "Fix the violations" in prompt:
            repair_prompts.append(prompt)
            if repaired:
                discount_rate = 0.09
        return SimpleNamespace(content=json.dumps({
            "growth_rate": 0.05, "discount_rate": discount_rate, "terminal_growth_rate": 0.025,
        }))

    monkeypatch.setattr(agents, "_get_llm", lambda demo: SimpleNamespace(invoke=invoke))
    reference = {
        **valuation_state, "ticker": "AAPL", "demo_mode": False, "anomalies": [],
        "trace": ["[DONE] ReAct plan after 1 tool calls"],
    }
    result = agents.run_fixed_tool_comparison(reference)
    assert len(repair_prompts) == (1 if repaired else 2)
    assert "5% ≤ WACC ≤ 25%" in repair_prompts[0]
    assert "[G2 iter 1] 2 violations found" in result["trace"]

    if repaired:
        assert "[G2 iter 2] 0 violations found" in result["trace"]
        assert result["g2_violations"] == []
        assert result["valuation"]["dcf"]["assumptions_used"]["discount_rate"] == "9.0%"
        assert not result["assumptions"].get("is_baseline_fallback")
    else:
        assert result["iteration"] == 3
        assert len(result["g2_violations"]) == 2
        assert result["assumptions"]["is_baseline_fallback"]
        assert result["valuation"]["dcf"] == result["baseline"]


def test_meta_filing_scenario_preserves_the_reported_valuation():
    cache = Path(__file__).resolve().parents[1] / "data" / "meta_edgar_cache.json"
    reference = {"ticker": "META", "raw_edgar_data": json.loads(cache.read_text(encoding="utf-8"))}
    reference.update(agents.node_normalize_xbrl(reference))
    reference.update(agents.node_anomaly_scan(reference))
    assert reference["filing_evidence"] == list(FILING_INDEX)
    reference.update({"assumptions": {}, "plan": {"methods": ["dcf", "pe_ratio"]}})

    reported = agents.node_valuation_engine(reference)
    reference["plan"]["filing_evidence_id"] = FILING_INDEX[0]["id"]
    proposed = agents.node_valuation_engine(reference)

    assert reported["evidence_sensitivity"] == {}
    assert reported["valuation"]["dcf"]["assumptions_used"]["shares_outstanding"] == 2_530_000_000
    assert reported["baseline"]["assumptions_used"]["shares_outstanding"] == 2_530_000_000
    assert proposed["valuation"] == reported["valuation"]
    assert proposed["valuation"]["pe_ratio"]["basis_value"] == 23.98
    sensitivity = proposed["evidence_sensitivity"]
    assert sensitivity["source"]["accession"] == "0001628280-26-003942"
    assert sensitivity["scenario_basic_eps"] == 30.30
    assert sensitivity["reported_implied_value"] == 599.50
    assert sensitivity["scenario_implied_value"] == pytest.approx(757.52, abs=0.01)

    reference["financials"]["financials"]["weighted_average_basic_shares"]["period_end"] = "2024-12-31"
    invalid = agents.node_valuation_engine(reference)["evidence_sensitivity"]
    assert "same annual period" in invalid["error"]


def test_filing_recovery_comparison_shares_restricted_index(monkeypatch):
    cache = Path(__file__).resolve().parents[1] / "data" / "meta_edgar_cache.json"
    reference = {"ticker": "META", "raw_edgar_data": json.loads(cache.read_text(encoding="utf-8"))}
    reference.update(agents.node_normalize_xbrl(reference))
    reference.update(agents.node_anomaly_scan(reference))
    reference.update(demo_mode=False, trace=["[DONE] ReAct plan after 1 tool calls"])
    received_indexes = []

    def plan_filing_review(state, *, fixed_tools):
        index = state["filing_evidence"]
        received_indexes.append(index)
        assert state["financials"] == reference["financials"]
        assert not search_evidence("tax provision", index)
        matches = search_evidence("discrete charge", index)
        assert [record["id"] for record in matches] == [FILING_INDEX[0]["id"]]
        return {
            "plan": {"methods": ["pe_ratio"], "filing_evidence_id": None if fixed_tools else matches[0]["id"]},
            "trace": ["[DONE] LLM-assisted plan produced" if fixed_tools else "[DONE] ReAct plan after 3 tool calls"],
        }

    monkeypatch.setattr(agents, "node_filing_analyst", plan_filing_review)
    outcomes = agents.run_filing_recovery_comparison(reference)

    assert len(received_indexes) == 2 and received_indexes[0] == received_indexes[1]
    assert search_evidence("tax provision", reference["filing_evidence"])
    assert outcomes["fixed"]["evidence_sensitivity"] == {}
    assert outcomes["react"]["evidence_sensitivity"]["scenario_basic_eps"] == 30.30

    received_indexes.clear()
    trial = agents.run_filing_search_trial(reference)
    assert trial == outcomes["react"]
    assert len(received_indexes) == 1
    assert search_evidence("tax provision", reference["filing_evidence"])


def test_react_only_uses_a_filing_supplement_it_retrieved(valuation_state):
    valuation_state["financials"]["financials"]["shares_outstanding"]["source_accession"] = "verified-10-k"
    plan = {"methods": ["dcf", "pe_ratio"], "trace": ["[DONE] ReAct plan after 2 tool calls"]}

    skipped = agents.node_valuation_engine({**valuation_state, "plan": plan})
    assert "dcf" not in skipped["valuation"]
    assert "pe_ratio" in skipped["valuation"]
    assert "did not retrieve" in skipped["valuation_method_errors"]["dcf"]
    assert skipped["baseline"]["assumptions_used"]["shares_outstanding"] == 10

    plan["filing_share_lookup_used"] = True
    recovered = agents.node_valuation_engine({**valuation_state, "plan": plan})
    assert recovered["valuation"]["dcf"]["assumptions_used"]["shares_outstanding"] == 10
