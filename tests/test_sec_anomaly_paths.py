import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import agents
from src.filing_analyst import run_filing_analyst
from tests.test_filing_analyst_react import _completion, _stub_openai


TESTS_DIR = Path(__file__).resolve().parent
DISTRESS_CASES = {"INTC": ("2024-12-28", 45), "BA": ("2024-12-31", 35)}


def sec_case(ticker):
    state = {"ticker": ticker, "raw_edgar_data": {}, "historical": {},
             "assumptions": {"growth_rate": 0.03, "discount_rate": 0.10, "terminal_growth_rate": 0.025}}
    if ticker == "META":
        cache = TESTS_DIR.parent / "data" / "meta_edgar_cache.json"
        state["raw_edgar_data"] = json.loads(cache.read_text(encoding="utf-8"))
    else:
        state["fiscal_period"] = DISTRESS_CASES[ticker][0]
        state.update(agents.node_fetch_edgar(state))
    state.update(agents.node_normalize_xbrl(state))
    state.update(agents.node_anomaly_scan(state))
    return state


def tool_call(name, **arguments):
    return _completion({"tool_calls": [{"id": name, "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)}}]}, finish_reason="tool_calls")


def draft(archetype, methods, **evidence):
    return _completion({"content": json.dumps({"archetype": archetype, "methods": methods, **evidence})})


@pytest.mark.parametrize("ticker", ["META", "INTC", "BA"])
def test_real_sec_facts_support_different_follow_up_tools(monkeypatch, ticker):
    state = sec_case(ticker)
    company_inputs = state["financials"]["financials"]
    events = []

    def respond(request):
        payload = json.loads(request.content)
        if payload["tool_choice"] == "required":
            return tool_call("analyze_margin_trends" if state["filing_evidence"] else "assess_financial_health")

        previous = payload["messages"][-1]
        tool = previous["tool_call_id"]
        outcome = json.loads(previous["content"])
        events.append((tool, outcome))

        match tool:
            case "analyze_margin_trends":
                assert outcome["open_question"]
                return tool_call("search_10k_evidence", query="discrete tax charge")
            case "search_10k_evidence":
                [match] = outcome["matches"]
                return tool_call("assess_tax_charge", evidence_id=match["id"])
            case "assess_tax_charge":
                assert outcome["amount_usd"] == 15_930_000_000
                return draft("mature_stable", ["pe_ratio"], filing_evidence_id=outcome["evidence_id"])
            case "assess_financial_health":
                assert outcome["status"] == "distressed"
                return tool_call("lookup_sector_peers", ticker=ticker, archetype="turnaround")
            case "lookup_sector_peers":
                return tool_call("suggest_valuation_methods", archetype="turnaround")
            case "suggest_valuation_methods":
                assert "dcf" not in {item["method"] for item in outcome}
                # Include DCF in the scripted draft to verify that the final guard removes it.
                return draft("turnaround", ["pb_vs_roe", "dcf"])
            case _:
                pytest.fail(f"Unexpected tool result: {tool}")

    with _stub_openai(monkeypatch, respond):
        plan = run_filing_analyst(state, llm=SimpleNamespace(model_name="gpt-4o-mini"))
    calls = [tool for tool, _ in events]
    assert plan.trace[-1] == f"[DONE] ReAct plan after {len(calls)} tool calls"
    result = agents.node_valuation_engine({**state, "plan": plan.model_dump()})

    if ticker == "META":
        assert calls == ["analyze_margin_trends", "search_10k_evidence", "assess_tax_charge"]
        review = events[0][1]["latest_margin_review"]
        assert review["net_margin_change_pp"] == pytest.approx(-7.83)
        assert review["operating_margin_change_pp"] == pytest.approx(-0.74)
        assert result["evidence_sensitivity"]["scenario_basic_eps"] == pytest.approx(30.30)
        reason = f"net margin {review['net_margin_change_pp']:+.2f} pp, operating margin {review['operating_margin_change_pp']:+.2f} pp"
    else:
        operating_cash_flow = company_inputs["operating_cash_flow"]["value"]
        capex = company_inputs["capital_expenditures"]["value"]
        assert {a["metric"] for a in state["anomalies"]} >= {"operating_income"}
        assert company_inputs["net_income"]["value"] < 0 and operating_cash_flow - capex < 0
        assert calls == ["assess_financial_health", "lookup_sector_peers", "suggest_valuation_methods"]
        assert events[0][1]["health_score"] == DISTRESS_CASES[ticker][1]
        assert any("Removed DCF" in line for line in plan.trace)
        assert "dcf" not in result["valuation"]
        if ticker == "BA":
            assert "pb_vs_roe" in result["valuation_method_errors"]
        else:
            assert "pb_vs_roe" in result["valuation"]
        reason = (f"health {events[0][1]['health_score']}/100, net loss and "
                  f"free cash flow ${(operating_cash_flow - capex) / 1e9:.3f}B")

    print(f"{ticker} {state['financials']['period_end']} | {reason} | {' -> '.join(calls)}")
