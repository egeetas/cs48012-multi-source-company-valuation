import json
from contextlib import contextmanager
from types import SimpleNamespace

import httpx
import openai
import pytest

from src.filing_evidence import FILING_INDEX
from src.filing_analyst import MAX_TOOL_CALLS, run_filing_analyst
from src.models import ValuationMethod


def _tool_call(call_id):
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": "suggest_valuation_methods",
            "arguments": '{"archetype": "mature_stable"}',
        },
    }


def _completion(message, *, finish_reason="stop"):
    return httpx.Response(200, json={
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-4o-mini",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", **message},
            "finish_reason": finish_reason,
        }],
    })


@contextmanager
def _stub_openai(monkeypatch, handler):
    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = openai.OpenAI(api_key="test-key", http_client=http_client)
        with monkeypatch.context() as patch:
            patch.setenv("OPENAI_API_KEY", "test-key")
            patch.setattr(openai, "OpenAI", lambda **kwargs: client)
            yield


def test_react_accepts_recommendation_objects_from_tool(monkeypatch):
    def handler(request):
        payload = json.loads(request.content)
        assert payload["response_format"] == {"type": "json_object"}
        if payload["tool_choice"] == "required":
            return _completion({"tool_calls": [_tool_call("call_1")]}, finish_reason="tool_calls")

        tool_result = payload["messages"][-1]
        assert tool_result["tool_call_id"] == "call_1"
        methods = json.loads(tool_result["content"])
        return _completion({"content": json.dumps({
            "archetype": "mature_stable",
            "methods": methods,
        })})

    with _stub_openai(monkeypatch, handler):
        plan = run_filing_analyst({"ticker": "AAPL"}, llm=SimpleNamespace(model_name="gpt-4o-mini"))

    assert plan.methods == [ValuationMethod.DCF, ValuationMethod.EV_EBITDA, ValuationMethod.PE_RATIO]
    assert plan.tool_calls_used == 1


@pytest.mark.parametrize(("net_income", "retry_search", "share_period", "include_scenario", "draft_timing"), [
    (90, False, "2025-12-31", True, None),
    (90, True, "2025-12-31", True, None),
    (90, False, "2024-12-31", False, None),
    (126, False, "2025-12-31", False, None),
    (90, False, "2025-12-31", True, "after_margin"),
    (90, False, "2025-12-31", True, "before_margin"),
])
def test_react_adapts_to_margin_review_and_filing_results(
    monkeypatch, net_income, retry_search, share_period, include_scenario, draft_timing,
):
    source = FILING_INDEX[0]
    case_plan = {"archetype": "mature_stable", "methods": ["pe_ratio"]}

    def call(name, call_id, **arguments):
        return _completion({"tool_calls": [{
            "id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }]}, finish_reason="tool_calls")

    def handler(request):
        payload = json.loads(request.content)
        assert not payload["parallel_tool_calls"]
        assert any(tool["function"]["name"] == "search_10k_evidence" for tool in payload["tools"])
        if payload["tool_choice"] == "required":
            if draft_timing == "before_margin":
                return _completion({"tool_calls": [_tool_call("recommendations")]}, finish_reason="tool_calls")
            return call("analyze_margin_trends", "margins")

        assert payload["tool_choice"] == "auto"
        last = payload["messages"][-1]
        if last["role"] == "user":
            if draft_timing == "before_margin":
                assert "Compare the annual operating and net margins" in last["content"]
                return call("analyze_margin_trends", "margins")
            assert draft_timing == "after_margin" and "open question about the tax provision" in last["content"]
            return call("search_10k_evidence", "first_search", query="tax provision")
        if last["tool_call_id"] == "recommendations":
            return _completion({"content": json.dumps(case_plan)})
        result = json.loads(last["content"])
        if last["tool_call_id"] == "margins":
            review = result["latest_margin_review"]
            assert review["operating_margin_change_pp"] == 0
            assert review["income_tax_expense_change_pct"] == 50
            assert ("open_question" in result) == (review["net_margin_change_pp"] < 0)
            if review["net_margin_change_pp"] > 0 or draft_timing == "after_margin":
                return _completion({"content": json.dumps(case_plan)})
            return call("search_10k_evidence", "first_search",
                        query="tax provision" if not retry_search else "profitability")
        if last["tool_call_id"] in ("first_search", "second_search"):
            matches = result["matches"]
            if not matches:
                assert retry_search and last["tool_call_id"] == "first_search"
                assert "materially different query" in result["open_question"]
                return call("search_10k_evidence", "second_search", query="deferred tax charge")
            assert [entry["id"] for entry in matches] == [source["id"]]
            return call("assess_tax_charge", "assessment", evidence_id=matches[0]["id"])
        assert last["tool_call_id"] == "assessment"
        if "error" in result:
            assert "same annual period" in result["error"]
            return _completion({"content": json.dumps(case_plan)})
        assert result["amount_usd"] == source["amount_usd"]
        return _completion({"content": json.dumps({
            **case_plan, "filing_evidence_id": result["evidence_id"], "filing_evidence_rationale": "Test sensitivity.",
        })})

    historical = {
        metric: [{"period_end": "2024-12-31", "value": 100}, {"period_end": "2025-12-31", "value": latest}]
        for metric, latest in (("revenue", 120), ("net_income", net_income),
                               ("operating_income", 120), ("income_tax_expense", 150))
    }
    fins = {
        "net_income": {"value": net_income * 1e9, "period_end": "2025-12-31"},
        "income_tax_expense": {"value": 150e9, "period_end": "2025-12-31"},
        "weighted_average_basic_shares": {"value": 2e9, "period_end": share_period},
    }
    with _stub_openai(monkeypatch, handler):
        plan = run_filing_analyst(
            {"ticker": "META", "filing_evidence": [source], "historical": historical,
             "financials": {"financials": fins}},
            llm=SimpleNamespace(model_name="gpt-4o-mini"),
        )

    assert plan.filing_evidence_id == (source["id"] if include_scenario else None)
    expected_calls = 1 if net_income == 126 else 3 + retry_search + (draft_timing == "before_margin")
    assert plan.trace[-1] == f"[DONE] ReAct plan after {expected_calls} tool calls"
    assert any(line.startswith("[OBSERVATION]") for line in plan.trace)
    assert any("no matching passage" in line for line in plan.trace) == retry_search


def test_react_rejects_unretrieved_evidence(monkeypatch):
    def handler(request):
        if json.loads(request.content)["tool_choice"] == "required":
            return _completion({"tool_calls": [_tool_call("call_1")]}, finish_reason="tool_calls")
        return _completion({"content": json.dumps({
            "archetype": "mature_stable", "methods": ["pe_ratio"], "filing_evidence_id": FILING_INDEX[0]["id"],
        })})

    with _stub_openai(monkeypatch, handler):
        plan = run_filing_analyst({"ticker": "META", "filing_evidence": list(FILING_INDEX)},
                                  llm=SimpleNamespace(model_name="gpt-4o-mini"))

    assert plan.filing_evidence_id is None
    assert any("The cited ID was not retrieved" in line for line in plan.trace)


def test_react_answers_all_call_ids_and_requests_plan_at_budget(monkeypatch):
    def handler(request):
        payload = json.loads(request.content)
        call_ids = [f"call_{index}" for index in range(MAX_TOOL_CALLS + 1)]
        if payload["tool_choice"] == "required":
            return _completion({"tool_calls": [_tool_call(call_id) for call_id in call_ids]},
                               finish_reason="tool_calls")

        assert payload["tool_choice"] == "none"
        tool_messages = [message for message in payload["messages"] if message["role"] == "tool"]
        assert [message["tool_call_id"] for message in tool_messages] == call_ids
        assert "budget is exhausted" in tool_messages[-1]["content"]
        return _completion({"content": '{"archetype":"mature_stable","methods":["dcf"]}'})

    with _stub_openai(monkeypatch, handler):
        plan = run_filing_analyst({"ticker": "AAPL"}, llm=SimpleNamespace(model_name="gpt-4o-mini"))

    assert plan.tool_calls_used == MAX_TOOL_CALLS
    assert plan.trace[-1] == f"[DONE] ReAct plan after {MAX_TOOL_CALLS} tool calls"


def test_react_retries_invalid_plan_without_falling_back(monkeypatch):
    def handler(request):
        payload = json.loads(request.content)
        last_message = payload["messages"][-1]
        if payload["tool_choice"] == "required":
            return _completion({"tool_calls": [_tool_call("call_1")]}, finish_reason="tool_calls")
        if last_message["role"] == "tool":
            return _completion({"content": '{"archetype":"mature_stable","methods":[{}]}'})

        assert "Return a valid JSON plan" in last_message["content"]
        return _completion({"content": '{"archetype":"mature_stable","methods":["dcf"]}'})

    with _stub_openai(monkeypatch, handler):
        plan = run_filing_analyst({"ticker": "AAPL"}, llm=SimpleNamespace(model_name="gpt-4o-mini"))

    assert plan.methods == [ValuationMethod.DCF]
    assert plan.trace[-1] == "[DONE] ReAct plan after 1 tool calls"


def test_react_classifies_percentages_without_inflating_growth(monkeypatch):
    def handler(request):
        payload = json.loads(request.content)
        if payload["tool_choice"] == "required":
            schema = next(tool["function"] for tool in payload["tools"]
                          if tool["function"]["name"] == "classify_archetype")
            assert "revenue_growth_pct" in schema["parameters"]["properties"]
            return _completion({"tool_calls": [{
                "id": "classify",
                "type": "function",
                "function": {
                    "name": "classify_archetype",
                    "arguments": json.dumps({
                        "revenue_growth_pct": 13.74,
                        "operating_margin_pct": 46.8,
                        "rd_intensity_pct": 10.7,
                        "debt_to_equity": 0.12,
                    }),
                },
            }]}, finish_reason="tool_calls")

        result = payload["messages"][-1]["content"]
        assert result == "mature_stable"
        return _completion({"content": json.dumps({"archetype": result, "methods": ["dcf"]})})

    with _stub_openai(monkeypatch, handler):
        plan = run_filing_analyst({"ticker": "MSFT"}, llm=SimpleNamespace(model_name="gpt-4o-mini"))

    assert plan.archetype.value == "mature_stable"
    assert plan.tool_calls_used == 1


@pytest.mark.parametrize("case, expected_path", [
    ("healthy", ["assess_financial_health", "compute_growth_metrics"]),
    ("distressed", ["assess_financial_health", "lookup_sector_peers", "suggest_valuation_methods"]),
    ("bank", ["classify_archetype", "assess_financial_health"]),
])
def test_react_selects_a_follow_up_from_the_previous_result(monkeypatch, case, expected_path):
    values = {
        "revenue": 100, "total_assets": 200, "stockholders_equity": 80, "total_debt": 40,
        "operating_cash_flow": 40, "capital_expenditures": 10, "cash_and_equivalents": 30, "net_income": 20,
    }
    if case == "distressed":
        values.update(total_debt=300, cash_and_equivalents=1, operating_cash_flow=-10, net_income=-20)
    elif case == "bank":
        del values["capital_expenditures"]

    calls = []

    def call(name, **arguments):
        calls.append(name)
        return _completion({"tool_calls": [{
            "id": name, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }]}, finish_reason="tool_calls")

    def handler(request):
        payload = json.loads(request.content)
        assert {tool["function"]["name"] for tool in payload["tools"]} >= {
            "classify_archetype", "assess_financial_health", "compute_growth_metrics",
            "lookup_sector_peers", "analyze_margin_trends",
        }
        if payload["tool_choice"] == "required":
            if case == "bank":
                return call("classify_archetype", revenue_growth_pct=0, operating_margin_pct=0,
                            rd_intensity_pct=0, debt_to_equity=0)
            return call("assess_financial_health")
        assert payload["tool_choice"] == "auto"
        last = payload["messages"][-1]
        if last["tool_call_id"] == "classify_archetype":
            assert last["content"] == "bank_financial"
            return call("assess_financial_health")
        if last["tool_call_id"] == "assess_financial_health":
            health = json.loads(last["content"])
            if health["status"] == "distressed":
                assert health["metrics"]["fcf_margin"] < 0
                return call("lookup_sector_peers", ticker="AAPL", archetype="turnaround")
            if health["status"] == "review_complete":
                return call("compute_growth_metrics")
            assert health["status"] == "bank_balance_sheet_review"
            assert "health_score" not in health
        if last["tool_call_id"] == "lookup_sector_peers":
            return call("suggest_valuation_methods", archetype="turnaround")
        if last["tool_call_id"] == "suggest_valuation_methods":
            assert {item["method"] for item in json.loads(last["content"])} == {"ev_sales", "pb_vs_roe"}
        methods = ["pb_vs_roe", "dcf"] if case == "distressed" else ["pb_vs_roe"]
        archetype = {"healthy": "mature_stable", "distressed": "turnaround", "bank": "bank_financial"}[case]
        return _completion({"content": json.dumps({"archetype": archetype, "methods": methods})})

    state = {
        "ticker": "JPM" if case == "bank" else "AAPL",
        "financials": {"sic": "6021" if case == "bank" else "3571",
                       "financials": {name: {"value": value} for name, value in values.items()}},
    }
    with _stub_openai(monkeypatch, handler):
        plan = run_filing_analyst(state, llm=SimpleNamespace(model_name="gpt-4o-mini"))

    assert calls == expected_path
    assert plan.trace[-1] == f"[DONE] ReAct plan after {len(expected_path)} tool calls"
    assert plan.methods == [ValuationMethod.PB_VS_ROE]
    if case == "bank":
        assert plan.archetype.value == "bank_financial"


@pytest.mark.parametrize("recoverable", [True, False])
def test_react_adapts_method_after_checking_dcf_inputs(monkeypatch, recoverable):
    share_record = {
        "value": 2_530_000_000,
        "period_end": "2025-12-31",
        "source_accession": "0001628280-26-003942",
    }

    def call(name, call_id):
        return _completion({"tool_calls": [{
            "id": call_id, "type": "function", "function": {"name": name, "arguments": "{}"},
        }]}, finish_reason="tool_calls")

    def handler(request):
        payload = json.loads(request.content)
        if payload["tool_choice"] == "required":
            assert "2.53B" not in payload["messages"][-1]["content"]
            return call("check_dcf_inputs", "check")

        result = payload["messages"][-1]
        if result["tool_call_id"] == "check":
            assert not json.loads(result["content"])["reported_shares_available"]
            return call("lookup_filing_shares", "lookup")

        if recoverable:
            assert json.loads(result["content"]) == share_record
        else:
            assert "No matching filing fact" in result["content"]
        return _completion({"content": json.dumps({
            "archetype": "mature_stable", "methods": ["dcf", "pe_ratio"] if recoverable else ["pe_ratio"],
        })})

    state = {"ticker": "META", "financials": {"financials": {
        "free_cash_flow": {"value": 46_109_000_000},
        "shares_outstanding": share_record if recoverable else {},
    }}}
    with _stub_openai(monkeypatch, handler):
        plan = run_filing_analyst(state, llm=SimpleNamespace(model_name="gpt-4o-mini"))

    assert plan.filing_share_lookup_used == recoverable
    assert (ValuationMethod.DCF in plan.methods) == recoverable
    assert ValuationMethod.PE_RATIO in plan.methods
    assert plan.tool_calls_used == 2
