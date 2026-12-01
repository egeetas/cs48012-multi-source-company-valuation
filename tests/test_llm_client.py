import json

import httpx
import openai

from src.llm_client import chat_model, to_responses_input, uses_chat_completions
from tests.test_anomaly_investigation import FINANCIALS, HISTORICAL, RAW, _document, _findings, _stub_openai
from src.anomaly_investigator import investigate
from src.investigation_signals import detect_investigation_signals


def test_model_routing():
    assert uses_chat_completions("gpt-4o-mini") and uses_chat_completions("gpt-4.1")
    assert not uses_chat_completions("gpt-6.2-sol")


def test_chat_model_omits_temperature_for_reasoning_models(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "high")
    assert chat_model("gpt-4o-mini").temperature == 0
    sol = chat_model("gpt-6.2-sol")
    assert sol.temperature is None and sol.reasoning_effort == "high"


def test_messages_translate_to_responses_input():
    reasoning = {"type": "reasoning", "id": "rs_1", "encrypted_content": "x", "summary": []}
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "result"},
        {"role": "assistant", "content": "ignored", "_response_items": [reasoning]},
        {"role": "user", "content": "next"},
    ]
    assert to_responses_input(messages) == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {"type": "function_call", "call_id": "c1", "name": "f", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "output": "result"},
        reasoning,
        {"role": "user", "content": "next"},
    ]


def _response(*items):
    return httpx.Response(200, json={
        "id": "resp_test", "object": "response", "created_at": 0, "model": "gpt-6.2-sol", "status": "completed",
        "output": list(items), "parallel_tool_calls": False, "tool_choice": "auto", "tools": [],
    })


def _function_call(call_id, name, **arguments):
    return {"type": "function_call", "id": f"fc_{call_id}", "call_id": call_id, "name": name,
            "arguments": json.dumps(arguments), "status": "completed"}


def test_investigator_runs_on_the_responses_api(monkeypatch):
    document = _document()
    signals = detect_investigation_signals(FINANCIALS, HISTORICAL, RAW)
    reasoning = {"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque", "summary": []}
    payloads = []

    def handler(request):
        assert request.url.path.endswith("/responses")
        payload = json.loads(request.content)
        payloads.append(payload)
        if len(payloads) == 1:
            return _response(reasoning, _function_call("s1", "search_filing", query="discrete charge valuation allowance"))
        if len(payloads) == 2:
            return _response(_function_call("s2", "search_filing", query="shares Class B common stock", section="Cover"))
        return _response(_function_call("f1", "submit_findings", findings=_findings(document)))

    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "low")
    with _stub_openai(monkeypatch, handler):
        result = investigate(signals, document, RAW, financial_summary="Test Corp", model_name="gpt-6.2-sol")

    assert result["status"] == "completed" and result["unresolved"] == []
    first, second = payloads[0], payloads[1]
    assert "temperature" not in first and first["reasoning"] == {"effort": "low"} and first["store"] is False
    assert first["tool_choice"] == "required" and first["parallel_tool_calls"] is False
    assert {"type", "name", "description", "parameters", "strict"} == set(first["tools"][0])
    assert second["input"][-3:-1] == [reasoning, {"type": "function_call", "id": "fc_s1", "call_id": "s1",
                                                  "name": "search_filing", "status": "completed",
                                                  "arguments": json.dumps({"query": "discrete charge valuation allowance"})}]
    assert second["input"][-1]["type"] == "function_call_output" and second["input"][-1]["call_id"] == "s1"
