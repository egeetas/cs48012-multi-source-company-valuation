import json
from contextlib import contextmanager

import httpx
import openai
import pytest

from src import anomaly_investigator, filing_text
from src.agents import node_investigate_anomalies, node_valuation_engine
from src.anomaly_investigator import MAX_TOOL_CALLS, investigate
from src.evidence_gate import apply_adjustments, stated_amounts, verify_findings
from src.filing_text import FilingDocument, find_annual_filing, html_to_lines, load_annual_report, split_sections
from src.investigation_signals import detect_investigation_signals

CHARGE = ("We recorded a $10.0 billion charge in the third quarter related to a valuation allowance "
          "against deferred tax assets. We do not expect this charge to recur.")
SHARES = ("On January 23, 2026, the registrant had 2,000,000,000 shares of Class A common stock and "
          "500,000,000 shares of Class B common stock outstanding.")
HTML = f"""<html><body><ix:header>hidden xbrl header</ix:header>
<div>FORM 10-K</div><div>{SHARES}</div>
<div>Item 7.</div><div>Item 8.</div>
<div>Item 7. Management&#8217;s Discussion and Analysis</div>
<p>Revenue grew because of advertising demand.</p><p>{CHARGE}</p>
<div>Item 8. Financial Statements</div>
<table><tr><td>Provision for income taxes</td><td>20,000</td></tr></table>
<script>var hidden = 1;</script></body></html>"""

FINANCIALS = {
    "ticker": "TEST", "cik": "0000000001", "company_name": "Test Corp", "period_end": "2025-12-31",
    "financials": {
        "revenue": {"value": 100e9}, "operating_income": {"value": 45e9}, "net_income": {"value": 30e9},
        "eps_basic": {"value": 12.0}, "weighted_average_basic_shares": {"value": 2.5e9},
        "operating_cash_flow": {"value": 50e9}, "free_cash_flow": {"value": 40e9},
    },
}
HISTORICAL = {
    "revenue": [{"period_end": "2025-12-31", "value": 100e9}, {"period_end": "2024-12-31", "value": 90e9}],
    "net_income": [{"period_end": "2025-12-31", "value": 30e9}, {"period_end": "2024-12-31", "value": 36e9}],
    "operating_income": [{"period_end": "2025-12-31", "value": 45e9}, {"period_end": "2024-12-31", "value": 40.5e9}],
    "operating_cash_flow": [{"period_end": "2025-12-31", "value": 50e9}],
}
RAW = {
    "ticker": "TEST", "cik": "0000000001",
    "submissions": {"filings": {"recent": {
        "form": ["8-K", "10-K"], "reportDate": ["2026-01-29", "2025-12-31"],
        "accessionNumber": ["0000000001-26-000002", "0000000001-26-000001"],
        "primaryDocument": ["test-8k.htm", "test-20251231.htm"],
    }}},
    "raw_facts": {"facts": {"us-gaap": {"IncomeTaxExpenseBenefit": {"units": {"USD": [
        {"form": "10-K", "end": "2025-12-31", "val": 20e9}, {"form": "10-K", "end": "2024-12-31", "val": 8e9},
    ]}}}}},
}


def _document():
    return FilingDocument(ticker="TEST", cik="0000000001", accession="0000000001-26-000001", form="10-K",
                          period_end="2025-12-31", url="https://example.test/10k",
                          sections=split_sections(html_to_lines(HTML)))


def _pid(document, text):
    return next(p["id"] for p in document.search(text, 10) if text in p["text"])


# ── Filing text ──────────────────────────────────────────────

def test_filing_text_sections_skip_hidden_content_and_table_of_contents():
    document = _document()
    names = [entry["section"] for entry in document.outline()]
    assert names == ["Cover Page", "Item 7. Management’s Discussion and Analysis", "Item 8. Financial Statements"]
    text = " ".join(p for s in document.sections for p in s["paragraphs"])
    assert "hidden" not in text
    assert "| Provision for income taxes | 20,000" in text


def test_search_ranks_matching_paragraphs_and_read_stays_in_section():
    document = _document()
    top = document.search("valuation allowance charge")[0]
    assert top["text"] == CHARGE and top["section"].startswith("Item 7")
    assert document.search("charge", section="Item 8") == []
    first = document.search("advertising demand")[0]["id"]
    assert [p["text"] for p in document.read(first, 10)] == ["Revenue grew because of advertising demand.", CHARGE]


def test_load_annual_report_fetches_matching_10k_and_caches(tmp_path, monkeypatch):
    monkeypatch.setattr(filing_text, "FILING_CACHE_DIR", tmp_path)
    requests = []

    def handler(request):
        requests.append(str(request.url))
        return httpx.Response(200, text=HTML)

    assert find_annual_filing(RAW["submissions"], "2025-12-31")["document"] == "test-20251231.htm"
    document, _ = load_annual_report(RAW, FINANCIALS, demo_mode=True)
    assert document is None  # demo mode never fetches

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        document, status = load_annual_report(RAW, FINANCIALS, demo_mode=False, http_client=client)
    assert requests == ["https://www.sec.gov/Archives/edgar/data/1/000000000126000001/test-20251231.htm"]
    assert document.accession == "0000000001-26-000001" and "Fetched" in status

    cached, status = load_annual_report(RAW, FINANCIALS, demo_mode=True)
    assert "cached" in status and cached.search("valuation allowance")[0]["text"] == CHARGE

    missing, status = load_annual_report(RAW, {**FINANCIALS, "period_end": "2023-12-31"}, demo_mode=False)
    assert missing is None and "No 10-K" in status


# ── Signals ──────────────────────────────────────────────────

def test_signals_describe_data_without_suggesting_causes():
    signals = detect_investigation_signals(FINANCIALS, HISTORICAL, RAW)
    assert [(s["id"], s["kind"]) for s in signals] == [("S1", "below_operating_line_gap"),
                                                       ("S2", "missing_share_count")]
    assert signals[0]["data"]["below_operating_line_total"] == 15e9
    for signal in signals:
        assert not {"tax", "charge", "allowance", "deferred"} & set(signal["question"].lower().split())


def test_no_signals_for_consistent_company():
    financials = {**FINANCIALS, "financials": {**FINANCIALS["financials"], "shares_outstanding": {"value": 2.5e9}}}
    historical = {**HISTORICAL, "net_income": [{"period_end": "2025-12-31", "value": 40e9},
                                               {"period_end": "2024-12-31", "value": 36e9}]}
    assert detect_investigation_signals(financials, historical, RAW) == []


def test_revenue_cash_and_discontinued_signals():
    historical = {
        "revenue": [{"period_end": "2025-12-31", "value": 70e9}, {"period_end": "2024-12-31", "value": 100e9}],
        "net_income": [{"period_end": "2025-12-31", "value": 10e9}],
        "operating_cash_flow": [{"period_end": "2025-12-31", "value": 2e9}],
    }
    financials = {**FINANCIALS, "financials": {"shares_outstanding": {"value": 1e9}}}
    raw = {"raw_facts": {"facts": {"us-gaap": {"IncomeLossFromDiscontinuedOperationsNetOfTax": {"units": {"USD": [
        {"form": "10-K", "end": "2025-12-31", "val": 3e9}]}}}}}}
    kinds = [s["kind"] for s in detect_investigation_signals(financials, historical, raw)]
    assert kinds == ["revenue_discontinuity", "earnings_cash_divergence", "discontinued_operations"]


# ── Evidence gate ────────────────────────────────────────────

def test_stated_amounts_reads_scaled_and_table_figures():
    assert stated_amounts("a $15.93 billion charge") == [15.93e9]
    assert 20e9 in stated_amounts("| Provision for income taxes | 20,000 |")


def _findings(document, *, charge_quote=CHARGE, amount=10e9, share_amount=2.5e9, recurring=False):
    return [
        {"signal_id": "S1", "status": "explained", "cause": "Discrete tax charge.", "recurring": recurring,
         "evidence": [{"paragraph_id": _pid(document, "valuation allowance"), "quote": charge_quote}],
         "adjustment": {"type": "exclude_non_recurring", "amount": amount, "direction": "add_back"}},
        {"signal_id": "S2", "status": "explained", "cause": "Cover page share count.",
         "evidence": [{"paragraph_id": _pid(document, "Class B common stock"), "quote": SHARES}],
         "adjustment": {"type": "set_share_count", "amount": share_amount}},
    ]


def test_gate_accepts_verbatim_quotes_and_stated_amounts():
    document = _document()
    signals = detect_investigation_signals(FINANCIALS, HISTORICAL, RAW)
    accepted, rejected = verify_findings(_findings(document), signals, document, set(document._paragraphs))
    assert rejected == []
    assert [f["adjustment"]["amount"] for f in accepted] == [10e9, 2.5e9]
    assert accepted[0]["evidence"][0]["section"].startswith("Item 7")


@pytest.mark.parametrize(("kwargs", "retrieved", "reason"), [
    ({"charge_quote": CHARGE.replace("$10.0", "$12.0")}, None, "not verbatim"),
    ({}, set(), "was not retrieved"),
    ({"amount": 12e9}, None, "not stated in the quoted text"),
    ({"recurring": None}, None, "non-recurring"),
    ({"share_amount": 2.2e9}, None, "share count is not stated"),
])
def test_gate_rejects_unsupported_findings(kwargs, retrieved, reason):
    document = _document()
    signals = detect_investigation_signals(FINANCIALS, HISTORICAL, RAW)
    seen = set(document._paragraphs) if retrieved is None else retrieved
    _, rejected = verify_findings(_findings(document, **kwargs), signals, document, seen)
    assert reason in rejected[0]["reason"]


def test_gate_limits_add_back_to_the_gap_below_operating_income():
    document = _document()
    signals = detect_investigation_signals(FINANCIALS, HISTORICAL, RAW)
    signals[0]["data"]["below_operating_line_total"] = 5e9
    _, rejected = verify_findings(_findings(document)[:1], signals, document, set(document._paragraphs))
    assert "exceeds the total between operating income and net income" in rejected[0]["reason"]


def test_apply_adjustments_updates_income_eps_and_shares():
    document = _document()
    signals = detect_investigation_signals(FINANCIALS, HISTORICAL, RAW)
    accepted, _ = verify_findings(_findings(document), signals, document, set(document._paragraphs))
    adjusted, applied = apply_adjustments(FINANCIALS, accepted)
    assert adjusted["financials"]["net_income"]["value"] == 40e9
    assert adjusted["financials"]["eps_basic"]["value"] == 16.0
    assert adjusted["financials"]["shares_outstanding"]["value"] == 2.5e9
    assert FINANCIALS["financials"]["net_income"]["value"] == 30e9  # original untouched
    assert [a["metric"] for a in applied] == ["net_income", "shares_outstanding"]


# ── Investigator ReAct loop ──────────────────────────────────

def _call(name, call_id, **arguments):
    return httpx.Response(200, json={
        "id": "chatcmpl-test", "object": "chat.completion", "created": 0, "model": "gpt-4o-mini",
        "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
            "role": "assistant", "content": None,
            "tool_calls": [{"id": call_id, "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)}}]}}],
    })


@contextmanager
def _stub_openai(monkeypatch, handler):
    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = openai.OpenAI(api_key="test-key", http_client=http_client)
        with monkeypatch.context() as patch:
            patch.setenv("OPENAI_API_KEY", "test-key")
            patch.setattr(openai, "OpenAI", lambda **kwargs: client)
            yield


def test_investigator_searches_reads_and_revises_after_gate_rejection(monkeypatch):
    document = _document()
    signals = detect_investigation_signals(FINANCIALS, HISTORICAL, RAW)
    charge_id, shares_id = _pid(document, "valuation allowance"), _pid(document, "Class B common stock")
    seen = []

    def handler(request):
        payload = json.loads(request.content)
        assert payload["tool_choice"] == "required" and not payload["parallel_tool_calls"]
        last = payload["messages"][-1]
        seen.append(last.get("tool_call_id"))
        if last["role"] == "user":
            assert "S1 [high] below_operating_line_gap" in last["content"]
            return _call("search_filing", "s1", query="items below operating income")
        result = json.loads(last["content"])
        if last["tool_call_id"] == "s1":
            assert charge_id not in [m["id"] for m in result["matches"]]  # first query misses
            return _call("search_filing", "s2", query="discrete charge valuation allowance")
        if last["tool_call_id"] == "s2":
            assert result["matches"][0]["id"] == charge_id
            return _call("search_filing", "s3", query="shares outstanding class", section="Cover")
        if last["tool_call_id"] == "s3":
            return _call("lookup_xbrl", "x1", concept="IncomeTax")
        if last["tool_call_id"] == "x1":
            assert result["similar_concepts"] == ["IncomeTaxExpenseBenefit"]
            bad = _findings(document, charge_quote="We recorded a $10.0 billion charge in the fourth quarter")
            return _call("submit_findings", "f1", findings=bad)
        if last["tool_call_id"] == "f1":
            assert result["accepted"] == ["S2"] and result["rejected"][0]["signal_id"] == "S1"
            return _call("submit_findings", "f2", findings=_findings(document))
        raise AssertionError(last)

    with _stub_openai(monkeypatch, handler):
        result = investigate(signals, document, RAW, financial_summary="Test Corp", model_name="gpt-4o-mini")

    assert result["status"] == "completed" and result["unresolved"] == []
    assert [f["signal_id"] for f in result["findings"]] == ["S1", "S2"]
    assert result["tool_calls"] == 6 and seen[-1] == "f1"
    assert any("[GE] Rejected S1: The quote is not verbatim" in line for line in result["trace"])
    assert shares_id in {e["paragraph_id"] for f in result["findings"] for e in f["evidence"]}


def test_investigator_rejects_quotes_from_paragraphs_it_never_read(monkeypatch):
    document = _document()
    signals = detect_investigation_signals(FINANCIALS, HISTORICAL, RAW)

    def handler(request):
        last = json.loads(request.content)["messages"][-1]
        if last["role"] == "user":
            return _call("submit_findings", "f1", findings=_findings(document))
        return _call("submit_findings", "f2", findings=[{"signal_id": "S1", "status": "unexplained", "cause": ""}])

    with _stub_openai(monkeypatch, handler):
        result = investigate(signals, document, RAW, financial_summary="", model_name="gpt-4o-mini")
    assert result["unresolved"] == ["S1", "S2"]
    assert all("not retrieved" in line for line in result["trace"] if line.startswith("[GE] Rejected"))


def test_investigator_forces_a_submission_on_the_last_call(monkeypatch):
    document = _document()
    signals = detect_investigation_signals(FINANCIALS, HISTORICAL, RAW)
    choices = []

    def handler(request):
        payload = json.loads(request.content)
        choices.append(payload["tool_choice"])
        if payload["tool_choice"] == "required":
            return _call("get_outline", f"o{len(choices)}")
        return _call("submit_findings", "final", findings=[
            {"signal_id": "S1", "status": "unexplained", "cause": "Not found."}])

    with _stub_openai(monkeypatch, handler):
        result = investigate(signals, document, RAW, financial_summary="", model_name="gpt-4o-mini")
    assert len(choices) == MAX_TOOL_CALLS
    assert choices[-1] == {"type": "function", "function": {"name": "submit_findings"}}
    assert result["status"] == "completed" and result["unresolved"] == ["S1", "S2"]


def test_investigator_needs_a_model_and_skips_clean_companies(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    signals = detect_investigation_signals(FINANCIALS, HISTORICAL, RAW)
    skipped = investigate(signals, _document(), RAW, financial_summary="", model_name="gpt-4o-mini")
    assert skipped["status"] == "skipped" and skipped["unresolved"] == ["S1", "S2"]
    assert investigate([], None, RAW, financial_summary="", model_name=None)["status"] == "no_signals"


# ── Pipeline integration ─────────────────────────────────────

def test_pipeline_node_without_agent_leaves_signals_unresolved(tmp_path, monkeypatch):
    monkeypatch.setattr(filing_text, "FILING_CACHE_DIR", tmp_path)
    (tmp_path / "test_0000000001-26-000001.json").write_text(json.dumps(_document().to_cache()))
    state = {"financials": FINANCIALS, "historical": HISTORICAL, "raw_edgar_data": RAW, "demo_mode": True}
    update = node_investigate_anomalies(state)
    assert update["investigation"]["status"] == "skipped"
    assert update["investigation"]["unresolved"] == ["S1", "S2"]
    assert "[FILING] Loaded cached 10-K 0000000001-26-000001." in update["trace"]


def test_valuation_engine_reports_normalized_results_only_from_verified_adjustments():
    document = _document()
    signals = detect_investigation_signals(FINANCIALS, HISTORICAL, RAW)
    accepted, _ = verify_findings(_findings(document), signals, document, set(document._paragraphs))
    state = {
        "financials": FINANCIALS, "historical": HISTORICAL, "plan": {"methods": ["pe_ratio", "dcf"]},
        "assumptions": {"growth_rate": 0.05, "discount_rate": 0.10, "terminal_growth_rate": 0.025},
        "investigation": {"findings": accepted},
    }
    update = node_valuation_engine(state)
    assert "dcf" in update["valuation_method_errors"]  # no reported share count
    normalized = update["normalized_valuation"]
    assert normalized["results"]["pe_ratio"]["basis_value"] == 16.0
    assert "dcf" in normalized["results"]
    assert node_valuation_engine({**state, "investigation": {}})["normalized_valuation"] == {}


def test_gate_points_to_the_retrieved_paragraph_that_holds_a_misattributed_quote():
    document = _document()
    signals = detect_investigation_signals(FINANCIALS, HISTORICAL, RAW)
    charge_id, other_id = _pid(document, "valuation allowance"), _pid(document, "advertising demand")
    finding = _findings(document)[:1]
    finding[0]["evidence"][0]["paragraph_id"] = other_id
    _, rejected = verify_findings(finding, signals, document, {charge_id, other_id})
    assert rejected[0]["reason"] == f"The quote appears in paragraph {charge_id}, not {other_id}. Cite {charge_id}."
    _, rejected = verify_findings(finding, signals, document, {other_id})
    assert "not verbatim text from paragraph" in rejected[0]["reason"]


def test_gate_requires_the_value_to_explain_a_missing_input():
    document = _document()
    signals = detect_investigation_signals(FINANCIALS, HISTORICAL, RAW)
    finding = _findings(document)[1:]
    finding[0]["adjustment"] = None
    _, rejected = verify_findings(finding, signals, document, set(document._paragraphs))
    assert "missing input" in rejected[0]["reason"]
    accepted, _ = verify_findings([{"signal_id": "S2", "status": "unexplained", "cause": "Not stated."}],
                                  signals, document, set())
    assert accepted[0]["status"] == "unexplained"


def test_gate_accepts_a_quote_cut_mid_sentence_with_added_punctuation():
    document = _document()
    signals = detect_investigation_signals(FINANCIALS, HISTORICAL, RAW)
    finding = _findings(document)[:1]
    finding[0]["evidence"][0]["quote"] = '"We recorded a $10.0 billion charge in the third quarter."'
    accepted, rejected = verify_findings(finding, signals, document, set(document._paragraphs))
    assert rejected == [] and accepted[0]["signal_id"] == "S1"
    finding[0]["evidence"][0]["quote"] = "We recorded a $10.0 billion charge in the fourth quarter."
    _, rejected = verify_findings(finding, signals, document, set(document._paragraphs))
    assert "not verbatim" in rejected[0]["reason"]
