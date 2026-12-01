"""
LangGraph Pipeline — v2 Architecture
======================================
Pipeline flow (from presentation slide 5):
  EDGAR → XBRL Normalizer → G1 → Anomaly Scan →
  Filing Analyst (ReAct) → Assumption Generator (LLM) →
  G2 Verifier ⟲ → Valuation Engine → Report Writer (LLM) →
  G3 → Report

Components:
  - 8 deterministic tools (0 tokens)
  - 1 bounded ReAct agent (Filing Analyst, ≤8 tool calls)
  - 2 LLM calls (Assumption Generator, Report Writer)
  - 3 code gates (G1, G2, G3)
  - G2 repair loop: up to 3 checks (initial check + 2 revisions), then baseline fallback

LLM usage: exactly 2 calls in happy path (+ Filing Analyst's bounded ReAct)
"""

from __future__ import annotations

import json
import os
from datetime import datetime

from langgraph.graph import StateGraph, END

from .edgar_client import normalize_ticker
from .filing_evidence import evidence_for_filing, tax_charge_sensitivity
from .models import ValuationState
from .tools import (
    fetch_edgar_data,
    normalize_xbrl,
    detect_anomalies,
    search_filing,
    get_metric_history,
    compute_dcf_from_financials,
    compute_multiples,
    compute_ratios,
    gate_g1_validate,
    gate_g2_verify,
    gate_g3_verify,
    baseline_valuation,
)
from .filing_analyst import run_filing_analyst
from .anomaly_investigator import investigate
from .evidence_gate import apply_adjustments
from .filing_text import load_annual_report
from .investigation_signals import detect_investigation_signals


# ═══════════════════════════════════════════════════════════════
# LLM Configuration
# ═══════════════════════════════════════════════════════════════

class MockLLMResponse:
    """Mock response for demo mode — zero API calls."""

    def __init__(self, content: str):
        self.content = content
        self.tool_calls = []


class MockLLM:
    """Mock LLM for demo mode. Returns pre-canned responses."""

    def invoke(self, messages, **kwargs):
        # Check the last message for context
        last_msg = messages[-1].content.lower() if messages else ""

        if not last_msg.startswith("write") and ("assumptions" in last_msg or "forecast" in last_msg):
            return MockLLMResponse(json.dumps({
                "growth_rate": 0.08,
                "discount_rate": 0.10,
                "terminal_growth_rate": 0.025,
                "reasoning": "Based on historical CAGR of ~8% with conservative fade. WACC estimated at 10% using CAPM with beta ~1.2. Terminal growth at GDP proxy of 2.5%.",
                "evidence": [
                    {"assumption": "growth_rate", "evidence_section": "MD&A", "evidence_quote": "Revenue grew 8% driven by Services segment"},
                    {"assumption": "discount_rate", "evidence_section": "Risk Factors", "evidence_quote": "Market risk factors support beta of 1.2"},
                ],
            }))
        elif "report" in last_msg or "write" in last_msg:
            return MockLLMResponse(
                "# Valuation Report\n\n"
                "## Executive Summary\n"
                "This report presents a multi-method valuation analysis based on SEC EDGAR filings.\n\n"
                "## Methodology\n"
                "The valuation employs a DCF model as the primary method, supplemented by comparable multiples analysis.\n\n"
                "## Key Findings\n"
                "The analysis identified the company as a mature, stable enterprise with consistent cash flow generation.\n\n"
                "## Valuation Results\n"
                "DCF and multiples approaches converge on a valuation range that reflects the company's strong fundamentals.\n\n"
                "## Risk Factors\n"
                "Key risks include market competition, regulatory changes, and macroeconomic conditions.\n\n"
                "## Disclaimer\n"
                "This is an automated analysis for educational purposes. Not investment advice."
            )
        else:
            return MockLLMResponse("Analysis complete.")

    def bind_tools(self, tools):
        return self


def _get_llm(demo_mode: bool):
    """Get LLM instance. Returns MockLLM in demo mode."""
    if demo_mode:
        return MockLLM()

    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        return MockLLM()

    try:
        from .llm_client import chat_model, configured_model
        return chat_model(configured_model())
    except Exception:
        return MockLLM()


# ═══════════════════════════════════════════════════════════════
# Pipeline Nodes (each is a function: state → state update)
# ═══════════════════════════════════════════════════════════════

def node_fetch_edgar(state: ValuationState) -> dict:
    """Node 1: Fetch EDGAR data (deterministic tool)."""
    ticker = state["ticker"]
    raw_data = fetch_edgar_data(ticker, demo_mode=state.get("demo_mode"))
    return {
        "raw_edgar_data": raw_data,
        "trace": [f"[EDGAR] Fetched data for {ticker}"],
    }


def node_normalize_xbrl(state: ValuationState) -> dict:
    """Node 2: XBRL Normalizer (deterministic tool)."""
    raw = state["raw_edgar_data"]
    financials = normalize_xbrl(raw)

    # Also get historical data
    historical = {}
    for metric in ["revenue", "net_income", "operating_income", "operating_cash_flow", "income_tax_expense"]:
        hist = get_metric_history(raw, metric, years=5)
        if hist:
            historical[metric] = hist

    return {
        "financials": financials,
        "historical": historical,
        "trace": [f"[XBRL] Normalized {len(financials.get('financials', {}))} metrics"],
    }


def node_gate_g1(state: ValuationState) -> dict:
    """Gate G1: Schema + A=L+E validation."""
    violations = gate_g1_validate(state["financials"])

    if violations:
        error_count = sum(1 for v in violations if v["severity"] == "error")
        return {
            "g1_violations": violations,
            "trace": [f"[G1] {len(violations)} violations ({error_count} errors)"],
        }
    return {
        "g1_violations": [],
        "trace": ["[G1] ✓ Schema valid, A=L+E holds"],
    }


def node_anomaly_scan(state: ValuationState) -> dict:
    """Node 3: Anomaly detection (deterministic tool)."""
    anomalies = detect_anomalies(state["financials"], state["historical"])

    # Search filings for context
    raw = state["raw_edgar_data"]
    submissions = raw.get("submissions", {})
    filing_sections = search_filing(submissions, "10-K")

    return {
        "anomalies": anomalies,
        "filing_sections": filing_sections,
        "filing_evidence": evidence_for_filing(state["financials"], submissions),
        "trace": [f"[ANOMALY] Found {len(anomalies)} anomalies"],
    }


def _financial_summary(financials: dict) -> str:
    fins = financials.get("financials", {})
    keys = ("revenue", "operating_income", "net_income", "income_tax_expense", "operating_cash_flow",
            "free_cash_flow", "eps_basic", "weighted_average_basic_shares", "shares_outstanding")
    lines = [f"Company: {financials.get('company_name', '')} ({financials.get('ticker', '')}), "
             f"fiscal period ending {financials.get('period_end', '')}"]
    # Only XBRL facts. A value supplemented from filing text (source_accession) is what the
    # investigator has to find and cite itself, so it is left out.
    lines += [f"  {key}: {fins[key]['value']:,} ({fins[key].get('xbrl_concept', '')})"
              for key in keys
              if fins.get(key, {}).get("value") is not None and not fins[key].get("source_accession")]
    return "\n".join(lines)


def node_investigate_anomalies(state: ValuationState) -> dict:
    """Anomaly Investigator: bounded ReAct agent that explains signals from the 10-K text."""
    financials = state["financials"]
    raw = state["raw_edgar_data"]
    signals = detect_investigation_signals(financials, state["historical"], raw)
    trace = [f"[SIGNALS] {len(signals)} investigation signals"]
    trace += [f"[SIGNAL] {s['id']} {s['kind']}: {s['observation']}" for s in signals]

    document = None
    if signals:
        document, load_status = load_annual_report(raw, financials, demo_mode=state.get("demo_mode", False))
        trace.append(f"[FILING] {load_status}")

    llm = _get_llm(state.get("demo_mode", False))
    model_name = None if isinstance(llm, MockLLM) else (
        getattr(llm, "model_name", None) or getattr(llm, "model", None))
    try:
        result = investigate(signals, document, raw, financial_summary=_financial_summary(financials),
                             model_name=model_name)
    except Exception as error:
        import traceback
        traceback.print_exc()
        result = {
            "status": "failed", "reason": f"Investigator error: {type(error).__name__}: {error}",
            "signals": signals, "document": document.metadata if document else None,
            "findings": [], "rejected": [], "unresolved": [s["id"] for s in signals],
            "tool_calls": 0, "trace": [f"[INVESTIGATOR] Failed: {type(error).__name__}: {error}"],
        }
    trace += result["trace"]
    trace.append(f"[INVESTIGATOR] {result['status']}: {result['reason']}")
    return {"investigation": result, "trace": trace}


def node_filing_analyst(state: ValuationState, *, fixed_tools: bool = False) -> dict:
    """Node 4: Filing Analyst ReAct agent (bounded, ≤8 tool calls)."""
    llm = _get_llm(state.get("demo_mode", False))

    # In demo mode, pass None to trigger deterministic path
    use_llm = None if isinstance(llm, MockLLM) else llm

    try:
        plan = run_filing_analyst(state, llm=use_llm, fixed_tools=fixed_tools)
    except Exception as e:
        if fixed_tools:
            raise
        # Graceful fallback: if LLM-based ReAct fails, use deterministic plan
        import traceback
        err_msg = f"[ANALYST] ReAct agent error: {type(e).__name__}: {e}"
        print(f"Filing Analyst fallback triggered: {err_msg}")
        traceback.print_exc()
        plan = run_filing_analyst(state, llm=None)  # deterministic fallback
        plan.trace.append(err_msg)
        plan.trace.append("[ANALYST] Fell back to deterministic plan")

    # Collect ReAct trace (each tool call the agent made)
    trace_lines = []
    if hasattr(plan, "trace") and plan.trace:
        for t in plan.trace:
            trace_lines.append(t)
    trace_lines.append(f"[ANALYST] Plan: archetype={plan.archetype.value}, methods={[m.value for m in plan.methods]}")

    return {
        "plan": plan.model_dump() if hasattr(plan, "model_dump") else plan.__dict__,
        "trace": trace_lines,
    }


def node_assumption_generator(state: ValuationState) -> dict:
    """Node 5: Assumption Generator (LLM call #1 of 2)."""
    llm = _get_llm(state.get("demo_mode", False))
    plan = state["plan"]
    financials = state["financials"]
    historical = state["historical"]

    # Build prompt with structured context
    prompt = f"""Based on the following financial analysis, generate DCF assumptions.

Company: {state['ticker']}
Archetype: {plan.get('archetype', 'mature_stable')}

Key Financials:
{json.dumps({k: v.get('value', 0) for k, v in financials.get('financials', {}).items()
             if isinstance(v, dict) and 'value' in v}, indent=2)}

Historical Revenue:
{json.dumps(historical.get('revenue', []), indent=2)}

Required output (JSON):
{{
    "growth_rate": <float, e.g. 0.08>,
    "discount_rate": <float, e.g. 0.10>,
    "terminal_growth_rate": <float, e.g. 0.025>,
    "reasoning": "<brief justification>",
    "evidence": [
        {{"assumption": "growth_rate", "evidence_section": "...", "evidence_quote": "..."}}
    ]
}}"""

    try:
        from langchain_core.messages import HumanMessage
        response = llm.invoke([HumanMessage(content=prompt)])
        content = response.content

        # Parse assumptions
        start = content.find("{")
        end = content.rfind("}") + 1
        if start >= 0 and end > start:
            assumptions = json.loads(content[start:end])
            assumptions["source"] = "Mock LLM" if isinstance(llm, MockLLM) else "OpenAI"
        else:
            assumptions = _default_assumptions()
    except (json.JSONDecodeError, ValueError):
        assumptions = _default_assumptions()
    except Exception as e:
        import traceback
        print(f"Assumption Generator error: {type(e).__name__}: {e}")
        traceback.print_exc()
        assumptions = _default_assumptions()
        assumptions["reasoning"] = f"LLM error fallback: {type(e).__name__}. Using conservative defaults."

    return {
        "assumptions": assumptions,
        "trace": [f"[ASSUMPTIONS] growth={assumptions.get('growth_rate', 'N/A')}, "
                  f"discount={assumptions.get('discount_rate', 'N/A')}, "
                  f"terminal={assumptions.get('terminal_growth_rate', 'N/A')}"],
    }


def _default_assumptions() -> dict:
    """Fallback assumptions if LLM fails to produce valid JSON."""
    return {
        "growth_rate": 0.05,
        "discount_rate": 0.10,
        "terminal_growth_rate": 0.025,
        "reasoning": "Default assumptions: conservative growth, standard WACC, GDP terminal growth",
        "source": "Fixed defaults",
    }


def node_gate_g2(state: ValuationState) -> dict:
    """Evaluate the current proposal and retain each round's findings in the trace."""
    assumptions = state["assumptions"]
    financials = state["financials"]
    historical = state["historical"]

    violations = gate_g2_verify(assumptions, financials, historical)
    iteration = state.get("iteration", 0) + 1

    return {
        "g2_violations": violations,
        "iteration": iteration,
        "trace": [
            f"[G2 iter {iteration}] {len(violations)} violations found",
            *(f"[G2] {v['description']} (expected {v['expected']}; actual {v['actual']})" for v in violations),
        ],
    }


def node_fix_assumptions(state: ValuationState) -> dict:
    """Ask the model to revise its proposal using deterministic G2 feedback."""
    llm = _get_llm(state.get("demo_mode", False))
    violations = state["g2_violations"]
    assumptions = state["assumptions"]

    try:
        violation_text = "\n".join([
            f"- {v['check']}: {v['description']} Expected: {v['expected']}. Actual: {v['actual']}."
            + (f" Computed evidence: {v['new_evidence']}" if v.get("new_evidence") else "")
            for v in violations
        ])

        prompt = f"""Your previous assumptions had these violations:

{violation_text}

Previous assumptions:
{json.dumps(assumptions, indent=2)}

Fix the violations and return corrected assumptions in the same JSON format.
Only change what the violations require. Keep everything else the same."""

        from langchain_core.messages import HumanMessage
        response = llm.invoke([HumanMessage(content=prompt)])
        content = response.content

        start = content.find("{")
        end = content.rfind("}") + 1
        if start >= 0 and end > start:
            fixed = json.loads(content[start:end])
            fixed["source"] = "Mock LLM" if isinstance(llm, MockLLM) else "OpenAI"
        else:
            fixed = assumptions
    except (json.JSONDecodeError, ValueError):
        fixed = assumptions
    except Exception as e:
        import traceback
        print(f"Fix Assumptions error: {type(e).__name__}: {e}")
        traceback.print_exc()
        fixed = assumptions

    changed = any(fixed.get(key) != assumptions.get(key)
                  for key in ("growth_rate", "discount_rate", "terminal_growth_rate"))
    return {
        "assumptions": fixed,
        "trace": ["[FIX] Revised rates submitted for G2 re-check" if changed
                  else "[FIX] No rate changes submitted for G2 re-check"],
    }


def node_baseline_fallback(state: ValuationState) -> dict:
    """Fallback to code-only baseline after G2 max retries."""
    baseline = baseline_valuation(state["financials"], state["historical"])
    assumptions = baseline["assumptions"]
    return {
        "assumptions": {
            **assumptions,
            "reasoning": "BASELINE FALLBACK: G2 verification failed after max retries. Using code-only assumptions.",
            "source": "Deterministic baseline",
            "is_baseline_fallback": True,
        },
        "baseline": baseline,
        "valuation": {"dcf": baseline} if "error" not in baseline else {},
        "valuation_method_errors": {"dcf": baseline["error"]} if "error" in baseline else {},
        "normalized_valuation": _normalized_valuation(state, ["dcf"], assumptions),
        "trace": ["[BASELINE] G2 check limit reached with unresolved findings. Using System A."],
    }


def node_valuation_engine(state: ValuationState) -> dict:
    """Execute the plan and compute the code-only DCF on the same inputs."""
    assumptions = state["assumptions"]
    financials = state["financials"]
    results = {}
    errors = {}
    plan = state.get("plan", {})
    methods = plan.get("methods", ["dcf"])
    share_count = financials.get("financials", {}).get("shares_outstanding", {})
    react_plan = any(line.startswith("[DONE] ReAct") for line in plan.get("trace", []))
    for method in dict.fromkeys(method.lower() for method in methods):
        if method == "dcf":
            if react_plan and share_count.get("source_accession") and not plan.get("filing_share_lookup_used"):
                output = {"error": "DCF was skipped because the ReAct plan did not retrieve the filing share count."}
            else:
                output = compute_dcf_from_financials(financials, assumptions)
        else:
            output = compute_multiples(financials, method=method)
        if "error" in output:
            errors[method] = output["error"]
        else:
            results[method] = output

    trace = [f"[VALUATION] Computed {len(results)} valuation methods"]
    trace.extend(f"[WARN] {method}: {error}" for method, error in errors.items())
    sensitivity = tax_charge_sensitivity(
        state.get("plan", {}), financials, state.get("filing_evidence", []), results.get("pe_ratio", {})
    )
    if "error" in sensitivity:
        trace.append(f"[EVIDENCE] P/E sensitivity skipped. {sensitivity['error']}")
    elif sensitivity:
        trace.append(f"[EVIDENCE] Ran P/E sensitivity using {sensitivity['source']['id']}.")
    results["ratios"] = compute_ratios(financials)
    normalized = _normalized_valuation(state, methods, assumptions)
    if normalized:
        trace.append(f"[NORMALIZED] Recomputed {len(normalized['results'])} methods with "
                     f"{len(normalized['applied'])} verified filing adjustments")
    return {
        "valuation": results,
        "baseline": baseline_valuation(financials, state["historical"]),
        "valuation_method_errors": errors,
        "evidence_sensitivity": sensitivity,
        "normalized_valuation": normalized,
        "trace": trace,
    }


def _normalized_valuation(state: ValuationState, methods: list[str], assumptions: dict) -> dict:
    """Recompute the plan's methods on financials adjusted by verified investigator findings."""
    findings = state.get("investigation", {}).get("findings", [])
    if not any(f.get("adjustment") for f in findings):
        return {}
    adjusted, applied = apply_adjustments(state["financials"], findings)
    results, errors = {}, {}
    for method in dict.fromkeys(m.lower() for m in methods):
        output = (compute_dcf_from_financials(adjusted, assumptions) if method == "dcf"
                  else compute_multiples(adjusted, method=method))
        (errors if "error" in output else results)[method] = output.get("error", output)
    return {"applied": applied, "results": results, "errors": errors}


def node_report_writer(state: ValuationState) -> dict:
    """Node 7: Report Writer (LLM call #2 of 2)."""
    llm = _get_llm(state.get("demo_mode", False))
    ticker = state["ticker"]
    financials = state["financials"]
    valuation = state["valuation"]
    plan = state["plan"]
    assumptions = state["assumptions"]
    anomalies = state.get("anomalies", [])

    prompt = f"""Write a professional valuation report for {ticker}.

Company: {financials.get('company_name', ticker)}
Archetype: {plan.get('archetype', 'N/A') if isinstance(plan, dict) else 'N/A'}
Analysis Date: {datetime.now().strftime('%Y-%m-%d')}

Valuation Results:
{json.dumps(valuation, indent=2, default=str)}

Assumptions:
{json.dumps(assumptions, indent=2, default=str)}

Anomalies:
{json.dumps(anomalies, indent=2, default=str)}

Anomaly investigation (findings verified against the 10-K; unresolved signals were not explained):
{json.dumps(_investigation_for_report(state), indent=2, default=str)}

Valuation on adjusted figures (only verified filing adjustments):
{json.dumps(state.get("normalized_valuation", {}), indent=2, default=str)}

Write a structured report with these sections:
1. Executive Summary
2. Company Overview and Classification
3. Methodology
4. Key Financial Metrics
5. Valuation Analysis (methods with computed results)
6. Risk Factors and Anomalies (state which signals were explained, with the cited filing section, and which remain unresolved)
7. Conclusion

Use only numbers and valuation methods with computed results. This is for educational purposes."""

    try:
        from langchain_core.messages import HumanMessage
        response = llm.invoke([HumanMessage(content=prompt)])
        report = response.content
    except Exception as e:
        import traceback
        print(f"Report Writer error: {type(e).__name__}: {e}")
        traceback.print_exc()
        # Generate a deterministic report
        report = _generate_fallback_report(ticker, financials, valuation, assumptions, anomalies,
                                           _investigation_for_report(state))

    is_baseline = assumptions.get("is_baseline_fallback", False)
    if is_baseline:
        report = "⚠️ BASELINE FALLBACK REPORT — G2 verification failed\n\n" + report

    return {
        "report": report,
        "trace": [f"[REPORT] Generated {len(report)} chars"],
    }


def _investigation_for_report(state: ValuationState) -> dict:
    investigation = state.get("investigation") or {}
    return {
        "status": investigation.get("status", "not_run"),
        "summary": investigation.get("reason", ""),
        "signals": [{"id": s["id"], "kind": s["kind"], "observation": s["observation"]}
                    for s in investigation.get("signals", [])],
        "findings": [{"signal_id": f["signal_id"], "status": f["status"], "cause": f.get("cause", ""),
                      "sections": sorted({e["section"] for e in f.get("evidence", [])}),
                      "adjustment": f.get("adjustment")} for f in investigation.get("findings", [])],
        "unresolved": investigation.get("unresolved", []),
    }


def _generate_fallback_report(ticker, financials, valuation, assumptions, anomalies, investigation=None):
    """Generate a deterministic report when LLM is unavailable."""
    fins = financials.get("financials", {})
    rev = fins.get("revenue", {}).get("value", 0)
    ni = fins.get("net_income", {}).get("value", 0)

    results = []
    dcf = valuation.get("dcf")
    if dcf:
        results.extend([
            f"- DCF Enterprise Value: ${dcf['enterprise_value']/1e9:.2f}B",
            f"- DCF Value Per Share: ${dcf['equity_value_per_share']:.2f}",
            f"- Growth Rate Assumption: {assumptions.get('growth_rate', 0.05):.1%}",
            f"- Discount Rate: {assumptions.get('discount_rate', 0.10):.1%}",
        ])
    for method, output in valuation.items():
        price = output.get("implied_share_price", output.get("implied_per_share"))
        if price is not None:
            results.append(f"- {method.upper()} Implied Value Per Share: ${price:.2f}")
        elif "implied_enterprise_value" in output:
            results.append(f"- {method.upper()} Enterprise Value: ${output['implied_enterprise_value']/1e9:.2f}B")
    valuation_text = "\n".join(results) or "No valuation method produced a result."
    net_margin = f"{ni/rev:.1%}" if rev else "Unavailable"

    return f"""# Valuation Report: {ticker}

## Executive Summary
This report summarizes valuation results for {ticker} based on SEC EDGAR filings.

## Key Financial Metrics
- Revenue: ${rev/1e9:.2f}B
- Net Income: ${ni/1e9:.2f}B
- Net Margin: {net_margin}

## Valuation Results
{valuation_text}

## Anomalies
{len(anomalies)} anomalies detected during analysis.

## Anomaly Investigation
{_investigation_text(investigation)}

## Risk Factors
Key risks include market competition, regulatory changes, and macroeconomic conditions.

## Disclaimer
This is an automated analysis for educational purposes. Not investment advice."""


def _investigation_text(investigation: dict | None) -> str:
    if not investigation or not investigation.get("signals"):
        return "No investigation signals were raised."
    lines = [investigation.get("summary", "")]
    for finding in investigation.get("findings", []):
        sections = ", ".join(finding["sections"]) or "no filing evidence"
        lines.append(f"- {finding['signal_id']} {finding['status']}: {finding['cause']} ({sections})")
    if investigation.get("unresolved"):
        lines.append(f"- Unresolved: {', '.join(investigation['unresolved'])}. Results use the reported figures.")
    return "\n".join(lines)


def node_gate_g3(state: ValuationState) -> dict:
    """Gate G3: Check that a report exists."""
    violations = gate_g3_verify(
        state["report"],
        state["valuation"],
        state["financials"],
    )
    return {
        "g3_violations": violations,
        "trace": [f"[G3] {'✓ Report present' if not violations else f'{len(violations)} issues'}"],
    }


# ═══════════════════════════════════════════════════════════════
# Conditional Edges
# ═══════════════════════════════════════════════════════════════

MAX_G2_CHECKS = 3


def should_continue_after_g1(state: ValuationState) -> str:
    """After G1: continue if no errors, else still continue with warnings."""
    violations = state.get("g1_violations", [])
    errors = [v for v in violations if v.get("severity") == "error"]

    # Only block on critical missing data
    critical_missing = [v for v in errors if v.get("check") == "required_field"
                        and v.get("description", "").endswith(": revenue")]
    if critical_missing:
        return END  # Can't continue without revenue

    return "anomaly_scan"


def should_retry_g2(state: ValuationState) -> str:
    """After G2: retry if violations and under max retries, else continue or fallback."""
    violations = state.get("g2_violations", [])
    iteration = state.get("iteration", 0)

    if not violations:
        return "valuation_engine"  # All clear
    elif iteration < MAX_G2_CHECKS:
        return "fix_assumptions"   # Retry
    else:
        return "baseline_fallback"  # Give up, use code-only


# ═══════════════════════════════════════════════════════════════
# Graph Construction
# ═══════════════════════════════════════════════════════════════

def build_valuation_graph(*, fixed_tool_comparison: bool = False) -> StateGraph:
    """
    Build the LangGraph pipeline matching v2 presentation architecture.

    Flow:
      fetch_edgar → normalize_xbrl → gate_g1 → anomaly_scan →
      investigate_anomalies → filing_analyst → assumption_generator → gate_g2 →
      (fix_assumptions ⟲ | baseline_fallback | valuation_engine) →
      report_writer → gate_g3 → END
    """
    graph = StateGraph(ValuationState)

    if fixed_tool_comparison:
        graph.add_node("filing_analyst", lambda state: node_filing_analyst(state, fixed_tools=True))
        graph.set_entry_point("filing_analyst")
    else:
        graph.add_node("filing_analyst", node_filing_analyst)
        graph.add_node("fetch_edgar", node_fetch_edgar)
        graph.add_node("normalize_xbrl", node_normalize_xbrl)
        graph.add_node("gate_g1", node_gate_g1)
        graph.add_node("anomaly_scan", node_anomaly_scan)
        graph.add_node("investigate_anomalies", node_investigate_anomalies)
        graph.set_entry_point("fetch_edgar")
        graph.add_edge("fetch_edgar", "normalize_xbrl")
        graph.add_edge("normalize_xbrl", "gate_g1")
        graph.add_conditional_edges("gate_g1", should_continue_after_g1,
                                    {"anomaly_scan": "anomaly_scan", END: END})
        graph.add_edge("anomaly_scan", "investigate_anomalies")
        graph.add_edge("investigate_anomalies", "filing_analyst")
    graph.add_node("assumption_generator", node_assumption_generator)
    graph.add_node("gate_g2", node_gate_g2)
    graph.add_node("fix_assumptions", node_fix_assumptions)
    graph.add_node("baseline_fallback", node_baseline_fallback)
    graph.add_node("valuation_engine", node_valuation_engine)
    graph.add_edge("filing_analyst", "assumption_generator")
    graph.add_edge("assumption_generator", "gate_g2")

    # G2 evaluator-optimizer loop
    graph.add_conditional_edges("gate_g2", should_retry_g2, {
        "valuation_engine": "valuation_engine",
        "fix_assumptions": "fix_assumptions",
        "baseline_fallback": "baseline_fallback",
    })
    graph.add_edge("fix_assumptions", "gate_g2")  # Retry loop
    if fixed_tool_comparison:
        graph.add_edge("baseline_fallback", END)
        graph.add_edge("valuation_engine", END)
    else:
        graph.add_node("report_writer", node_report_writer)
        graph.add_node("gate_g3", node_gate_g3)
        graph.add_edge("baseline_fallback", "report_writer")
        graph.add_edge("valuation_engine", "report_writer")
        graph.add_edge("report_writer", "gate_g3")
        graph.add_edge("gate_g3", END)

    return graph


# ═══════════════════════════════════════════════════════════════
# Entry Point
# ═══════════════════════════════════════════════════════════════

def run_valuation(ticker: str, *, demo_mode: bool | None = None) -> dict:
    """
    Run the full valuation pipeline.
    Returns the final state with all results.
    """
    if demo_mode is None:
        demo_mode = os.getenv("DEMO_MODE", "false").lower() == "true"
    graph = build_valuation_graph()
    app = graph.compile()

    initial_state: ValuationState = {
        "ticker": normalize_ticker(ticker),
        "demo_mode": demo_mode,
        "raw_edgar_data": {},
        "financials": {},
        "historical": {},
        "anomalies": [],
        "filing_sections": [],
        "filing_evidence": [],
        "plan": {},
        "assumptions": {},
        "g1_violations": [],
        "g2_violations": [],
        "g3_violations": [],
        "valuation": {},
        "baseline": {},
        "valuation_method_errors": {},
        "evidence_sensitivity": {},
        "investigation": {},
        "normalized_valuation": {},
        "report": "",
        "iteration": 0,
        "trace": [],
    }

    final_state = app.invoke(initial_state)
    return final_state


def _comparison_input(reference: ValuationState) -> ValuationState:
    if reference["demo_mode"] or not any(line.startswith("[DONE] ReAct") for line in reference["trace"]):
        raise ValueError("Run a live analysis that completes ReAct before running the comparison.")

    return {
        "ticker": reference["ticker"],
        "demo_mode": False,
        "financials": reference["financials"],
        "historical": reference["historical"],
        "anomalies": reference["anomalies"],
        "filing_evidence": reference.get("filing_evidence", []),
        "investigation": reference.get("investigation", {}),
        "iteration": 0,
        "trace": [],
    }


def run_fixed_tool_comparison(reference: ValuationState) -> ValuationState:
    """Run the control from the reference run's normalized SEC input."""
    return build_valuation_graph(fixed_tool_comparison=True).compile().invoke(_comparison_input(reference))


def _restricted_filing_search_input(reference: ValuationState) -> ValuationState:
    state = _comparison_input(reference)
    if not state["filing_evidence"]:
        raise ValueError("This search trial requires an indexed filing excerpt.")

    # Restrict the search aliases while keeping the filing passages and figures available.
    state["filing_evidence"] = [
        {**source, "keywords": tuple(word for word in source["keywords"] if word not in {"tax", "taxes"})}
        for source in state["filing_evidence"]
    ]
    return state


def _run_restricted_filing_search(state: ValuationState, *, fixed_tools: bool) -> dict:
    run = node_filing_analyst(state, fixed_tools=fixed_tools)
    if not fixed_tools and not any(line.startswith("[DONE] ReAct") for line in run["trace"]):
        raise RuntimeError("The filing analyst did not complete the ReAct search trial.")
    plan = run["plan"]
    reported_pe = compute_multiples(state["financials"], "pe_ratio") if "pe_ratio" in plan["methods"] else {}
    sensitivity = tax_charge_sensitivity(
        plan, state["financials"], state["filing_evidence"],
        reported_pe if "error" not in reported_pe else {},
    )
    return {"trace": run["trace"], "evidence_sensitivity": sensitivity}


def run_filing_search_trial(reference: ValuationState) -> dict:
    """Run the analyst against a restricted filing index to observe its search decisions."""
    return _run_restricted_filing_search(_restricted_filing_search_input(reference), fixed_tools=False)


def run_filing_recovery_comparison(reference: ValuationState) -> dict:
    """Compare the one-pass control and ReAct on the same restricted filing index."""
    state = _restricted_filing_search_input(reference)
    return {"fixed": _run_restricted_filing_search(state, fixed_tools=True),
            "react": _run_restricted_filing_search(state, fixed_tools=False)}
