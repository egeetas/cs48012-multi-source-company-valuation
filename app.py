"""Streamlit entry point for the company valuation pipeline."""

import json
import os
import re
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

from src.edgar_client import cached_tickers

load_dotenv()
st.set_page_config(page_title="Company Valuation", layout="wide")

METHOD_NAMES = {
    "dcf": "DCF",
    "pe_ratio": "P/E",
    "ev_sales": "EV/Sales",
    "pb_vs_roe": "P/B–ROE",
}
SIGNAL_NAMES = {
    "below_operating_line_gap": "Net margin and operating margin",
    "revenue_discontinuity": "Revenue change",
    "earnings_cash_divergence": "Earnings and cash flow",
    "missing_share_count": "Period-end share count",
    "discontinued_operations": "Discontinued operations",
}
METRIC_NAMES = {
    "net_income": "Net income",
    "shares_outstanding": "Period-end shares",
    "eps_basic": "Basic EPS",
}
COMPANY_NAMES = {"META": "Meta", "DIS": "Disney", "F": "Ford"}
TOOL_LINE = re.compile(r"^\[TOOL (\d+)(?:/\d+)?\] (\w+)(.*)$")
TOOL_RESULT_PREFIXES = (
    "[RESULT]", "[OBSERVATION]", "[GE]", "[EVIDENCE] Search ", "[INPUT REVIEW] DCF requirements:",
    "[INPUT REVIEW] Retrieved ", "[INPUT REVIEW] No matching ",
)


def format_currency(value):
    for scale, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(value) >= scale:
            return f"${value / scale:,.2f}{suffix}"
    return f"${value:,.2f}"


def format_input(metric, value, unit="USD"):
    if value is None:
        return "—"
    if metric == "shares_outstanding" or unit == "shares":
        return f"{value:,.0f}"
    return format_currency(value) if unit.startswith("USD") else f"{value:,.2f}"


def show_tool_calls(trace):
    rows = []
    for line in trace:
        if match := TOOL_LINE.match(line):
            number, name, arguments = match.groups()
            arguments = arguments.strip()
            if arguments.startswith("(") and arguments.endswith(")"):
                arguments = arguments[1:-1]
            if name == "submit_findings" or arguments == "{}":
                arguments = ""
            rows.append({"Step": f"Tool {number}", "Tool": name, "Input": arguments, "Result": ""})
        elif rows and line.startswith(TOOL_RESULT_PREFIXES):
            message = line.split("] ", 1)[-1]
            result = rows[-1]["Result"]
            rows[-1]["Result"] = f"{result} · {message}" if result else message
    if rows:
        st.dataframe(rows, hide_index=True, height=36 * len(rows) + 40)
    else:
        st.caption("No tool calls were recorded.")


def show_activity(result):
    investigation = result.get("investigation", {})
    st.subheader("Anomaly investigation")
    if investigation.get("reason"):
        st.caption(investigation["reason"])
    show_tool_calls(investigation.get("trace", []))

    st.subheader("Valuation planning")
    planner_trace = result.get("plan", {}).get("trace", [])
    if any(line.startswith("[LLM-ASSISTED]") for line in planner_trace):
        st.caption("Planning used the fallback tool sequence.")
    show_tool_calls(planner_trace)

    with st.expander("Full pipeline trace"):
        st.code("\n".join(result.get("trace", [])), language=None)

    if result.get("filing_evidence") and any(line.startswith("[DONE] ReAct") for line in planner_trace):
        with st.expander("10-K search retry trial"):
            st.caption("The trial removes broad tax keywords from the search index. "
                       "The agent chooses its own queries against the same filing excerpt.")
            if st.button("Run search trial"):
                from src.agents import run_filing_search_trial

                st.session_state.pop("filing_search_trial", None)
                try:
                    with st.spinner("Running the 10-K search trial…"):
                        st.session_state["filing_search_trial"] = run_filing_search_trial(result)
                except Exception as error:
                    st.error(f"The search trial failed. {error}")
            if trial := st.session_state.get("filing_search_trial"):
                show_tool_calls(trial["trace"])


def show_investigation(result):
    investigation = result.get("investigation", {})
    signals = investigation.get("signals", [])
    findings = {finding["signal_id"]: finding for finding in investigation.get("findings", [])}
    adjustments = result.get("normalized_valuation", {}).get("applied", [])

    if not signals:
        st.info(investigation.get("reason") or "No investigation signals.")
        return

    st.subheader("What the agent found")
    document = investigation.get("document") or {}
    if document.get("url"):
        st.markdown(f"[SEC Form 10-K · {document['accession']}]({document['url']})")
    if investigation.get("status") != "completed" and investigation.get("reason"):
        st.warning(investigation["reason"])

    for signal in signals:
        signal_id = signal["id"]
        finding = findings.get(signal_id, {})
        applied = [item for item in adjustments if item["signal_id"] == signal_id]
        if finding.get("status") != "explained":
            decision = "Unresolved"
        elif applied:
            decision = "Adjustment applied"
        else:
            decision = "Reported figures used"
        title = SIGNAL_NAMES.get(signal["kind"], signal["kind"].replace("_", " ").title())
        with st.container(border=True):
            st.markdown(f"**{title} · {decision}**")
            st.write(signal["observation"])
            if finding.get("cause"):
                st.write(finding["cause"])
            for item in applied:
                metric = item["metric"]
                before = format_input(metric, item["before"])
                after = format_input(metric, item["after"])
                st.write(f"{METRIC_NAMES.get(metric, metric)} · {before} → {after}")
            if finding.get("evidence"):
                with st.expander("Filing evidence"):
                    for item in finding["evidence"]:
                        st.markdown(f"> {item['quote']}")
                        st.caption(f"{item['section']} · {item['paragraph_id']}")

    if investigation.get("rejected"):
        with st.expander("Evidence checks"):
            for item in investigation["rejected"]:
                st.write(f"{item['signal_id']} · {item['reason']}")


def valuation_values(entry):
    values = {}
    for key in ("equity_value_per_share", "implied_share_price", "implied_per_share"):
        if entry.get(key) is not None:
            values["Value per share"] = f"${entry[key]:,.2f}"
            break
    for key in ("enterprise_value", "implied_enterprise_value"):
        if entry.get(key) is not None:
            values["Enterprise value"] = format_currency(entry[key])
            break
    if entry.get("basis") == "EPS":
        values["Basic EPS"] = f"${entry['basis_value']:,.2f}"
    return values


def show_valuation(result):
    st.subheader("Valuation impact")
    reported = {method: output for method, output in result.get("valuation", {}).items() if method != "ratios"}
    normalized = result.get("normalized_valuation", {})
    adjusted = normalized.get("results", {})
    has_adjustments = bool(normalized.get("applied"))
    assumptions = result.get("assumptions", {})
    rows = []
    for method in dict.fromkeys([*reported, *adjusted]):
        original = valuation_values(reported.get(method, {}))
        updated = valuation_values(adjusted.get(method, {}))
        for metric in dict.fromkeys([*original, *updated]):
            row = {"Method": METHOD_NAMES.get(method, method.upper()), "Measure": metric}
            if has_adjustments:
                row.update({"Reported inputs": original.get(metric, "—"), "Adjusted inputs": updated.get(metric, "—")})
            else:
                row["Result"] = original[metric]
            rows.append(row)
    if rows:
        st.dataframe(rows, hide_index=True)
    else:
        st.info("No valuation method returned a result.")

    if assumptions.get("is_baseline_fallback"):
        st.caption("DCF uses fallback assumptions after the proposed rates failed validation.")
    if "dcf" in reported or "dcf" in adjusted:
        growth, discount, terminal = st.columns(3)
        for column, label, key in (
            (growth, "Growth rate", "growth_rate"),
            (discount, "Discount rate", "discount_rate"),
            (terminal, "Terminal growth", "terminal_growth_rate"),
        ):
            rate = assumptions.get(key)
            if isinstance(rate, (int, float)):
                column.metric(label, f"{rate:.1%}")

    reported_errors = result.get("valuation_method_errors", {})
    adjusted_errors = normalized.get("errors", {})
    if reported_errors or adjusted_errors:
        with st.expander("Calculation notes"):
            for label, errors in (("Reported inputs", reported_errors), ("Adjusted inputs", adjusted_errors)):
                for method, error in errors.items():
                    st.write(f"{label} · {METHOD_NAMES.get(method, method.upper())} · {error}")


def show_details(result):
    with st.expander("Financial inputs"):
        financials = result.get("financials", {}).get("financials", {})
        rows = [
            {
                "Metric": METRIC_NAMES.get(metric, metric.replace("_", " ").title()),
                "Value": format_input(metric, item["value"], item.get("unit") or "USD"),
                "Period": item.get("period_end"),
            }
            for metric, item in sorted(financials.items())
            if "value" in item
        ]
        if rows:
            st.dataframe(rows, hide_index=True)
    st.download_button(
        "Download report (JSON)",
        data=json.dumps(result, indent=2, default=str),
        file_name=f"{result['ticker']}_valuation_{datetime.now():%Y%m%d}.json",
        mime="application/json",
    )


st.title("Company Valuation")
st.caption("Analyze a company’s SEC filings, investigate unusual figures, and see how verified findings affect valuation.")

configured = bool(os.getenv("OPENAI_API_KEY", "").strip())
if not configured:
    st.warning("Set OPENAI_API_KEY in .env to run the analysis.")

companies = [*dict.fromkeys([*COMPANY_NAMES, *cached_tickers()]), "Other ticker"]
selection = st.selectbox(
    "Company",
    companies,
    format_func=lambda symbol: f"{COMPANY_NAMES[symbol]} ({symbol})" if symbol in COMPANY_NAMES else symbol,
)
ticker = st.text_input("Ticker symbol", placeholder="e.g. BRK.B").strip() if selection == "Other ticker" else selection

if st.button("Run analysis", type="primary", disabled=not (ticker and configured)):
    from src.agents import run_valuation

    st.session_state.pop("result", None)
    st.session_state.pop("filing_search_trial", None)
    try:
        with st.spinner(f"Analyzing {ticker.upper()} and investigating its SEC filing…"):
            st.session_state["result"] = run_valuation(ticker, demo_mode=False)
    except Exception as error:
        st.error(f"Analysis failed for {ticker.upper()}. {error}")

if result := st.session_state.get("result"):
    financials = result.get("financials", {})
    company = financials.get("company_name")
    ticker = result["ticker"]
    st.header(f"{company} · {ticker}" if company else ticker)
    source = result.get("raw_edgar_data", {}).get("data_source", "SEC EDGAR")
    st.caption(f"{source} · Fiscal period ending {financials.get('period_end') or 'Unavailable'}")

    if not result.get("plan"):
        st.error("The SEC filing did not contain enough annual financial data to run the analysis.")
    else:
        activity_tab, investigation_tab, valuation_tab, report_tab = st.tabs(
            ["Tool calls", "Investigation", "Valuation", "Report"]
        )
        with activity_tab:
            show_activity(result)
        with investigation_tab:
            show_investigation(result)
        with valuation_tab:
            show_valuation(result)
        with report_tab:
            if result.get("report"):
                st.markdown(result["report"])
            show_details(result)
