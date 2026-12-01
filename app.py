"""
Multi-Source Company Valuation Agent — Streamlit UI
=====================================================
Web-based interface for the valuation pipeline.

Usage:
  streamlit run app.py
"""

import json
import os
from datetime import datetime
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from src.edgar_client import cached_tickers

# ─── Page Config ─────────────────────────────────────────────

st.set_page_config(
    page_title="Valuation Agent",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────────

st.markdown("""
<style>
    /* Main styling */
    .main-header {
        background: linear-gradient(135deg, #1e3a5f 0%, #2d5a87 100%);
        padding: 2rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 2rem;
    }
    .main-header h1 {
        margin: 0;
        font-size: 2rem;
    }
    .main-header p {
        margin: 0.3rem 0 0 0;
        opacity: 0.8;
        font-size: 0.95rem;
    }

    [data-testid="stMetric"] {
        border-top: 2px solid #567ea6;
        padding-top: 0.65rem;
    }

    /* Status badges */
    .badge-pass {
        background: #d4edda;
        color: #155724;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .badge-fail {
        background: #f8d7da;
        color: #721c24;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .badge-warn {
        background: #fff3cd;
        color: #856404;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
    }

    /* Pipeline step */
    .pipeline-step {
        border-left: 3px solid #2d5a87;
        padding-left: 1rem;
        margin-bottom: 0.8rem;
    }

    /* Section dividers */
    .section-header {
        border-bottom: 2px solid #2d5a87;
        padding-bottom: 0.5rem;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }

    /* Hide streamlit defaults */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display: none;}
</style>
""", unsafe_allow_html=True)


# ─── Sidebar ─────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Configuration")

    # Mode selection
    demo_mode = st.toggle(
        "Demo Mode",
        value=os.getenv("DEMO_MODE", "false").lower() == "true",
        help="Demo mode uses cached data and mock LLM — no API key needed"
    )

    if not demo_mode:
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            st.warning("No API key found. Enable Demo Mode or set OPENAI_API_KEY in .env")

    st.divider()

    st.markdown("## 📋 Architecture")
    st.markdown("""
    **Pipeline Components:**

    🔧 **8 Deterministic Tools** (0 tokens)
    - EDGAR Client, XBRL Normalizer
    - Anomaly Scanner, Filing Search
    - DCF Engine, Multiples Engine
    - Ratio Calculator, Baseline

    🛡️ **3 Gates** (guardrails)
    - G1: Schema validation
    - G2: Assumption bounds ⟲
    - G3: Report presence

    🤖 **Agentic Components**
    - Filing Analyst (ReAct, ≤8 tools)
    - Assumption Generator (LLM)
    - Report Writer (LLM)
    """)

    st.divider()

    st.markdown("## 🏫 Course Info")
    st.caption("CS48012 — Agentic AI Systems")
    st.caption("Sabanci University · Fall 2026")


# ─── Header ──────────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>📊 Multi-Source Company Valuation Agent</h1>
    <p>SEC EDGAR financials · Deterministic DCF · Bounded ReAct</p>
</div>
""", unsafe_allow_html=True)


# ─── Ticker Input ────────────────────────────────────────────

demo_tickers = cached_tickers()
input_col, run_col = st.columns([3, 1])
with input_col:
    if demo_mode:
        ticker = st.selectbox("Cached Company", demo_tickers, disabled=not demo_tickers)
        if not demo_tickers:
            st.info("Run a company in Live Mode to save SEC data for offline use.")
    else:
        ticker_col, quick_col = st.columns([2, 1])
        with ticker_col:
            ticker = st.text_input(
                "Ticker Symbol",
                placeholder="e.g. MSFT, META, NVDA or BRK.B",
                key="live_ticker",
                on_change=lambda: st.session_state.update(quick_ticker=""),
            ).strip()
        with quick_col:
            st.selectbox(
                "Quick Select",
                ["", "AAPL", "MSFT", "META", "NVDA", "AMZN", "GOOGL", "TSLA", "JPM", "XOM", "JNJ"],
                key="quick_ticker",
                on_change=lambda: st.session_state.update(live_ticker=st.session_state["quick_ticker"]),
            )

with run_col:
    st.markdown("<br>", unsafe_allow_html=True)
    run_button = st.button("🚀 Run Analysis", type="primary", disabled=not ticker)


# ─── Helper Functions ────────────────────────────────────────

def format_currency(val: float) -> str:
    """Format large numbers with B/M/K suffix."""
    if abs(val) >= 1e12:
        return f"${val/1e12:,.2f}T"
    elif abs(val) >= 1e9:
        return f"${val/1e9:,.2f}B"
    elif abs(val) >= 1e6:
        return f"${val/1e6:,.2f}M"
    elif abs(val) >= 1e3:
        return f"${val/1e3:,.1f}K"
    else:
        return f"${val:,.2f}"


def gate_badge(violations: list, gate_name: str) -> str:
    """Return HTML badge for gate status."""
    if not violations:
        return f'<span class="badge-pass">✅ {gate_name} Passed</span>'
    else:
        return f'<span class="badge-fail">❌ {gate_name}: {len(violations)} violation(s)</span>'


def show_investigation(result: dict) -> None:
    investigation = result.get("investigation") or {}
    signals = investigation.get("signals", [])
    st.markdown("#### 🔎 Anomaly Investigation")
    st.caption("Code detects where the XBRL figures disagree. The ReAct investigator searches the 10-K for the "
               "cause. The evidence gate (GE) accepts a finding only if its quotes are verbatim text the agent "
               "retrieved and any adjustment amount is stated in them.")
    if not signals:
        st.success("No investigation signals. The valuation uses the reported figures.")
        return

    status = investigation.get("status", "not_run")
    document = investigation.get("document") or {}
    cols = st.columns(4)
    cols[0].metric("Signals", len(signals))
    cols[1].metric("Explained (verified)", len(signals) - len(investigation.get("unresolved", [])))
    cols[2].metric("Investigator tool calls", investigation.get("tool_calls", 0))
    cols[3].metric("Status", status)
    if document.get("url"):
        st.markdown(f"Source: [{document['form']} {document['accession']}]({document['url']})")
    if status != "completed":
        st.warning(investigation.get("reason", ""))

    findings = {f["signal_id"]: f for f in investigation.get("findings", [])}
    for signal in signals:
        finding = findings.get(signal["id"])
        explained = finding and finding["status"] == "explained"
        icon = "✅" if explained else "❓"
        with st.expander(f"{icon} {signal['id']} · {signal['kind'].replace('_', ' ')} · {signal['severity']}",
                         expanded=True):
            st.markdown(f"**Observed:** {signal['observation']}")
            st.markdown(f"**Question:** {signal['question']}")
            if not finding:
                st.markdown("_Unresolved. The valuation uses the reported figures for this item._")
                continue
            st.markdown(f"**Finding ({finding['status']}):** {finding.get('cause', '')}")
            for item in finding.get("evidence", []):
                st.markdown(f"> {item['quote']}\n\n— {item['section']} (`{item['paragraph_id']}`)")
            if finding.get("adjustment"):
                st.markdown(f"**Verified adjustment:** `{json.dumps(finding['adjustment'])}`")

    for rejection in investigation.get("rejected", []):
        st.error(f"GE rejected {rejection['signal_id']}: {rejection['reason']}")

    normalized = result.get("normalized_valuation") or {}
    if normalized:
        st.markdown("##### Reported vs adjusted figures")
        reported = result.get("valuation", {})
        rows = []
        for method, output in normalized["results"].items():
            def per_share(entry):
                value = entry.get("equity_value_per_share", entry.get("implied_share_price", entry.get("implied_per_share")))
                return f"${value:,.2f}" if value is not None else "—"
            rows.append({"Method": method.upper(), "Reported figures": per_share(reported.get(method, {})),
                         "Adjusted figures": per_share(output)})
        st.table(rows)
        for item in normalized["applied"]:
            st.caption(f"{item['signal_id']}: {item['metric']} {item['before']} → {item['after']} "
                       f"(source {item['source']})")

    trace = investigation.get("trace", [])
    with st.expander("Investigator trace"):
        for line in trace:
            st.markdown(f"▸ `{line}`")


def show_filing_recovery_comparison(result: dict, can_compare: bool) -> None:
    st.markdown("#### Agentic test · Recover a missed 10-K disclosure")
    st.caption("Both workflows get the same SEC figures and filing excerpt. The test removes the broad keywords "
               "`tax` and `taxes` from their shared index. More specific terms can still find the excerpt.")
    if st.button("Run search recovery comparison", disabled=not can_compare):
        from src.agents import run_filing_recovery_comparison

        st.session_state.pop("filing_recovery_comparison", None)
        try:
            with st.spinner("Running ReAct and the fixed-query control..."):
                st.session_state["filing_recovery_comparison"] = run_filing_recovery_comparison(result)
        except Exception as error:
            st.error(f"Recovery comparison failed ({type(error).__name__}). Try again.")

    recovery = st.session_state.get("filing_recovery_comparison")
    if not recovery:
        return

    rows = []
    for key, label in (("react", "B · ReAct"), ("fixed", "C · Fixed tools + LLM")):
        run = recovery[key]
        sensitivity = run["evidence_sensitivity"]
        source = sensitivity.get("source")
        rows.append({
            "Workflow": label,
            "Validated disclosure": source["id"] if source else "No supported disclosure",
            "EPS excluding the charge": f"${sensitivity['scenario_basic_eps']:.2f}" if source else "—",
            "P/E scenario value per share": f"${sensitivity['scenario_implied_value']:,.2f}" if source else "—",
        })
    st.dataframe(rows, hide_index=True)
    with st.expander("Search and validation traces", expanded=True):
        for key, label in (("react", "B · ReAct"), ("fixed", "C · Fixed tools + LLM")):
            st.markdown(f"**{label}**")
            search_trace = [line for line in recovery[key]["trace"] if line.startswith("[EVIDENCE]")
                            or (line.startswith("[TOOL") and " search_10k_evidence " in line)]
            st.code("\n".join(search_trace) or "No filing search was recorded.", language=None)
            if error := recovery[key]["evidence_sensitivity"].get("error"):
                st.info(error)
    st.caption("This controlled test compares adaptive search with the current single preset query. "
               "A preset retry or an LLM supplied with the excerpt can also solve the case.")


# ─── Run Pipeline ────────────────────────────────────────────

if run_button and ticker:
    try:
        from src.agents import run_valuation
        with st.spinner(f"Running valuation for {ticker.upper()}..."):
            result = run_valuation(ticker, demo_mode=demo_mode)

        # Store in session state
        st.session_state["result"] = result
        st.session_state["ticker"] = result["ticker"]
        st.session_state["demo_mode"] = demo_mode
        st.session_state["run_time"] = datetime.now().strftime("%H:%M:%S")
        st.session_state.pop("fixed_tool_comparison", None)
        st.session_state.pop("filing_recovery_comparison", None)

    except Exception as e:
        st.error(f"Pipeline error: {str(e)}")
        st.stop()


# ─── Display Results ─────────────────────────────────────────

if "result" in st.session_state:
    result = st.session_state["result"]
    ticker = st.session_state["ticker"]

    mode_label = "🟡 Demo Mode" if st.session_state.get("demo_mode") else "🟢 Live Mode"
    company = result.get("financials", {}).get("company_name")
    st.subheader(f"{ticker} · {company}" if company else ticker)
    source = result.get("raw_edgar_data", {}).get("data_source", "Source unavailable")
    period = result.get("financials", {}).get("period_end", "Unavailable")
    st.caption(f"{mode_label} · {source} · Fiscal period ending {period} · Run at {st.session_state.get('run_time', '')}")

    if not result.get("plan"):
        st.error(f"Analysis stopped for {ticker}. SEC EDGAR has no usable annual revenue in the supported XBRL fields.")
        st.stop()

    valuation = result.get("valuation", {})
    baseline = result.get("baseline", {})
    dcf = valuation.get("dcf", {})
    plan = result.get("plan", {})
    assumptions = result.get("assumptions", {})
    trace = result.get("trace", [])
    react_completed = any(line.startswith("[DONE] ReAct") for line in trace)
    method_errors = result.get("valuation_method_errors", {})
    computed_methods = [method.upper() for method in valuation if method != "ratios"]
    if assumptions.get("is_baseline_fallback"):
        pipeline_label = "Baseline fallback"
    elif st.session_state.get("demo_mode"):
        pipeline_label = "Demo pipeline"
    elif react_completed:
        pipeline_label = "ReAct pipeline"
    elif any(line.startswith("[DONE] LLM-assisted") for line in trace):
        pipeline_label = "LLM-assisted fallback"
    else:
        pipeline_label = "Deterministic plan fallback"

    baseline_price = baseline.get("equity_value_per_share")
    pipeline_price = dcf.get("equity_value_per_share")
    a, b, methods_col, tools_col = st.columns(4)
    a.metric("A · Baseline DCF / share", f"${baseline_price:,.2f}" if baseline_price is not None else "Unavailable")
    b.metric(f"B · {pipeline_label} DCF / share", f"${pipeline_price:,.2f}" if pipeline_price is not None else "Unavailable")
    methods_col.metric("Computed valuation methods", len(computed_methods))
    tools_col.metric("ReAct tool calls", plan.get("tool_calls_used", 0))

    # ── Gate Status Row ──────────────────────────────────
    g1, g2, g3_col = st.columns(3)

    with g1:
        g1v = result.get("g1_violations", [])
        st.markdown(gate_badge(g1v, "G1 Schema"), unsafe_allow_html=True)

    with g2:
        g2v = result.get("g2_violations", [])
        iteration = result.get("iteration", 0)
        if not g2v:
            st.markdown(f'<span class="badge-pass">✅ G2 Assumptions (iter {iteration})</span>', unsafe_allow_html=True)
        else:
            st.markdown(f'<span class="badge-fail">❌ G2: {len(g2v)} violations</span>', unsafe_allow_html=True)

    with g3_col:
        g3v = result.get("g3_violations", [])
        st.markdown(gate_badge(g3v, "G3 Report Presence"), unsafe_allow_html=True)

    st.divider()

    # ── Tabs ─────────────────────────────────────────────
    comparison_tab, investigation_tab, tab5, tab1, tab2, tab3, tab4, tab6 = st.tabs([
        "Baseline Comparison", "Anomaly Investigation", "Pipeline Trace", "Financials", "Analysis",
        "Valuation", "Report", "Raw Data"
    ])

    # ── Anomaly Investigation ────────────────────────────
    with investigation_tab:
        show_investigation(result)

    # ── Tab 1: Financials ────────────────────────────────
    with tab1:
        fins = result.get("financials", {}).get("financials", {})

        if fins:
            # Key metrics in columns
            fin_cols = st.columns(3)
            important_metrics = ["revenue", "net_income", "operating_income", "total_assets",
                               "total_liabilities", "stockholders_equity", "free_cash_flow",
                               "shares_outstanding", "research_development"]

            for i, key in enumerate(important_metrics):
                if key in fins and isinstance(fins[key], dict):
                    data = fins[key]
                    val = data.get("value", 0)
                    with fin_cols[i % 3]:
                        label = key.replace("_", " ").title()
                        st.metric(label, format_currency(val))

            # Full table
            with st.expander("📋 All Financial Metrics"):
                table_data = []
                for key, data in sorted(fins.items()):
                    if isinstance(data, dict) and "value" in data:
                        table_data.append({
                            "Metric": key.replace("_", " ").title(),
                            "Value": format_currency(data["value"]),
                            "Period": data.get("period_end", "")[:10],
                            "XBRL Source": data.get("xbrl_concept", "")[:40],
                        })
                if table_data:
                    st.dataframe(table_data, use_container_width=True, hide_index=True)
        else:
            st.info("No financial data available")

        # Anomalies
        st.markdown("#### 🚨 Anomaly Detection")
        anomalies = result.get("anomalies", [])
        if anomalies:
            for a in anomalies:
                severity = a.get("severity", "low")
                icon = {"high": "🔴", "medium": "🟡", "low": "🔵"}.get(severity, "⚪")
                st.markdown(f"{icon} **[{severity.upper()}]** {a.get('description', '')}")
        else:
            st.success("No anomalies detected")

    # ── Tab 2: Analysis (Plan + Assumptions) ─────────────
    with tab2:
        col_plan, col_assumptions = st.columns(2)

        with col_plan:
            st.markdown("#### 🤖 Filing Analyst Plan")
            if plan:
                st.markdown(f"**Archetype:** `{plan.get('archetype', 'N/A')}`")

                methods = plan.get("methods", [])
                if methods:
                    st.markdown(f"**Methods:** {', '.join(f'`{m}`' for m in methods)}")

                peers = plan.get("peers", [])
                if peers:
                    peer_tickers = [p.get("ticker", "?") if isinstance(p, dict) else str(p) for p in peers]
                    st.markdown(f"**Peers:** {', '.join(peer_tickers)}")

                adjustments = plan.get("adjustments", [])
                if adjustments:
                    st.markdown(f"**Adjustments:** {len(adjustments)}")
                    for adj in adjustments[:5]:
                        if isinstance(adj, dict):
                            st.markdown(f"- `{adj.get('metric', '?')}` — {adj.get('rationale', '')[:80]}")

                reasoning = plan.get("reasoning", "")
                if reasoning:
                    with st.expander("💭 Reasoning"):
                        st.markdown(reasoning)
            else:
                st.info("No plan generated")

        with col_assumptions:
            st.markdown("#### 💡 DCF Assumptions")
            if assumptions:
                growth = assumptions.get("growth_rate", "N/A")
                discount = assumptions.get("discount_rate", "N/A")
                terminal = assumptions.get("terminal_growth_rate", "N/A")

                if isinstance(growth, (int, float)):
                    st.metric("Growth Rate", f"{growth:.1%}")
                else:
                    st.metric("Growth Rate", str(growth))

                if isinstance(discount, (int, float)):
                    st.metric("Discount Rate (WACC)", f"{discount:.1%}")
                else:
                    st.metric("Discount Rate (WACC)", str(discount))

                if isinstance(terminal, (int, float)):
                    st.metric("Terminal Growth", f"{terminal:.1%}")
                else:
                    st.metric("Terminal Growth", str(terminal))

                reasoning = assumptions.get("reasoning", "")
                if reasoning:
                    with st.expander("💭 Assumption Reasoning"):
                        st.markdown(reasoning)
            else:
                st.info("No assumptions generated")

            # G2 details
            if g2v:
                st.markdown("#### ⚠️ G2 Violations")
                for v in g2v:
                    if isinstance(v, dict):
                        st.warning(v.get("description", str(v)))

    # ── Tab 3: Valuation ─────────────────────────────────
    with tab3:
        for method, error in method_errors.items():
            st.warning(f"{method.upper()} · {error}")

        # DCF details
        if dcf and "error" not in dcf:
            st.markdown("#### 📈 DCF Valuation")

            dcf_cols = st.columns(4)
            with dcf_cols[0]:
                st.metric("Enterprise Value", format_currency(dcf.get("enterprise_value", 0)))
            with dcf_cols[1]:
                st.metric("Equity Value / Share", f"${dcf.get('equity_value_per_share', 0):,.2f}")
            with dcf_cols[2]:
                st.metric("PV of FCFs", format_currency(dcf.get("pv_of_projected_fcfs", 0)))
            with dcf_cols[3]:
                st.metric("PV of Terminal Value", format_currency(dcf.get("pv_of_terminal_value", 0)))

            # Projected cash flows table
            projected = dcf.get("projected_cash_flows", [])
            if projected:
                st.markdown("**Projected Cash Flows:**")
                cf_data = []
                for p in projected:
                    cf_data.append({
                        "Year": p["year"],
                        "Projected FCF": format_currency(p["projected_fcf"]),
                        "Present Value": format_currency(p["present_value"]),
                    })
                st.dataframe(cf_data, use_container_width=True, hide_index=True)

        # Multiples
        multiple_methods = [method for method in ("ev_sales", "pe_ratio", "pb_vs_roe") if method in valuation]
        if multiple_methods:
            st.markdown("#### 📊 Multiples-Based Valuation")
            for method, column in zip(multiple_methods, st.columns(len(multiple_methods))):
                mult = valuation[method]
                label = method.replace("_", "/").upper()
                price = mult.get("implied_share_price", mult.get("implied_per_share"))
                multiple = mult.get("multiple_used", mult.get("implied_pb"))
                display_value = f"${price:,.2f}" if price is not None else format_currency(mult["implied_enterprise_value"])
                display_label = label if price is not None else f"{label} · Enterprise Value"
                column.metric(display_label, display_value, delta=f"{multiple}× multiple" if multiple else None)

        # Ratios
        ratios = valuation.get("ratios", {})
        if ratios:
            with st.expander("📋 Financial Ratios"):
                ratio_cols = st.columns(3)
                for i, (key, val) in enumerate(sorted(ratios.items())):
                    with ratio_cols[i % 3]:
                        label = key.replace("_", " ").title()
                        if "margin" in key or "intensity" in key or key in ("roa", "roe"):
                            st.metric(label, f"{val:.2f}%")
                        else:
                            st.metric(label, f"{val:.2f}")

    with comparison_tab:
        if not baseline:
            st.info("Run an analysis to compare its result with the deterministic DCF.")
        else:
            can_compare = react_completed and not st.session_state.get("demo_mode")
            if result.get("filing_evidence"):
                show_filing_recovery_comparison(result, can_compare)
                st.divider()
            st.markdown("#### Normal valuation comparison")
            if st.button("Run fixed tools + LLM", disabled=not can_compare):
                from src.agents import run_fixed_tool_comparison
                try:
                    with st.spinner("Running the fixed-tool control on the same SEC inputs..."):
                        st.session_state["fixed_tool_comparison"] = run_fixed_tool_comparison(result)
                except Exception as error:
                    st.error(f"Fixed-tool comparison failed ({type(error).__name__}). Check the model connection and try again.")
            if not can_compare:
                st.caption("Complete a live ReAct run to enable the fixed-tool control.")

            fixed = st.session_state.get("fixed_tool_comparison")
            st.caption("All columns use the same SEC inputs and DCF formula. B lets the model choose tools. "
                       "C runs a fixed sequence before asking the same model to interpret the results.")
            baseline_assumptions = baseline["assumptions"]
            rows = [{
                "Metric": label,
                "A · Deterministic DCF": f"{baseline_assumptions[key]:.2%}",
                f"B · {pipeline_label}": f"{assumptions[key]:.2%}" if dcf and key in assumptions else "—",
            } for label, key in (
                ("Growth rate", "growth_rate"),
                ("Discount rate", "discount_rate"),
                ("Terminal growth", "terminal_growth_rate"),
            )]
            rows.append({
                "Metric": "Selected methods",
                "A · Deterministic DCF": "DCF",
                f"B · {pipeline_label}": ", ".join(method.upper() for method in plan.get("methods", [])) or "—",
            })
            rows.append({
                "Metric": "DCF value per share",
                "A · Deterministic DCF": f"${baseline_price:,.2f}" if baseline_price is not None else "—",
                f"B · {pipeline_label}": f"${pipeline_price:,.2f}" if pipeline_price is not None else "—",
            })
            rows.append({
                "Metric": "Computed methods",
                "A · Deterministic DCF": "DCF" if baseline_price is not None else "—",
                f"B · {pipeline_label}": ", ".join(computed_methods) or "—",
            })
            rows.extend([
                {"Metric": "Assumption source", "A · Deterministic DCF": "Historical growth + fixed rates",
                 f"B · {pipeline_label}": assumptions.get("source", "Unavailable")},
                {"Metric": "Analysis tool calls", "A · Deterministic DCF": "—",
                 f"B · {pipeline_label}": str(plan.get("tool_calls_used") or plan.get("fixed_tool_calls_used", 0))},
            ])
            fixed_label = "C · Fixed tools + LLM"
            if fixed:
                fixed_assumptions = fixed["assumptions"]
                fixed_valuation = fixed["valuation"]
                fixed_dcf = fixed_valuation.get("dcf", {})
                fixed_price = fixed_dcf.get("equity_value_per_share")
                fixed_values = [
                    f"{fixed_assumptions[key]:.2%}" if fixed_dcf and key in fixed_assumptions else "—"
                    for key in ("growth_rate", "discount_rate", "terminal_growth_rate")
                ] + [
                    ", ".join(method.upper() for method in fixed["plan"]["methods"]),
                    f"${fixed_price:,.2f}" if fixed_price is not None else "—",
                    ", ".join(method.upper() for method in fixed_valuation if method != "ratios") or "—",
                    fixed_assumptions.get("source", "Unavailable"),
                    str(fixed["plan"]["fixed_tool_calls_used"]),
                ]
                for row, value in zip(rows, fixed_values):
                    row[fixed_label] = value
            else:
                for row in rows:
                    row[fixed_label] = "—"
                rows[-2][fixed_label] = "Run the fixed-tool control"

            for label, method, key in (
                ("P/E implied value per share", "pe_ratio", "implied_share_price"),
                ("EV/Sales enterprise value", "ev_sales", "implied_enterprise_value"),
            ):
                pipeline_value = valuation.get(method, {}).get(key)
                control_value = (fixed or {}).get("valuation", {}).get(method, {}).get(key)
                if pipeline_value is not None or control_value is not None:
                    rows.append({
                        "Metric": label,
                        "A · Deterministic DCF": "—",
                        f"B · {pipeline_label}": format_currency(pipeline_value) if pipeline_value is not None else "—",
                        fixed_label: format_currency(control_value) if control_value is not None else "—",
                    })
            st.dataframe(rows, hide_index=True)
            share_input = result["financials"]["financials"].get("shares_outstanding", {})
            if share_input.get("source_url"):
                st.markdown(
                    f"Verified period-end shares: {share_input['value']:,} as of {share_input['period_end']} "
                    f"([SEC 10-K balance sheet]({share_input['source_url']}))."
                )
                if react_completed and not assumptions.get("is_baseline_fallback"):
                    if plan.get("filing_share_lookup_used"):
                        st.caption("ReAct retrieved the filing share count while planning the valuation.")
                    else:
                        st.caption("ReAct completed its plan without retrieving the filing share count.")
            st.caption(baseline["note"])
            if "error" in baseline:
                st.info(baseline["error"])
            if assumptions.get("is_baseline_fallback"):
                st.info("G2 rejected the ReAct pipeline assumptions. Column B uses the deterministic baseline.")
            elif not dcf:
                st.info(method_errors.get("dcf", "The pipeline plan did not select DCF."))
            if fixed:
                if fixed_assumptions.get("is_baseline_fallback"):
                    st.info("G2 rejected the fixed-tool control assumptions. Column C uses the deterministic baseline.")
                elif not fixed_dcf:
                    st.info(fixed["valuation_method_errors"].get("dcf", "The fixed-tool plan did not select DCF."))
                with st.expander("Fixed-tool control trace"):
                    st.code("\n".join(fixed["trace"]), language=None)

            if result.get("filing_evidence"):
                st.markdown("#### 10-K evidence and valuation impact")
                for label, run in ((f"B · {pipeline_label}", result), (fixed_label, fixed)):
                    if not run:
                        continue
                    sensitivity = run.get("evidence_sensitivity", {})
                    st.markdown(f"**{label}**")
                    if "error" in sensitivity:
                        st.info(sensitivity["error"])
                    elif not sensitivity:
                        st.caption("No filing-based scenario was run.")
                    else:
                        filing = sensitivity["source"]
                        st.markdown(f"> {filing['quote']}")
                        st.markdown(f"[SEC Form 10-K · {filing['section']} · {filing['period_end']}]({filing['url']})")
                        if sensitivity["rationale"]:
                            st.write(f"Model rationale: {sensitivity['rationale']}")
                        reported, scenario = st.columns(2)
                        reported.metric("Reported basic EPS", f"${sensitivity['reported_basic_eps']:.2f}")
                        scenario.metric("Basic EPS excluding the disclosed charge", f"${sensitivity['scenario_basic_eps']:.2f}")
                        st.caption(f"At the same {sensitivity['multiple']:g}× P/E multiple, implied value per share "
                                   f"moves from ${sensitivity['reported_implied_value']:,.2f} to "
                                   f"${sensitivity['scenario_implied_value']:,.2f} in this sensitivity. "
                                   "Reported earnings and DCF inputs are preserved.")

    # ── Tab 4: Report ────────────────────────────────────
    with tab4:
        report = result.get("report", "")
        if report:
            st.markdown(report)

            # G3 status
            if g3v:
                st.divider()
                st.markdown("#### G3 Report Presence")
                for v in g3v:
                    if isinstance(v, dict):
                        st.warning(v.get("description", str(v)))
            else:
                st.divider()
                st.info("G3 confirmed that the report contains text. Numeric verification is planned for the final demo.")
        else:
            st.info("No report generated")

    # ── Tab 5: Pipeline Trace ────────────────────────────
    with tab5:
        if trace:
            st.markdown("#### 🔄 Execution Trace")
            for line in trace:
                if "[G1]" in line or "[G2]" in line or "[G3]" in line:
                    if "✓" in line:
                        st.markdown(f"✅ `{line}`")
                    else:
                        st.markdown(f"⚠️ `{line}`")
                elif "[TOOL" in line:
                    st.markdown(f"🔧 `{line}`")
                elif "[BASELINE]" in line:
                    st.markdown(f"🔴 `{line}`")
                elif "[DONE]" in line:
                    st.markdown(f"✅ `{line}`")
                elif "[DEMO]" in line:
                    st.markdown(f"🟡 `{line}`")
                else:
                    st.markdown(f"▸ `{line}`")
        else:
            st.info("No trace available")

    # ── Tab 6: Raw Data ──────────────────────────────────
    with tab6:
        st.markdown("#### 📋 Full Pipeline Output (JSON)")
        st.json(result, expanded=False)

        # Download button
        export = dict(result)
        if "fixed_tool_comparison" in st.session_state:
            export["fixed_tool_comparison"] = st.session_state["fixed_tool_comparison"]
        json_str = json.dumps(export, indent=2, default=str)
        st.download_button(
            label="⬇️ Download Full Report (JSON)",
            data=json_str,
            file_name=f"{ticker}_valuation_{datetime.now().strftime('%Y%m%d')}.json",
            mime="application/json",
        )

else:
    # Landing page — no results yet
    st.markdown("---")

    st.markdown("### 🏗️ Pipeline Architecture")

    col_det, col_agent, col_gate = st.columns(3)

    with col_det:
        st.markdown("""
        #### 🔧 Deterministic Tools
        *Zero tokens — exact computation*

        | Tool | Purpose |
        |------|---------|
        | EDGAR Client | SEC data fetch |
        | XBRL Normalizer | Field mapping |
        | Anomaly Scanner | Outlier detection |
        | DCF Engine | Cash flow model |
        | Multiples Engine | Comparable valuation |
        | Ratio Calculator | Financial ratios |
        """)

    with col_agent:
        st.markdown("""
        #### 🤖 Agentic Components
        *Bounded LLM usage*

        | Component | Type |
        |-----------|------|
        | Filing Analyst | ReAct (≤8 calls) |
        | Assumption Gen. | Single LLM call |
        | Report Writer | Single LLM call |

        *"Only use LLM where judgment is needed"*
        """)

    with col_gate:
        st.markdown("""
        #### 🛡️ Verification Gates
        *LLM checker must NOT be LLM*

        | Gate | Checks |
        |------|--------|
        | G1 | Schema + A=L+E |
        | G2 | Assumption bounds ⟲ |
        | G3 | Report presence |

        *Deterministic guards on LLM output*
        """)

    st.markdown("---")

    # Supported tickers
    st.markdown("### 🌍 Supported Companies")
    st.markdown("Live Mode looks up SEC tickers and uses supported annual US-GAAP facts. Demo Mode lists locally cached companies.")

    peer_cols = st.columns(5)
    sectors = {
        "Big Tech": ["AAPL", "MSFT", "GOOGL", "META", "AMZN"],
        "Semiconductors": ["NVDA", "AMD", "INTC"],
        "Automotive": ["TSLA", "F", "GM"],
        "Finance": ["JPM", "GS", "BAC"],
        "Other": ["JNJ", "PFE", "XOM", "WMT", "DIS", "NFLX", "CRM"],
    }

    for i, (sector, tickers_list) in enumerate(sectors.items()):
        with peer_cols[i]:
            st.markdown(f"**{sector}**")
            st.markdown(", ".join(f"`{t}`" for t in tickers_list))
