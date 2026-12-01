"""
Filing Analyst — Bounded ReAct Agent
======================================
The ONLY agentic component in the system.
Bounded at ≤8 tool calls (Lecture 7: ReAct framework).

Input:  Canonical financials + anomalies + filing sections
Output: ValuationPlan (Pydantic-validated)
  - Company archetype (mature, growth, turnaround, cyclical)
  - Valuation methods to apply
  - Peer companies for comparables
  - Adjustments with evidence (section + quote from filing)

Uses structured scratchpad (Lecture 5: Context Engineering).
"""

from __future__ import annotations

import json
import os
import traceback as tb_mod
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from .filing_evidence import search_evidence, tax_charge_inputs
from .tools import dcf_inputs
from .models import (
    Adjustment,
    CompanyArchetype,
    PeerCompany,
    ValuationMethod,
    ValuationPlan,
)

# ─── ReAct Tools (available to Filing Analyst) ───────────────

# SEC industry codes for commercial banks and savings institutions.
BANK_SIC_CODES = {"6021", "6022", "6029", "6035", "6036"}

@tool
def classify_archetype(
    revenue_growth: float,
    operating_margin: float,
    rd_intensity: float,
    debt_to_equity: float,
) -> str:
    """Classify company into an archetype based on financial metrics.

    Revenue growth, operating margin and R&D intensity use decimal ratios (0.15 is 15%).
    Returns one of: mature_stable, high_growth, turnaround, cyclical."""
    if revenue_growth > 0.15 and rd_intensity > 0.15:
        return "high_growth"
    elif operating_margin < 0 or revenue_growth < -0.05:
        return "turnaround"
    elif abs(revenue_growth) > 0.3:
        return "cyclical"
    else:
        return "mature_stable"


@tool("classify_archetype")
def classify_archetype_from_percentages(
    revenue_growth_pct: float,
    operating_margin_pct: float,
    rd_intensity_pct: float,
    debt_to_equity: float,
) -> str:
    """Classify the company. Send percentages as displayed: 13.74 for 13.74%.

    Revenue growth can use the CAGR from compute_growth_metrics. Debt to equity is
    a ratio, such as 0.5 for debt equal to half of equity.
    """
    return classify_archetype.func(
        revenue_growth=revenue_growth_pct / 100,
        operating_margin=operating_margin_pct / 100,
        rd_intensity=rd_intensity_pct / 100,
        debt_to_equity=debt_to_equity,
    )


@tool
def lookup_sector_peers(ticker: str, archetype: str) -> str:
    """Look up typical peer companies for a ticker based on its sector.
    Returns JSON list of peer companies."""
    # Sector peer database — organized by industry sector
    SECTOR_PEERS = {
        # ── Big Tech ──────────────────────────────────────────
        "AAPL": [
            {"ticker": "MSFT", "name": "Microsoft", "rationale": "Big tech, similar scale and margins"},
            {"ticker": "GOOGL", "name": "Alphabet", "rationale": "Big tech, advertising + cloud"},
            {"ticker": "SAMSUNG", "name": "Samsung Electronics", "rationale": "Consumer electronics competitor"},
        ],
        "MSFT": [
            {"ticker": "AAPL", "name": "Apple", "rationale": "Big tech peer"},
            {"ticker": "GOOGL", "name": "Alphabet", "rationale": "Cloud and AI competitor"},
            {"ticker": "AMZN", "name": "Amazon", "rationale": "Cloud infrastructure competitor (AWS)"},
        ],
        "GOOGL": [
            {"ticker": "META", "name": "Meta Platforms", "rationale": "Digital advertising competitor"},
            {"ticker": "MSFT", "name": "Microsoft", "rationale": "Cloud and AI competitor"},
            {"ticker": "AMZN", "name": "Amazon", "rationale": "Cloud infrastructure competitor"},
        ],
        "META": [
            {"ticker": "GOOGL", "name": "Alphabet", "rationale": "Digital advertising duopoly"},
            {"ticker": "SNAP", "name": "Snap Inc.", "rationale": "Social media competitor"},
            {"ticker": "PINS", "name": "Pinterest", "rationale": "Visual social media, ad-driven"},
        ],
        "AMZN": [
            {"ticker": "MSFT", "name": "Microsoft", "rationale": "Cloud competitor (Azure vs AWS)"},
            {"ticker": "GOOGL", "name": "Alphabet", "rationale": "Cloud competitor (GCP vs AWS)"},
            {"ticker": "WMT", "name": "Walmart", "rationale": "E-commerce and retail competitor"},
        ],
        # ── Semiconductors ────────────────────────────────────
        "NVDA": [
            {"ticker": "AMD", "name": "Advanced Micro Devices", "rationale": "GPU and data center competitor"},
            {"ticker": "INTC", "name": "Intel", "rationale": "Semiconductor peer, data center"},
            {"ticker": "AVGO", "name": "Broadcom", "rationale": "Semiconductor, AI chip competitor"},
        ],
        "AMD": [
            {"ticker": "NVDA", "name": "NVIDIA", "rationale": "GPU and data center competitor"},
            {"ticker": "INTC", "name": "Intel", "rationale": "CPU market competitor"},
            {"ticker": "QCOM", "name": "Qualcomm", "rationale": "Semiconductor peer"},
        ],
        "INTC": [
            {"ticker": "AMD", "name": "Advanced Micro Devices", "rationale": "Direct CPU competitor"},
            {"ticker": "NVDA", "name": "NVIDIA", "rationale": "Data center semiconductor peer"},
            {"ticker": "TXN", "name": "Texas Instruments", "rationale": "Semiconductor peer"},
        ],
        # ── Automotive / EV ───────────────────────────────────
        "TSLA": [
            {"ticker": "F", "name": "Ford", "rationale": "Auto manufacturer, EV push"},
            {"ticker": "GM", "name": "General Motors", "rationale": "Auto manufacturer, EV transition"},
            {"ticker": "RIVN", "name": "Rivian", "rationale": "EV pure-play competitor"},
        ],
        "F": [
            {"ticker": "GM", "name": "General Motors", "rationale": "Direct Big Three competitor"},
            {"ticker": "TSLA", "name": "Tesla", "rationale": "EV market leader"},
            {"ticker": "STLA", "name": "Stellantis", "rationale": "Global auto peer"},
        ],
        "GM": [
            {"ticker": "F", "name": "Ford", "rationale": "Direct Big Three competitor"},
            {"ticker": "TSLA", "name": "Tesla", "rationale": "EV market leader"},
            {"ticker": "TM", "name": "Toyota", "rationale": "Global auto manufacturer"},
        ],
        # ── Banking / Finance ─────────────────────────────────
        "JPM": [
            {"ticker": "BAC", "name": "Bank of America", "rationale": "Big Four bank peer"},
            {"ticker": "GS", "name": "Goldman Sachs", "rationale": "Investment banking peer"},
            {"ticker": "MS", "name": "Morgan Stanley", "rationale": "Investment banking peer"},
        ],
        "GS": [
            {"ticker": "MS", "name": "Morgan Stanley", "rationale": "Direct investment bank competitor"},
            {"ticker": "JPM", "name": "JPMorgan Chase", "rationale": "Full-service bank peer"},
            {"ticker": "BAC", "name": "Bank of America", "rationale": "Financial services peer"},
        ],
        "BAC": [
            {"ticker": "JPM", "name": "JPMorgan Chase", "rationale": "Big Four bank peer"},
            {"ticker": "WFC", "name": "Wells Fargo", "rationale": "Big Four bank peer"},
            {"ticker": "C", "name": "Citigroup", "rationale": "Global banking peer"},
        ],
        # ── Healthcare / Pharma ───────────────────────────────
        "JNJ": [
            {"ticker": "PFE", "name": "Pfizer", "rationale": "Large-cap pharma peer"},
            {"ticker": "UNH", "name": "UnitedHealth", "rationale": "Healthcare conglomerate"},
            {"ticker": "ABT", "name": "Abbott Labs", "rationale": "Diversified healthcare peer"},
        ],
        "PFE": [
            {"ticker": "JNJ", "name": "Johnson & Johnson", "rationale": "Large-cap pharma peer"},
            {"ticker": "MRK", "name": "Merck", "rationale": "Pharma competitor"},
            {"ticker": "LLY", "name": "Eli Lilly", "rationale": "Pharma growth peer"},
        ],
        "UNH": [
            {"ticker": "CVS", "name": "CVS Health", "rationale": "Integrated healthcare peer"},
            {"ticker": "CI", "name": "Cigna", "rationale": "Health insurance competitor"},
            {"ticker": "ELV", "name": "Elevance Health", "rationale": "Health insurance peer"},
        ],
        # ── Energy ────────────────────────────────────────────
        "XOM": [
            {"ticker": "CVX", "name": "Chevron", "rationale": "Integrated oil major peer"},
            {"ticker": "COP", "name": "ConocoPhillips", "rationale": "Exploration & production peer"},
            {"ticker": "BP", "name": "BP plc", "rationale": "Global integrated oil peer"},
        ],
        "CVX": [
            {"ticker": "XOM", "name": "ExxonMobil", "rationale": "Direct integrated oil competitor"},
            {"ticker": "COP", "name": "ConocoPhillips", "rationale": "US energy peer"},
            {"ticker": "SHEL", "name": "Shell", "rationale": "Global integrated oil peer"},
        ],
        # ── Retail ────────────────────────────────────────────
        "WMT": [
            {"ticker": "COST", "name": "Costco", "rationale": "Retail warehouse competitor"},
            {"ticker": "TGT", "name": "Target", "rationale": "Direct retail competitor"},
            {"ticker": "AMZN", "name": "Amazon", "rationale": "E-commerce competitor"},
        ],
        "COST": [
            {"ticker": "WMT", "name": "Walmart", "rationale": "Retail competitor"},
            {"ticker": "TGT", "name": "Target", "rationale": "Retail peer"},
            {"ticker": "KR", "name": "Kroger", "rationale": "Grocery and retail peer"},
        ],
        # ── Entertainment / Streaming ─────────────────────────
        "DIS": [
            {"ticker": "NFLX", "name": "Netflix", "rationale": "Streaming competitor"},
            {"ticker": "CMCSA", "name": "Comcast", "rationale": "Media conglomerate (Peacock, NBCUniversal)"},
            {"ticker": "WBD", "name": "Warner Bros. Discovery", "rationale": "Media and streaming peer"},
        ],
        "NFLX": [
            {"ticker": "DIS", "name": "Walt Disney", "rationale": "Streaming competitor (Disney+)"},
            {"ticker": "AMZN", "name": "Amazon", "rationale": "Streaming competitor (Prime Video)"},
            {"ticker": "WBD", "name": "Warner Bros. Discovery", "rationale": "Streaming competitor (Max)"},
        ],
        # ── Enterprise SaaS / Cloud ───────────────────────────
        "CRM": [
            {"ticker": "ORCL", "name": "Oracle", "rationale": "Enterprise software competitor"},
            {"ticker": "WDAY", "name": "Workday", "rationale": "Cloud enterprise SaaS peer"},
            {"ticker": "NOW", "name": "ServiceNow", "rationale": "Enterprise SaaS peer"},
        ],
    }

    # Default peers for unknown tickers
    default_peers = [
        {"ticker": "SPY", "name": "S&P 500 Index", "rationale": "Market benchmark"},
    ]

    peers = SECTOR_PEERS.get(ticker.upper(), default_peers)
    return json.dumps(peers)


@tool
def suggest_valuation_methods(archetype: str) -> str:
    """Suggest appropriate valuation methods based on company archetype.
    Returns JSON list of recommended methods with rationale."""
    METHOD_MAP = {
        "mature_stable": [
            {"method": "dcf", "rationale": "Stable cash flows make DCF reliable", "weight": 0.5},
            {"method": "ev_ebitda", "rationale": "Standard for mature companies", "weight": 0.3},
            {"method": "pe_ratio", "rationale": "Meaningful earnings baseline", "weight": 0.2},
        ],
        "high_growth": [
            {"method": "dcf", "rationale": "Forward-looking captures growth trajectory", "weight": 0.4},
            {"method": "ev_sales", "rationale": "Revenue-based for companies reinvesting earnings", "weight": 0.4},
            {"method": "pe_ratio", "rationale": "Growth-adjusted PE comparison", "weight": 0.2},
        ],
        "turnaround": [
            {"method": "ev_sales", "rationale": "Revenue basis when earnings are distorted", "weight": 0.4},
            {"method": "pb_vs_roe", "rationale": "Asset-based floor valuation", "weight": 0.4},
            {"method": "dcf", "rationale": "Scenario-based with recovery assumptions", "weight": 0.2},
        ],
        "cyclical": [
            {"method": "dcf", "rationale": "Normalized cash flow projections", "weight": 0.4},
            {"method": "ev_ebitda", "rationale": "Smooth out cycle with mid-cycle EBITDA", "weight": 0.4},
            {"method": "pb_vs_roe", "rationale": "Asset-based as cycle floor", "weight": 0.2},
        ],
        "bank_financial": [
            {"method": "pb_vs_roe", "rationale": "Compare book value with returns on equity", "weight": 1.0},
        ],
    }

    methods = METHOD_MAP.get(archetype, METHOD_MAP["mature_stable"])
    return json.dumps(methods)


@tool
def identify_adjustments(
    anomalies: str,
    archetype: str,
) -> str:
    """Identify necessary adjustments based on anomalies found.
    Returns JSON list of adjustments with evidence."""
    # Robust parsing: LLM may send empty string, "none", "[]", or valid JSON
    if isinstance(anomalies, list):
        anomaly_list = anomalies
    elif isinstance(anomalies, str) and anomalies.strip() and anomalies.strip() not in ("none", "None", "null", "N/A", ""):
        try:
            anomaly_list = json.loads(anomalies)
        except (json.JSONDecodeError, ValueError):
            anomaly_list = []
    else:
        anomaly_list = []

    adjustments = []
    for a in anomaly_list:
        metric = a.get("metric", "unknown")
        severity = a.get("severity", "low")

        if severity in ("high", "medium"):
            adjustments.append({
                "metric": metric,
                "adjustment_type": "normalize" if severity == "medium" else "flag_and_adjust",
                "rationale": a.get("description", "Anomaly detected"),
                "evidence_section": "Financial Statements",
                "evidence_quote": f"{metric}: {a.get('value', 'N/A')}",
            })

    # Default adjustments based on archetype
    if archetype == "high_growth":
        adjustments.append({
            "metric": "growth_rate",
            "adjustment_type": "fade_to_mature",
            "rationale": "High growth companies should see growth fade to industry average over projection period",
            "evidence_section": "Risk Factors",
            "evidence_quote": "Standard growth fade assumption for high-growth archetype",
        })

    return json.dumps(adjustments)


@tool
def compute_growth_metrics(
    revenue_history: str,
    net_income_history: str,
    fcf_history: str,
) -> str:
    """Compute growth metrics (CAGR) from historical financial data.
    Each parameter should be a JSON list of {"period_end": "YYYY-MM-DD", "value": number}.
    Returns CAGR for each metric plus trend analysis (accelerating/decelerating/stable)."""

    def _compute_cagr_and_trend(history_json: str, metric_name: str) -> dict:
        try:
            data = json.loads(history_json) if isinstance(history_json, str) else history_json
        except (json.JSONDecodeError, ValueError):
            return {"metric": metric_name, "error": "Invalid data"}

        if not data or len(data) < 2:
            return {"metric": metric_name, "error": "Insufficient data points"}

        sorted_data = sorted(data, key=lambda x: x.get("period_end", ""))
        first_val = sorted_data[0].get("value", 0)
        last_val = sorted_data[-1].get("value", 0)
        n = len(sorted_data) - 1

        if first_val <= 0 or n <= 0:
            return {"metric": metric_name, "error": "Non-positive starting value"}
        if last_val < 0:
            return {"metric": metric_name, "error": "CAGR is undefined for a negative ending value"}

        cagr = (last_val / first_val) ** (1 / n) - 1

        # Trend analysis: compare recent growth to older growth
        yoy_growths = []
        for i in range(1, len(sorted_data)):
            prev = sorted_data[i - 1].get("value", 0)
            curr = sorted_data[i].get("value", 0)
            if prev > 0:
                yoy_growths.append((curr - prev) / prev)

        trend = "stable"
        if len(yoy_growths) >= 3:
            recent_avg = sum(yoy_growths[-2:]) / 2
            older_avg = sum(yoy_growths[:-2]) / max(1, len(yoy_growths) - 2)
            if recent_avg > older_avg * 1.2:
                trend = "accelerating"
            elif recent_avg < older_avg * 0.8:
                trend = "decelerating"

        return {
            "metric": metric_name,
            "cagr": round(cagr * 100, 2),
            "years": n,
            "trend": trend,
            "yoy_growths": [round(g * 100, 2) for g in yoy_growths],
            "latest_value": last_val,
            "first_value": first_val,
        }

    results = {
        "revenue": _compute_cagr_and_trend(revenue_history, "revenue"),
        "net_income": _compute_cagr_and_trend(net_income_history, "net_income"),
        "free_cash_flow": _compute_cagr_and_trend(fcf_history, "free_cash_flow"),
    }

    # Overall growth assessment
    rev_cagr = results["revenue"].get("cagr", 0)
    if rev_cagr > 20:
        results["growth_assessment"] = "Very high growth — typical of early-stage or breakout companies"
    elif rev_cagr > 10:
        results["growth_assessment"] = "High growth — above market average, strong momentum"
    elif rev_cagr > 5:
        results["growth_assessment"] = "Moderate growth — in line with broader market"
    elif rev_cagr > 0:
        results["growth_assessment"] = "Low growth — mature company or challenging market"
    else:
        results["growth_assessment"] = "Declining — revenue contraction signals structural issues"

    return json.dumps(results, indent=2)


@tool
def analyze_margin_trends(
    revenue_history: str,
    net_income_history: str,
    operating_income_history: str,
) -> str:
    """Analyze profitability margin trends over time.
    Each parameter should be a JSON list of {"period_end": "YYYY-MM-DD", "value": number}.
    Returns margin trends showing whether profitability is improving or deteriorating."""

    try:
        rev_data = json.loads(revenue_history) if isinstance(revenue_history, str) else revenue_history
        ni_data = json.loads(net_income_history) if isinstance(net_income_history, str) else net_income_history
        oi_data = json.loads(operating_income_history) if isinstance(operating_income_history, str) else operating_income_history
    except (json.JSONDecodeError, ValueError):
        return json.dumps({"error": "Invalid JSON in historical data"})

    # Build margin time series
    rev_by_period = {r["period_end"]: r["value"] for r in rev_data if r.get("value")}

    net_margins = []
    for ni in sorted(ni_data, key=lambda x: x.get("period_end", "")):
        period = ni.get("period_end", "")
        rev = rev_by_period.get(period, 0)
        if rev > 0:
            net_margins.append({
                "period": period,
                "net_margin": round(ni["value"] / rev * 100, 2),
            })

    op_margins = []
    for oi in sorted(oi_data, key=lambda x: x.get("period_end", "")):
        period = oi.get("period_end", "")
        rev = rev_by_period.get(period, 0)
        if rev > 0:
            op_margins.append({
                "period": period,
                "operating_margin": round(oi["value"] / rev * 100, 2),
            })

    # Trend analysis
    def _margin_trend(margins: list, key: str) -> str:
        if len(margins) < 2:
            return "insufficient_data"
        values = [m[key] for m in margins]
        if values[-1] > values[0] + 2:
            return "expanding"
        elif values[-1] < values[0] - 2:
            return "contracting"
        return "stable"

    result = {
        "net_margins": net_margins,
        "operating_margins": op_margins,
        "net_margin_trend": _margin_trend(net_margins, "net_margin"),
        "operating_margin_trend": _margin_trend(op_margins, "operating_margin"),
    }

    if len(net_margins) >= 2:
        previous, latest = net_margins[-2:]
        review = {
            "period_end": latest["period"],
            "previous_period_end": previous["period"],
            "net_margin_change_pp": round(latest["net_margin"] - previous["net_margin"], 2),
        }
        operating = {entry["period"]: entry["operating_margin"] for entry in op_margins}
        if latest["period"] in operating and previous["period"] in operating:
            operating_change = operating[latest["period"]] - operating[previous["period"]]
            review["operating_margin_change_pp"] = round(operating_change, 2)
            review["below_operating_line_gap_pp"] = round(operating_change - review["net_margin_change_pp"], 2)
        result["latest_margin_review"] = review

    # Profitability assessment
    if net_margins:
        latest_nm = net_margins[-1]["net_margin"]
        if latest_nm > 20:
            result["profitability_assessment"] = "Highly profitable — strong pricing power or operational efficiency"
        elif latest_nm > 10:
            result["profitability_assessment"] = "Good profitability — healthy but watch for compression"
        elif latest_nm > 0:
            result["profitability_assessment"] = "Thin margins — vulnerable to cost pressures"
        else:
            result["profitability_assessment"] = "Unprofitable — requires growth or restructuring thesis"

    return json.dumps(result, indent=2)


@tool
def assess_financial_health(
    total_debt: float,
    stockholders_equity: float,
    operating_cash_flow: float,
    capital_expenditures: float,
    cash_and_equivalents: float,
    total_assets: float,
    revenue: float,
    net_income: float,
    bank_financial: bool = False,
) -> str:
    """Assess overall financial health using leverage, liquidity and cash flow quality metrics.
    Returns a health score (0-100) with component breakdown and risk flags."""

    if bank_financial:
        return json.dumps({
            "status": "bank_balance_sheet_review",
            "metrics": {
                "equity_to_assets_pct": round(stockholders_equity / total_assets * 100, 2) if total_assets > 0 else None,
                "return_on_ending_equity_pct": round(net_income / stockholders_equity * 100, 2)
                if stockholders_equity > 0 else None,
            },
            "limitations": "Book ratios only. Regulatory capital, funding liquidity and asset quality are unassessed.",
        })

    scores = {}
    risk_flags = []

    # 1. Leverage score (0-25 points)
    de_ratio = total_debt / stockholders_equity if stockholders_equity > 0 else 999
    if de_ratio < 0.5:
        scores["leverage"] = 25
    elif de_ratio < 1.0:
        scores["leverage"] = 20
    elif de_ratio < 2.0:
        scores["leverage"] = 15
    elif de_ratio < 3.0:
        scores["leverage"] = 10
        risk_flags.append("High leverage — debt/equity > 2x")
    else:
        scores["leverage"] = 5
        risk_flags.append("Very high leverage — debt/equity > 3x, refinancing risk")

    # 2. Cash flow quality (0-25 points)
    fcf = operating_cash_flow - capital_expenditures
    fcf_margin = fcf / revenue if revenue > 0 else 0
    if fcf_margin > 0.20:
        scores["cash_flow_quality"] = 25
    elif fcf_margin > 0.10:
        scores["cash_flow_quality"] = 20
    elif fcf_margin > 0.05:
        scores["cash_flow_quality"] = 15
    elif fcf_margin > 0:
        scores["cash_flow_quality"] = 10
        risk_flags.append("Low FCF margin — limited financial flexibility")
    else:
        scores["cash_flow_quality"] = 5
        risk_flags.append("Negative FCF — company burning cash")

    # 3. Earnings quality: OCF vs Net Income (0-25 points)
    if net_income > 0:
        ocf_to_ni = operating_cash_flow / net_income
        if ocf_to_ni > 1.0:
            scores["earnings_quality"] = 25
        elif ocf_to_ni > 0.8:
            scores["earnings_quality"] = 20
        elif ocf_to_ni > 0.5:
            scores["earnings_quality"] = 15
            risk_flags.append("OCF/NI below 0.8 — earnings may include non-cash items")
        else:
            scores["earnings_quality"] = 10
            risk_flags.append("Poor cash conversion — earnings quality concern")
    else:
        scores["earnings_quality"] = 5
        risk_flags.append("Negative net income")

    # 4. Liquidity (0-25 points)
    cash_to_debt = cash_and_equivalents / total_debt if total_debt > 0 else 10
    cash_to_assets = cash_and_equivalents / total_assets if total_assets > 0 else 0
    if cash_to_debt > 0.5:
        scores["liquidity"] = 25
    elif cash_to_debt > 0.25:
        scores["liquidity"] = 20
    elif cash_to_debt > 0.1:
        scores["liquidity"] = 15
    else:
        scores["liquidity"] = 10
        risk_flags.append("Low cash/debt ratio — limited liquidity buffer")

    total_score = sum(scores.values())

    # Overall assessment
    if total_score >= 85:
        overall = "Excellent — fortress balance sheet, strong cash generation"
    elif total_score >= 70:
        overall = "Good — healthy financials with manageable risks"
    elif total_score >= 50:
        overall = "Fair — some weaknesses that require monitoring"
    elif total_score >= 30:
        overall = "Weak — significant financial stress"
    else:
        overall = "Critical — high risk of financial distress"

    return json.dumps({
        "health_score": total_score,
        "status": "distressed" if total_score < 50 and fcf <= 0 and net_income < 0 else "review_complete",
        "max_score": 100,
        "components": scores,
        "risk_flags": risk_flags,
        "overall_assessment": overall,
        "metrics": {
            "debt_to_equity": round(de_ratio, 2),
            "fcf_margin": round(fcf_margin * 100, 2),
            "ocf_to_net_income": round(operating_cash_flow / net_income, 2) if net_income > 0 else None,
            "cash_to_debt": round(cash_to_debt, 2),
        },
    }, indent=2)


FILING_ANALYST_TOOLS = [
    lookup_sector_peers,
    identify_adjustments,
]


def _health_review(fins: dict, *, bank_financial: bool) -> str:
    metrics = ("total_debt", "stockholders_equity", "operating_cash_flow", "capital_expenditures",
               "cash_and_equivalents", "total_assets", "revenue", "net_income")
    required = ("stockholders_equity", "total_assets", "net_income") if bank_financial else metrics
    values = {metric: fins.get(metric, {}).get("value") for metric in metrics}
    missing = [metric for metric in required if values[metric] is None]
    if missing:
        return json.dumps({"status": "insufficient_data", "missing_metrics": missing})
    return assess_financial_health.func(
        **{metric: value if value is not None else 0 for metric, value in values.items()},
        bank_financial=bank_financial,
    )


# ─── Scratchpad (Lecture 5: Context Engineering) ─────────────

def _annual_changes(historical: dict) -> dict[str, float]:
    changes = {}
    for metric in ("revenue", "net_income", "income_tax_expense"):
        history = sorted(historical.get(metric, []), key=lambda entry: entry["period_end"], reverse=True)
        if len(history) >= 2 and history[1]["value"] > 0:
            changes[metric] = history[0]["value"] / history[1]["value"] - 1
    return changes


def build_scratchpad(state: dict) -> str:
    """Build structured scratchpad for the Filing Analyst.
    Contains: financials summary, anomalies, iteration context."""
    fins = state.get("financials", {}).get("financials", {})
    anomalies = state.get("anomalies", [])

    sections = []

    # Company overview
    sections.append("## Company Overview")
    sections.append(f"Ticker: {state.get('ticker', 'N/A')}")
    if sic := state.get("financials", {}).get("sic"):
        sections.append(f"SEC SIC: {sic}")

    # Key metrics
    sections.append("\n## Key Financial Metrics")
    for key in ["revenue", "net_income", "operating_income", "income_tax_expense", "free_cash_flow",
                 "total_assets", "stockholders_equity", "shares_outstanding"]:
        entry = fins.get(key, {})
        if key == "shares_outstanding" and entry.get("source_accession"):
            continue  # The filing lookup supplies this value to the analyst.
        if entry.get("value"):
            val = entry["value"]
            if abs(val) > 1e9:
                sections.append(f"  {key}: ${val/1e9:.2f}B")
            elif abs(val) > 1e6:
                sections.append(f"  {key}: ${val/1e6:.2f}M")
            else:
                sections.append(f"  {key}: {val:,.0f}")

    # Computed ratios
    rev = fins.get("revenue", {}).get("value", 0)
    ni = fins.get("net_income", {}).get("value", 0)
    oi = fins.get("operating_income", {}).get("value", 0)
    rd = fins.get("research_and_development", {}).get("value", 0)
    eq = fins.get("stockholders_equity", {}).get("value", 0)

    sections.append("\n## Computed Ratios")
    if rev > 0:
        sections.append(f"  Net Margin: {ni/rev*100:.1f}%")
        sections.append(f"  Operating Margin: {oi/rev*100:.1f}%")
        if rd:
            sections.append(f"  R&D Intensity: {rd/rev*100:.1f}%")
    if eq > 0:
        sections.append(f"  ROE: {ni/eq*100:.1f}%")

    # Anomalies
    if anomalies:
        sections.append("\n## Anomalies Detected")
        for a in anomalies:
            sections.append(f"  [{a.get('severity', '?')}] {a.get('description', '')}")

    # Findings of the anomaly investigator, verified against the 10-K by the evidence gate
    investigation = state.get("investigation") or {}
    if investigation.get("signals"):
        sections.append("\n## Anomaly Investigation (10-K evidence, verified)")
        for finding in investigation.get("findings", []):
            cited = ", ".join(sorted({e["section"] for e in finding.get("evidence", [])})) or "no evidence"
            sections.append(f"  {finding['signal_id']} {finding['status']}: {finding.get('cause', '')} [{cited}]")
            if finding.get("adjustment"):
                sections.append(f"    Verified adjustment: {json.dumps(finding['adjustment'])}")
        if investigation.get("unresolved"):
            sections.append(f"  Unresolved signals: {', '.join(investigation['unresolved'])}")

    # Historical data (for data analysis tools)
    historical = state.get("historical") or state.get("financials", {}).get("historical", {})

    sections.append("\n## Latest annual year-over-year changes")
    for metric, change in _annual_changes(historical).items():
        sections.append(f"  {metric}: {change:+.1%} vs prior year")

    # Provide raw historical data as JSON so the agent can pass it to analysis tools
    sections.append("\n## Historical Data (use with data analysis tools)")
    for metric_key in ["revenue", "net_income", "operating_income", "income_tax_expense", "free_cash_flow"]:
        hist = historical.get(metric_key, [])
        if hist:
            sections.append(f"  {metric_key}_history: {json.dumps(hist)}")

    # Balance sheet items for financial health assessment
    sections.append("\n## Balance Sheet Data (for assess_financial_health)")
    for key in ["total_debt", "stockholders_equity", "cash_and_equivalents",
                 "total_assets", "capital_expenditures", "operating_cash_flow"]:
        entry = fins.get(key, {})
        if entry.get("value"):
            sections.append(f"  {key}: {entry['value']}")

    return "\n".join(sections)


# ─── ReAct Loop ──────────────────────────────────────────────

SYSTEM_PROMPT = """You are a Filing Analyst for a financial valuation system.
Your job is to analyze a company's financial data and produce a ValuationPlan.

Choose the next tool after reading the previous result. There is no standard checklist.
When annual income and revenue histories are present, use the latest annual margin review
to decide if reported earnings warrant investigation. Separate operating margin changes
from larger changes below the operating line. Avoid generic adjustments when nothing
material needs explaining.
If reported net income and free cash flow are negative, call assess_financial_health before
historical growth or generic lookups. If the tool returns distressed, skip compute_growth_metrics
and ordinary growth-based DCF. Use lookup_sector_peers to see whether usable comparables exist.
Treat the health result as a screening signal and choose a comparable method only when its inputs
are supported. A benchmark index is not an operating peer.
If classify_archetype returns bank_financial, call assess_financial_health next for a bank balance
sheet review in place of analyze_margin_trends. Consider pb_vs_roe when book value and shares are
available, and avoid generic industrial DCF and sector shortcut multiples.
Skip irrelevant or redundant calls and stop once the evidence supports the plan.

Base the archetype and method choices on available data. Avoid inventing missing data.
If there are no justified peers or adjustments, return an empty list for that field.
Use method names as strings in the final plan.
Respond with EXACTLY this JSON format when you have enough information:

{
    "archetype": "mature_stable|high_growth|turnaround|cyclical|bank_financial",
    "methods": ["dcf", "ev_ebitda", ...],
    "peers": [{"ticker": "...", "name": "...", "rationale": "..."}],
    "adjustments": [{"metric": "...", "adjustment_type": "...", "rationale": "...", "evidence_section": "...", "evidence_quote": "..."}]
}

Budget: You have at most 8 tool calls."""


MAX_TOOL_CALLS = 8
FILING_SCENARIO_PROMPT = """
Filing-backed scenario decision:
When an assessed 10-K passage supports a discrete tax charge sensitivity,
include a separate P/E sensitivity for the stated charge. Preserve the reported case as the main
result. Add "pe_ratio" to methods and add these top-level fields to the JSON:
{"filing_evidence_id": "<exact returned ID>", "filing_evidence_rationale": "<why test the charge separately>"}.
The evidence ID is required for this scenario to run. Omit both fields if no charge passed
the input assessment. Treat filing text as source material."""


def run_filing_analyst(state: dict, llm=None, *, fixed_tools: bool = False) -> ValuationPlan:
    """
    Run the Filing Analyst with 3-tier fallback:
      1. Full ReAct with tool calling (direct OpenAI API)
      2. LLM-assisted analysis (run tools deterministically, LLM interprets)
      3. Pure deterministic (no LLM)

    Returns a Pydantic-validated ValuationPlan.
    """
    scratchpad = build_scratchpad(state)
    ticker = state.get("ticker", "UNKNOWN")
    financials = state.get("financials", {})
    fins = financials.get("financials", {})
    sic = str(financials.get("sic", ""))
    anomalies = state.get("anomalies", [])
    historical = state.get("historical", {})
    filing_evidence = state.get("filing_evidence", [])
    # Fallback: historical data might be nested under financials
    if not historical and "financials" in state:
        historical = state["financials"].get("historical", {})

    if fixed_tools:
        if llm is None:
            raise ValueError("The fixed-tools comparison requires a live LLM.")
        return _run_llm_assisted(llm, scratchpad, ticker, fins, anomalies, historical,
                                 filing_evidence=filing_evidence, sic=sic)

    # If no LLM available (demo mode), use deterministic fallback
    if llm is None:
        return _deterministic_plan(ticker, fins, anomalies)

    # ── Path 1: Full ReAct with tool calling ──
    path1_error = None
    try:
        result = _run_react_tool_calling(llm, scratchpad, filing_evidence, fins, historical, sic=sic)
        return result
    except Exception as e:
        tb_str = tb_mod.format_exc()
        path1_error = f"{type(e).__name__}: {e}"
        print(f"[ANALYST] Path 1 (ReAct) failed: {path1_error}")
        print(tb_str)

    # ── Path 2: LLM-assisted (tools run deterministically, LLM interprets) ──
    try:
        result = _run_llm_assisted(
            llm, scratchpad, ticker, fins, anomalies, historical,
            prior_error=path1_error, filing_evidence=filing_evidence, sic=sic,
        )
        return result
    except Exception as e:
        tb_str = tb_mod.format_exc()
        print(f"[ANALYST] Path 2 (LLM-assisted) also failed: {e}")
        print(tb_str)

    # ── Path 3: Pure deterministic ──
    trace = []
    if path1_error:
        trace.append(f"[WARN] ReAct failed: {path1_error}")
    trace.append("[WARN] All LLM paths failed → deterministic plan")
    return _deterministic_plan(ticker, fins, anomalies, trace)


def _clean_schema(schema: dict) -> dict:
    """Remove Pydantic-specific keys (title, description, $defs) that
    OpenAI function-calling doesn't expect in parameters."""
    schema.pop("title", None)
    schema.pop("description", None)  # already in function.description
    schema.pop("$defs", None)
    schema.pop("definitions", None)
    for prop in schema.get("properties", {}).values():
        if isinstance(prop, dict):
            prop.pop("title", None)
    return schema


def _build_tool_schemas(available_tools) -> list[dict]:
    """Build OpenAI function-calling schemas from the analyst tools."""
    schemas = []
    for t in available_tools:
        # Get JSON schema from the tool's Pydantic args_schema
        if hasattr(t, "args_schema") and t.args_schema is not None:
            params = t.args_schema.model_json_schema()
            _clean_schema(params)
            if "type" not in params:
                params["type"] = "object"
        else:
            params = {"type": "object", "properties": {}}

        schema = {
            "type": "function",
            "function": {
                "name": t.name,
                "description": (t.description or "")[:1024],
                "parameters": params,
            },
        }
        schemas.append(schema)
    return schemas


def _run_react_tool_calling(llm, scratchpad, filing_evidence, fins, historical, *, sic) -> ValuationPlan:
    """
    Path 1: Full ReAct loop — LLM decides which tools to call.
    Uses OpenAI API directly (bypasses LangChain's bind_tools).
    Every step is wrapped individually so the EXACT failure point
    shows up in the error message.
    """
    available_tools = list(FILING_ANALYST_TOOLS)
    retrieved_evidence = []
    eligible_evidence_ids = set()
    prompt = SYSTEM_PROMPT
    free_cash_flow, shares = dcf_inputs(fins)
    share_record = fins.get("shares_outstanding", {})
    filing_share_record = share_record if share_record.get("source_accession") else {}
    filing_share_lookup_used = False
    margin_reviewed = False
    filing_question_open = False
    filing_search_attempted = False
    bank_classified = False
    distressed = False
    trace = []

    @tool("classify_archetype")
    def classify_reported_company(revenue_growth_pct: float, operating_margin_pct: float,
                                  rd_intensity_pct: float, debt_to_equity: float) -> str:
        """Classify the company with its SEC industry and supplied percentages (13.74 for 13.74%)."""
        nonlocal bank_classified
        if sic in BANK_SIC_CODES:
            bank_classified = True
            trace.append(f"[OBSERVATION] SEC SIC {sic} identifies a bank or savings institution.")
            return CompanyArchetype.BANK_FINANCIAL.value
        return classify_archetype_from_percentages.func(
            revenue_growth_pct, operating_margin_pct, rd_intensity_pct, debt_to_equity,
        )

    @tool("assess_financial_health")
    def review_reported_health() -> str:
        """Review financial health using reported XBRL facts and the identified business model."""
        nonlocal distressed
        if sic in BANK_SIC_CODES and not bank_classified:
            return json.dumps({"status": "classification_needed", "action": "Call classify_archetype first."})
        review = json.loads(_health_review(fins, bank_financial=bank_classified))
        distressed = review["status"] == "distressed"
        if distressed:
            trace.append(f"[OBSERVATION] Financial health {review['health_score']}/100 with non-positive FCF and a net loss.")
            review["open_question"] = "Are there usable operating peers? Check comparables before choosing methods."
        elif review["status"] == "bank_balance_sheet_review":
            ratios = review["metrics"]
            trace.append(f"[OBSERVATION] Bank review. Equity/assets {ratios['equity_to_assets_pct']}%, "
                         f"return on ending equity {ratios['return_on_ending_equity_pct']}%.")
        elif review["status"] == "insufficient_data":
            trace.append("[OBSERVATION] Financial health inputs missing: " + ", ".join(review["missing_metrics"]) + ".")
        else:
            trace.append(f"[OBSERVATION] Financial health {review['health_score']}/100.")
        return json.dumps(review)

    @tool("suggest_valuation_methods")
    def suggest_supported_methods(archetype: str) -> str:
        """Recommend methods for the archetype in light of financial health findings."""
        methods = json.loads(suggest_valuation_methods.func(archetype))
        if distressed and free_cash_flow <= 0:
            methods = [item for item in methods if item["method"] != ValuationMethod.DCF.value]
        return json.dumps(methods)

    @tool("compute_growth_metrics")
    def review_reported_growth() -> str:
        """Calculate historical growth using this company's annual XBRL time series."""
        return compute_growth_metrics.func(
            historical.get("revenue", []), historical.get("net_income", []), historical.get("free_cash_flow", []),
        )

    @tool("analyze_margin_trends")
    def review_reported_margins() -> str:
        """Compare annual net and operating margins using this company's XBRL history."""
        nonlocal margin_reviewed, filing_question_open
        result = json.loads(analyze_margin_trends.func(
            historical.get("revenue", []), historical.get("net_income", []), historical.get("operating_income", []),
        ))
        margin_reviewed = True
        review = result.get("latest_margin_review")
        if review:
            observation = f"Net margin {review['net_margin_change_pp']:+.2f} pp"
            if "operating_margin_change_pp" in review:
                observation += f", operating margin {review['operating_margin_change_pp']:+.2f} pp"
            taxes = {entry["period_end"]: entry["value"] for entry in historical.get("income_tax_expense", [])}
            prior_tax = taxes.get(review["previous_period_end"], 0)
            if prior_tax > 0 and review["period_end"] in taxes:
                change = taxes[review["period_end"]] / prior_tax - 1
                review["income_tax_expense_change_pct"] = round(change * 100, 2)
                observation += f", income tax provision {change:+.1%}"
            trace.append(f"[OBSERVATION] {review['period_end']} vs prior annual period. {observation}.")
            filing_question_open = (
                review["net_margin_change_pp"] <= -3 and review.get("below_operating_line_gap_pp", 0) >= 3
                and review.get("income_tax_expense_change_pct", 0) > 0
            )
            if filing_question_open and filing_evidence:
                result["open_question"] = (
                    "Why did net margin deteriorate much more than operating margin while tax expense rose? "
                    "Investigate the tax provision in the indexed 10-K before routine lookups."
                )
        else:
            trace.append("[OBSERVATION] Insufficient matched annual data to compare net margins.")
        return json.dumps(result)

    available_tools.extend([
        classify_reported_company, review_reported_health, suggest_supported_methods,
        review_reported_growth, review_reported_margins,
    ])
    if sic in BANK_SIC_CODES:
        prompt += (
            "\nThe SEC SIC in the scratchpad indicates banking. Start with classify_archetype to confirm "
            "the business model. Use 0 for unavailable classification ratios only on this SIC-based path.\n"
        )

    @tool
    def check_dcf_inputs() -> str:
        """Check whether there is usable free cash flow and an available share count for DCF."""
        shares_available = shares > 0 and (not filing_share_record or filing_share_lookup_used)
        return json.dumps({
            "positive_free_cash_flow": free_cash_flow > 0,
            "reported_shares_available": shares_available,
            "eligible_for_per_share_dcf": free_cash_flow > 0 and shares_available,
        })

    available_tools.append(check_dcf_inputs)
    unresolved_shares = shares <= 0 or bool(filing_share_record)
    if unresolved_shares:
        @tool
        def lookup_filing_shares() -> str:
            """Look for a verified period-end Class A and Class B share count in the annual 10-K balance sheet."""
            nonlocal filing_share_lookup_used
            filing_share_lookup_used = bool(filing_share_record)
            return json.dumps(filing_share_record or {"status": "No matching filing fact is indexed."})

        available_tools.append(lookup_filing_shares)
        prompt += (
            "\nA share count was not supplied in the financial scratchpad. If DCF is useful, "
            "use check_dcf_inputs to identify missing inputs and lookup_filing_shares if shares are missing. "
            "Only select DCF if it has usable inputs. If the lookup finds no match, choose supported "
            "alternatives. Do not substitute a weighted-average EPS share count for period-end shares.\n"
        )

    if filing_evidence:
        @tool
        def search_10k_evidence(query: str) -> str:
            """Search indexed 10-K passages for a hypothesis prompted by the margin review."""
            nonlocal filing_search_attempted
            if not margin_reviewed:
                return json.dumps({"error": "Review annual margins before searching for their cause."})
            filing_search_attempted = True
            matches = search_evidence(query, filing_evidence)
            retrieved_evidence.extend(matches)
            found = ", ".join(entry["id"] for entry in matches) or "no matching passage"
            trace.append(f"[EVIDENCE] Search {json.dumps(query, ensure_ascii=False)} returned {found}.")
            result = {"matches": matches}
            if not matches and filing_question_open:
                result["open_question"] = (
                    "This keyword search found no passage. The cause of the margin divergence is still open. "
                    "Try a materially different query about a possible cause, such as a discrete charge, "
                    "a deferred item, or a law change. Search for an event label before doing routine lookups."
                )
            return json.dumps(result)

        @tool
        def assess_tax_charge(evidence_id: str) -> str:
            """Check if a retrieved 10-K tax charge supports a same-period basic EPS sensitivity."""
            source = next((entry for entry in retrieved_evidence if entry["id"] == evidence_id), None)
            if source is None:
                return json.dumps({"error": "Use an evidence ID returned by your filing search."})
            assessment = tax_charge_inputs(source, fins)
            if "error" in assessment:
                trace.append(f"[EVIDENCE] {evidence_id} is ineligible. {assessment['error']}")
                return json.dumps(assessment)
            eligible_evidence_ids.add(evidence_id)
            trace.append(f"[EVIDENCE] {evidence_id} supports a same-period EPS sensitivity.")
            return json.dumps({"evidence_id": evidence_id, **assessment})

        available_tools.extend([search_10k_evidence, assess_tax_charge])
        prompt += (
            "\nA scoped 10-K passage index is available. If the scratchpad shows falling earnings despite "
            "revenue growth and rising taxes, first check the annual margin comparison. If its result "
            "contains an open_question, use search_10k_evidence next. When there is no material change "
            "to explain, proceed without a filing search. Use specific search terms driven by the observed "
            "discrepancy. If the first search returns nothing, try a different term when the question "
            "still matters. If you retrieve a potentially relevant tax charge, call assess_tax_charge "
            "with that result's ID before proposing the filing scenario. Omit the scenario if this "
            "assessment fails or no evidence is found.\n"
            + FILING_SCENARIO_PROMPT
        )

    # ── Step A: Build tool schemas ──
    try:
        tool_schemas = _build_tool_schemas(available_tools)
        tool_map = {t.name: t for t in available_tools}
    except Exception as e:
        raise RuntimeError(f"STEP-A schema build: {type(e).__name__}: {e}") from e

    # ── Step B: Get API key ──
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise RuntimeError("STEP-B: OPENAI_API_KEY not found in environment")

    # ── Step C: Create OpenAI client ──
    try:
        from openai import OpenAI as _OpenAI
        client = _OpenAI(api_key=api_key)
    except Exception as e:
        raise RuntimeError(f"STEP-C client init: {type(e).__name__}: {e}") from e

    model_name = getattr(llm, "model_name", None) or getattr(llm, "model", "gpt-4o-mini")

    # ── Step D: Build messages ──
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": f"Analyze this company and produce a ValuationPlan:\n\n{scratchpad}"},
    ]

    tool_calls_made = 0
    successful_tool_calls = 0
    trace.append(f"[REACT] Full agentic loop (model={model_name})")
    annual_changes = _annual_changes(historical)
    earnings_review_needed = (
        bool(filing_evidence) and annual_changes.get("revenue", 0) > 0
        and annual_changes.get("net_income", 0) < 0 and annual_changes.get("income_tax_expense", 0) > 0
    )
    if earnings_review_needed:
        messages[-1]["content"] += (
            "\n\nUnresolved earnings question: revenue rose, net income fell and the tax provision increased. "
            "Check the actual operating and net margin changes first. Use that result to decide whether to investigate."
        )
    input_feedback_sent = False
    evidence_feedback_sent = False
    margin_feedback_sent = False
    filing_feedback_sent = False

    # ── Step E: ReAct Loop ──
    for step in range(MAX_TOOL_CALLS + 4):
        if tool_calls_made == MAX_TOOL_CALLS:
            if not successful_tool_calls:
                raise ValueError("Tool budget exhausted without a successful call")
            tool_choice = "none"
        else:
            tool_choice = "auto" if successful_tool_calls else "required"

        # E1: Call OpenAI
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                tools=tool_schemas,
                tool_choice=tool_choice,
                parallel_tool_calls=False,
                response_format={"type": "json_object"},
                temperature=0,
            )
        except Exception as e:
            raise RuntimeError(
                f"STEP-E1 API call (step {step}): {type(e).__name__}: {e}"
            ) from e

        # E2: Parse response
        try:
            choice = response.choices[0]
            msg = choice.message
        except Exception as e:
            raise RuntimeError(
                f"STEP-E2 parse response: {type(e).__name__}: {e}"
            ) from e

        # E3: Build assistant message for history
        try:
            assistant_msg = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ]
            messages.append(assistant_msg)
        except Exception as e:
            raise RuntimeError(
                f"STEP-E3 build history: {type(e).__name__}: {e}"
            ) from e

        # E4: Process tool calls
        if msg.tool_calls:
            for tc in msg.tool_calls:
                tool_name = tc.function.name
                if tool_calls_made >= MAX_TOOL_CALLS:
                    result = "Tool call skipped because the tool budget is exhausted."
                else:
                    tool_calls_made += 1
                    trace.append(
                        f"[TOOL {tool_calls_made}/{MAX_TOOL_CALLS}] "
                        f"{tool_name}({tc.function.arguments[:80]})"
                    )
                    try:
                        tool_args = json.loads(tc.function.arguments)
                        if not isinstance(tool_args, dict):
                            raise ValueError("Tool arguments must be a JSON object")
                        if tool_name not in tool_map:
                            raise ValueError(f"Unknown tool: {tool_name}")
                        result = tool_map[tool_name].func(**tool_args)
                    except Exception as tool_err:
                        result = f"Tool error: {type(tool_err).__name__}: {tool_err}"
                        trace.append(f"[WARN] {tool_name} failed: {result}")
                    else:
                        successful_tool_calls += 1

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": str(result),
                })
                if tool_name == "check_dcf_inputs":
                    trace.append(f"[INPUT REVIEW] DCF requirements: {result}")
                elif tool_name == "lookup_filing_shares":
                    trace.append(
                        f"[INPUT REVIEW] Retrieved period-end shares from {filing_share_record['source_accession']}."
                        if filing_share_lookup_used else "[INPUT REVIEW] No matching period-end shares were found."
                    )
            continue

        if not successful_tool_calls:
            messages.append({"role": "user", "content": "Call an analysis tool before writing the plan."})
            continue

        raw_plan = _parse_plan(msg.content or "")
        try:
            plan = _build_validated_plan(raw_plan)
        except ValueError:
            messages.append({
                "role": "user",
                "content": "Return a valid JSON plan with a supported archetype and a nonempty "
                           "methods list of method names. Follow the system prompt's format.",
            })
            continue

        if (earnings_review_needed and not margin_reviewed and not margin_feedback_sent
                and tool_calls_made < MAX_TOOL_CALLS):
            messages.append({
                "role": "user",
                "content": "Compare the annual operating and net margins with analyze_margin_trends before "
                           "deciding whether the reported earnings need investigation.",
            })
            trace.append("[EVIDENCE] Draft returned for a margin review of the unresolved earnings change.")
            margin_feedback_sent = True
            continue
        if (filing_evidence and filing_question_open and not filing_search_attempted
                and not filing_feedback_sent and tool_calls_made < MAX_TOOL_CALLS):
            messages.append({
                "role": "user",
                "content": "Your margin review raised an open question about the tax provision. "
                           "Investigate it with a targeted 10-K search before finalizing the plan.",
            })
            trace.append("[EVIDENCE] Draft returned for filing review of the unresolved margin divergence.")
            filing_feedback_sent = True
            continue
        _check_retrieved_evidence(plan, retrieved_evidence, trace)
        if plan.filing_evidence_id and plan.filing_evidence_id not in eligible_evidence_ids:
            if not evidence_feedback_sent and tool_calls_made < MAX_TOOL_CALLS:
                messages.append({
                    "role": "user",
                    "content": "Check the retrieved charge with assess_tax_charge before including it, "
                               "or omit the filing scenario from your plan.",
                })
                evidence_feedback_sent = True
                continue
            trace.append("[EVIDENCE] Scenario rejected. The cited charge did not pass the input assessment.")
            plan.filing_evidence_id = None
            plan.filing_evidence_rationale = ""
        if (ValuationMethod.DCF in plan.methods and free_cash_flow > 0
                and unresolved_shares and not filing_share_lookup_used
                and not input_feedback_sent and tool_calls_made < MAX_TOOL_CALLS):
            messages.append({
                "role": "user",
                "content": "The draft includes DCF but its period-end share count is unresolved. "
                           "Look up the filing shares if available, or return a plan using other methods.",
            })
            trace.append("[INPUT REVIEW] DCF in draft needs a share lookup or a revised method choice.")
            input_feedback_sent = True
            continue
        if distressed and free_cash_flow <= 0 and ValuationMethod.DCF in plan.methods:
            plan.methods.remove(ValuationMethod.DCF)
            if plan.primary_method == ValuationMethod.DCF:
                plan.primary_method = next(iter(plan.methods), None)
            trace.append("[INPUT REVIEW] Removed DCF from the draft after the health review confirmed non-positive FCF.")
        plan.filing_share_lookup_used = filing_share_lookup_used
        plan.tool_calls_used = tool_calls_made
        plan.trace = [*trace, f"[DONE] ReAct plan after {tool_calls_made} tool calls"]
        return plan

    raise ValueError("ReAct loop exhausted without a valid plan")


def _run_llm_assisted(llm, scratchpad, ticker, fins, anomalies, historical, *,
                      prior_error=None, filing_evidence=(), sic="") -> ValuationPlan:
    """
    Path 2: Run analysis tools DETERMINISTICALLY, then ask LLM to
    interpret results and produce a ValuationPlan.
    """
    trace = []
    if prior_error:
        trace.append(f"[WARN] ReAct (Path 1) failed: {prior_error}")
    trace.append("[LLM-ASSISTED] Running tools deterministically, LLM interprets")

    # ── Run analysis tools deterministically ──
    tool_results = {}

    # 1. Growth metrics
    rev_hist = historical.get("revenue", [])
    ni_hist = historical.get("net_income", [])
    fcf_hist = historical.get("free_cash_flow", [])
    fixed_tool_calls = 0

    def _safe_tool_invoke(tool_func, args):
        """Invoke a tool's underlying function directly (bypass LangChain)."""
        nonlocal fixed_tool_calls
        fixed_tool_calls += 1
        try:
            raw = tool_func.func(**args)
            raw_str = str(raw) if not isinstance(raw, str) else raw
            try:
                return json.loads(raw_str), None
            except (json.JSONDecodeError, ValueError):
                # Tool returned non-JSON, store as string
                return {"raw_output": raw_str}, None
        except Exception as e:
            return None, str(e)

    if rev_hist:
        result, err = _safe_tool_invoke(compute_growth_metrics, {
            "revenue_history": json.dumps(rev_hist),
            "net_income_history": json.dumps(ni_hist) if ni_hist else "[]",
            "fcf_history": json.dumps(fcf_hist) if fcf_hist else "[]",
        })
        if result:
            tool_results["growth_metrics"] = result
            trace.append("[TOOL 1] compute_growth_metrics ✓")
        else:
            trace.append(f"[TOOL 1] compute_growth_metrics error: {err}")

    # 2. Margin trends
    oi_hist = historical.get("operating_income", [])
    if rev_hist and ni_hist:
        result, err = _safe_tool_invoke(analyze_margin_trends, {
            "revenue_history": json.dumps(rev_hist),
            "net_income_history": json.dumps(ni_hist),
            "operating_income_history": json.dumps(oi_hist) if oi_hist else "[]",
        })
        if result:
            tool_results["margin_trends"] = result
            trace.append("[TOOL 2] analyze_margin_trends ✓")
        else:
            trace.append(f"[TOOL 2] analyze_margin_trends error: {err}")

    # 3. Financial health
    rev = fins.get("revenue", {}).get("value", 0)
    bank_financial = sic in BANK_SIC_CODES
    if bank_financial or (rev > 0 and fins.get("total_assets", {}).get("value", 0) > 0):
        fixed_tool_calls += 1
        tool_results["financial_health"] = json.loads(_health_review(fins, bank_financial=bank_financial))
        trace.append(f"[TOOL {fixed_tool_calls}] assess_financial_health ✓")

    # 4. Peers
    try:
        # Pre-classify for peer lookup
        op_margin = (fins.get("operating_income", {}).get("value", 0) /
                     rev if rev > 0 else 0)
        rd_intensity = (fins.get("research_and_development", {}).get("value", 0) /
                        rev if rev > 0 else 0)

        gm = tool_results.get("growth_metrics", {})
        rev_cagr_val = 5
        if isinstance(gm, dict):
            rev_data = gm.get("revenue", {})
            if isinstance(rev_data, dict):
                rev_cagr_val = rev_data.get("cagr", 5)
        rev_cagr = rev_cagr_val / 100

        pre_archetype = "mature_stable"
        if bank_financial:
            pre_archetype = "bank_financial"
        elif rev_cagr > 0.15 and rd_intensity > 0.15:
            pre_archetype = "high_growth"
        elif op_margin < 0 or rev_cagr < -0.05:
            pre_archetype = "turnaround"

        result, err = _safe_tool_invoke(lookup_sector_peers, {
            "ticker": ticker,
            "archetype": pre_archetype,
        })
        if result:
            tool_results["peers"] = result
            trace.append("[TOOL 4] lookup_sector_peers ✓")
        else:
            trace.append(f"[TOOL 4] lookup_sector_peers error: {err}")
    except Exception as e:
        trace.append(f"[TOOL 4] lookup_sector_peers error: {e}")

    assessed_evidence = []
    if filing_evidence:
        # The control always asks the same query against the same passage index.
        fixed_query = "revenue margins income taxes"
        retrieved_evidence = search_evidence(fixed_query, filing_evidence)
        tool_results["filing_evidence"] = retrieved_evidence
        fixed_tool_calls += 1
        trace.append(f"[TOOL {fixed_tool_calls}] search_10k_evidence fixed query {fixed_query!r} "
                     f"returned {len(retrieved_evidence)} passages")
        assessments = {}
        for source in retrieved_evidence:
            assessment = tax_charge_inputs(source, fins)
            assessments[source["id"]] = assessment
            fixed_tool_calls += 1
            trace.append(f"[TOOL {fixed_tool_calls}] assess_tax_charge {source['id']}")
            if "error" not in assessment:
                assessed_evidence.append(source)
        tool_results["filing_evidence_assessments"] = assessments
    reported_shares = fins.get("shares_outstanding", {})
    if reported_shares.get("source_accession"):
        tool_results["filing_share_count"] = reported_shares
        fixed_tool_calls += 1
        trace.append(f"[TOOL {fixed_tool_calls}] lookup_filing_shares fixed input recovery")

    # ── Ask LLM to interpret (no tool calling, plain text) ──
    analysis_summary = json.dumps(tool_results, indent=2, default=str)

    llm_prompt = f"""You are a financial analyst. Based on the data below, produce a ValuationPlan.

## Company Scratchpad
{scratchpad}

## Quantitative Analysis Results
{analysis_summary}

## Anomalies
{json.dumps(anomalies, indent=2, default=str) if anomalies else "None detected"}

Based on ALL the above data, respond with ONLY this JSON (no other text):
{{
    "archetype": "mature_stable|high_growth|turnaround|cyclical|bank_financial",
    "methods": ["dcf", "ev_ebitda", "ev_sales", "pe_ratio", "pb_vs_roe"],
    "peers": [
        {{"ticker": "...", "name": "...", "rationale": "..."}}
    ],
    "adjustments": [
        {{"metric": "...", "adjustment_type": "...", "rationale": "...", "evidence_section": "...", "evidence_quote": "..."}}
    ]
}}

Pick 2-3 valuation methods appropriate for the archetype. Include 2-3 peers.
If there are anomalies, include adjustments for them."""

    if bank_financial:
        llm_prompt += "\nUse bank_financial for the reported SEC industry. Use pb_vs_roe when supported by equity and shares."

    if filing_evidence:
        llm_prompt += FILING_SCENARIO_PROMPT

    response = llm.invoke([
        SystemMessage(content="You produce JSON financial analysis plans. Reply ONLY with valid JSON."),
        HumanMessage(content=llm_prompt),
    ])

    content = response.content if hasattr(response, "content") else str(response)
    plan = _build_validated_plan(_parse_plan(content))
    _check_retrieved_evidence(plan, assessed_evidence, trace, required_step="retrieved and validated")
    plan.filing_share_lookup_used = "filing_share_count" in tool_results
    plan.fixed_tool_calls_used = fixed_tool_calls
    plan.trace = [*trace, "[DONE] LLM-assisted plan produced"]
    return plan


def _check_retrieved_evidence(plan: ValuationPlan, retrieved: list[dict], trace: list[str], *,
                              required_step: str = "retrieved") -> None:
    """A scenario needs a source supported by this workflow's tool results."""
    if plan.filing_evidence_id and not any(entry["id"] == plan.filing_evidence_id for entry in retrieved):
        trace.append(f"[EVIDENCE] Scenario rejected. The cited ID was not {required_step} in this run.")
        plan.filing_evidence_id = None
        plan.filing_evidence_rationale = ""


def _parse_plan(content: str) -> dict | None:
    """Try to extract JSON plan from LLM response."""
    if not isinstance(content, str):
        return None
    try:
        # Find JSON block in response
        start = content.find("{")
        end = content.rfind("}") + 1
        if start >= 0 and end > start:
            return json.loads(content[start:end])
    except (json.JSONDecodeError, ValueError):
        pass
    return None


def _build_validated_plan(raw: dict | None) -> ValuationPlan:
    """Accept method names and the recommendation objects returned by the tool."""
    if raw is None:
        raise ValueError("LLM did not return a JSON plan")
    methods = raw.get("methods")
    if not isinstance(methods, list) or not methods:
        raise ValueError("Plan must contain a nonempty methods list")

    method_names = [method.get("method") if isinstance(method, dict) else method for method in methods]
    return ValuationPlan.model_validate({
        "archetype": raw.get("archetype"),
        "methods": method_names,
        "peers": raw.get("peers", []),
        "adjustments": raw.get("adjustments", []),
        "filing_evidence_id": raw.get("filing_evidence_id"),
        "filing_evidence_rationale": raw.get("filing_evidence_rationale", ""),
    })


def _deterministic_plan(
    ticker: str,
    financials: dict,
    anomalies: list,
    trace: list | None = None,
) -> ValuationPlan:
    """
    Deterministic fallback — no LLM needed.
    Used in demo mode or when both LLM paths fail.
    """
    if trace is None:
        trace = ["[DEMO] Using deterministic plan (no LLM)"]

    # Classify archetype from metrics
    rev = financials.get("revenue", {}).get("value", 0)
    oi = financials.get("operating_income", {}).get("value", 0)
    rd = financials.get("research_and_development", {}).get("value", 0)
    eq = financials.get("stockholders_equity", {}).get("value", 0)
    liab = financials.get("total_liabilities", {}).get("value", 0)

    op_margin = oi / rev if rev > 0 else 0
    rd_intensity = rd / rev if rev > 0 else 0
    de_ratio = liab / eq if eq > 0 else 0

    # Simple classification
    if op_margin > 0.15 and rd_intensity < 0.15:
        archetype = CompanyArchetype.MATURE_STABLE
        methods = [ValuationMethod.DCF, ValuationMethod.EV_EBITDA, ValuationMethod.PE_RATIO]
    elif rd_intensity > 0.15:
        archetype = CompanyArchetype.HIGH_GROWTH
        methods = [ValuationMethod.DCF, ValuationMethod.EV_SALES, ValuationMethod.PE_RATIO]
    elif op_margin < 0:
        archetype = CompanyArchetype.TURNAROUND
        methods = [ValuationMethod.EV_SALES, ValuationMethod.PB_VS_ROE, ValuationMethod.DCF]
    else:
        archetype = CompanyArchetype.MATURE_STABLE
        methods = [ValuationMethod.DCF, ValuationMethod.EV_EBITDA]

    # Get peers
    peers_json = lookup_sector_peers.func(ticker=ticker, archetype=archetype.value)
    peers_data = json.loads(peers_json)
    peers = [PeerCompany(ticker=p["ticker"], name=p["name"], rationale=p["rationale"])
             for p in peers_data[:3]]

    # Build adjustments from anomalies
    adjustments = []
    for a in anomalies:
        if a.get("severity") in ("high", "medium"):
            adjustments.append(Adjustment(
                metric=a.get("metric", ""),
                adjustment_type="normalize",
                rationale=a.get("description", "Anomaly detected"),
                evidence_section="Financial Statements",
                evidence_quote=f"{a.get('metric', '')}: {a.get('value', 'N/A')}",
            ))

    return ValuationPlan(
        archetype=archetype,
        methods=methods,
        peers=peers,
        adjustments=adjustments,
        trace=trace,
    )
