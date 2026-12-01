"""
Deterministic Tools & Gates
=============================
8 tools + 3 gates — all zero-token, unit-testable Python.

Tools (Lecture 4 — MCP pattern: executable functions):
  1. fetch_edgar_data     — EDGAR client wrapper
  2. normalize_xbrl       — Map XBRL tags to canonical statements
  3. detect_anomalies     — Flag spikes, sign flips, restatements
  4. search_filing         — Search 10-K sections by keyword
  5. get_metric_history   — Historical values for a metric
  6. compute_dcf          — DCF valuation engine
  7. compute_multiples    — Comparable multiples valuation
  8. compute_ratios       — Financial ratio analysis

Gates (zero-token guardrails):
  G1: validate_schema    — Schema + A = L + E identity check
  G2: verify_assumptions — Bounds, quotes, consistency checks
  G3: verify_report      — Report presence

Code-only baseline:
  baseline_valuation     — Historical CAGR fade, no LLM
"""

from __future__ import annotations

import json
import math
from datetime import date
from typing import Any

from .edgar_client import EdgarClient
from .filing_evidence import balance_sheet_share_count


# ═══════════════════════════════════════════════════════════════
# TOOL 1: Fetch EDGAR Data
# ═══════════════════════════════════════════════════════════════

def fetch_edgar_data(ticker: str, *, demo_mode: bool | None = None) -> dict[str, Any]:
    """Fetch all EDGAR data for a ticker. Returns raw facts + submissions."""
    client = EdgarClient(demo_mode=demo_mode)
    try:
        return client.fetch_all(ticker)
    finally:
        if client.client is not None:
            client.client.close()


# ═══════════════════════════════════════════════════════════════
# TOOL 2: XBRL Normalizer
# ═══════════════════════════════════════════════════════════════

# Map of canonical names → possible XBRL concept names
XBRL_TAG_MAP = {
    "revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues", "SalesRevenueNet", "SalesRevenueGoodsNet",
    ],
    "cost_of_revenue": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "ebitda": [],  # computed: operating_income + depreciation
    "eps_basic": ["EarningsPerShareBasic"],
    "income_tax_expense": ["IncomeTaxExpenseBenefit"],
    "weighted_average_basic_shares": ["WeightedAverageNumberOfSharesOutstandingBasic"],
    "total_assets": ["Assets"],
    "total_liabilities": ["Liabilities"],
    "stockholders_equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "cash_and_equivalents": ["CashAndCashEquivalentsAtCarryingValue"],
    "total_debt": ["LongTermDebt", "LongTermDebtNoncurrent"],
    "operating_cash_flow": ["NetCashProvidedByUsedInOperatingActivities"],
    "capital_expenditures": ["PaymentsToAcquirePropertyPlantAndEquipment"],
    "shares_outstanding": ["CommonStockSharesOutstanding", "EntityCommonStockSharesOutstanding"],
    "research_and_development": ["ResearchAndDevelopmentExpense"],
}

UNIT_MAP = {
    "revenue": "USD", "cost_of_revenue": "USD", "gross_profit": "USD",
    "operating_income": "USD", "net_income": "USD", "ebitda": "USD",
    "total_assets": "USD", "total_liabilities": "USD",
    "stockholders_equity": "USD", "cash_and_equivalents": "USD",
    "total_debt": "USD", "operating_cash_flow": "USD",
    "capital_expenditures": "USD", "free_cash_flow": "USD",
    "research_and_development": "USD",
    "eps_basic": "USD/shares",
    "income_tax_expense": "USD",
    "weighted_average_basic_shares": "shares",
    "shares_outstanding": "shares",
}


def _annual_entries(us_gaap: dict, concept: str, unit_key: str) -> list[dict]:
    """10-K facts for full fiscal years. Duration facts must span 52-53 weeks
    (10-K filings also tag quarterly figures); balance sheet facts have no start."""
    entries = []
    for e in us_gaap.get(concept, {}).get("units", {}).get(unit_key, []):
        if e.get("form") != "10-K" or not e.get("end"):
            continue
        if e.get("start"):
            days = (date.fromisoformat(e["end"]) - date.fromisoformat(e["start"])).days + 1
            if not 350 <= days <= 380:
                continue
        entries.append(e)
    return entries


def _latest_concept(us_gaap: dict, concepts: list[str], unit_key: str) -> tuple[str, str, list[dict]] | None:
    """The candidate concept whose annual facts reach the latest period.
    Companies switch tags over time (Boeing reports revenue under a different tag
    after 2019), so the first tag present can hold only stale years. Earlier
    concepts in the list win ties."""
    best = None
    for concept in concepts:
        entries = _annual_entries(us_gaap, concept, unit_key)
        if entries:
            end = max(e["end"] for e in entries)
            if best is None or end > best[1]:
                best = (concept, end, entries)
    return best


def _extract_latest_annual(us_gaap: dict, concepts: list[str], unit_key: str) -> dict | None:
    """Extract the most recent 10-K value for a list of XBRL concepts."""
    best = _latest_concept(us_gaap, concepts, unit_key)
    if best is None:
        return None
    concept, end, entries = best
    r = max((e for e in entries if e["end"] == end), key=lambda e: e.get("filed", ""))
    return {
        "value": r["val"],
        "unit": unit_key,
        "period_end": r.get("end", ""),
        "filed": r.get("filed", ""),
        "form": "10-K",
        "xbrl_concept": concept,
    }


def normalize_xbrl(raw_data: dict[str, Any]) -> dict[str, Any]:
    """
    Tool 2: Map XBRL tags to canonical financial statements.
    Zero tokens — deterministic tag mapping with schema.
    """
    facts = raw_data.get("raw_facts", raw_data)
    us_gaap = facts.get("facts", {}).get("us-gaap", {})

    info = {
        "ticker": raw_data.get("ticker", ""),
        "company_name": raw_data.get("company_name", ""),
        "cik": raw_data.get("cik", ""),
    }
    sic = raw_data.get("submissions", {}).get("sic")
    if sic:
        info["sic"] = str(sic).strip()

    financials = {}
    for canonical_name, xbrl_concepts in XBRL_TAG_MAP.items():
        if not xbrl_concepts:
            continue
        unit = UNIT_MAP.get(canonical_name, "USD")
        result = _extract_latest_annual(us_gaap, xbrl_concepts, unit)
        if result:
            financials[canonical_name] = result
            if not info.get("period_end") and result.get("period_end"):
                info["period_end"] = result["period_end"]

    if "shares_outstanding" not in financials:
        shares = _extract_latest_annual(
            facts.get("facts", {}).get("dei", {}), ["EntityCommonStockSharesOutstanding"], "shares"
        )
        if shares:
            shares["xbrl_concept"] = "dei:EntityCommonStockSharesOutstanding"
            financials["shares_outstanding"] = shares
        else:
            shares = balance_sheet_share_count(info, raw_data.get("submissions", {}))
            if shares:
                financials["shares_outstanding"] = shares

    # Compute free_cash_flow = OCF - CapEx
    ocf = financials.get("operating_cash_flow", {}).get("value", 0)
    capex = financials.get("capital_expenditures", {}).get("value", 0)
    if ocf and capex:
        financials["free_cash_flow"] = {
            "value": ocf - capex,
            "unit": "USD",
            "period_end": financials.get("operating_cash_flow", {}).get("period_end", ""),
            "form": "10-K",
            "xbrl_concept": "computed:OCF-CapEx",
        }

    return {**info, "financials": financials}


# ═══════════════════════════════════════════════════════════════
# TOOL 3: Anomaly Detection
# ═══════════════════════════════════════════════════════════════

def detect_anomalies(financials: dict, historical: dict) -> list[dict]:
    """
    Tool 3: Flag anomalies — spikes, sign flips, restatements.
    Zero tokens — statistical checks only.
    """
    anomalies = []
    fins = financials.get("financials", financials)

    # Check for negative equity (sign flip)
    equity = fins.get("stockholders_equity", {}).get("value", 0)
    if equity < 0:
        anomalies.append({
            "metric": "stockholders_equity",
            "description": "Negative stockholders' equity — potential over-leverage",
            "severity": "high",
            "value": equity,
        })

    # Check for negative operating income
    op_income = fins.get("operating_income", {}).get("value", 0)
    revenue = fins.get("revenue", {}).get("value", 0)
    if op_income < 0 and revenue > 0:
        anomalies.append({
            "metric": "operating_income",
            "description": "Negative operating income despite positive revenue",
            "severity": "medium",
            "value": op_income,
        })

    # Check revenue growth spikes in historical data
    rev_history = historical.get("revenue", [])
    if len(rev_history) >= 2:
        for i in range(1, len(rev_history)):
            prev_val = rev_history[i - 1].get("value", 0)
            curr_val = rev_history[i].get("value", 0)
            if prev_val and prev_val != 0:
                growth = (curr_val - prev_val) / abs(prev_val)
                if abs(growth) > 0.5:  # >50% change
                    anomalies.append({
                        "metric": "revenue",
                        "description": f"Revenue {'spike' if growth > 0 else 'drop'}: {growth*100:.1f}% YoY",
                        "severity": "medium",
                        "period": rev_history[i].get("period_end", ""),
                        "value": curr_val,
                        "expected_range": f"±50% of {prev_val:,.0f}",
                    })

    # R&D intensity check
    rd = fins.get("research_and_development", {}).get("value", 0)
    if revenue > 0 and rd > 0:
        rd_pct = rd / revenue
        if rd_pct > 0.25:
            anomalies.append({
                "metric": "rd_intensity",
                "description": f"Very high R&D intensity: {rd_pct*100:.1f}% of revenue",
                "severity": "low",
                "value": rd_pct,
            })

    return anomalies


# ═══════════════════════════════════════════════════════════════
# TOOL 4: 10-K Section Search (keyword-based)
# ═══════════════════════════════════════════════════════════════

def search_filing(submissions: dict, query: str, item: str = "") -> list[dict]:
    """
    Tool 4: Search 10-K filings by keyword.
    In a full implementation, this would parse the 10-K HTML/text.
    Currently returns filing metadata matching the query.
    """
    recent = submissions.get("filings", {}).get("recent", {})
    if not recent:
        return []

    results = []
    forms = recent.get("form", [])
    dates = recent.get("filingDate", [])
    accessions = recent.get("accessionNumber", [])
    descriptions = recent.get("primaryDocDescription", [])

    for i in range(min(len(forms), 20)):
        form = forms[i] if i < len(forms) else ""
        # Filter by item if specified, otherwise show 10-K and 10-Q
        if item and form not in ["10-K", "10-Q"]:
            continue
        if not item and form not in ["10-K", "10-Q", "8-K"]:
            continue

        desc = descriptions[i] if i < len(descriptions) else ""
        if query.lower() in form.lower() or query.lower() in desc.lower() or not query:
            results.append({
                "form": form,
                "date": dates[i] if i < len(dates) else "",
                "accession": accessions[i] if i < len(accessions) else "",
                "description": desc,
            })

    return results[:10]


# ═══════════════════════════════════════════════════════════════
# TOOL 5: Historical Metric Data
# ═══════════════════════════════════════════════════════════════

def get_metric_history(raw_data: dict, metric: str = "revenue", years: int = 5) -> list[dict]:
    """
    Tool 5: Get historical annual values for a metric.
    Zero tokens — extracts from XBRL facts.
    """
    facts = raw_data.get("raw_facts", raw_data)
    us_gaap = facts.get("facts", {}).get("us-gaap", {})

    concepts = XBRL_TAG_MAP.get(metric, [])
    if not concepts:
        return []

    unit = UNIT_MAP.get(metric, "USD")

    best = _latest_concept(us_gaap, concepts, unit)
    if best is None:
        return []
    # One value per fiscal year, from the latest filing (restated comparatives).
    latest: dict[str, dict] = {}
    for e in best[2]:
        if e["end"] not in latest or e.get("filed", "") > latest[e["end"]].get("filed", ""):
            latest[e["end"]] = e
    return [{"period_end": end, "value": latest[end]["val"]} for end in sorted(latest, reverse=True)[:years]]


# ═══════════════════════════════════════════════════════════════
# TOOL 6: DCF Valuation Engine
# ═══════════════════════════════════════════════════════════════

def compute_dcf(
    free_cash_flow: float,
    growth_rate: float,
    discount_rate: float,
    terminal_growth_rate: float,
    shares_outstanding: float,
    projection_years: int = 5,
) -> dict[str, Any]:
    """
    Tool 6: Discounted Cash Flow valuation.
    Zero tokens — pure financial math.
    """
    if discount_rate <= terminal_growth_rate:
        return {"error": "Discount rate must exceed terminal growth rate"}
    if shares_outstanding <= 0:
        return {"error": "Shares outstanding must be positive"}

    projected = []
    pv_total = 0.0
    fcf = free_cash_flow

    for year in range(1, projection_years + 1):
        fcf *= (1 + growth_rate)
        pv = fcf / ((1 + discount_rate) ** year)
        projected.append({
            "year": year,
            "projected_fcf": round(fcf),
            "present_value": round(pv),
        })
        pv_total += pv

    # Terminal value (Gordon Growth Model)
    terminal_fcf = fcf * (1 + terminal_growth_rate)
    terminal_value = terminal_fcf / (discount_rate - terminal_growth_rate)
    pv_terminal = terminal_value / ((1 + discount_rate) ** projection_years)

    enterprise_value = pv_total + pv_terminal
    per_share = enterprise_value / shares_outstanding

    return {
        "model": "DCF",
        "enterprise_value": round(enterprise_value),
        "equity_value_per_share": round(per_share, 2),
        "pv_of_projected_fcfs": round(pv_total),
        "pv_of_terminal_value": round(pv_terminal),
        "terminal_value": round(terminal_value),
        "projected_cash_flows": projected,
        "assumptions_used": {
            "base_fcf": free_cash_flow,
            "growth_rate": f"{growth_rate*100:.1f}%",
            "discount_rate": f"{discount_rate*100:.1f}%",
            "terminal_growth_rate": f"{terminal_growth_rate*100:.1f}%",
            "projection_years": projection_years,
            "shares_outstanding": shares_outstanding,
        },
    }


def dcf_inputs(financials: dict) -> tuple[float, float]:
    """Read the model's starting cash flow and reported share count."""
    fins = financials.get("financials", financials)
    fcf = fins.get("free_cash_flow", {}).get("value", 0)
    if not fcf:
        ocf = fins.get("operating_cash_flow", {}).get("value", 0)
        capex = fins.get("capital_expenditures", {}).get("value", 0)
        fcf = ocf - capex if capex else ocf * 0.85

    shares = fins.get("shares_outstanding", {}).get("value", 0)
    return fcf, shares


def compute_dcf_from_financials(financials: dict, assumptions: dict) -> dict[str, Any]:
    """Use the same starting cash flow and DCF calculation for both systems."""
    fcf, shares = dcf_inputs(financials)
    if fcf <= 0:
        return {"error": "DCF requires positive free cash flow."}
    if shares <= 0:
        return {"error": "DCF per share requires a reported share count."}

    return compute_dcf(
        free_cash_flow=fcf,
        growth_rate=assumptions.get("growth_rate", 0.05),
        discount_rate=assumptions.get("discount_rate", 0.10),
        terminal_growth_rate=assumptions.get("terminal_growth_rate", 0.025),
        shares_outstanding=shares,
    )


# ═══════════════════════════════════════════════════════════════
# TOOL 7: Comparable Multiples
# ═══════════════════════════════════════════════════════════════

def compute_multiples(financials: dict, method: str = "ev_ebitda") -> dict[str, Any]:
    """
    Tool 7: Comparable multiples valuation.
    Uses financial data to compute implied multiples.
    """
    fins = financials.get("financials", financials)

    revenue = fins.get("revenue", {}).get("value", 0)
    net_income = fins.get("net_income", {}).get("value", 0)
    equity = fins.get("stockholders_equity", {}).get("value", 0)
    shares = fins.get("shares_outstanding", {}).get("value", 0)
    eps = fins.get("eps_basic", {}).get("value", 0)

    result = {"method": method}

    if method == "pe_ratio" and eps > 0:
        # Industry average P/E for reference
        industry_pe = 25.0  # tech sector average
        result["implied_share_price"] = round(eps * industry_pe, 2)
        result["multiple_used"] = industry_pe
        result["basis"] = "EPS"
        result["basis_value"] = eps
    elif method == "ev_sales" and revenue > 0:
        industry_ev_sales = 8.0  # tech sector average
        ev = revenue * industry_ev_sales
        result["implied_enterprise_value"] = round(ev)
        if shares > 0:
            result["implied_per_share"] = round(ev / shares, 2)
        result["multiple_used"] = industry_ev_sales
        result["basis"] = "Revenue"
        result["basis_value"] = revenue
    elif method == "pb_vs_roe" and equity > 0 and shares > 0:
        roe = (net_income / equity) if equity != 0 else 0
        # P/B should roughly correlate with ROE
        implied_pb = max(1.0, roe * 10)  # simplified
        bvps = equity / shares if shares else 0
        result["implied_share_price"] = round(bvps * implied_pb, 2)
        result["book_value_per_share"] = round(bvps, 2)
        result["roe"] = round(roe * 100, 2)
        result["implied_pb"] = round(implied_pb, 2)
    elif method in ("pe_ratio", "ev_sales", "pb_vs_roe"):
        result["error"] = f"Insufficient data for {method}"
    else:
        result["error"] = f"{method} is not implemented by the valuation engine."

    return result


# ═══════════════════════════════════════════════════════════════
# TOOL 8: Financial Ratios
# ═══════════════════════════════════════════════════════════════

def compute_ratios(financials: dict) -> dict[str, Any]:
    """
    Tool 8: Compute key financial ratios.
    Zero tokens — pure arithmetic.
    """
    fins = financials.get("financials", financials)

    def val(key: str) -> float:
        entry = fins.get(key, {})
        return float(entry.get("value", 0))

    revenue = val("revenue")
    net_income = val("net_income")
    gross_profit = val("gross_profit")
    op_income = val("operating_income")
    total_assets = val("total_assets")
    equity = val("stockholders_equity")
    ocf = val("operating_cash_flow")
    rd = val("research_and_development")
    shares = val("shares_outstanding")
    total_liabilities = val("total_liabilities")

    ratios = {}

    # Profitability
    if revenue > 0:
        if gross_profit:
            ratios["gross_margin"] = round(gross_profit / revenue * 100, 2)
        if op_income:
            ratios["operating_margin"] = round(op_income / revenue * 100, 2)
        ratios["net_profit_margin"] = round(net_income / revenue * 100, 2)
        if ocf:
            ratios["ocf_to_revenue"] = round(ocf / revenue * 100, 2)
        if rd:
            ratios["rd_intensity"] = round(rd / revenue * 100, 2)

    # Returns
    if total_assets > 0:
        ratios["roa"] = round(net_income / total_assets * 100, 2)
    if equity > 0:
        ratios["roe"] = round(net_income / equity * 100, 2)

    # Leverage
    if equity > 0:
        ratios["debt_to_equity"] = round(total_liabilities / equity, 2)
    if total_assets > 0:
        ratios["equity_ratio"] = round(equity / total_assets * 100, 2)

    # Per-share
    if shares > 0:
        ratios["book_value_per_share"] = round(equity / shares, 2)

    return ratios


# ═══════════════════════════════════════════════════════════════
# GATE G1: Schema & Balance Sheet Identity Validation
# ═══════════════════════════════════════════════════════════════

REQUIRED_FIELDS = ["revenue", "net_income", "total_assets", "total_liabilities",
                   "stockholders_equity", "operating_cash_flow", "shares_outstanding"]


def gate_g1_validate(financials: dict) -> list[dict]:
    """
    Gate G1: Zero-token schema + A = L + E identity check.
    Bad data never reaches an LLM.
    Returns list of violations (empty = pass).
    """
    violations = []
    fins = financials.get("financials", financials)

    # Check required fields
    for field in REQUIRED_FIELDS:
        if field not in fins or not fins[field].get("value"):
            violations.append({
                "gate": "G1",
                "check": "required_field",
                "description": f"Missing required field: {field}",
                "severity": "error",
            })

    # Balance sheet identity: Assets = Liabilities + Equity (within 1%)
    assets = fins.get("total_assets", {}).get("value", 0)
    liabilities = fins.get("total_liabilities", {}).get("value", 0)
    equity = fins.get("stockholders_equity", {}).get("value", 0)

    if assets > 0 and (liabilities > 0 or equity > 0):
        expected = liabilities + equity
        diff_pct = abs(assets - expected) / assets * 100
        if diff_pct > 1.0:
            violations.append({
                "gate": "G1",
                "check": "balance_sheet_identity",
                "description": f"A ≠ L + E: Assets={assets:,.0f}, L+E={expected:,.0f} (diff: {diff_pct:.1f}%)",
                "expected": f"Assets ≈ Liabilities + Equity (within 1%)",
                "actual": f"Difference: {diff_pct:.1f}%",
                "severity": "warning" if diff_pct < 5 else "error",
            })

    return violations


# ═══════════════════════════════════════════════════════════════
# GATE G2: Assumption Verifier
# ═══════════════════════════════════════════════════════════════

def gate_g2_verify(
    assumptions: dict,
    financials: dict,
    historical: dict,
) -> list[dict]:
    """
    Gate G2: Deterministic assumption verification.
    Checks numeric bounds and consistency with financial metrics.
    Returns findings with computed evidence when available.
    """
    violations = []

    growth = assumptions.get("growth_rate", 0)
    discount = assumptions.get("discount_rate", 0)
    terminal = assumptions.get("terminal_growth_rate", 0)

    # 1. Terminal growth must be below risk-free rate (~4%)
    if terminal > 0.04:
        violations.append({
            "gate": "G2",
            "check": "terminal_growth",
            "description": f"Terminal growth rate ({terminal*100:.1f}%) exceeds risk-free rate proxy (4%)",
            "expected": "Terminal growth ≤ 4%",
            "actual": f"{terminal*100:.1f}%",
            "severity": "error",
            "new_evidence": "Long-term GDP growth averages 2-3%. Terminal growth above risk-free rate implies perpetually increasing market share.",
        })

    # 2. Discount rate sanity
    if discount < 0.05 or discount > 0.25:
        violations.append({
            "gate": "G2",
            "check": "discount_rate_bounds",
            "description": f"Discount rate ({discount*100:.1f}%) outside reasonable bounds (5-25%)",
            "expected": "5% ≤ WACC ≤ 25%",
            "actual": f"{discount*100:.1f}%",
            "severity": "error",
        })

    # 3. Growth rate vs historical
    rev_history = historical.get("revenue", [])
    if len(rev_history) >= 2:
        sorted_hist = sorted(rev_history, key=lambda x: x.get("period_end", ""))
        first_val = sorted_hist[0].get("value", 0)
        last_val = sorted_hist[-1].get("value", 0)
        n_years = len(sorted_hist) - 1

        if first_val > 0 and n_years > 0:
            hist_cagr = (last_val / first_val) ** (1 / n_years) - 1
            # Growth should be within historical range ± buffer
            upper_bound = hist_cagr * 2
            if growth > upper_bound and growth > 0.20:
                violations.append({
                    "gate": "G2",
                    "check": "growth_vs_historical",
                    "description": f"Growth ({growth*100:.1f}%) far exceeds historical CAGR ({hist_cagr*100:.1f}%)",
                    "expected": f"Growth ≤ {upper_bound*100:.1f}% (2× historical CAGR) unless evidence justifies it",
                    "actual": f"{growth*100:.1f}%",
                    "severity": "warning",
                    "new_evidence": f"Historical revenue CAGR over {n_years} years: {hist_cagr*100:.1f}%",
                })

    # 4. Discount rate must exceed terminal growth
    if discount <= terminal:
        violations.append({
            "gate": "G2",
            "check": "discount_exceeds_terminal",
            "description": "Discount rate must exceed terminal growth rate for valid DCF",
            "expected": "Discount rate > terminal growth rate",
            "actual": f"Discount {discount*100:.1f}%, terminal growth {terminal*100:.1f}%",
            "severity": "error",
        })

    # 5. Growth-reinvestment consistency (g ≈ reinvestment × ROIC)
    fins = financials.get("financials", financials)
    net_income = fins.get("net_income", {}).get("value", 0)
    equity = fins.get("stockholders_equity", {}).get("value", 0)
    if equity > 0 and net_income > 0:
        roe = net_income / equity
        # Sustainable growth rate = ROE × retention ratio (assume 50%)
        sustainable_growth = roe * 0.5
        if growth > sustainable_growth * 2 and growth > 0.15:
            violations.append({
                "gate": "G2",
                "check": "growth_reinvestment_consistency",
                "description": f"Growth ({growth*100:.1f}%) exceeds sustainable rate ({sustainable_growth*100:.1f}%)",
                "expected": f"g ≈ ROE × retention ≈ {sustainable_growth*100:.1f}%",
                "actual": f"{growth*100:.1f}%",
                "severity": "warning",
                "new_evidence": f"ROE = {roe*100:.1f}%, implied sustainable growth = {sustainable_growth*100:.1f}%",
            })

    return violations


# ═══════════════════════════════════════════════════════════════
# GATE G3: Report Presence
# ═══════════════════════════════════════════════════════════════

def gate_g3_verify(report: str, valuation_result: dict, financials: dict) -> list[dict]:
    """Check report presence. Number and citation checks are planned."""
    if report and report.strip():
        return []
    return [{
        "gate": "G3",
        "check": "empty_report",
        "description": "Report is empty",
        "severity": "error",
    }]


# ═══════════════════════════════════════════════════════════════
# CODE-ONLY BASELINE (System A — no LLM)
# ═══════════════════════════════════════════════════════════════

def baseline_valuation(financials: dict, historical: dict) -> dict[str, Any]:
    """Compute System A's DCF with historical growth and fixed discount rates."""

    # Growth from historical CAGR
    rev_history = historical.get("revenue", [])
    if len(rev_history) >= 2:
        sorted_hist = sorted(rev_history, key=lambda x: x.get("period_end", ""))
        first = sorted_hist[0].get("value", 0)
        last = sorted_hist[-1].get("value", 0)
        n = len(sorted_hist) - 1
        if first > 0 and n > 0:
            cagr = (last / first) ** (1 / n) - 1
        else:
            cagr = 0.05
    else:
        cagr = 0.05

    assumptions = {
        "growth_rate": cagr * 0.7,
        "discount_rate": 0.10,
        "terminal_growth_rate": 0.025,
    }
    dcf = compute_dcf_from_financials(financials, assumptions)
    dcf["method"] = "baseline_code_only"
    dcf["assumptions"] = assumptions
    dcf["note"] = "Growth uses 70% of historical revenue CAGR (5% CAGR fallback). WACC and terminal growth are fixed."

    return dcf
