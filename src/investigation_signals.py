"""
Investigation Signals
=====================
Deterministic detection of inconsistencies in the XBRL data (zero tokens).

Each signal states what the numbers show and asks an open question. The
questions describe the data only. They do not suggest a cause or search terms,
so the investigator has to find the explanation in the filing itself.
"""

from __future__ import annotations

from typing import Any

BELOW_LINE_GAP_PP = 3.0          # net margin fell this many points more than operating margin
REVENUE_CHANGE_THRESHOLD = 0.20  # year-over-year revenue change that may signal a scope change
CASH_CONVERSION_FLOOR = 0.60     # operating cash flow below this share of positive net income

DISCONTINUED_CONCEPTS = (
    "IncomeLossFromDiscontinuedOperationsNetOfTax",
    "IncomeLossFromDiscontinuedOperationsNetOfTaxAttributableToReportingEntity",
)


def _by_period(series: list[dict]) -> dict[str, float]:
    return {entry["period_end"]: entry["value"] for entry in series if entry.get("period_end")}


def _latest_pair(*series: dict[str, float]) -> tuple[str, str] | None:
    """Latest two periods present in every series."""
    common = sorted(set.intersection(*(set(s) for s in series)), reverse=True)
    return (common[0], common[1]) if len(common) >= 2 else None


def _latest_annual(us_gaap: dict, concept: str, period_end: str) -> float | None:
    entries = us_gaap.get(concept, {}).get("units", {}).get("USD", [])
    values = [e["val"] for e in entries if e.get("form") == "10-K" and e.get("end") == period_end]
    return values[0] if values else None


def detect_investigation_signals(financials: dict, historical: dict, raw_edgar_data: dict | None = None) -> list[dict]:
    """Return open questions about the latest annual period, ordered by severity."""
    fins = financials.get("financials", financials)
    period_end = financials.get("period_end", "")
    signals: list[dict] = []

    revenue = _by_period(historical.get("revenue", []))
    net_income = _by_period(historical.get("net_income", []))
    operating_income = _by_period(historical.get("operating_income", []))
    tax_expense = _by_period(historical.get("income_tax_expense", []))
    operating_cash_flow = _by_period(historical.get("operating_cash_flow", []))

    # 1. Net margin moved much more than operating margin.
    pair = _latest_pair(revenue, net_income, operating_income)
    if pair:
        current, prior = pair
        if revenue[current] > 0 and revenue[prior] > 0:
            net_change = (net_income[current] / revenue[current] - net_income[prior] / revenue[prior]) * 100
            op_change = (operating_income[current] / revenue[current]
                         - operating_income[prior] / revenue[prior]) * 100
            gap = net_change - op_change
            if gap <= -BELOW_LINE_GAP_PP:
                data = {
                    "period_end": current, "prior_period_end": prior,
                    "net_margin_change_pp": round(net_change, 2),
                    "operating_margin_change_pp": round(op_change, 2),
                    "operating_income": operating_income[current], "net_income": net_income[current],
                    "below_operating_line_total": operating_income[current] - net_income[current],
                }
                observation = (f"Net margin changed {net_change:+.2f} pp while operating margin changed "
                               f"{op_change:+.2f} pp ({current} vs {prior}).")
                if current in tax_expense and prior in tax_expense:
                    data["income_tax_expense"] = tax_expense[current]
                    data["prior_income_tax_expense"] = tax_expense[prior]
                    observation += (f" Income tax expense was {tax_expense[current]:,.0f} vs "
                                    f"{tax_expense[prior]:,.0f}.")
                signals.append({
                    "kind": "below_operating_line_gap", "severity": "high", "observation": observation,
                    "question": "What items between operating income and net income explain the difference, "
                                "and does the filing indicate whether they will recur?",
                    "allowed_adjustments": ["exclude_non_recurring"], "data": data,
                })

    # 2. Revenue changed enough that the periods may not be comparable.
    if len(revenue) >= 2:
        current, prior = sorted(revenue, reverse=True)[:2]
        if revenue[prior] > 0:
            change = revenue[current] / revenue[prior] - 1
            if abs(change) >= REVENUE_CHANGE_THRESHOLD:
                signals.append({
                    "kind": "revenue_discontinuity", "severity": "medium",
                    "observation": f"Revenue changed {change:+.1%} year over year ({current} vs {prior}).",
                    "question": "Is the revenue change organic, or do the two periods cover a different "
                                "business scope?",
                    "allowed_adjustments": [], "data": {"period_end": current, "prior_period_end": prior,
                                                        "revenue_change_pct": round(change * 100, 2)},
                })

    # 3. Earnings and operating cash flow disagree.
    if period_end in net_income and period_end in operating_cash_flow:
        ni, ocf = net_income[period_end], operating_cash_flow[period_end]
        if (ni > 0 and ocf < CASH_CONVERSION_FLOOR * ni) or (ni < 0 < ocf):
            signals.append({
                "kind": "earnings_cash_divergence", "severity": "medium",
                "observation": f"Operating cash flow was {ocf:,.0f} against net income of {ni:,.0f} ({period_end}).",
                "question": "What non-cash or timing items explain the difference between net income and "
                            "operating cash flow?",
                "allowed_adjustments": [], "data": {"period_end": period_end, "net_income": ni,
                                                    "operating_cash_flow": ocf},
            })

    # 4. A valuation input is missing from the XBRL facts.
    shares = fins.get("shares_outstanding", {})
    if not shares.get("value") or shares.get("source_accession"):
        data = {"period_end": period_end}
        if weighted := fins.get("weighted_average_basic_shares", {}).get("value"):
            data["weighted_average_basic_shares"] = weighted
        signals.append({
            "kind": "missing_share_count", "severity": "high",
            "observation": "The XBRL company facts do not include a period-end common share count.",
            "question": "What number of common shares outstanding does the filing report?",
            "allowed_adjustments": ["set_share_count"], "requires_adjustment": True, "data": data,
        })

    # 5. Discontinued operations reported in XBRL.
    us_gaap = (raw_edgar_data or {}).get("raw_facts", {}).get("facts", {}).get("us-gaap", {})
    for concept in DISCONTINUED_CONCEPTS:
        value = _latest_annual(us_gaap, concept, period_end)
        if value:
            signals.append({
                "kind": "discontinued_operations", "severity": "medium",
                "observation": f"XBRL reports {concept} of {value:,.0f} for {period_end}.",
                "question": "What business was discontinued, and are the prior-period figures comparable "
                            "with the current period?",
                "allowed_adjustments": [], "data": {"period_end": period_end, "value": value},
            })
            break

    order = {"high": 0, "medium": 1, "low": 2}
    signals.sort(key=lambda s: order[s["severity"]])
    for index, signal in enumerate(signals, start=1):
        signal["id"] = f"S{index}"
    return signals


def summarize_signals(signals: list[dict[str, Any]]) -> str:
    return "\n".join(f"{s['id']} [{s['severity']}] {s['kind']}: {s['observation']} Question: {s['question']}"
                     for s in signals)
