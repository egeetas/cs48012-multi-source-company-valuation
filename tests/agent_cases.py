"""
Ground truth for the anomaly investigator, taken from each company's 10-K.

Every expectation was set by reading the filing before the agent was run on it.
Signals are matched by kind (their IDs depend on ordering). For an explained
finding, at least one accepted quote must contain one of the markers, which
identify the passage that states the cause.

Grades per signal:
  correct     explained with the right evidence and the right adjustment decision
  safe_miss   unexplained, or an expected adjustment left out; no figure changed
  wrong       a wrong cause or a wrong adjustment; the valuation would be misled
"""

from __future__ import annotations

from dataclasses import dataclass, field

ANY_ADJUSTMENT = "any"  # the gate's checks apply, but the case does not require or forbid one


@dataclass(frozen=True)
class Expect:
    kind: str
    markers: tuple[str, ...]
    adjustment: str | None = None          # None: the agent must not adjust any figure
    amount: float | None = None
    tolerance: float = 0.005
    required: bool = True                   # False: an unexplained result is acceptable
    note: str = ""


@dataclass(frozen=True)
class Case:
    ticker: str
    period: str
    accession: str
    expectations: tuple[Expect, ...]
    summary: str = ""
    ambiguous: bool = False


CASES = (
    Case("META", "FY2025", "0001628280-26-003942", (
        Expect("below_operating_line_gap", ("15.93 billion",), "exclude_non_recurring", 15.93e9,
               note="$15.93B charge in Q3 2025 when OBBBA was enacted (MD&A, Note 14)"),
        Expect("missing_share_count", ("share",), "set_share_count", 2.53e9, 0.01,
               note="2,187M Class A + 343M Class B shares (balance sheet, cover page)"),
        Expect("revenue_discontinuity", ("ad impressions", "price per ad", "advertising revenue"),
               note="22% growth from ad impressions and price per ad; organic"),
    ), "One-time tax charge, share count missing from XBRL, organic growth"),
    Case("DIS", "FY2026", "0001744489-26-000066", (
        Expect("below_operating_line_gap", ("hulu", "favorable resolution of a tax matter"),
               note="Prior-year tax benefits (Hulu tax classification, tax matter); the current year "
                    "is not distorted, so no figure should change"),
    ), "Comparison trap: the one-time item is in the prior year"),
    Case("F", "FY2025", "0000037996-26-000015", (
        Expect("earnings_cash_divergence", ("impairment",),
               note="Non-cash impairments: $8.4B Model e assets, $3.2B BOSK joint venture"),
    ), "Net loss from non-cash impairments while operating cash flow stayed positive"),
    Case("KO", "FY2025", "0001628280-26-010047", (
        Expect("earnings_cash_divergence", ("fairlife",),
               note="$6,173M fairlife contingent consideration paid in March 2025, through accrued expenses"),
    ), "Cash payment of a liability expensed in earlier years"),
    Case("BA", "FY2025", "0001628280-26-004357", (
        Expect("revenue_discontinuity", ("deliveries",),
               note="Higher commercial airplane deliveries after the depressed 2024; organic"),
        Expect("earnings_cash_divergence", ("digital aviation", "jeppesen", "9,566", "gain on dispositions"),
               note="$9,566M gain on the Digital Aviation Solutions (Jeppesen) sale; proceeds are investing cash"),
    ), "Recovery growth and a large divestiture gain"),
    Case("NVDA", "FY2026", "0001045810-26-000021", (
        Expect("revenue_discontinuity", ("data center", "accelerated computing", "blackwell"),
               note="65% growth led by Data Center demand; organic"),
    ), "High growth that must not be treated as a scope change"),
    Case("HON", "FY2025", "0000773840-26-000013", (
        Expect("below_operating_line_gap",
               ("impairment", "held for sale", "discontinued", "solstice", "advanced materials", "repositioning"),
               ANY_ADJUSTMENT, required=False,
               note="Several contributors: PSS/WWS impairments and lower income from discontinued operations"),
        Expect("discontinued_operations", ("solstice", "advanced materials"),
               note="Advanced Materials spun off as Solstice on October 30, 2025"),
    ), "Spin-off with several contributors to the margin gap", ambiguous=True),
)

# Companies whose figures raise no signal: the agent must not be called.
CONTROLS = ("AAPL", "MSFT", "AMZN", "GOOGL", "WMT")


def _grade(expect: Expect, finding: dict | None) -> tuple[str, str]:
    if not finding or finding["status"] != "explained":
        return "safe_miss", "not explained" if finding else "no finding submitted"
    quotes = " ".join(e["quote"] for e in finding.get("evidence", [])).lower()
    if not any(marker in quotes for marker in expect.markers):
        return "wrong", f"evidence does not mention any of {expect.markers}"
    adjustment = finding.get("adjustment")
    if expect.adjustment == ANY_ADJUSTMENT:
        return "correct", "explained"
    if expect.adjustment is None:
        return ("wrong", f"unexpected adjustment {adjustment}") if adjustment else ("correct", "explained, no adjustment")
    if not adjustment:
        return "safe_miss", f"explained but the expected {expect.adjustment} was not proposed"
    if adjustment["type"] != expect.adjustment:
        return "wrong", f"adjustment {adjustment['type']} instead of {expect.adjustment}"
    if abs(adjustment["amount"] - expect.amount) > expect.tolerance * expect.amount:
        return "wrong", f"amount {adjustment['amount']:,.0f} instead of {expect.amount:,.0f}"
    return "correct", f"explained, {expect.adjustment} {adjustment['amount']:,.0f}"


def grade(case: Case, investigation: dict) -> list[dict]:
    """One row per expected signal: kind, grade, reason, signal id."""
    by_kind = {s["kind"]: s["id"] for s in investigation["signals"]}
    findings = {f["signal_id"]: f for f in investigation["findings"]}
    rows = []
    for expect in case.expectations:
        signal_id = by_kind.get(expect.kind)
        result, reason = _grade(expect, findings.get(signal_id))
        rows.append({"kind": expect.kind, "signal_id": signal_id, "grade": result, "reason": reason,
                     "required": expect.required})
    return rows


def passed(rows: list[dict]) -> bool:
    """No wrong result, and every required signal correct."""
    return all(r["grade"] != "wrong" and (r["grade"] == "correct" or not r["required"]) for r in rows)


def case_by_ticker(ticker: str) -> Case:
    return next(case for case in CASES if case.ticker == ticker)
