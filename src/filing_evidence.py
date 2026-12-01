"""Scoped filing excerpts for evidence-driven valuation scenarios."""

import re


META_FY2025_FILING = {
    "cik": "0001326801",
    "period_end": "2025-12-31",
    "accession": "0001628280-26-003942",
    "url": "https://www.sec.gov/Archives/edgar/data/1326801/000162828026003942/meta-20251231.htm",
}


# Curated from SEC EDGAR for the progress case. The search tool works on this
# small local index so the demo and its control share the same source passages.
FILING_INDEX = ({
    **META_FY2025_FILING,
    "id": "META-2025-10K-N14-TAX",
    "section": "Note 14. Income Taxes",
    "quote": "We recorded a $15.93 billion charge in the third quarter of 2025",
    "summary": "Meta attributes the discrete income-tax charge to the enactment of OBBBA.",
    "amount_usd": 15_930_000_000,
    "keywords": ("tax", "taxes", "charge", "obbba", "camt", "deferred", "allowance"),
},)

BALANCE_SHEET_SHARES = ({
    **META_FY2025_FILING,
    "section": "Consolidated Balance Sheets",
    "class_a_shares": 2_187_000_000,
    "class_b_shares": 343_000_000,
},)


def _matching_filing_records(financials: dict, submissions: dict, records: tuple) -> list[dict]:
    recent = submissions.get("filings", {}).get("recent", {})
    filings = set(zip(recent.get("form", []), recent.get("reportDate", []),
                      recent.get("accessionNumber", [])))
    return [
        entry for entry in records
        if entry["cik"] == financials.get("cik")
        and entry["period_end"] == financials.get("period_end")
        and ("10-K", entry["period_end"], entry["accession"]) in filings
    ]


def evidence_for_filing(financials: dict, submissions: dict) -> list[dict]:
    return _matching_filing_records(financials, submissions, FILING_INDEX)


def balance_sheet_share_count(financials: dict, submissions: dict) -> dict | None:
    """Use balance sheet share classes only for the matching annual filing."""
    matches = _matching_filing_records(financials, submissions, BALANCE_SHEET_SHARES)
    if not matches:
        return None
    source = matches[0]
    return {
        "value": source["class_a_shares"] + source["class_b_shares"],
        "unit": "shares",
        "period_end": source["period_end"],
        "form": "10-K",
        "xbrl_concept": "10-K balance sheet: Class A + Class B",
        "source_url": source["url"],
        "source_section": source["section"],
        "source_accession": source["accession"],
    }


def search_evidence(query: str, evidence: list[dict]) -> list[dict]:
    words = set(re.findall(r"[a-z]+", query.lower()))
    return [entry for entry in evidence if words.intersection(entry["keywords"])]


def tax_charge_inputs(source: dict, fins: dict) -> dict:
    """Check whether the filing charge can be reconciled with the annual XBRL inputs."""
    inputs = [fins.get(key, {}) for key in ("net_income", "income_tax_expense", "weighted_average_basic_shares")]
    if any(metric.get("period_end") != source["period_end"] for metric in inputs):
        return {"error": "The filing and XBRL financial inputs must cover the same annual period."}

    net_income, tax_expense, shares = (metric["value"] for metric in inputs)
    amount = source["amount_usd"]
    if shares <= 0 or not 0 < amount <= tax_expense:
        return {"error": "The reported tax provision or EPS share denominator does not support this scenario."}

    return {"amount_usd": amount, "scenario_eps": (net_income + amount) / shares}


def tax_charge_sensitivity(plan: dict, financials: dict, evidence: list[dict], reported_pe: dict) -> dict:
    """Run the cited charge-exclusion scenario using same-period XBRL facts."""
    evidence_id = plan.get("filing_evidence_id")
    if not evidence_id:
        return {}
    source = next((entry for entry in evidence if entry["id"] == evidence_id), None)
    if source is None or not reported_pe:
        return {"error": "The sensitivity requires matching filing evidence and a computed P/E result."}

    inputs = tax_charge_inputs(source, financials["financials"])
    if "error" in inputs:
        return inputs
    scenario_eps = inputs["scenario_eps"]
    multiple = reported_pe["multiple_used"]
    return {
        "source": source,
        "rationale": plan.get("filing_evidence_rationale", ""),
        "reported_basic_eps": reported_pe["basis_value"],
        "scenario_basic_eps": round(scenario_eps, 2),
        "multiple": multiple,
        "reported_implied_value": reported_pe["implied_share_price"],
        "scenario_implied_value": round(scenario_eps * multiple, 2),
    }
