"""Deterministic selection of comparable, source-backed financial facts."""
from datetime import date
from itertools import product
from math import isfinite


class ComparisonError(ValueError):
    """The available records cannot support a unique comparison."""


def _period(record):
    try:
        start, end = (date.fromisoformat(record[key]) for key in ("start", "end"))
    except (KeyError, TypeError, ValueError):
        return None
    # Calendar years and 52/53-week fiscal years use inclusive dates.
    if end.year != record["year"] or (end - start).days + 1 not in range(364, 372):
        return None
    return start, end


def compare(data, company, metric, earlier_year, later_year, scope):
    """Select two consecutive annual facts from the later filing or abstain."""
    if later_year != earlier_year + 1:
        raise ComparisonError("Choose consecutive fiscal years for a year-over-year comparison.")

    filings = {item["id"]: item for item in data["filings"]}
    candidates = [
        row for row in data["records"]
        if row["company"].casefold() == company.casefold()
        and row["metric"] == metric and row["scope"] == scope
    ]
    earlier = [row for row in candidates if row["year"] == earlier_year]
    later = [row for row in candidates if row["year"] == later_year]
    matches, reasons = [], set()
    if not earlier or not later:
        reasons.add("missing an annual record for the requested scope")

    for old, new in product(earlier, later):
        filing = filings.get(new["filing_id"])
        if (not filing or filing["report_year"] != later_year
                or old["filing_id"] != new["filing_id"]):
            reasons.add("records are not from the same later-year filing")
            continue
        if not old["unit"] or old["unit"] != new["unit"] or old["cik"] != new["cik"]:
            reasons.add("units or issuer identifiers do not match")
            continue
        old_period, new_period = _period(old), _period(new)
        if not old_period or not new_period or (new_period[0] - old_period[1]).days != 1:
            reasons.add("periods are not consecutive full fiscal years")
            continue
        notes = [
            note for note in data["evidence"]
            if note["filing_id"] == filing["id"]
            and {old["id"], new["id"]} <= set(note["record_ids"])
        ]
        scope_notes = [n for n in notes if n["kind"] == "scope" and n.get("scope") == scope]
        amount_notes = [n for n in notes if n["kind"] == "amounts"]
        if not scope_notes or not amount_notes:
            reasons.add("missing scope or amount evidence linked to both records")
            continue
        matches.append((old, new, filing, scope_notes + amount_notes))

    if len(matches) != 1:
        detail = "multiple supported pairs" if matches else "; ".join(sorted(reasons))
        raise ComparisonError(f"No unique comparable annual pair: {detail}.")
    old, new, filing, evidence = matches[0]
    if not all(type(row["value"]) in (int, float) and isfinite(row["value"]) for row in (old, new)):
        raise ComparisonError("Both amounts must be finite numbers.")
    if old["value"] <= 0:
        raise ComparisonError("Percentage change requires a positive earlier amount.")
    change = (new["value"] - old["value"]) / old["value"] * 100
    return old, new, filing, evidence, change
