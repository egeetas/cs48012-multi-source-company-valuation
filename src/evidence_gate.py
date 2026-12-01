"""
Evidence Gate (GE)
==================
Deterministic verification of the anomaly investigator's findings (zero tokens).

A finding is accepted only if:
  - it answers a signal raised in this run
  - every quote appears verbatim in a paragraph the agent retrieved in this run
  - an adjustment is allowed for that signal, its amount is stated in the quotes,
    and it stays within limits derived from the XBRL facts

The agent decides what to investigate and how to interpret it. This gate decides
whether the cited filing text supports the numbers that reach the valuation.
"""

from __future__ import annotations

import re
from itertools import combinations

from .filing_text import FilingDocument, normalize_quote_text

MIN_QUOTE_CHARS = 25
AMOUNT_TOLERANCE = 0.005
SHARE_COUNT_RANGE = (0.8, 1.2)  # vs weighted-average basic shares, when available

_SCALED = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(trillion|billion|million|thousand)\b", re.IGNORECASE)
_NUMBER = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.,])\d+(?:\.\d+)?(?![\d,])")
_SCALES = {"trillion": 1e12, "billion": 1e9, "million": 1e6, "thousand": 1e3}


def stated_amounts(text: str) -> list[float]:
    """Numbers stated in text. Scaled amounts use their words; plain numbers also count in thousands and millions."""
    amounts = []
    scaled_spans = []
    for match in _SCALED.finditer(text):
        amounts.append(float(match.group(1).replace(",", "")) * _SCALES[match.group(2).lower()])
        scaled_spans.append(match.span(1))
    for match in _NUMBER.finditer(text):
        if any(start <= match.start() < end for start, end in scaled_spans):
            continue
        value = float(match.group(0).replace(",", ""))
        amounts.extend((value, value * 1e3, value * 1e6))  # tables are often in thousands or millions
    return amounts


def _matches(amount: float, candidates: list[float]) -> bool:
    return any(abs(candidate - amount) <= AMOUNT_TOLERANCE * abs(amount) for candidate in candidates)


def _reject(finding: dict, reason: str) -> dict:
    return {"signal_id": finding.get("signal_id"), "reason": reason, "finding": finding}


def verify_findings(findings: list[dict], signals: list[dict], document: FilingDocument,
                    retrieved_ids: set[str]) -> tuple[list[dict], list[dict]]:
    """Return (accepted findings, rejections with reasons)."""
    accepted, rejected = [], []
    signal_map = {signal["id"]: signal for signal in signals}
    answered = set()

    for finding in findings:
        signal = signal_map.get(finding.get("signal_id"))
        if signal is None:
            rejected.append(_reject(finding, "The signal_id does not match a signal raised in this run."))
            continue
        if signal["id"] in answered:
            rejected.append(_reject(finding, "Submit one finding per signal."))
            continue
        status = finding.get("status")
        if status not in ("explained", "unexplained"):
            rejected.append(_reject(finding, "Status must be 'explained' or 'unexplained'."))
            continue
        if status == "unexplained":
            answered.add(signal["id"])
            accepted.append({**finding, "evidence": [], "adjustment": None})
            continue

        evidence, reason = _verify_evidence(finding.get("evidence") or [], document, retrieved_ids)
        if reason:
            rejected.append(_reject(finding, reason))
            continue

        adjustment = finding.get("adjustment")
        if signal.get("requires_adjustment") and not adjustment:
            rejected.append(_reject(finding, "This signal is a missing input. It is explained only by the value "
                                             f"the filing states ({signal['allowed_adjustments'][0]}). "
                                             "Submit that adjustment or mark the signal unexplained."))
            continue
        if adjustment:
            reason = _verify_adjustment(adjustment, finding, signal, evidence)
            if reason:
                rejected.append(_reject(finding, reason))
                continue
            adjustment = {**adjustment, "amount": float(adjustment["amount"])}

        answered.add(signal["id"])
        accepted.append({**finding, "evidence": evidence, "adjustment": adjustment or None})

    return accepted, rejected


def _verify_evidence(items: list[dict], document: FilingDocument,
                     retrieved_ids: set[str]) -> tuple[list[dict], str]:
    if not items:
        return [], "An explained finding needs at least one quote from the filing."
    verified = []
    for item in items:
        pid = item.get("paragraph_id", "")
        # A quote may end mid-sentence: ignore closing punctuation and quotation marks the agent added.
        quote = normalize_quote_text(item.get("quote", "")).strip(" \"'").rstrip(".,;:")
        if len(quote) < MIN_QUOTE_CHARS:
            return [], f"The quote from {pid} is shorter than {MIN_QUOTE_CHARS} characters."
        paragraph = document.paragraph(pid) if pid in retrieved_ids else None
        if paragraph and quote in normalize_quote_text(paragraph["text"]):
            verified.append({"paragraph_id": pid, "section": paragraph["section"], "quote": item["quote"]})
            continue
        # Tell the agent where the text really is, if it retrieved it. The agent must resubmit the citation.
        located = [other for other in sorted(retrieved_ids)
                   if quote in normalize_quote_text((document.paragraph(other) or {}).get("text", ""))]
        if located:
            return [], f"The quote appears in paragraph {located[0]}, not {pid}. Cite {located[0]}."
        if pid not in retrieved_ids:
            return [], (f"Paragraph {pid} was not retrieved by a search or read in this run, and the quote is not "
                        "in any retrieved paragraph. Retrieve the passage first and copy the quote from the tool output.")
        return [], (f"The quote is not verbatim text from paragraph {pid} or any other retrieved paragraph. "
                    "Copy the sentence exactly as the tool output shows it.")
    return verified, ""


def _verify_adjustment(adjustment: dict, finding: dict, signal: dict, evidence: list[dict]) -> str:
    kind = adjustment.get("type")
    if kind not in signal.get("allowed_adjustments", []):
        return f"Adjustment '{kind}' is not allowed for a {signal['kind']} signal."
    try:
        amount = float(adjustment.get("amount"))
    except (TypeError, ValueError):
        return "The adjustment amount must be a number in units (USD or shares)."
    if not amount > 0:
        return "The adjustment amount must be positive."

    quoted = [value for item in evidence for value in stated_amounts(item["quote"])]
    data = signal.get("data", {})

    if kind == "exclude_non_recurring":
        if finding.get("recurring") is not False:
            return "Only an item the filing describes as non-recurring can be excluded. Set recurring to false."
        if adjustment.get("direction") not in ("add_back", "deduct"):
            return "Direction must be 'add_back' (a charge) or 'deduct' (a gain)."
        if not _matches(amount, quoted):
            return "The adjustment amount is not stated in the quoted text."
        limit = data.get("below_operating_line_total")
        if adjustment["direction"] == "add_back" and limit is not None and amount > limit:
            return (f"The add-back ({amount:,.0f}) exceeds the total between operating income and net income "
                    f"({limit:,.0f}).")
        return ""

    if kind == "set_share_count":
        sums = quoted + [a + b for a, b in combinations(quoted, 2)]
        if not _matches(amount, sums):
            return "The share count is not stated in the quoted text (as one figure or the sum of two classes)."
        if not any("share" in item["quote"].lower() for item in evidence):
            return "The quoted text for a share count must refer to shares."
        weighted = data.get("weighted_average_basic_shares")
        if weighted:
            low, high = SHARE_COUNT_RANGE
            if not low * weighted <= amount <= high * weighted:
                return (f"The share count ({amount:,.0f}) is outside {low:.0%}-{high:.0%} of weighted-average "
                        f"basic shares ({weighted:,.0f}).")
        return ""

    return f"Unsupported adjustment type '{kind}'."


def apply_adjustments(financials: dict, findings: list[dict]) -> tuple[dict, list[dict]]:
    """Return a normalized copy of the financials and the adjustments applied to it."""
    normalized = {**financials, "financials": {k: dict(v) for k, v in financials.get("financials", {}).items()}}
    fins = normalized["financials"]
    applied = []
    for finding in findings:
        adjustment = finding.get("adjustment")
        if not adjustment:
            continue
        source = ", ".join(item["paragraph_id"] for item in finding["evidence"])
        if adjustment["type"] == "exclude_non_recurring" and "net_income" in fins:
            sign = 1 if adjustment["direction"] == "add_back" else -1
            before = fins["net_income"]["value"]
            fins["net_income"]["value"] = before + sign * adjustment["amount"]
            fins["net_income"]["xbrl_concept"] = f"{fins['net_income'].get('xbrl_concept', '')} adjusted"
            shares = fins.get("weighted_average_basic_shares", {}).get("value")
            if shares and "eps_basic" in fins:
                fins["eps_basic"]["value"] = round(fins["net_income"]["value"] / shares, 4)
            applied.append({"signal_id": finding["signal_id"], "metric": "net_income", "before": before,
                            "after": fins["net_income"]["value"], "source": source})
        elif adjustment["type"] == "set_share_count":
            before = fins.get("shares_outstanding", {}).get("value")
            fins["shares_outstanding"] = {"value": adjustment["amount"], "unit": "shares",
                                          "period_end": financials.get("period_end", ""), "form": "10-K",
                                          "xbrl_concept": f"filing_text:{source}"}
            applied.append({"signal_id": finding["signal_id"], "metric": "shares_outstanding", "before": before,
                            "after": adjustment["amount"], "source": source})
    return normalized, applied
