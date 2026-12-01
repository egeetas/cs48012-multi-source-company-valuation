"""Historical snapshots transcribed from the linked SEC annual filings."""

import json
from pathlib import Path

from .tools import UNIT_MAP


_SNAPSHOT_PATH = Path(__file__).resolve().parent.parent / "data" / "sec_distress_fy2024.json"


def annual_case_options() -> dict[tuple[str, str], str]:
    cases = json.loads(_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    return {(ticker, case["period_end"]): f"{case['company_name']} ({ticker}) · FY{case['period_end'][:4]}"
            for ticker, case in cases.items()}


def load_annual_case(ticker: str, period_end: str) -> dict:
    cases = json.loads(_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    case = cases.get(ticker)
    if not case or case["period_end"] != period_end:
        raise ValueError(f"No SEC annual snapshot for {ticker} ending {period_end}.")

    amounts = case["amounts_usd_millions"]
    values = {key: value * 1_000_000 for key, value in amounts.items()}
    values["free_cash_flow"] = values["operating_cash_flow"] - values["capital_expenditures"]
    for key in ("eps_basic", "shares_outstanding"):
        if key in case:
            values[key] = case[key]
    financials = {key: {"value": value, "period_end": period_end, "form": "10-K",
                        "unit": UNIT_MAP.get(key, "USD")} for key, value in values.items()}
    return {
        "ticker": ticker,
        "company_name": case["company_name"],
        "period_end": period_end,
        "data_source": "SEC Form 10-K snapshot",
        "source_url": case["source_url"],
        "financials": financials,
    }
