"""
SEC EDGAR Client
=================
Deterministic tool #1: Fetches XBRL facts and 10-K documents from SEC EDGAR.

Zero tokens — pure HTTP + JSON parsing.
Implements rate limiting (≤10 req/s), on-disk cache, and retry with backoff.

Endpoints:
  - Company tickers: sec.gov/files/company_tickers.json
  - Company facts:   data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json
  - Submissions:     data.sec.gov/submissions/CIK{cik}.json
"""

import json
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx

# SEC requires a valid User-Agent header — set via environment variable
_default_ua = "CS48012-ValuationAgent student@university.edu"
EDGAR_HEADERS = {
    "User-Agent": os.environ.get("EDGAR_USER_AGENT", _default_ua),
    "Accept": "application/json",
}

COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"

CACHE_DIR = Path(__file__).parent.parent / "data"
CACHE_SUFFIX = "_edgar_cache.json"


def normalize_ticker(ticker: str) -> str:
    symbol = ticker.strip().upper().replace(".", "-")
    if not re.fullmatch(r"[A-Z0-9]+(?:-[A-Z0-9]+)*", symbol):
        raise ValueError("Enter a valid ticker symbol, such as MSFT or BRK.B.")
    return symbol


def cached_tickers() -> list[str]:
    return sorted(
        path.name.removesuffix(CACHE_SUFFIX).upper()
        for path in CACHE_DIR.glob(f"*{CACHE_SUFFIX}")
        if path.is_file()
    )

# Well-known tickers for offline/demo resolution
KNOWN_TICKERS = {
    "AAPL": {"cik": "0000320193", "name": "Apple Inc"},
    "MSFT": {"cik": "0000789019", "name": "Microsoft Corp"},
    "GOOGL": {"cik": "0001652044", "name": "Alphabet Inc"},
    "AMZN": {"cik": "0001018724", "name": "Amazon Com Inc"},
    "TSLA": {"cik": "0001318605", "name": "Tesla Inc"},
    "META": {"cik": "0001326801", "name": "Meta Platforms Inc"},
    "NVDA": {"cik": "0001045810", "name": "Nvidia Corp"},
}


class EdgarClient:
    """
    SEC EDGAR XBRL API client.
    Deterministic: no LLM involvement, all data processing is code.
    In DEMO_MODE, uses only cached data — no network calls.
    """

    def __init__(self, *, demo_mode: bool | None = None):
        if demo_mode is None:
            demo_mode = os.getenv("DEMO_MODE", "false").lower() == "true"
        self._demo = demo_mode
        if not self._demo:
            self.client = httpx.Client(headers=EDGAR_HEADERS, timeout=30.0, follow_redirects=True)
        else:
            self.client = None
        self._ticker_map: dict[str, dict] = {}
        self._last_request_time = 0.0
        self._min_interval = 0.1  # 10 req/s rate limit

    def _rate_limit(self):
        """Enforce SEC EDGAR rate limit: ≤10 requests/second."""
        now = time.time()
        elapsed = now - self._last_request_time
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_request_time = time.time()

    def _fetch(self, url: str, retries: int = 2) -> dict[str, Any] | None:
        """HTTP GET with rate limiting and retry. Returns None in demo mode."""
        if self._demo:
            return None
        for attempt in range(retries + 1):
            self._rate_limit()
            try:
                resp = self.client.get(url)
                resp.raise_for_status()
                return resp.json()
            except Exception:
                if attempt < retries:
                    time.sleep(1.0 * (attempt + 1))  # backoff
                continue
        return None

    def _load_cache(self, ticker: str) -> dict[str, Any] | None:
        """Load cached EDGAR data."""
        path = CACHE_DIR / f"{normalize_ticker(ticker).lower()}{CACHE_SUFFIX}"
        if path.exists():
            with open(path) as f:
                return json.load(f)
        return None

    def _save_cache(self, ticker: str, data: dict):
        """Save EDGAR data to cache."""
        CACHE_DIR.mkdir(exist_ok=True)
        path = CACHE_DIR / f"{normalize_ticker(ticker).lower()}{CACHE_SUFFIX}"
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)

    def resolve_ticker(self, ticker: str) -> dict[str, str]:
        """Convert ticker → CIK + company name."""
        ticker = normalize_ticker(ticker)

        # 1. Check well-known tickers (always works, demo or live)
        if ticker in KNOWN_TICKERS:
            return KNOWN_TICKERS[ticker]

        # 2. Try cache
        cached = self._load_cache(ticker)
        if cached and "cik" in cached:
            return {"cik": cached["cik"], "name": cached.get("company_name", "")}

        # 3. In demo mode, don't hit network
        if self._demo:
            available = ", ".join(cached_tickers()) or "none"
            raise ValueError(f"No cached EDGAR data for {ticker}. Demo tickers: {available}.")

        # 4. Fetch ticker map from SEC
        if not self._ticker_map:
            data = self._fetch(COMPANY_TICKERS_URL)
            if data is None:
                raise ValueError(f"SEC EDGAR ticker lookup is unavailable for {ticker}. Try live mode again later.")
            for entry in data.values():
                t = normalize_ticker(entry["ticker"])
                self._ticker_map[t] = {
                    "cik": str(entry["cik_str"]).zfill(10),
                    "name": entry["title"],
                }

        if ticker in self._ticker_map:
            return self._ticker_map[ticker]

        raise ValueError(f"Ticker '{ticker}' not found")

    def fetch_company_facts(self, ticker: str) -> dict[str, Any]:
        """Fetch XBRL company facts (all financial data)."""
        info = self.resolve_ticker(ticker)
        facts = self._fetch(COMPANY_FACTS_URL.format(cik=info["cik"]))
        if facts:
            return facts
        # Fallback to cache
        cached = self._load_cache(ticker)
        if cached and "raw_facts" in cached:
            return cached["raw_facts"]
        return {}

    def fetch_submissions(self, ticker: str) -> dict[str, Any]:
        """Fetch filing submissions metadata."""
        info = self.resolve_ticker(ticker)
        subs = self._fetch(SUBMISSIONS_URL.format(cik=info["cik"]))
        if subs:
            return subs
        return {}

    def fetch_all(self, ticker: str) -> dict[str, Any]:
        """
        Fetch all data for a ticker — the primary entry point.
        Returns raw EDGAR data with facts and submissions.
        In demo mode, only uses cached data.
        """
        ticker = normalize_ticker(ticker)

        # In demo mode, go straight to cache
        if self._demo:
            cached = self._load_cache(ticker)
            if cached:
                cached["data_source"] = "SEC EDGAR Cached Data (Demo Mode)"
                return cached
            available = ", ".join(cached_tickers()) or "none"
            raise ValueError(f"No cached EDGAR data for {ticker}. Demo tickers: {available}.")

        info = self.resolve_ticker(ticker)
        facts = self._fetch(COMPANY_FACTS_URL.format(cik=info["cik"]))
        submissions = self._fetch(SUBMISSIONS_URL.format(cik=info["cik"]))

        if facts and submissions:
            result = {
                "ticker": ticker,
                "company_name": info["name"],
                "cik": info["cik"],
                "data_source": "SEC EDGAR Live API",
                "raw_facts": facts,
                "submissions": submissions,
            }
            self._save_cache(ticker, result)
            return result

        # Fallback to cache
        cached = self._load_cache(ticker)
        if cached:
            cached["data_source"] = "SEC EDGAR Cached Data"
            return cached

        raise ValueError(f"Cannot fetch data for {ticker}: EDGAR unreachable, no cache")
