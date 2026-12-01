from src import edgar_client
from src.filing_evidence import balance_sheet_share_count
from src.tools import compute_multiples, normalize_xbrl


def test_balance_sheet_share_count_requires_report_period_and_accession():
    financials = {"cik": "0001326801", "period_end": "2025-12-31"}
    recent = {"form": ["10-K"], "reportDate": ["2025-12-31"], "accessionNumber": ["0001628280-26-003942"]}
    submissions = {"filings": {"recent": recent}}
    assert balance_sheet_share_count(financials, submissions)["value"] == 2_530_000_000
    assert balance_sheet_share_count({**financials, "period_end": "2026-12-31"}, submissions) is None
    recent["accessionNumber"] = ["different-filing"]
    assert balance_sheet_share_count(financials, submissions) is None


def test_uncached_share_class_ticker_resolves_through_sec(monkeypatch):
    client = edgar_client.EdgarClient(demo_mode=False)
    try:
        def fetch(url):
            assert url == edgar_client.COMPANY_TICKERS_URL
            return {"0": {"ticker": "BRK-B", "cik_str": 1067983, "title": "Berkshire Hathaway"}}

        monkeypatch.setattr(client, "_load_cache", lambda ticker: None)
        monkeypatch.setattr(client, "_fetch", fetch)
        assert client.resolve_ticker(" brk.b ")["cik"] == "0001067983"
    finally:
        client.client.close()


def test_normalizer_uses_dei_share_count_when_gaap_count_is_missing():
    facts = {"facts": {"dei": {"EntityCommonStockSharesOutstanding": {"units": {
        "shares": [{"val": 123, "form": "10-K", "end": "2025-12-31"}],
    }}}}}
    shares = normalize_xbrl(facts)["financials"]["shares_outstanding"]

    assert shares["value"] == 123
    assert shares["xbrl_concept"] == "dei:EntityCommonStockSharesOutstanding"


def test_missing_shares_still_allows_enterprise_value():
    financials = {"revenue": {"value": 100}, "stockholders_equity": {"value": 50}}

    sales = compute_multiples(financials, "ev_sales")
    assert sales["implied_enterprise_value"] == 800
    assert "implied_per_share" not in sales
    assert "error" in compute_multiples(financials, "pb_vs_roe")
