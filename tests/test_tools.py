"""
Tests for Deterministic Tools (tools.py)
==========================================
8 tools + 3 gates — all zero-token, pure Python.
These tests verify the core financial logic works correctly.
"""

import pytest
from src.tools import (
    normalize_xbrl,
    detect_anomalies,
    compute_dcf,
    compute_multiples,
    compute_ratios,
    gate_g1_validate,
    gate_g2_verify,
    gate_g3_verify,
    baseline_valuation,
    get_metric_history,
)


# ─── Fixtures ─────────────────────────────────────────────────

@pytest.fixture
def sample_financials():
    """Realistic financial data for Apple-like company."""
    return {
        "ticker": "TEST",
        "company_name": "Test Corp",
        "financials": {
            "revenue":              {"value": 400_000_000_000, "unit": "USD", "period_end": "2024-09-28"},
            "cost_of_revenue":      {"value": 220_000_000_000, "unit": "USD", "period_end": "2024-09-28"},
            "gross_profit":         {"value": 180_000_000_000, "unit": "USD", "period_end": "2024-09-28"},
            "operating_income":     {"value": 120_000_000_000, "unit": "USD", "period_end": "2024-09-28"},
            "net_income":           {"value": 100_000_000_000, "unit": "USD", "period_end": "2024-09-28"},
            "total_assets":         {"value": 350_000_000_000, "unit": "USD", "period_end": "2024-09-28"},
            "total_liabilities":    {"value": 250_000_000_000, "unit": "USD", "period_end": "2024-09-28"},
            "stockholders_equity":  {"value": 100_000_000_000, "unit": "USD", "period_end": "2024-09-28"},
            "cash_and_equivalents": {"value":  30_000_000_000, "unit": "USD", "period_end": "2024-09-28"},
            "total_debt":           {"value":  80_000_000_000, "unit": "USD", "period_end": "2024-09-28"},
            "operating_cash_flow":  {"value": 120_000_000_000, "unit": "USD", "period_end": "2024-09-28"},
            "capital_expenditures": {"value":  10_000_000_000, "unit": "USD", "period_end": "2024-09-28"},
            "free_cash_flow":       {"value": 110_000_000_000, "unit": "USD", "period_end": "2024-09-28"},
            "shares_outstanding":   {"value":  15_000_000_000, "unit": "shares", "period_end": "2024-09-28"},
            "eps_basic":            {"value": 6.67, "unit": "USD/shares", "period_end": "2024-09-28"},
            "research_and_development": {"value": 30_000_000_000, "unit": "USD", "period_end": "2024-09-28"},
        },
    }


@pytest.fixture
def sample_historical():
    """5-year historical data for growth analysis."""
    return {
        "revenue": [
            {"period_end": "2020-09-26", "value": 275_000_000_000},
            {"period_end": "2021-09-25", "value": 366_000_000_000},
            {"period_end": "2022-09-24", "value": 394_000_000_000},
            {"period_end": "2023-09-30", "value": 383_000_000_000},
            {"period_end": "2024-09-28", "value": 400_000_000_000},
        ],
        "net_income": [
            {"period_end": "2020-09-26", "value": 57_000_000_000},
            {"period_end": "2021-09-25", "value": 95_000_000_000},
            {"period_end": "2022-09-24", "value": 100_000_000_000},
            {"period_end": "2023-09-30", "value": 97_000_000_000},
            {"period_end": "2024-09-28", "value": 100_000_000_000},
        ],
    }


@pytest.fixture
def broken_financials():
    """Financials where A ≠ L + E (should fail G1)."""
    return {
        "financials": {
            "revenue":             {"value": 100_000_000, "unit": "USD"},
            "net_income":          {"value":  10_000_000, "unit": "USD"},
            "total_assets":        {"value": 500_000_000, "unit": "USD"},
            "total_liabilities":   {"value": 200_000_000, "unit": "USD"},
            "stockholders_equity": {"value": 100_000_000, "unit": "USD"},  # 200+100=300 ≠ 500
            "operating_cash_flow": {"value":  15_000_000, "unit": "USD"},
            "shares_outstanding":  {"value":   1_000_000, "unit": "shares"},
        },
    }


# ═══════════════════════════════════════════════════════════════
# TEST GROUP 1: DCF Engine
# ═══════════════════════════════════════════════════════════════

class TestComputeDCF:
    """Test the DCF valuation engine — core financial math."""

    def test_basic_dcf(self):
        """DCF with standard inputs should produce valid results."""
        result = compute_dcf(
            free_cash_flow=100_000_000_000,
            growth_rate=0.10,
            discount_rate=0.09,
            terminal_growth_rate=0.025,
            shares_outstanding=15_000_000_000,
        )
        assert "enterprise_value" in result
        assert result["enterprise_value"] > 0
        assert result["equity_value_per_share"] > 0
        assert len(result["projected_cash_flows"]) == 5

    def test_dcf_projected_cash_flows_grow(self):
        """Each year's projected FCF should be higher than the previous."""
        result = compute_dcf(
            free_cash_flow=100_000_000_000,
            growth_rate=0.10,
            discount_rate=0.09,
            terminal_growth_rate=0.025,
            shares_outstanding=15_000_000_000,
        )
        fcfs = [cf["projected_fcf"] for cf in result["projected_cash_flows"]]
        for i in range(1, len(fcfs)):
            assert fcfs[i] > fcfs[i - 1], "Projected FCF should grow each year"

    def test_dcf_present_values_decrease(self):
        """Present values should decrease over time (time value of money)."""
        result = compute_dcf(
            free_cash_flow=100_000_000_000,
            growth_rate=0.05,
            discount_rate=0.10,
            terminal_growth_rate=0.025,
            shares_outstanding=15_000_000_000,
        )
        pvs = [cf["present_value"] for cf in result["projected_cash_flows"]]
        for i in range(1, len(pvs)):
            assert pvs[i] < pvs[i - 1], "Present value should decrease (discount effect dominates)"

    def test_dcf_invalid_discount_rate(self):
        """Discount rate ≤ terminal growth should return error."""
        result = compute_dcf(
            free_cash_flow=100_000_000_000,
            growth_rate=0.10,
            discount_rate=0.02,          # less than terminal
            terminal_growth_rate=0.025,
            shares_outstanding=15_000_000_000,
        )
        assert "error" in result

    def test_dcf_zero_shares(self):
        """Zero shares should return error."""
        result = compute_dcf(
            free_cash_flow=100_000_000_000,
            growth_rate=0.10,
            discount_rate=0.09,
            terminal_growth_rate=0.025,
            shares_outstanding=0,
        )
        assert "error" in result

    def test_dcf_higher_growth_means_higher_value(self):
        """Higher growth rate should produce higher per-share value."""
        low_growth = compute_dcf(100e9, 0.05, 0.10, 0.025, 15e9)
        high_growth = compute_dcf(100e9, 0.15, 0.10, 0.025, 15e9)
        assert high_growth["equity_value_per_share"] > low_growth["equity_value_per_share"]

    def test_dcf_higher_discount_means_lower_value(self):
        """Higher discount rate should produce lower per-share value."""
        low_disc = compute_dcf(100e9, 0.10, 0.08, 0.025, 15e9)
        high_disc = compute_dcf(100e9, 0.10, 0.15, 0.025, 15e9)
        assert low_disc["equity_value_per_share"] > high_disc["equity_value_per_share"]


# ═══════════════════════════════════════════════════════════════
# TEST GROUP 2: Anomaly Detection
# ═══════════════════════════════════════════════════════════════

class TestAnomalyDetection:
    """Test the anomaly scanner — detects financial outliers."""

    def test_no_anomalies_healthy_company(self, sample_financials, sample_historical):
        """Healthy financials should produce zero anomalies."""
        anomalies = detect_anomalies(sample_financials, sample_historical)
        # May have some minor ones but no high severity
        high = [a for a in anomalies if a.get("severity") == "high"]
        assert len(high) == 0

    def test_negative_equity_detected(self):
        """Negative stockholders' equity should trigger high-severity anomaly."""
        fins = {
            "financials": {
                "stockholders_equity": {"value": -50_000_000},
                "revenue": {"value": 100_000_000},
                "operating_income": {"value": 10_000_000},
                "research_and_development": {"value": 5_000_000},
            },
        }
        anomalies = detect_anomalies(fins, {})
        eq_anomalies = [a for a in anomalies if a["metric"] == "stockholders_equity"]
        assert len(eq_anomalies) == 1
        assert eq_anomalies[0]["severity"] == "high"

    def test_revenue_spike_detected(self):
        """Revenue growth >50% YoY should be flagged."""
        historical = {
            "revenue": [
                {"period_end": "2023-01-01", "value": 100_000_000},
                {"period_end": "2024-01-01", "value": 200_000_000},  # 100% jump
            ],
        }
        anomalies = detect_anomalies({"financials": {}}, historical)
        rev_anomalies = [a for a in anomalies if a["metric"] == "revenue"]
        assert len(rev_anomalies) >= 1
        assert "spike" in rev_anomalies[0]["description"].lower()

    def test_revenue_drop_detected(self):
        """Revenue drop >50% YoY should be flagged."""
        historical = {
            "revenue": [
                {"period_end": "2023-01-01", "value": 200_000_000},
                {"period_end": "2024-01-01", "value": 50_000_000},  # 75% drop
            ],
        }
        anomalies = detect_anomalies({"financials": {}}, historical)
        rev_anomalies = [a for a in anomalies if a["metric"] == "revenue"]
        assert len(rev_anomalies) >= 1
        assert "drop" in rev_anomalies[0]["description"].lower()

    def test_high_rd_flagged(self):
        """R&D intensity >25% of revenue should be flagged."""
        fins = {
            "financials": {
                "revenue": {"value": 100_000_000},
                "research_and_development": {"value": 30_000_000},  # 30%
                "stockholders_equity": {"value": 50_000_000},
                "operating_income": {"value": 10_000_000},
            },
        }
        anomalies = detect_anomalies(fins, {})
        rd_anomalies = [a for a in anomalies if a["metric"] == "rd_intensity"]
        assert len(rd_anomalies) == 1


# ═══════════════════════════════════════════════════════════════
# TEST GROUP 3: Financial Ratios
# ═══════════════════════════════════════════════════════════════

class TestComputeRatios:
    """Test the ratio calculator — arithmetic correctness."""

    def test_margins_computed(self, sample_financials):
        """Should compute gross, operating, net margins."""
        ratios = compute_ratios(sample_financials)
        assert "gross_margin" in ratios
        assert "operating_margin" in ratios
        assert "net_profit_margin" in ratios
        # Verify values: gross = 180B/400B = 45%
        assert ratios["gross_margin"] == 45.0
        assert ratios["operating_margin"] == 30.0
        assert ratios["net_profit_margin"] == 25.0

    def test_roe_computed(self, sample_financials):
        """ROE = net_income / equity = 100B / 100B = 100%."""
        ratios = compute_ratios(sample_financials)
        assert ratios["roe"] == 100.0

    def test_debt_to_equity(self, sample_financials):
        """D/E = total_liabilities / equity = 250B / 100B = 2.5."""
        ratios = compute_ratios(sample_financials)
        assert ratios["debt_to_equity"] == 2.5

    def test_empty_financials(self):
        """Empty data should return empty ratios (no crash)."""
        ratios = compute_ratios({"financials": {}})
        assert isinstance(ratios, dict)


# ═══════════════════════════════════════════════════════════════
# TEST GROUP 4: Multiples Valuation
# ═══════════════════════════════════════════════════════════════

class TestComputeMultiples:
    """Test comparable multiples engine."""

    def test_pe_ratio(self, sample_financials):
        """PE ratio should produce valid per-share price."""
        result = compute_multiples(sample_financials, method="pe_ratio")
        assert "implied_share_price" in result
        # 6.67 EPS × 25 PE = 166.75
        assert result["implied_share_price"] == pytest.approx(166.75, rel=0.01)

    def test_ev_sales(self, sample_financials):
        """EV/Sales should produce valid enterprise value."""
        result = compute_multiples(sample_financials, method="ev_sales")
        assert "implied_enterprise_value" in result
        assert result["implied_enterprise_value"] > 0

    def test_pb_vs_roe(self, sample_financials):
        """P/B vs ROE should produce valid share price."""
        result = compute_multiples(sample_financials, method="pb_vs_roe")
        assert "implied_share_price" in result
        assert result["roe"] == pytest.approx(100.0, rel=0.01)


# ═══════════════════════════════════════════════════════════════
# TEST GROUP 5: Gate G1 — Schema & Balance Sheet Identity
# ═══════════════════════════════════════════════════════════════

class TestGateG1:
    """Gate G1: schema completeness + A = L + E identity check."""

    def test_valid_data_passes(self, sample_financials):
        """Valid financials (A = L + E) should pass G1."""
        violations = gate_g1_validate(sample_financials)
        # Check no errors (warnings OK)
        errors = [v for v in violations if v["severity"] == "error"]
        assert len(errors) == 0

    def test_missing_field_detected(self):
        """Missing required fields should be caught."""
        fins = {"financials": {"revenue": {"value": 100}}}
        violations = gate_g1_validate(fins)
        assert len(violations) > 0
        # At least net_income, total_assets etc should be missing
        missing = [v for v in violations if v["check"] == "required_field"]
        assert len(missing) >= 5

    def test_balance_sheet_mismatch(self, broken_financials):
        """A ≠ L + E should trigger violation."""
        violations = gate_g1_validate(broken_financials)
        identity_violations = [v for v in violations if v["check"] == "balance_sheet_identity"]
        assert len(identity_violations) == 1


# ═══════════════════════════════════════════════════════════════
# TEST GROUP 6: Gate G2 — Assumption Verifier
# ═══════════════════════════════════════════════════════════════

class TestGateG2:
    """Gate G2: assumption bounds & consistency checks."""

    def test_valid_assumptions_pass(self, sample_financials, sample_historical):
        """Reasonable assumptions should pass G2."""
        assumptions = {
            "growth_rate": 0.08,
            "discount_rate": 0.10,
            "terminal_growth_rate": 0.025,
        }
        violations = gate_g2_verify(assumptions, sample_financials, sample_historical)
        errors = [v for v in violations if v["severity"] == "error"]
        assert len(errors) == 0

    def test_terminal_growth_too_high(self, sample_financials, sample_historical):
        """Terminal growth > 4% should be rejected."""
        assumptions = {
            "growth_rate": 0.08,
            "discount_rate": 0.10,
            "terminal_growth_rate": 0.06,  # Too high!
        }
        violations = gate_g2_verify(assumptions, sample_financials, sample_historical)
        terminal = [v for v in violations if v["check"] == "terminal_growth"]
        assert len(terminal) == 1
        assert terminal[0]["severity"] == "error"

    def test_discount_rate_too_low(self, sample_financials, sample_historical):
        """Discount rate < 5% should be rejected."""
        assumptions = {
            "growth_rate": 0.08,
            "discount_rate": 0.03,  # Too low!
            "terminal_growth_rate": 0.025,
        }
        violations = gate_g2_verify(assumptions, sample_financials, sample_historical)
        disc = [v for v in violations if v["check"] == "discount_rate_bounds"]
        assert len(disc) == 1

    def test_discount_rate_too_high(self, sample_financials, sample_historical):
        """Discount rate > 25% should be rejected."""
        assumptions = {
            "growth_rate": 0.08,
            "discount_rate": 0.30,  # Too high!
            "terminal_growth_rate": 0.025,
        }
        violations = gate_g2_verify(assumptions, sample_financials, sample_historical)
        disc = [v for v in violations if v["check"] == "discount_rate_bounds"]
        assert len(disc) == 1

    def test_discount_below_terminal(self, sample_financials, sample_historical):
        """Discount rate ≤ terminal growth should be caught."""
        assumptions = {
            "growth_rate": 0.08,
            "discount_rate": 0.02,
            "terminal_growth_rate": 0.025,
        }
        violations = gate_g2_verify(assumptions, sample_financials, sample_historical)
        checks = [v["check"] for v in violations]
        assert "discount_exceeds_terminal" in checks


# ═══════════════════════════════════════════════════════════════
# TEST GROUP 7: Gate G3 — Report Verification
# ═══════════════════════════════════════════════════════════════

class TestGateG3:
    """Gate G3: report number verification."""

    def test_valid_report_passes(self, sample_financials):
        """Non-empty report should pass G3."""
        report = "DCF Value: $219.93 per share. Enterprise Value: $3.2T."
        valuation = {"equity_value_per_share": 219.93, "enterprise_value": 3_200_000_000_000}
        violations = gate_g3_verify(report, valuation, sample_financials)
        assert len(violations) == 0

    def test_empty_report_fails(self, sample_financials):
        """Empty report should fail G3."""
        violations = gate_g3_verify("", {}, sample_financials)
        assert len(violations) == 1
        assert violations[0]["check"] == "empty_report"


# ═══════════════════════════════════════════════════════════════
# TEST GROUP 8: Baseline Valuation (System A — no LLM)
# ═══════════════════════════════════════════════════════════════

class TestBaselineValuation:
    """Test the code-only baseline — no LLM involved."""

    def test_baseline_produces_result(self, sample_financials, sample_historical):
        """Baseline should produce valid per-share value."""
        result = baseline_valuation(sample_financials, sample_historical)
        assert "equity_value_per_share" in result
        assert result["equity_value_per_share"] > 0
        assert result["method"] == "baseline_code_only"

    def test_baseline_uses_conservative_growth(self, sample_financials, sample_historical):
        """Baseline should fade growth (0.7× CAGR)."""
        result = baseline_valuation(sample_financials, sample_historical)
        growth = float(result["assumptions_used"]["growth_rate"].replace("%", "")) / 100
        # Historical CAGR ≈ 9.8%, faded = 6.9%
        assert growth < 0.10, "Baseline should use conservative faded growth"
        assert growth > 0.03, "But not unreasonably low"


def test_latest_annual_uses_the_tag_with_the_newest_year_and_skips_quarters():
    """Companies switch XBRL tags (Boeing after 2019); 10-K filings also tag quarterly figures."""
    from src.tools import normalize_xbrl

    def fact(start, end, val, filed):
        return {"start": start, "end": end, "val": val, "form": "10-K", "filed": filed}

    us_gaap = {
        "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": [
            fact("2019-01-01", "2019-12-31", 76.6e9, "2020-01-31")]}},
        "Revenues": {"units": {"USD": [
            fact("2024-01-01", "2024-12-31", 66.5e9, "2025-02-03"),
            fact("2024-01-01", "2024-12-31", 66.6e9, "2026-01-30"),   # restated comparative
            fact("2025-10-01", "2025-12-31", 23.9e9, "2026-01-30"),   # fourth quarter
            fact("2025-01-01", "2025-12-31", 89.5e9, "2026-01-30"),
        ]}},
    }
    raw = {"raw_facts": {"facts": {"us-gaap": us_gaap}}}
    revenue = normalize_xbrl(raw)["financials"]["revenue"]
    assert (revenue["value"], revenue["period_end"], revenue["xbrl_concept"]) == (89.5e9, "2025-12-31", "Revenues")
    assert get_metric_history(raw, "revenue") == [{"period_end": "2025-12-31", "value": 89.5e9},
                                                  {"period_end": "2024-12-31", "value": 66.6e9}]
