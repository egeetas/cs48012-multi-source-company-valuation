"""
Tests for Filing Analyst Tools (filing_analyst.py)
====================================================
7 tools used by the ReAct agent.
4 original: classify_archetype, lookup_sector_peers, suggest_valuation_methods, identify_adjustments
3 new data-driven: compute_growth_metrics, analyze_margin_trends, assess_financial_health
"""

import json
import pytest
from src.filing_analyst import (
    classify_archetype,
    lookup_sector_peers,
    suggest_valuation_methods,
    identify_adjustments,
    compute_growth_metrics,
    analyze_margin_trends,
    assess_financial_health,
)


# ═══════════════════════════════════════════════════════════════
# TEST GROUP 1: Archetype Classification
# ═══════════════════════════════════════════════════════════════

class TestClassifyArchetype:
    """Test the 4-way archetype classification logic."""

    def test_high_growth(self):
        """High revenue growth + high R&D → high_growth."""
        result = classify_archetype.invoke({
            "revenue_growth": 0.25,
            "operating_margin": 0.20,
            "rd_intensity": 0.20,
            "debt_to_equity": 0.5,
        })
        assert result == "high_growth"

    def test_mature_stable(self):
        """Moderate growth, low R&D → mature_stable."""
        result = classify_archetype.invoke({
            "revenue_growth": 0.05,
            "operating_margin": 0.25,
            "rd_intensity": 0.05,
            "debt_to_equity": 1.0,
        })
        assert result == "mature_stable"

    def test_turnaround_negative_margin(self):
        """Negative operating margin → turnaround."""
        result = classify_archetype.invoke({
            "revenue_growth": 0.02,
            "operating_margin": -0.10,
            "rd_intensity": 0.05,
            "debt_to_equity": 2.0,
        })
        assert result == "turnaround"

    def test_turnaround_revenue_decline(self):
        """Revenue decline >5% → turnaround."""
        result = classify_archetype.invoke({
            "revenue_growth": -0.10,
            "operating_margin": 0.10,
            "rd_intensity": 0.05,
            "debt_to_equity": 1.5,
        })
        assert result == "turnaround"

    def test_cyclical(self):
        """Large revenue swing (>30%) but positive margins → cyclical."""
        result = classify_archetype.invoke({
            "revenue_growth": 0.35,
            "operating_margin": 0.15,
            "rd_intensity": 0.05,
            "debt_to_equity": 1.0,
        })
        assert result == "cyclical"


# ═══════════════════════════════════════════════════════════════
# TEST GROUP 2: Sector Peers
# ═══════════════════════════════════════════════════════════════

class TestLookupSectorPeers:
    """Test sector peer lookup with known and unknown tickers."""

    def test_known_ticker_aapl(self):
        """AAPL should return MSFT, GOOGL, SAMSUNG."""
        result = json.loads(lookup_sector_peers.invoke({"ticker": "AAPL", "archetype": "high_growth"}))
        tickers = [p["ticker"] for p in result]
        assert "MSFT" in tickers
        assert "GOOGL" in tickers
        assert len(result) == 3

    def test_unknown_ticker_defaults(self):
        """Unknown ticker should return S&P 500 benchmark."""
        result = json.loads(lookup_sector_peers.invoke({"ticker": "UNKNOWN", "archetype": "mature_stable"}))
        assert len(result) >= 1
        assert result[0]["ticker"] == "SPY"

    def test_case_insensitive(self):
        """Ticker lookup should be case-insensitive."""
        upper = json.loads(lookup_sector_peers.invoke({"ticker": "AAPL", "archetype": "mature_stable"}))
        lower = json.loads(lookup_sector_peers.invoke({"ticker": "aapl", "archetype": "mature_stable"}))
        assert upper == lower

    def test_nvda_has_semiconductor_peers(self):
        """NVDA should return semiconductor peers like AMD, INTC."""
        result = json.loads(lookup_sector_peers.invoke({"ticker": "NVDA", "archetype": "high_growth"}))
        tickers = [p["ticker"] for p in result]
        assert "AMD" in tickers
        assert "INTC" in tickers
        assert len(result) == 3

    def test_jpm_has_banking_peers(self):
        """JPM should return banking peers like BAC, GS."""
        result = json.loads(lookup_sector_peers.invoke({"ticker": "JPM", "archetype": "mature_stable"}))
        tickers = [p["ticker"] for p in result]
        assert "BAC" in tickers
        assert "GS" in tickers

    def test_xom_has_energy_peers(self):
        """XOM should return energy peers like CVX."""
        result = json.loads(lookup_sector_peers.invoke({"ticker": "XOM", "archetype": "mature_stable"}))
        tickers = [p["ticker"] for p in result]
        assert "CVX" in tickers

    def test_all_known_tickers_return_three_peers(self):
        """Every explicitly defined ticker should have exactly 3 peers."""
        known_tickers = ["AAPL", "MSFT", "GOOGL", "META", "AMZN", "NVDA", "AMD",
                         "INTC", "TSLA", "F", "GM", "JPM", "GS", "BAC", "JNJ",
                         "PFE", "UNH", "XOM", "CVX", "WMT", "COST", "DIS", "NFLX", "CRM"]
        for ticker in known_tickers:
            result = json.loads(lookup_sector_peers.invoke({"ticker": ticker, "archetype": "mature_stable"}))
            assert len(result) == 3, f"{ticker} should have 3 peers, got {len(result)}"


# ═══════════════════════════════════════════════════════════════
# TEST GROUP 3: Valuation Method Suggestions
# ═══════════════════════════════════════════════════════════════

class TestSuggestValuationMethods:
    """Test valuation method recommendations per archetype."""

    def test_mature_includes_dcf(self):
        """Mature companies should include DCF with high weight."""
        result = json.loads(suggest_valuation_methods.invoke({"archetype": "mature_stable"}))
        dcf = [m for m in result if m["method"] == "dcf"]
        assert len(dcf) == 1
        assert dcf[0]["weight"] >= 0.4

    def test_high_growth_includes_ev_sales(self):
        """High growth should include EV/Sales (earnings may be reinvested)."""
        result = json.loads(suggest_valuation_methods.invoke({"archetype": "high_growth"}))
        ev_sales = [m for m in result if m["method"] == "ev_sales"]
        assert len(ev_sales) == 1

    def test_turnaround_includes_pb(self):
        """Turnaround should include P/B vs ROE (asset-based floor)."""
        result = json.loads(suggest_valuation_methods.invoke({"archetype": "turnaround"}))
        pb = [m for m in result if m["method"] == "pb_vs_roe"]
        assert len(pb) == 1

    def test_weights_sum_to_one(self):
        """All method weights should sum to 1.0 for each archetype."""
        for archetype in ["mature_stable", "high_growth", "turnaround", "cyclical"]:
            result = json.loads(suggest_valuation_methods.invoke({"archetype": archetype}))
            total_weight = sum(m["weight"] for m in result)
            assert total_weight == pytest.approx(1.0, abs=0.01), f"{archetype} weights don't sum to 1.0"

    def test_unknown_archetype_defaults(self):
        """Unknown archetype should fall back to mature_stable methods."""
        result = json.loads(suggest_valuation_methods.invoke({"archetype": "unknown_type"}))
        mature = json.loads(suggest_valuation_methods.invoke({"archetype": "mature_stable"}))
        assert result == mature


# ═══════════════════════════════════════════════════════════════
# TEST GROUP 4: Adjustment Identification
# ═══════════════════════════════════════════════════════════════

class TestIdentifyAdjustments:
    """Test anomaly → adjustment mapping."""

    def test_high_severity_anomaly_creates_adjustment(self):
        """High-severity anomalies should produce adjustments."""
        anomalies = json.dumps([
            {"metric": "stockholders_equity", "severity": "high", "description": "Negative equity", "value": -50_000_000}
        ])
        result = json.loads(identify_adjustments.invoke({"anomalies": anomalies, "archetype": "turnaround"}))
        eq_adj = [a for a in result if a["metric"] == "stockholders_equity"]
        assert len(eq_adj) == 1
        assert eq_adj[0]["adjustment_type"] == "flag_and_adjust"

    def test_medium_severity_normalizes(self):
        """Medium-severity anomalies get 'normalize' adjustment."""
        anomalies = json.dumps([
            {"metric": "revenue", "severity": "medium", "description": "Revenue spike >50%", "value": 200_000_000}
        ])
        result = json.loads(identify_adjustments.invoke({"anomalies": anomalies, "archetype": "cyclical"}))
        rev_adj = [a for a in result if a["metric"] == "revenue"]
        assert len(rev_adj) == 1
        assert rev_adj[0]["adjustment_type"] == "normalize"

    def test_low_severity_ignored(self):
        """Low-severity anomalies should NOT produce adjustments."""
        anomalies = json.dumps([
            {"metric": "some_metric", "severity": "low", "description": "Minor variance"}
        ])
        result = json.loads(identify_adjustments.invoke({"anomalies": anomalies, "archetype": "mature_stable"}))
        metric_adj = [a for a in result if a["metric"] == "some_metric"]
        assert len(metric_adj) == 0

    def test_high_growth_adds_fade_adjustment(self):
        """High growth archetype should add growth fade adjustment."""
        result = json.loads(identify_adjustments.invoke({"anomalies": "[]", "archetype": "high_growth"}))
        fade = [a for a in result if a["adjustment_type"] == "fade_to_mature"]
        assert len(fade) == 1

    def test_empty_anomalies_string(self):
        """Empty anomalies string should not crash."""
        result = json.loads(identify_adjustments.invoke({"anomalies": "", "archetype": "mature_stable"}))
        assert isinstance(result, list)

    def test_none_anomalies_string(self):
        """'none' string (LLM output) should not crash."""
        result = json.loads(identify_adjustments.invoke({"anomalies": "none", "archetype": "mature_stable"}))
        assert isinstance(result, list)


# ═══════════════════════════════════════════════════════════════
# TEST GROUP 5: Growth Metrics (New Tool)
# ═══════════════════════════════════════════════════════════════

class TestComputeGrowthMetrics:
    """Test CAGR computation and trend detection."""

    @pytest.fixture
    def revenue_history(self):
        return json.dumps([
            {"period_end": "2020-01-01", "value": 100_000_000},
            {"period_end": "2021-01-01", "value": 120_000_000},
            {"period_end": "2022-01-01", "value": 150_000_000},
            {"period_end": "2023-01-01", "value": 170_000_000},
            {"period_end": "2024-01-01", "value": 200_000_000},
        ])

    @pytest.fixture
    def flat_history(self):
        return json.dumps([
            {"period_end": "2020-01-01", "value": 100_000_000},
            {"period_end": "2021-01-01", "value": 100_000_000},
            {"period_end": "2022-01-01", "value": 100_000_000},
            {"period_end": "2023-01-01", "value": 100_000_000},
            {"period_end": "2024-01-01", "value": 100_000_000},
        ])

    def test_cagr_positive(self, revenue_history, flat_history):
        """Growing revenue should produce positive CAGR."""
        result = json.loads(compute_growth_metrics.invoke({
            "revenue_history": revenue_history,
            "net_income_history": flat_history,
            "fcf_history": flat_history,
        }))
        assert result["revenue"]["cagr"] > 0
        # 100M → 200M over 4 years = 18.9% CAGR
        assert result["revenue"]["cagr"] == pytest.approx(18.92, abs=0.5)

    def test_flat_revenue_zero_cagr(self, flat_history):
        """Flat revenue should produce 0% CAGR."""
        result = json.loads(compute_growth_metrics.invoke({
            "revenue_history": flat_history,
            "net_income_history": flat_history,
            "fcf_history": flat_history,
        }))
        assert result["revenue"]["cagr"] == pytest.approx(0.0, abs=0.01)

    def test_growth_assessment_categories(self, revenue_history, flat_history):
        """Growth assessment should match CAGR ranges."""
        result = json.loads(compute_growth_metrics.invoke({
            "revenue_history": revenue_history,
            "net_income_history": flat_history,
            "fcf_history": flat_history,
        }))
        # ~18.9% CAGR → "High growth"
        assert "High growth" in result["growth_assessment"]

    def test_insufficient_data(self, flat_history):
        """Single data point should return error."""
        single = json.dumps([{"period_end": "2024-01-01", "value": 100}])
        result = json.loads(compute_growth_metrics.invoke({
            "revenue_history": single,
            "net_income_history": flat_history,
            "fcf_history": flat_history,
        }))
        assert "error" in result["revenue"]

    def test_invalid_json_handled(self, flat_history):
        """Invalid JSON should return error, not crash."""
        result = json.loads(compute_growth_metrics.invoke({
            "revenue_history": "not valid json",
            "net_income_history": flat_history,
            "fcf_history": flat_history,
        }))
        assert "error" in result["revenue"]


# ═══════════════════════════════════════════════════════════════
# TEST GROUP 6: Margin Trends (New Tool)
# ═══════════════════════════════════════════════════════════════

class TestAnalyzeMarginTrends:
    """Test margin computation and trend detection."""

    @pytest.fixture
    def expanding_margins(self):
        """Revenue flat, income rising → expanding margins."""
        rev = json.dumps([
            {"period_end": "2021-01-01", "value": 100_000_000},
            {"period_end": "2022-01-01", "value": 100_000_000},
            {"period_end": "2023-01-01", "value": 100_000_000},
            {"period_end": "2024-01-01", "value": 100_000_000},
        ])
        ni = json.dumps([
            {"period_end": "2021-01-01", "value": 10_000_000},
            {"period_end": "2022-01-01", "value": 15_000_000},
            {"period_end": "2023-01-01", "value": 20_000_000},
            {"period_end": "2024-01-01", "value": 25_000_000},
        ])
        oi = json.dumps([
            {"period_end": "2021-01-01", "value": 15_000_000},
            {"period_end": "2022-01-01", "value": 20_000_000},
            {"period_end": "2023-01-01", "value": 25_000_000},
            {"period_end": "2024-01-01", "value": 30_000_000},
        ])
        return rev, ni, oi

    def test_expanding_margin_detected(self, expanding_margins):
        """Rising income on flat revenue → expanding margin trend."""
        rev, ni, oi = expanding_margins
        result = json.loads(analyze_margin_trends.invoke({
            "revenue_history": rev,
            "net_income_history": ni,
            "operating_income_history": oi,
        }))
        assert result["net_margin_trend"] == "expanding"
        assert result["operating_margin_trend"] == "expanding"

    def test_margin_values_correct(self, expanding_margins):
        """Net margin = NI/Revenue should be mathematically correct."""
        rev, ni, oi = expanding_margins
        result = json.loads(analyze_margin_trends.invoke({
            "revenue_history": rev,
            "net_income_history": ni,
            "operating_income_history": oi,
        }))
        # First period: 10M/100M = 10%
        assert result["net_margins"][0]["net_margin"] == 10.0
        # Last period: 25M/100M = 25%
        assert result["net_margins"][-1]["net_margin"] == 25.0

    def test_profitability_assessment(self, expanding_margins):
        """25% net margin → 'Highly profitable'."""
        rev, ni, oi = expanding_margins
        result = json.loads(analyze_margin_trends.invoke({
            "revenue_history": rev,
            "net_income_history": ni,
            "operating_income_history": oi,
        }))
        assert "Highly profitable" in result["profitability_assessment"]

    def test_invalid_json(self):
        """Invalid JSON input should return error."""
        result = json.loads(analyze_margin_trends.invoke({
            "revenue_history": "bad",
            "net_income_history": "bad",
            "operating_income_history": "bad",
        }))
        assert "error" in result


# ═══════════════════════════════════════════════════════════════
# TEST GROUP 7: Financial Health (New Tool)
# ═══════════════════════════════════════════════════════════════

class TestAssessFinancialHealth:
    """Test the health scoring system (0-100 scale)."""

    def test_excellent_health(self):
        """Strong company should score ≥85 (Excellent)."""
        result = json.loads(assess_financial_health.invoke({
            "total_debt": 10_000_000,
            "stockholders_equity": 100_000_000,   # D/E = 0.1
            "operating_cash_flow": 50_000_000,
            "capital_expenditures": 5_000_000,     # FCF margin = 45/100 = 45%
            "cash_and_equivalents": 30_000_000,    # cash/debt = 3.0
            "total_assets": 200_000_000,
            "revenue": 100_000_000,
            "net_income": 30_000_000,              # OCF/NI = 1.67
        }))
        assert result["health_score"] >= 85
        assert "Excellent" in result["overall_assessment"]
        assert len(result["risk_flags"]) == 0

    def test_weak_health(self):
        """Highly leveraged, negative FCF company should score low."""
        result = json.loads(assess_financial_health.invoke({
            "total_debt": 500_000_000,
            "stockholders_equity": 50_000_000,     # D/E = 10
            "operating_cash_flow": 5_000_000,
            "capital_expenditures": 20_000_000,    # Negative FCF
            "cash_and_equivalents": 10_000_000,
            "total_assets": 600_000_000,
            "revenue": 100_000_000,
            "net_income": -10_000_000,             # Negative NI
        }))
        assert result["health_score"] < 50
        assert len(result["risk_flags"]) >= 2

    def test_health_score_range(self):
        """Health score should be between 0 and 100."""
        result = json.loads(assess_financial_health.invoke({
            "total_debt": 50_000_000,
            "stockholders_equity": 100_000_000,
            "operating_cash_flow": 30_000_000,
            "capital_expenditures": 10_000_000,
            "cash_and_equivalents": 20_000_000,
            "total_assets": 200_000_000,
            "revenue": 150_000_000,
            "net_income": 20_000_000,
        }))
        assert 0 <= result["health_score"] <= 100
        assert result["max_score"] == 100

    def test_zero_equity_handled(self):
        """Zero equity should not crash (division by zero guard)."""
        result = json.loads(assess_financial_health.invoke({
            "total_debt": 50_000_000,
            "stockholders_equity": 0,
            "operating_cash_flow": 10_000_000,
            "capital_expenditures": 5_000_000,
            "cash_and_equivalents": 5_000_000,
            "total_assets": 100_000_000,
            "revenue": 50_000_000,
            "net_income": 5_000_000,
        }))
        # Should handle gracefully — D/E defaults to 999
        assert isinstance(result["health_score"], (int, float))

    def test_component_scores_sum_to_total(self):
        """Component scores should sum to total health score."""
        result = json.loads(assess_financial_health.invoke({
            "total_debt": 50_000_000,
            "stockholders_equity": 100_000_000,
            "operating_cash_flow": 30_000_000,
            "capital_expenditures": 10_000_000,
            "cash_and_equivalents": 20_000_000,
            "total_assets": 200_000_000,
            "revenue": 150_000_000,
            "net_income": 20_000_000,
        }))
        component_sum = sum(result["components"].values())
        assert component_sum == result["health_score"]
