"""
Tests for Pydantic Models (models.py)
======================================
Ensures data validation, enum constraints, and schema correctness.
"""

import pytest
from pydantic import ValidationError
from src.models import (
    Adjustment,
    Anomaly,
    Assumptions,
    CanonicalFinancials,
    CompanyArchetype,
    DCFResult,
    FinancialMetric,
    ForecastAssumption,
    HistoricalData,
    HistoricalDataPoint,
    MultiplesResult,
    PeerCompany,
    ValuationMethod,
    ValuationPlan,
    ValuationResult,
    ValuationState,
    Violation,
)


# ═══════════════════════════════════════════════════════════════
# TEST GROUP 1: Enums
# ═══════════════════════════════════════════════════════════════

class TestEnums:
    """Verify enum values match our 4 archetypes and 6 valuation methods."""

    def test_archetype_values(self):
        """Should have exactly 6 archetypes."""
        archetypes = list(CompanyArchetype)
        assert CompanyArchetype.MATURE_STABLE in archetypes
        assert CompanyArchetype.HIGH_GROWTH in archetypes
        assert CompanyArchetype.TURNAROUND in archetypes
        assert CompanyArchetype.CYCLICAL in archetypes
        assert len(archetypes) == 6  # Including BANK_FINANCIAL and MIXED_SEGMENTS

    def test_valuation_method_values(self):
        """Should have 6 valuation methods."""
        methods = list(ValuationMethod)
        assert ValuationMethod.DCF in methods
        assert ValuationMethod.EV_EBITDA in methods
        assert ValuationMethod.EV_SALES in methods
        assert ValuationMethod.PE_RATIO in methods
        assert ValuationMethod.PB_VS_ROE in methods
        assert len(methods) == 6


# ═══════════════════════════════════════════════════════════════
# TEST GROUP 2: FinancialMetric Model
# ═══════════════════════════════════════════════════════════════

class TestFinancialMetric:
    """Test the atomic financial data point model."""

    def test_valid_metric(self):
        """Standard financial metric should validate."""
        metric = FinancialMetric(
            value=100_000_000,
            unit="USD",
            period_end="2024-09-28",
        )
        assert metric.value == 100_000_000
        assert metric.unit == "USD"

    def test_negative_value_allowed(self):
        """Negative values (losses) should be valid."""
        metric = FinancialMetric(value=-50_000_000, unit="USD")
        assert metric.value == -50_000_000

    def test_zero_value_allowed(self):
        """Zero values should be valid."""
        metric = FinancialMetric(value=0, unit="USD")
        assert metric.value == 0


# ═══════════════════════════════════════════════════════════════
# TEST GROUP 3: ValuationPlan Model
# ═══════════════════════════════════════════════════════════════

class TestValuationPlan:
    """Test the Filing Analyst output schema."""

    def test_valid_plan(self):
        """Complete valuation plan should validate."""
        plan = ValuationPlan(
            archetype=CompanyArchetype.HIGH_GROWTH,
            methods=[ValuationMethod.DCF, ValuationMethod.EV_SALES],
            peers=[PeerCompany(ticker="MSFT", name="Microsoft", rationale="Big tech peer")],
            adjustments=[
                Adjustment(
                    metric="growth_rate",
                    adjustment_type="fade_to_mature",
                    rationale="Growth should fade over projection period",
                    evidence_section="Risk Factors",
                    evidence_quote="Competition intensifying",
                )
            ],
        )
        assert plan.archetype == CompanyArchetype.HIGH_GROWTH
        assert len(plan.methods) == 2
        assert len(plan.peers) == 1

    def test_missing_archetype_fails(self):
        """ValuationPlan without archetype should fail validation."""
        with pytest.raises(ValidationError):
            ValuationPlan(
                methods=[ValuationMethod.DCF],
                peers=[],
                adjustments=[],
            )

    def test_empty_methods_allowed(self):
        """Empty methods list should be valid (gets defaults later)."""
        plan = ValuationPlan(
            archetype=CompanyArchetype.MATURE_STABLE,
            methods=[],
            peers=[],
            adjustments=[],
        )
        assert len(plan.methods) == 0


# ═══════════════════════════════════════════════════════════════
# TEST GROUP 4: Anomaly Model
# ═══════════════════════════════════════════════════════════════

class TestAnomalyModel:
    """Test the anomaly data model."""

    def test_valid_anomaly(self):
        """Standard anomaly should validate."""
        anomaly = Anomaly(
            metric="stockholders_equity",
            description="Negative equity detected",
            severity="high",
            value=-50_000_000,
        )
        assert anomaly.severity == "high"
        assert anomaly.value == -50_000_000


# ═══════════════════════════════════════════════════════════════
# TEST GROUP 5: Violation Model
# ═══════════════════════════════════════════════════════════════

class TestViolationModel:
    """Test the gate violation model."""

    def test_valid_violation(self):
        """Gate violation should validate."""
        v = Violation(
            gate="G2",
            check="terminal_growth",
            description="Terminal growth rate 6% exceeds 4% cap",
            severity="error",
        )
        assert v.gate == "G2"
        assert v.check == "terminal_growth"
        assert v.severity == "error"


# ═══════════════════════════════════════════════════════════════
# TEST GROUP 6: ValuationState TypedDict
# ═══════════════════════════════════════════════════════════════

class TestValuationState:
    """Test the pipeline shared state."""

    def test_state_initialization(self):
        """State should accept all expected fields."""
        state: ValuationState = {
            "ticker": "AAPL",
            "financials": {},
            "historical": {},
            "anomalies": [],
            "plan": None,
            "assumptions": None,
            "valuation_result": None,
            "report": "",
            "trace": [],
            "g2_violations": [],
            "g2_retry_count": 0,
        }
        assert state["ticker"] == "AAPL"
        assert state["g2_retry_count"] == 0

    def test_trace_is_list(self):
        """Trace field should support append (Annotated[list, operator.add])."""
        state: ValuationState = {
            "ticker": "TEST",
            "trace": ["Step 1"],
        }
        state["trace"] = state["trace"] + ["Step 2"]
        assert len(state["trace"]) == 2
