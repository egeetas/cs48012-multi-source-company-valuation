"""
Pydantic Models & Typed State
==============================
Structured data models for the valuation pipeline.

Lecture 5 concepts applied:
  - Structured scratchpad with Pydantic validation
  - Typed shared state with Annotated reducers
  - Semantic memory: company data persists across pipeline stages
  - Episodic memory: trace list records the agent's reasoning history

Lecture 7 concepts applied:
  - ValuationPlan: output of the Filing Analyst's ReAct planning loop
  - Each assumption must carry evidence (quote + section) for grounded verification
"""

from __future__ import annotations

import operator
from enum import Enum
from typing import Annotated, Any

from pydantic import BaseModel, Field
from typing_extensions import TypedDict


# ── Enums ────────────────────────────────────────────────────

class ValuationMethod(str, Enum):
    DCF = "dcf"
    EV_EBITDA = "ev_ebitda"
    EV_EBIT = "ev_ebit"
    EV_SALES = "ev_sales"
    PE_RATIO = "pe_ratio"
    PB_VS_ROE = "pb_vs_roe"


class CompanyArchetype(str, Enum):
    MATURE_STABLE = "mature_stable"
    HIGH_GROWTH = "high_growth"
    TURNAROUND = "turnaround"
    CYCLICAL = "cyclical"
    BANK_FINANCIAL = "bank_financial"
    MIXED_SEGMENTS = "mixed_segments"


# ── Financial Data Models ────────────────────────────────────

class FinancialMetric(BaseModel):
    """A single financial metric from XBRL data."""
    value: float
    unit: str = "USD"
    period_end: str = ""
    filed: str = ""
    form: str = "10-K"
    xbrl_concept: str = ""


class CanonicalFinancials(BaseModel):
    """
    Canonical financial statements normalized from XBRL.
    Maps raw XBRL tags to standard names (Lecture 4: tool output schema).
    Gate G1 validates: schema completeness + A = L + E identity.
    """
    ticker: str
    company_name: str = ""
    cik: str = ""
    period_end: str = ""

    # Income Statement
    revenue: FinancialMetric | None = None
    cost_of_revenue: FinancialMetric | None = None
    gross_profit: FinancialMetric | None = None
    operating_income: FinancialMetric | None = None
    net_income: FinancialMetric | None = None
    ebitda: FinancialMetric | None = None
    eps_basic: FinancialMetric | None = None

    # Balance Sheet
    total_assets: FinancialMetric | None = None
    total_liabilities: FinancialMetric | None = None
    stockholders_equity: FinancialMetric | None = None
    cash_and_equivalents: FinancialMetric | None = None
    total_debt: FinancialMetric | None = None

    # Cash Flow
    operating_cash_flow: FinancialMetric | None = None
    capital_expenditures: FinancialMetric | None = None
    free_cash_flow: FinancialMetric | None = None

    # Shares
    shares_outstanding: FinancialMetric | None = None

    # R&D
    research_and_development: FinancialMetric | None = None


class HistoricalDataPoint(BaseModel):
    period_end: str
    value: float


class HistoricalData(BaseModel):
    """Multi-year historical data for trend analysis."""
    revenue: list[HistoricalDataPoint] = []
    net_income: list[HistoricalDataPoint] = []
    operating_cash_flow: list[HistoricalDataPoint] = []
    eps: list[HistoricalDataPoint] = []


# ── Anomaly Detection ────────────────────────────────────────

class Anomaly(BaseModel):
    """An anomaly detected in the financial data."""
    metric: str
    description: str
    severity: str = "medium"  # low, medium, high
    period: str = ""
    value: float | None = None
    expected_range: str = ""


# ── Valuation Plan (Filing Analyst output) ───────────────────

class PeerCompany(BaseModel):
    ticker: str
    name: str = ""
    rationale: str = ""


class Adjustment(BaseModel):
    """An adjustment the agent recommends, with evidence."""
    metric: str
    adjustment_type: str = ""  # e.g., "normalize", "exclude", "segment_split"
    rationale: str = ""
    description: str = ""
    evidence_section: str = ""  # e.g., "Item 7"
    evidence_quote: str = ""   # verbatim quote from filing


class ValuationPlan(BaseModel):
    """
    Output of the Filing Analyst agent (Lecture 7: ReAct).
    This is the ONLY place where an LLM decides the valuation approach.
    The plan is Pydantic-validated; peers must exist in EDGAR.
    """
    archetype: CompanyArchetype
    methods: list[ValuationMethod]
    primary_method: ValuationMethod | None = None  # defaults to first method
    peers: list[PeerCompany] = Field(default_factory=list, max_length=8)
    adjustments: list[Adjustment] = Field(default_factory=list)
    reasoning: str = ""
    tool_calls_used: int = 0
    fixed_tool_calls_used: int = 0
    filing_evidence_id: str | None = None
    filing_evidence_rationale: str = ""
    filing_share_lookup_used: bool = False
    trace: list[str] = Field(default_factory=list)


# ── Forecast Assumptions (LLM call output) ───────────────────

class ForecastAssumption(BaseModel):
    """
    A single forecast assumption with grounded evidence.
    Gate G2 validates: quote exists, value in range, consistency checks.
    """
    metric: str                 # e.g., "revenue_growth"
    year: int
    value: float
    rationale: str
    evidence_section: str = ""  # e.g., "Item 7"
    evidence_quote: str = ""    # verbatim sentence from filing


class Assumptions(BaseModel):
    """Full set of forecast assumptions for valuation."""
    growth_rate: float
    discount_rate: float
    terminal_growth_rate: float
    projection_years: int = 5
    assumptions: list[ForecastAssumption] = []
    reasoning: str = ""


# ── Gate Violations ──────────────────────────────────────────

class Violation(BaseModel):
    """A violation found by a gate (G1, G2, or G3)."""
    gate: str           # "G1", "G2", "G3"
    check: str          # e.g., "balance_sheet_identity"
    description: str
    expected: str = ""
    actual: str = ""
    severity: str = "error"  # "error" or "warning"
    new_evidence: str = ""   # evidence the LLM didn't have (for G2)


# ── Valuation Results ────────────────────────────────────────

class DCFResult(BaseModel):
    """DCF valuation output."""
    enterprise_value: float = 0
    equity_value_per_share: float = 0
    pv_of_projected_fcfs: float = 0
    pv_of_terminal_value: float = 0
    terminal_value: float = 0
    projected_cash_flows: list[dict] = []
    assumptions_used: dict = {}


class MultiplesResult(BaseModel):
    """Comparable multiples valuation output."""
    method: str = ""
    implied_value: float = 0
    multiple_used: float = 0
    peer_average: float = 0
    peers_used: list[str] = []


class ValuationResult(BaseModel):
    """Combined valuation result."""
    primary_value: float = 0
    dcf: DCFResult | None = None
    multiples: MultiplesResult | None = None
    ratios: dict = {}


# ── Pipeline State (LangGraph TypedDict) ─────────────────────

class ValuationState(TypedDict):
    """
    Shared state across the entire pipeline.

    Uses Annotated[list, operator.add] so each node APPENDS
    to list fields (structured scratchpad — Lecture 5).

    Memory types (Lecture 5 — CoALA framework):
      - Working memory: this state dict
      - Semantic memory: financials, historical data
      - Episodic memory: trace records each step
      - Procedural memory: each node's system prompt
    """
    # Input
    ticker: str
    demo_mode: bool

    # Data (populated by deterministic tools)
    raw_edgar_data: dict[str, Any]
    financials: dict[str, Any]       # CanonicalFinancials as dict
    historical: dict[str, Any]       # HistoricalData as dict
    anomalies: list[dict]            # list of Anomaly dicts
    filing_sections: list[dict]      # 10-K section search results
    filing_evidence: list[dict]

    # Plan (populated by Filing Analyst agent)
    plan: dict[str, Any]             # ValuationPlan as dict

    # Assumptions (populated by Assumption Generator LLM call)
    assumptions: dict[str, Any]      # Assumptions as dict

    # Gate results
    g1_violations: list[dict]        # G1: schema + A=L+E
    g2_violations: list[dict]        # G2: findings from the current check
    g3_violations: list[dict]        # G3: report presence

    # Valuation result
    valuation: dict[str, Any]        # ValuationResult as dict
    baseline: dict[str, Any]
    valuation_method_errors: dict[str, str]
    evidence_sensitivity: dict[str, Any]

    # Anomaly investigation (signals → bounded ReAct → evidence gate GE)
    investigation: dict[str, Any]
    normalized_valuation: dict[str, Any]   # plan methods on GE-verified adjusted figures

    # Report
    report: str

    # Control flow
    iteration: int                   # G2 loop counter (max 3)

    # Trace (append-only — episodic memory)
    trace: Annotated[list[str], operator.add]
