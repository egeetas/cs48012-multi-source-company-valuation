# Multi-Source Company Valuation Agent

An AI-powered financial analysis system that automates company valuation using SEC EDGAR data, LangGraph orchestration, and a hybrid deterministic-agentic architecture.

**Course:** CS48012 — Agentic AI Systems: Architecture and Deployment  
**University:** Sabanci University, Fall 2026

---

## Architecture Overview

```
SEC EDGAR API
     │
     ▼
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
│ EDGAR Client│────▶│XBRL Normalize│────▶│ Gate G1 (Schema) │
└─────────────┘     └──────────────┘     └────────┬────────┘
                                                   │
                                                   ▼
                                         ┌─────────────────┐
                                         │  Anomaly Scanner │
                                         └────────┬────────┘
                                                   │
                                                   ▼
                                     ┌──────────────────────────┐
                                     │  Filing Analyst (ReAct)  │
                                     │  ┌────────────────────┐  │
                                     │  │ 7 Tools:           │  │
                                     │  │ • classify_arch.   │  │
                                     │  │ • lookup_peers     │  │
                                     │  │ • suggest_methods  │  │
                                     │  │ • identify_adj.    │  │
                                     │  │ • growth_metrics   │  │
                                     │  │ • margin_trends    │  │
                                     │  │ • financial_health │  │
                                     │  └────────────────────┘  │
                                     │  ≤ 8 tool calls (bound)  │
                                     └────────────┬─────────────┘
                                                   │
                                                   ▼
                                     ┌──────────────────────────┐
                                     │  Assumption Generator    │◀─┐
                                     │  (LLM)                   │  │
                                     └────────────┬─────────────┘  │
                                                   │               │
                                                   ▼               │
                                     ┌──────────────────────────┐  │
                                     │  Gate G2 (Assumptions)   │──┘
                                     │  max 3 retries           │
                                     └────────────┬─────────────┘
                                                   │ ✓
                                                   ▼
                                     ┌──────────────────────────┐
                                     │  Valuation Engine (DCF)  │
                                     └────────────┬─────────────┘
                                                   │
                                                   ▼
                                     ┌──────────────────────────┐
                                     │  Report Writer (LLM)     │
                                     └────────────┬─────────────┘
                                                   │
                                                   ▼
                                     ┌──────────────────────────┐
                                     │  Gate G3 (Presence)      │
                                     └────────────┬─────────────┘
                                                   │
                                                   ▼
                                              Final Report
```

### Design Principles

| Component | Type | Why |
|-----------|------|-----|
| 8 Deterministic Tools | Code (0 tokens) | Financial math must be exact — no hallucination risk |
| Filing Analyst | ReAct Agent (bounded) | Needs judgment to classify company archetype and select methods |
| Assumption Generator | Single LLM Call | Generates financial assumptions from context |
| Report Writer | Single LLM Call | Natural language synthesis of numerical results |
| 3 Gates (G1, G2, G3) | Deterministic Code | The mechanism that checks LLM output must NOT be LLM |

### Key Concepts (from course lectures)

- **ReAct Framework** (Lecture 7): Filing Analyst uses Thought → Action → Observation loop, bounded at ≤8 tool calls
- **Context Engineering** (Lecture 5): Structured scratchpad carries financial data through the pipeline
- **Evaluator-Optimizer Loop** (Lectures 2–3): Python G2 checks the proposed rates, sends findings to the LLM for revision, and checks again. Up to three checks (two revisions) run before System A takes over. The trace keeps each check's findings and routing uses only the latest check.
- **Gate Design**: Gates are intentionally deterministic — LLM checking LLM defeats the purpose

---

## Project Structure

```
valuation-agent/
├── main.py                  # CLI entry point (Rich terminal UI)
├── requirements.txt         # Python dependencies
├── .env.example             # Configuration template
├── README.md                # This file
│
├── src/
│   ├── __init__.py
│   ├── models.py            # Pydantic models & TypedDict state (272 lines)
│   ├── edgar_client.py      # SEC EDGAR API client (197 lines)
│   ├── tools.py             # 8 deterministic tools + 3 gates (690 lines)
│   ├── filing_analyst.py    # ReAct agent with 7 tools (740 lines)
│   └── agents.py            # LangGraph pipeline orchestration (578 lines)
│
├── tests/
│   ├── __init__.py
│   ├── test_tools.py        # 28 tests for deterministic tools & gates
│   ├── test_filing_analyst_tools.py  # 33 tests for analyst tools
│   └── test_models.py       # 15 tests for Pydantic models
│
└── data/                    # Cached EDGAR responses & reports
    ├── aapl_edgar_cache.json
    └── aapl_valuation_report.json
```

**Total: ~4,000 lines of code | 76 unit tests**

---

## Setup

### Prerequisites

- Python 3.10+
- OpenAI API key (for live mode)

### Installation

```bash
# Clone the repository
git clone <repo-url>
cd valuation-agent

# Create virtual environment
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### Configuration (.env)

```env
OPENAI_API_KEY=sk-your-key-here    # Required for live mode
DEMO_MODE=true                      # Set to false for live API calls
```

---

## Usage

### Run Analysis

```bash
# Demo mode (no API key needed)
python main.py

# Live mode (requires API key)
# Set DEMO_MODE=false in .env first
python main.py
```

The system will prompt for a ticker symbol (e.g., AAPL, MSFT, TSLA) and run the full pipeline.

### Compare the pipeline with the deterministic baseline

Run `python -m streamlit run app.py`, turn off Demo Mode, and run a ticker. **Baseline Comparison** shows the rule-based DCF alongside the pipeline result from the same SEC data and DCF calculation. System A uses 70% of historical revenue CAGR, a 10% discount rate, and 2.5% terminal growth. System B runs the methods selected in the filing plan and shows a DCF only if that method succeeds. A G2 fallback is identified in the comparison. Demo Mode uses mock model responses for offline display.

After a completed live ReAct run, choose **Run fixed tools + LLM** to populate System C. C reuses that run's normalized SEC inputs, executes a preset analysis sequence, and asks the same model to produce a plan without choosing tools. The assumption generator, G2 checks, and valuation engine are shared with B. The table and exported JSON include the control results and trace. This compares the workflows as implemented, including differences in the evidence passed to their planning prompts.

For the **META FY2025** progress case, both workflows can access a curated local excerpt from its SEC 10-K. ReAct can compare the change in operating margin with the change in net margin, then decide whether to investigate. It chooses its filing search terms and can reformulate the query if no passage matches. If it finds a relevant tax charge, it can pass the returned evidence ID to `assess_tax_charge` to check the annual XBRL inputs. The fixed-tool control uses one preset query and assesses the matches. A supported scenario appears as a separate basic EPS and P/E sensitivity using the same multiple. **Pipeline Trace** shows the margin observation, search results, and input assessment. The local passage index covers this filing only.

At the top of **Baseline Comparison**, select **Run search recovery comparison**. Both planners use the same financial data and the same excerpt with the broad `tax` and `taxes` search keywords removed. The test shows each workflow's validated disclosure, EPS sensitivity, and implied P/E value alongside the search traces. It measures adaptation to a search miss against the current one-query control.

For the same filing, the engine has a verified supplement to Company Facts from the consolidated balance sheet. ReAct can check DCF inputs and chooses whether to retrieve the period-end shares through `lookup_filing_shares` or to use other methods. If it selects DCF without retrieving this supplemental fact, the engine skips that method and explains why. The deterministic baseline uses the verified fact directly. The fixed-tool control retrieves it through its preset sequence. The comparison links to the filing.

For an operating company, a low financial-health score combined with a net loss and non-positive free cash flow opens a comparable-company review before any growth analysis. For banks identified by their SEC SIC, `classify_archetype` leads to a balance-sheet review using book equity and reported earnings. The bank review reports equity/assets and return on ending equity. Regulatory capital, funding liquidity, and asset quality are outside this review. The trace records the observations that guide these tool choices.

Use **Ticker Symbol** or **Quick Select** in Live Mode. A company needs supported annual XBRL facts for the desired valuation methods. **Cached Company** in Demo Mode lists available local SEC snapshots, which are saved after a successful live fetch.

### Run Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test file
python -m pytest tests/test_tools.py -v
python -m pytest tests/test_filing_analyst_tools.py -v
python -m pytest tests/test_models.py -v

# Run with coverage
python -m pytest tests/ -v --tb=short
```

---

## Pipeline Flow

1. **EDGAR Client** — Fetches 10-K filing data from SEC EDGAR XBRL API
2. **XBRL Normalizer** — Standardizes financial fields (Revenue, NetIncome, etc.)
3. **Gate G1 (Schema)** — Validates data completeness and balance sheet identity
4. **Anomaly Scanner** — Detects 4 anomaly types: revenue spike/drop (>50% YoY), negative equity, negative operating income, high R&D intensity (>25%)
4b. **Anomaly Investigator (ReAct) + Gate GE** — Explains investigation signals from the full 10-K text (see below)
5. **Filing Analyst (ReAct)** — Classifies company into 1 of 4 archetypes, selects valuation methods, identifies peers
6. **Assumption Generator (LLM)** — Generates DCF assumptions (growth rate, discount rate, terminal rate)
7. **Gate G2 (Assumptions)** — Checks numeric bounds and consistency. Allows up to two revisions before falling back to System A.
8. **Valuation Engine** — Runs the selected methods and computes a deterministic DCF on the same financial inputs for comparison
9. **Report Writer (LLM)** — Generates natural language investment report
10. **Gate G3 (Report Presence)** — Checks that the report contains text. Numeric and citation checks are planned for the final demo.

### Anomaly Investigation

Code finds where the XBRL figures disagree or are incomplete. An agent finds out why in the filing. Code checks the agent's evidence before any number changes.

1. **Signals (code, `src/investigation_signals.py`).** Net margin falling much more than operating margin, a revenue change of 20% or more, operating cash flow far from net income, a missing period-end share count, and discontinued operations. Each signal states the data and asks an open question. The questions do not name a cause or search terms.
2. **Filing text (code, `src/filing_text.py`).** Fetches the 10-K that matches the XBRL period from SEC EDGAR Archives, splits it into Item and Note sections with paragraph IDs, and caches it in `data/filings/`. Demo Mode reads only the cache.
3. **Investigator (ReAct, `src/anomaly_investigator.py`).** Chooses which signal to pursue, what to search for, which paragraphs to read in context and which XBRL concepts to check. At most 14 tool calls. It ends by calling `submit_findings`.
4. **Gate GE (code, `src/evidence_gate.py`).** Accepts a finding only if every quote is verbatim text from a paragraph the agent retrieved in this run. An adjustment must be allowed for the signal and stated in the quotes. An add-back cannot exceed the total between operating income and net income. A share count must be within 80–120% of weighted-average basic shares. Rejections go back to the agent once for revision.
5. **Adjusted valuation.** Verified adjustments (a non-recurring item excluded from net income, a share count from the filing) produce a second set of results next to the reported ones. Unresolved signals leave the reported figures unchanged and are listed in the report.

Without a language model the investigator does not run. Signals stay unresolved and no adjusted valuation is produced. Companies with no signals (for example AAPL and MSFT in the cached snapshots) make no investigator calls. The **Anomaly Investigation** tab shows signals, findings with quotes, gate rejections and reported vs adjusted values.

### Company Archetypes

| Archetype | Criteria | Primary Method |
|-----------|----------|----------------|
| `mature_stable` | Default (steady growth, positive margins) | DCF |
| `high_growth` | Revenue growth >15% AND R&D >15% | EV/Sales |
| `turnaround` | Operating loss OR revenue decline >5% | P/B |
| `cyclical` | Revenue volatility >30% | Normalized PE |

### Anomaly Detection Rules

| Anomaly | Trigger | Severity |
|---------|---------|----------|
| Revenue spike | >50% YoY growth | High |
| Revenue drop | >50% YoY decline | High |
| Negative equity | Stockholders' equity < 0 | High |
| Negative operating income | Operating income < 0 | Medium |
| High R&D intensity | R&D / Revenue > 25% | Low |

---

## Testing Strategy

Only **deterministic components** are unit tested (76 tests). LLM-dependent components are verified at **runtime** by the three Gates:

| Component | Testing Method |
|-----------|---------------|
| DCF Engine, Ratios, Multiples | Unit tests (exact math) |
| Anomaly Detection | Unit tests (rule-based) |
| Gates G1, G2, G3 | Unit tests (boundary checks) |
| Archetype Classifier | Unit tests (threshold logic) |
| Peer Lookup, Method Selection | Unit tests (mapping logic) |
| Growth Metrics, Margins, Health | Unit tests (calculations) |
| Filing Analyst (ReAct) | Runtime — G1 validates input |
| Assumption Generator (LLM) | Runtime — G2 validates output |
| Report Writer (LLM) | Runtime — G3 checks report presence |

---

## Supported Tickers

The system works for **any company listed on SEC EDGAR**. Peer comparison quality varies:

- **Full peer support:** AAPL, MSFT, TSLA, AMZN, GOOGL, META, NVDA, JPM, GS, BAC, JNJ, PFE, UNH, XOM, CVX, WMT, COST, DIS, NFLX, CRM
- **Fallback (SPY benchmark):** All other SEC-listed companies

---

## Technology Stack

- **LangGraph** — State machine orchestration with conditional edges
- **LangChain + OpenAI** — LLM integration with tool binding
- **Pydantic v2** — Type-safe data models with validation
- **SEC EDGAR XBRL API** — Financial data source (no API key needed)
- **Rich** — Terminal UI with progress indicators
- **pytest** — Unit testing framework

---

## Demo Mode

Set `DEMO_MODE=true` in `.env` to run without an API key. Demo mode uses a `MockLLM` class that:

- Bypasses all agentic behavior (no ReAct loop)
- Uses `_deterministic_plan()` instead of LLM calls
- Produces consistent, reproducible output
- Useful for testing pipeline flow and presentation demos

---

## License

Academic project — Sabanci University CS48012, Fall 2026.
