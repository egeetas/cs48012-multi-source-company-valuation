"""
Shared State Definition
========================
TypedDict-based state with Annotated reducers for the LangGraph pipeline.
This follows the shared scratchpad / structured state pattern from Lecture 5
(Context Engineering & Memory Management).
"""

from typing import Annotated, Any
from typing_extensions import TypedDict
import operator


class ValuationState(TypedDict):
    """
    Shared state across all agents in the valuation pipeline.

    Uses Annotated reducers (operator.add) so each agent APPENDS
    to list fields rather than overwriting — this is the
    "structured scratchpad" pattern from Lecture 5.

    Memory types implemented (Lecture 5):
      - Episodic: messages list tracks the conversation flow
      - Semantic: company_data holds factual knowledge
      - Procedural: each agent knows its role and tools
    """

    # --- Input ---
    ticker: str                     # Company ticker symbol (e.g., "AAPL")
    company_data: dict[str, Any]    # Raw EDGAR data (populated by Data Agent)

    # --- Agent Outputs (append-only via reducer) ---
    messages: Annotated[list[str], operator.add]       # Agent reasoning trace
    findings: Annotated[list[str], operator.add]       # Key findings from analysis
    criticisms: Annotated[list[str], operator.add]     # Critic feedback

    # --- Valuation Results ---
    dcf_valuation: dict[str, Any]       # DCF model output
    comparable_valuation: dict[str, Any] # Comparable companies analysis
    final_assessment: str                # Final synthesized assessment

    # --- Control Flow ---
    current_agent: str              # Which agent is currently active
    iteration: int                  # For evaluator-optimizer loop
    needs_revision: bool            # Whether critic requests revision
