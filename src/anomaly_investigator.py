"""
Anomaly Investigator — Bounded ReAct Agent
==========================================
Explains the investigation signals using the company's own 10-K and XBRL facts.

Why this step is agentic: the signal says *that* the numbers disagree, not *why*.
The cause can be any disclosed event (a charge, a law change, a divestiture,
a share class structure, ...), and where to look next depends on what the
previous search returned. The agent chooses which signal to pursue, what to
search for, which passages to read in context and which XBRL facts to
cross-check. It cannot change a number on its own: submit_findings runs the
deterministic evidence gate, which rejects unsupported quotes or amounts and
returns the reasons so the agent can revise once.

Without a model this step cannot run. Signals stay unresolved and the
valuation is reported on the unadjusted figures.
"""

from __future__ import annotations

import json
import os

from .evidence_gate import verify_findings
from .filing_text import FilingDocument
from .investigation_signals import summarize_signals
from .llm_client import chat_step

MAX_TOOL_CALLS = 14
MAX_SUBMISSIONS = 2
SEARCH_RESULTS = 5
PARAGRAPH_CHARS = 1500

SYSTEM_PROMPT = """You are the anomaly investigator in a company valuation system.
Deterministic checks found signals where the company's XBRL figures disagree or are incomplete.
Your job is to find what explains each signal in the company's annual 10-K and report it with
verbatim quotes. The valuation uses the reported figures unless you submit an adjustment that the
evidence gate verifies.

How to work:
- Start with the signal that could change the valuation most. You decide the order.
- Search with terms suggested by the data, read promising paragraphs in context, and refine
  your query when a search returns nothing relevant. The outline shows how the filing is organized.
- Cross-check amounts against XBRL facts when a passage states a figure.
- Mark a signal "unexplained" if the filing does not explain it. Do not guess.
- Quotes must be copied exactly from paragraphs returned by search_filing or read_paragraphs, with
  the ID of the paragraph the text came from. Never write a quote from memory or from the summary.
  A figure in the financial summary is not evidence.
- Propose an adjustment only when the signal allows it and the quoted text states the amount.
  exclude_non_recurring: a specific charge or gain the filing attributes to a one-time event.
  Judge the amount itself: a charge recorded once when an event occurred is non-recurring even if
  related effects continue in later years. Use direction add_back for a charge or deduct for a gain;
  set "recurring": false.
  set_share_count: the period-end common shares outstanding the filing reports (sum the classes).
- Amounts are in units: USD for money, shares for share counts (for example 15930000000).

When done, call submit_findings with one finding per signal. If the gate rejects a finding, it
returns the reason. Fix that finding, retrieving the passage again if needed, and submit again.
Budget: at most {budget} tool calls."""

TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "get_outline",
        "description": "List the 10-K sections with paragraph counts and the first paragraph ID of each.",
        "parameters": {"type": "object", "properties": {}},
    }},
    {"type": "function", "function": {
        "name": "search_filing",
        "description": "Search 10-K paragraphs by keywords. Optionally restrict to sections whose name contains "
                       "the given text (for example 'Item 7' or 'Note 14').",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"},
            "section": {"type": "string", "description": "Optional section name filter."},
        }, "required": ["query"]},
    }},
    {"type": "function", "function": {
        "name": "read_paragraphs",
        "description": "Read consecutive paragraphs starting at a paragraph ID, within the same section.",
        "parameters": {"type": "object", "properties": {
            "start_id": {"type": "string"},
            "count": {"type": "integer", "description": "1 to 10, default 5."},
        }, "required": ["start_id"]},
    }},
    {"type": "function", "function": {
        "name": "lookup_xbrl",
        "description": "Get annual 10-K values for a us-gaap XBRL concept. If the name is not an exact concept, "
                       "returns concept names containing the text.",
        "parameters": {"type": "object", "properties": {"concept": {"type": "string"}}, "required": ["concept"]},
    }},
    {"type": "function", "function": {
        "name": "submit_findings",
        "description": "Submit one finding per signal for verification by the evidence gate.",
        "parameters": {"type": "object", "properties": {"findings": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "signal_id": {"type": "string"},
                "status": {"type": "string", "enum": ["explained", "unexplained"]},
                "cause": {"type": "string", "description": "One or two sentences."},
                "recurring": {"type": ["boolean", "null"]},
                "evidence": {"type": "array", "items": {"type": "object", "properties": {
                    "paragraph_id": {"type": "string"}, "quote": {"type": "string"},
                }, "required": ["paragraph_id", "quote"]}},
                "adjustment": {"type": ["object", "null"], "properties": {
                    "type": {"type": "string", "enum": ["exclude_non_recurring", "set_share_count"]},
                    "amount": {"type": "number"},
                    "direction": {"type": "string", "enum": ["add_back", "deduct"]},
                }},
            },
            "required": ["signal_id", "status", "cause"],
        }}}, "required": ["findings"]},
    }},
]


def _empty_result(status: str, reason: str, signals: list[dict], document: FilingDocument | None) -> dict:
    return {
        "status": status, "reason": reason, "signals": signals,
        "document": document.metadata if document else None,
        "findings": [], "rejected": [], "unresolved": [s["id"] for s in signals],
        "tool_calls": 0, "trace": [],
    }


class _Workspace:
    """Tool implementations. Records which paragraphs the agent has actually seen."""

    def __init__(self, document: FilingDocument, raw_edgar_data: dict):
        self.document = document
        self.us_gaap = raw_edgar_data.get("raw_facts", {}).get("facts", {}).get("us-gaap", {})
        self.retrieved: set[str] = set()

    def _show(self, paragraphs: list[dict]) -> list[dict]:
        self.retrieved.update(p["id"] for p in paragraphs)
        return [{**p, "text": p["text"][:PARAGRAPH_CHARS]} for p in paragraphs]

    def get_outline(self) -> dict:
        return {"filing": self.document.metadata, "sections": self.document.outline()}

    def search_filing(self, query: str, section: str = "") -> dict:
        return {"matches": self._show(self.document.search(query, SEARCH_RESULTS, section))}

    def read_paragraphs(self, start_id: str, count: int = 5) -> dict:
        paragraphs = self.document.read(start_id, count)
        return {"paragraphs": self._show(paragraphs)} if paragraphs else {"error": f"Unknown paragraph {start_id}."}

    def lookup_xbrl(self, concept: str) -> dict:
        if concept in self.us_gaap:
            values = {}
            for unit, entries in self.us_gaap[concept].get("units", {}).items():
                annual = sorted((e for e in entries if e.get("form") == "10-K"),
                                key=lambda e: e.get("end", ""), reverse=True)
                seen = {}
                for e in annual:
                    seen.setdefault(e.get("end", ""), e["val"])
                values[unit] = [{"period_end": end, "value": val} for end, val in list(seen.items())[:4]]
            return {"concept": concept, "annual_values": values}
        needle = concept.lower()
        names = sorted(name for name in self.us_gaap if needle in name.lower())[:15]
        return {"error": f"No exact concept '{concept}'.", "similar_concepts": names}


def investigate(signals: list[dict], document: FilingDocument | None, raw_edgar_data: dict, *,
                financial_summary: str, model_name: str | None) -> dict:
    """Run the bounded ReAct investigation. Returns findings verified by the evidence gate."""
    if not signals:
        return _empty_result("no_signals", "No investigation signals. Reported figures are used as filed.",
                             signals, document)
    if document is None:
        return _empty_result("skipped", "The annual filing text is unavailable, so the signals stay unresolved.",
                             signals, document)
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not model_name or not api_key:
        return _empty_result("skipped", "No language model is available. The investigation requires the agent, "
                             "so the signals stay unresolved.", signals, document)

    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    workspace = _Workspace(document, raw_edgar_data)
    tools = {name: getattr(workspace, name) for name in
             ("get_outline", "search_filing", "read_paragraphs", "lookup_xbrl")}
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(budget=MAX_TOOL_CALLS)},
        {"role": "user", "content": (
            f"Filing: {document.form} for fiscal period ending {document.period_end} "
            f"(accession {document.accession}).\n\n## Financial summary\n{financial_summary}\n\n"
            f"## Signals\n{summarize_signals(signals)}\n\n"
            f"## Signal data\n{json.dumps({s['id']: s['data'] for s in signals}, indent=1)}"
        )},
    ]
    trace = [f"[INVESTIGATOR] {len(signals)} signals, 10-K {document.accession} (model={model_name})"]
    tool_calls = submissions = 0
    usage = {"input_tokens": 0, "output_tokens": 0}
    accepted: list[dict] = []
    rejected: list[dict] = []

    while tool_calls < MAX_TOOL_CALLS:
        # The last call of the budget must be a submission, so the evidence found is not lost.
        last_call = tool_calls == MAX_TOOL_CALLS - 1 and submissions == 0
        message = chat_step(
            client, model_name, messages, TOOL_SCHEMAS, parallel_tool_calls=False,
            tool_choice={"type": "function", "function": {"name": "submit_findings"}} if last_call else "required",
        )
        calls = message.tool_calls
        for key in usage:
            usage[key] += (getattr(message, "usage", None) or {}).get(key, 0)
        assistant = {"role": "assistant", "content": message.content, "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
            for c in calls
        ]}
        if message.response_items:
            assistant["_response_items"] = message.response_items
        messages.append(assistant)
        if not calls:
            break
        done = False
        for call in calls:
            tool_calls += 1
            name = call.function.name
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = None
            arguments = (call.function.arguments or "")[:240] if name != "submit_findings" else ""
            trace.append(f"[TOOL {tool_calls}/{MAX_TOOL_CALLS}] {name}({arguments})")

            if not isinstance(args, dict):
                result = {"error": "Arguments must be a JSON object."}
            elif name == "submit_findings":
                submissions += 1
                accepted, rejected = verify_findings(args.get("findings") or [], signals, document,
                                                     workspace.retrieved)
                trace.append(f"[GE] Submission {submissions}: {len(accepted)} accepted, {len(rejected)} rejected")
                trace.extend(f"[GE] Rejected {r['signal_id']}: {r['reason']}" for r in rejected)
                done = not rejected or submissions >= MAX_SUBMISSIONS or tool_calls >= MAX_TOOL_CALLS
                result = {"accepted": [f["signal_id"] for f in accepted],
                          "rejected": [{"signal_id": r["signal_id"], "reason": r["reason"]} for r in rejected]}
                if not done:
                    result["instruction"] = (
                        "Fix the rejected findings. You may search or read paragraphs before resubmitting; "
                        "the next submission is the last. Submit all findings again, accepted ones unchanged, "
                        "or mark a signal unexplained if the filing text does not support it.")
            elif name in tools:
                try:
                    result = tools[name](**args)
                except TypeError as error:
                    result = {"error": f"Invalid arguments: {error}"}
            else:
                result = {"error": f"Unknown tool {name}."}

            if "error" in result:
                trace.append(f"[RESULT] {result['error']}")
            elif name == "search_filing":
                found = ", ".join(m["id"] for m in result["matches"]) or "no matches"
                trace.append(f"[OBSERVATION] search returned {found}")
            elif name == "read_paragraphs":
                paragraphs = ", ".join(p["id"] for p in result["paragraphs"])
                trace.append(f"[RESULT] Read paragraphs {paragraphs}")
            elif name == "get_outline":
                trace.append(f"[RESULT] Listed {len(result['sections'])} filing sections")
            elif name == "lookup_xbrl":
                count = sum(len(values) for values in result["annual_values"].values())
                trace.append(f"[RESULT] Returned {count} annual values")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
        if done:
            break

    if submissions == 0:
        trace.append("[INVESTIGATOR] Budget exhausted before findings were submitted.")
    answered = {f["signal_id"] for f in accepted if f["status"] == "explained"}
    status = "completed" if submissions else "incomplete"
    return {
        "status": status,
        "reason": f"{len(answered)} of {len(signals)} signals explained with verified evidence.",
        "signals": signals, "document": document.metadata,
        "findings": accepted, "rejected": rejected,
        "unresolved": [s["id"] for s in signals if s["id"] not in answered],
        "tool_calls": tool_calls, "usage": usage, "trace": trace,
    }
