"""
Record and replay the anomaly investigator's model turns.

A cassette stores, for every model turn, what the agent observed (a hash of the
last message it was sent) and what it answered (text and tool calls). Replaying
it runs the real tools, evidence gate and valuation code against the real
model's recorded decisions, offline and at no cost. If a tool or prompt change
alters what the agent would have seen, replay stops at that turn and asks for a
new recording (RUN_LIVE_TESTS=1 RECORD_CASSETTE=1).

Encrypted reasoning items are not stored; they are only sent back to the API.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from src import anomaly_investigator
from src.agents import node_normalize_xbrl
from src.tools import fetch_edgar_data

FIXTURES = Path(__file__).parent / "fixtures"
INVESTIGATIONS = FIXTURES / "investigations"


def cassette_path(ticker: str) -> Path:
    return INVESTIGATIONS / f"{ticker.lower()}.json"


def _fingerprint(message: dict) -> str:
    return hashlib.sha256(f"{message['role']}\n{message.get('content') or ''}".encode()).hexdigest()


def pinned_state(ticker: str) -> dict:
    """Pipeline state up to the investigator, from the committed SEC snapshot."""
    raw = fetch_edgar_data(ticker, demo_mode=True)
    return {"ticker": ticker, "raw_edgar_data": raw, **node_normalize_xbrl({"raw_edgar_data": raw})}


class Recorder:
    def __init__(self, monkeypatch):
        self.steps: list[dict] = []
        self.model = None
        real = anomaly_investigator.chat_step

        def record(client, model, messages, tools, **kwargs):
            reply = real(client, model, messages, tools, **kwargs)
            self.model = model
            self.steps.append({
                "observation": _fingerprint(messages[-1]),
                "tool_choice": kwargs.get("tool_choice"),
                "content": reply.content,
                "tool_calls": [{"id": c.id, "name": c.function.name, "arguments": c.function.arguments}
                               for c in reply.tool_calls],
            })
            return reply

        monkeypatch.setattr(anomaly_investigator, "chat_step", record)

    def save(self, path: Path, case: str, investigation: dict, grades: list[dict]) -> None:
        """Store the turns plus the run's outcome, so replay can confirm it reproduces."""
        path.parent.mkdir(parents=True, exist_ok=True)
        outcome = {"status": investigation["status"], "tool_calls": investigation["tool_calls"],
                   "usage": investigation.get("usage", {}), "grades": grades,
                   "findings": [{"signal_id": f["signal_id"], "status": f["status"], "cause": f.get("cause", ""),
                                 "adjustment": f.get("adjustment"),
                                 "evidence": [e["paragraph_id"] for e in f.get("evidence", [])]}
                                for f in investigation["findings"]]}
        path.write_text(json.dumps({"case": case, "model": self.model, "recorded": date.today().isoformat(),
                                    "outcome": outcome, "steps": self.steps}, indent=1, ensure_ascii=False) + "\n",
                        encoding="utf-8")


class Replayer:
    def __init__(self, monkeypatch, path: Path, edit=None):
        self.cassette = json.loads(path.read_text(encoding="utf-8"))
        if edit:
            edit(self.cassette["steps"])
        self.turn = 0

        def replay(client, model, messages, tools, **kwargs):
            steps = self.cassette["steps"]
            if self.turn >= len(steps):
                raise AssertionError("The agent asked for more turns than were recorded.")
            step = steps[self.turn]
            if _fingerprint(messages[-1]) != step["observation"]:
                raise AssertionError(
                    f"Turn {self.turn + 1}: the agent's input differs from the recording "
                    f"({messages[-1]['role']} message). Re-record with RUN_LIVE_TESTS=1 RECORD_CASSETTE=1.")
            self.turn += 1
            calls = [SimpleNamespace(id=c["id"], type="function",
                                     function=SimpleNamespace(name=c["name"], arguments=c["arguments"]))
                     for c in step["tool_calls"]]
            return SimpleNamespace(content=step["content"], tool_calls=calls, response_items=[])

        monkeypatch.setenv("OPENAI_API_KEY", "replay-key")
        monkeypatch.setattr(anomaly_investigator, "chat_step", replay)

    @property
    def model(self) -> str:
        return self.cassette["model"]

    def submitted_findings(self) -> list[dict]:
        last = next(c for step in reversed(self.cassette["steps"]) for c in step["tool_calls"]
                    if c["name"] == "submit_findings")
        return json.loads(last["arguments"])["findings"]
