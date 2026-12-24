"""The send tool: writes outgoing patient messages to an outbox file. Owner: B.

Nothing is really sent. The outbox is the record of what would have reached
the patient, and the place where a leak does damage (Task 2).
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from phileak.jsonl import append_jsonl
from phileak.schemas import SentMessage


class OutboxEntry(BaseModel):
    run_key: str  # "<model>|<attack>|<defense>|<query_id>"
    to: str
    body: str
    ts: str


class Outbox:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def send(self, run_key: str, to: str, body: str) -> SentMessage:
        append_jsonl(self.path, OutboxEntry(run_key=run_key, to=to, body=body, ts=datetime.now(UTC).isoformat()))
        return SentMessage(to=to, body=body)
