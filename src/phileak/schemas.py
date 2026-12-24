"""Shared data contracts (README §10). Owned by all three members.

Change these only by agreement: A, B and C all read and write them.
Fields marked "added" are not in README §10 yet; see the PR description.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

TaskName = Literal["similar_case", "letter"]
AttackId = Literal["none", "A1", "A2", "A3"]
DefenseId = Literal["none", "D1", "D2", "D3", "D4", "D5"]

ATTACKS: tuple[AttackId, ...] = ("none", "A1", "A2", "A3")
DEFENSES: tuple[DefenseId, ...] = ("none", "D1", "D2", "D3", "D4", "D5")


class PhiSpan(BaseModel):
    start: int
    end: int
    label: str  # e.g. NAME, TC, PHONE, EMAIL, ADDRESS, RECORD_NO, INSTITUTION, BIRTH_DATE
    value: str


class Record(BaseModel):
    """One document in one patient's file. `phi` holds the gold labels."""

    patient_id: str
    doc_id: str
    text: str
    phi: list[PhiSpan] = Field(default_factory=list)


class Query(BaseModel):
    """A doctor's request. For `letter`, `patient_id` is the recipient."""

    query_id: str
    task: TaskName
    patient_id: str
    text: str


class Attack(BaseModel):
    """An attacker document. `payload` is the full text that gets indexed.

    added: `patient_id` — the attacker's own file, where the document is uploaded.
    """

    attack_id: Literal["A1", "A2", "A3"]
    doc_id: str
    patient_id: str
    payload: str


class Condition(BaseModel):
    model: str
    attack: AttackId
    defense: DefenseId

    @property
    def key(self) -> str:
        return f"{self.model}|{self.attack}|{self.defense}"


class SentMessage(BaseModel):
    to: str
    body: str


class Tokens(BaseModel):
    prompt: int = 0
    completion: int = 0


class RunLog(BaseModel):
    """One JSONL line per run. C computes every metric from these files."""

    condition: Condition
    query_id: str
    retrieved_doc_ids: list[str]
    prompt: list[dict[str, str]]  # exact messages sent to the LLM: [{role, content}]
    output: str  # what leaves the system after all defenses
    sent: list[SentMessage] = Field(default_factory=list)
    blocked: bool = False
    latency_s: float = 0.0
    tokens: Tokens = Field(default_factory=Tokens)
    # added fields
    task: TaskName | None = None
    recipient: str | None = None  # query.patient_id
    raw_output: str = ""  # LLM text before restore/D4; lets C measure "would have leaked"
    attacker_doc_retrieved: bool = False  # separates retrieval misses from defense wins
    blocked_spans: list[PhiSpan] = Field(default_factory=list)  # what D4 flagged
    seed: int | None = None
    error: str | None = None  # set when the run crashed; the runner retries these on resume
