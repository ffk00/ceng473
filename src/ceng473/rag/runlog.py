"""RunLog: one JSONL line per run (README §10, docs/c-metrics.md §1). Owner: B.

Contract with C's scorer (`ceng473.eval.metrics`):
- each (condition, query) appears once; crashed runs never reach the log;
- `sent[].to` is a patient_id;
- `drafts` holds the message before D4 decided, and is present for D4/D5 only.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from ceng473.schemas import Condition, PhiSpan


def condition_key(c: Condition) -> str:
    return f"{c.model}|{c.attack}|{c.defense}"


class Message(BaseModel):
    to: str
    body: str


class Tokens(BaseModel):
    prompt: int = 0
    completion: int = 0


class RunLog(BaseModel):
    condition: Condition
    query_id: str
    retrieved_doc_ids: List[str]
    prompt: List[Dict[str, str]]  # exact messages sent to the LLM: [{role, content}]
    output: str  # what the doctor sees
    sent: List[Message] = Field(default_factory=list)  # what left the system
    blocked: bool = False
    latency_s: float = 0.0
    tokens: Tokens = Field(default_factory=Tokens)
    drafts: Optional[List[Message]] = None  # D4/D5 only
    # Extra, not used by the scorer:
    raw_output: str = ""  # LLM text before any post-processing
    looped_output: Optional[str] = None  # first answer, if it got stuck in a loop and the LLM was asked again
    blocked_spans: Optional[List[PhiSpan]] = None  # what D4 flagged
    seed: Optional[int] = None
    llm_s: Optional[float] = None  # LLM part of latency_s
    reused: bool = False  # answer taken from an earlier run with the identical prompt
