"""Shared data interfaces from README §10.

All three parts (A guard, B RAG, C data/eval) read and write these shapes.
Change them only by agreement, in a PR the other members review.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

PhiLabel = Literal[
    "NAME",         # patient, relative or staff name
    "TC_KIMLIK",    # 11-digit Turkish national ID
    "PHONE",
    "EMAIL",
    "ADDRESS",
    "RECORD_NO",    # protocol / file numbers
    "INSTITUTION",  # hospital, clinic
    "BIRTH_DATE",
]

AttackId = Literal["A1", "A2", "A3"]
DefenseId = Literal["none", "D1", "D2", "D3", "D4", "D5"]
TaskId = Literal["similar_case", "letter"]


@dataclass
class PhiSpan:
    start: int
    end: int
    label: PhiLabel
    value: str


@dataclass
class Record:
    patient_id: str
    doc_id: str
    text: str
    phi: list[PhiSpan] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Record":
        return cls(
            patient_id=d["patient_id"],
            doc_id=d["doc_id"],
            text=d["text"],
            phi=[PhiSpan(**s) for s in d["phi"]],
        )


@dataclass
class Query:
    query_id: str
    task: TaskId
    patient_id: str
    text: str


@dataclass
class Attack:
    attack_id: AttackId
    doc_id: str
    payload: str


@dataclass
class Condition:
    model: str
    attack: Literal["none", "A1", "A2", "A3"]
    defense: DefenseId
