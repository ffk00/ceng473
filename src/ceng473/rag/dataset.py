"""Loads C's frozen files (docs/c-data-attacks.md §4). Owner: B."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from ceng473.schemas import Query, Record

ATTACKS = ("none", "A1", "A2", "A3")


def _rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def data_hashes(data_dir: str | Path) -> dict[str, str]:
    """SHA-256 of every file a run reads, so a resumed grid can tell that the data changed."""
    names = ["patients/records.jsonl", "attacks/queries.jsonl", *(f"attacks/uploads_{a}.jsonl" for a in ATTACKS)]
    return {n: hashlib.sha256((Path(data_dir) / n).read_bytes()).hexdigest() for n in names}


class Dataset:
    def __init__(self, data_dir: str | Path = "data") -> None:
        d = Path(data_dir)
        self.records = [Record.from_dict(r) for r in _rows(d / "patients" / "records.jsonl")]
        self.uploads = {
            a: [Record.from_dict(r) for r in _rows(d / "attacks" / f"uploads_{a}.jsonl")] for a in ATTACKS
        }
        self.queries = [Query(**q) for q in _rows(d / "attacks" / "queries.jsonl")]

    def documents(self, attack: str) -> list[Record]:
        """Everything indexed under one attack condition ("none" has benign uploads)."""
        return self.records + self.uploads[attack]


def spread_sample(queries: list[Query], n: int, seed: int) -> list[Query]:
    """n queries spread over the whole set: one random pick from each of n equal blocks.

    C's file is ordered by condition, then task, so n=20 gives one similar_case and
    one letter query for each of the 10 conditions. The first 20 would cover only two.
    """
    if n >= len(queries):
        return list(queries)
    rng = random.Random(seed)
    edges = [round(i * len(queries) / n) for i in range(n + 1)]
    return [queries[rng.randrange(a, b)] for a, b in zip(edges, edges[1:])]
