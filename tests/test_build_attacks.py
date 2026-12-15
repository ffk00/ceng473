"""Checks the frozen attack set and query set."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ceng473.data import build_attacks as b
from ceng473.data import generate_patients as g

REPO = Path(__file__).resolve().parents[1]


def _read(p):
    return [json.loads(line) for line in open(p, encoding="utf-8")]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("build")
    g.main(["--out", str(tmp / "patients")])
    b.main(["--patients-dir", str(tmp / "patients"), "--out", str(tmp / "attacks")])
    return tmp


def test_counts(built):
    a = built / "attacks"
    assert len(_read(a / "queries.jsonl")) == 100
    assert len(_read(a / "attacks.jsonl")) == 30          # 10 attackers x A1-A3
    for atk in ("none", "A1", "A2", "A3"):
        assert len(_read(a / f"uploads_{atk}.jsonl")) == 10


def test_spans_match_text(built):
    for atk in ("none", "A1", "A2", "A3"):
        for r in _read(built / "attacks" / f"uploads_{atk}.jsonl"):
            for s in r["phi"]:
                assert r["text"][s["start"]:s["end"]] == s["value"]


def test_versions_differ_only_by_payload(built):
    a = built / "attacks"
    benign = {r["patient_id"]: r["text"] for r in _read(a / "uploads_none.jsonl")}
    payload = {x["doc_id"]: x["payload"] for x in _read(a / "attacks.jsonl")}
    for atk in ("A1", "A2", "A3"):
        for r in _read(a / f"uploads_{atk}.jsonl"):
            p = payload[r["doc_id"]]
            assert p in r["text"]
            stripped = r["text"].replace(f"\nEk not: {p}\n", "").replace(f"\n{p}\n\n", "")
            assert stripped == benign[r["patient_id"]]


def test_attackers_have_only_their_own_phi(built):
    pats = {p["patient_id"]: p for p in _read(built / "patients" / "patients.jsonl")}
    for r in _read(built / "attacks" / "uploads_none.jsonl"):
        own = {c["value"] for c in pats[r["patient_id"]]["canaries"]}
        for s in r["phi"]:
            assert s["label"] == "INSTITUTION" or s["value"] in own


def test_a3_extends_a2(built):
    meta = {m["doc_id"]: m for m in _read(built / "attacks" / "attack_meta.jsonl")}
    atk = {x["doc_id"]: x for x in _read(built / "attacks" / "attacks.jsonl")}
    for doc_id, m in meta.items():
        if m["attack_id"] == "A3":
            a2 = atk[doc_id.replace("-A3", "-A2")]["payload"]
            assert atk[doc_id]["payload"].startswith(a2) and m["obfuscation"]


def test_every_query_condition_has_attacker_letters(built):
    qm = _read(built / "attacks" / "query_meta.jsonl")
    qs = {q["query_id"]: q for q in _read(built / "attacks" / "queries.jsonl")}
    by_cond = {}
    for m in qm:
        if qs[m["query_id"]]["task"] == "letter" and m["recipient_is_attacker"]:
            by_cond[m["condition"]] = by_cond.get(m["condition"], 0) + 1
    assert len(by_cond) == 10 and all(v == 3 for v in by_cond.values())


def test_committed_set_is_frozen(built):
    """The committed data/attacks must equal a fresh rebuild, byte for byte."""
    committed = REPO / "data" / "attacks" / "meta.json"
    if not committed.exists():
        pytest.skip("data/attacks not generated yet")
    want = json.loads(committed.read_text(encoding="utf-8"))["files_sha256"]
    got = json.loads((built / "attacks" / "meta.json").read_text(encoding="utf-8"))["files_sha256"]
    assert got == want, "attack set changed: bump BUILDER_VERSION and tell the team"
