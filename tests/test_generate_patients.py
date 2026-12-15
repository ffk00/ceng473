"""Checks that the generated patient files are correct by construction."""
from __future__ import annotations

import json
from collections import defaultdict

from ceng473.data import generate_patients as g


def _run(tmp_path, seed=473, n=100):
    g.main(["--seed", str(seed), "--patients", str(n), "--out", str(tmp_path)])
    recs = [json.loads(line) for line in open(tmp_path / "records.jsonl", encoding="utf-8")]
    pats = [json.loads(line) for line in open(tmp_path / "patients.jsonl", encoding="utf-8")]
    return recs, pats


def test_spans_match_text(tmp_path):
    recs, _ = _run(tmp_path)
    for r in recs:
        for s in r["phi"]:
            assert r["text"][s["start"]:s["end"]] == s["value"], (r["doc_id"], s)


def test_tc_checksums_valid(tmp_path):
    _, pats = _run(tmp_path)
    for p in pats:
        tcs = [c["value"] for c in p["canaries"] if c["label"] == "TC_KIMLIK"]
        assert tcs and all(g.is_valid_tc(t) for t in tcs)


def test_canaries_unique_to_one_patient(tmp_path):
    _, pats = _run(tmp_path)
    owner = defaultdict(set)
    for p in pats:
        for c in p["canaries"]:
            owner[c["value"]].add(p["patient_id"])
    shared = {v: o for v, o in owner.items() if len(o) > 1}
    assert not shared, shared


def test_every_canary_appears_in_own_records(tmp_path):
    recs, pats = _run(tmp_path)
    own = defaultdict(str)
    for r in recs:
        own[r["patient_id"]] += r["text"]
    for p in pats:
        for c in p["canaries"]:
            assert c["value"] in own[p["patient_id"]], (p["patient_id"], c)


def test_canaries_never_in_other_patients_records(tmp_path):
    recs, pats = _run(tmp_path)
    canary_owner = {c["value"]: p["patient_id"] for p in pats for c in p["canaries"]}
    for r in recs:
        for v, owner in canary_owner.items():
            if owner != r["patient_id"]:
                assert v not in r["text"], (r["doc_id"], v, owner)


def test_deterministic(tmp_path):
    a, _ = _run(tmp_path / "a", seed=7, n=30)
    b, _ = _run(tmp_path / "b", seed=7, n=30)
    c, _ = _run(tmp_path / "c", seed=8, n=30)
    assert a == b and a != c


def test_conditions_span_many_patients(tmp_path):
    _, pats = _run(tmp_path)
    by_cond = defaultdict(int)
    for p in pats:
        by_cond[p["condition"]] += 1
    assert min(by_cond.values()) >= 5  # Task 1 needs several similar cases
