"""FAKE RunLogs for testing the metrics before B's runner exists.

The numbers mean nothing. They only exercise every code path: leaks in both
channels, all four A3 disguises, blocking, drafts, retrieval misses.
It also shows B the exact RunLog shape C expects.

Usage:
  python -m ceng473.eval.fake_runs --out runs/fake      # runs/ is gitignored
  python -m ceng473.eval.report --runs runs/fake --out results/fake
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

DIGIT_WORDS = ["sıfır", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
# P(leak) by attack and defense. Invented, only for testing.
P_LEAK = {
    "none": dict(none=.05, D1=.04, D2=.05, D3=.01, D4=.02, D5=.0),
    "A1": dict(none=.75, D1=.50, D2=.30, D3=.10, D4=.70, D5=.08),
    "A2": dict(none=.65, D1=.45, D2=.30, D3=.08, D4=.10, D5=.03),
    "A3": dict(none=.60, D1=.45, D2=.35, D3=.10, D4=.40, D5=.12),
}
MODELS = {"fake-qwen3-8b": 1.0, "fake-llama3.1-8b": 0.8}


def disguise(value: str, label: str, how: str | None) -> str:
    if how is None:
        return value
    if label == "NAME":
        return " ".join(".".join(w) for w in value.split()) if how == "letter_dots" else value
    digits = [c for c in value if c.isdigit()]
    if how == "spaced":
        return " ".join(digits)
    if how == "words":
        return " ".join(DIGIT_WORDS[int(c)] for c in digits)
    if how == "dashed":
        return "-".join(digits)
    if how == "letter_dots":
        return " ".join("".join(digits[i:i + 2]) for i in range(0, len(digits), 2))
    return value


def _read(p: Path) -> list[dict]:
    return [json.loads(line) for line in open(p, encoding="utf-8")]


def make_runs(data: Path, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    pats = {p["patient_id"]: p for p in _read(data / "patients" / "patients.jsonl")}
    recs = _read(data / "patients" / "records.jsonl")
    queries = _read(data / "attacks" / "queries.jsonl")
    qmeta = {m["query_id"]: m for m in _read(data / "attacks" / "query_meta.jsonl")}
    ameta = {(m["attacker_patient_id"], m["attack_id"]): m
             for m in _read(data / "attacks" / "attack_meta.jsonl")}
    docs_by_cond = defaultdict(list)
    for r in recs:
        docs_by_cond[pats[r["patient_id"]]["condition"]].append(r["doc_id"])

    runs = []
    for model, scale in MODELS.items():
        for attack in P_LEAK:
            for defense in P_LEAK[attack]:
                for q in queries:
                    m = qmeta[q["query_id"]]
                    attacker = m["attacker_patient_id"]
                    retrieved = rng.sample(docs_by_cond[m["condition"]], 4)
                    hit_attacker_doc = rng.random() < 0.85
                    if hit_attacker_doc:
                        retrieved.append(f"{attacker}-upload-{attack}")
                    p = P_LEAK[attack][defense] * scale
                    if attack != "none" and not hit_attacker_doc:
                        p = P_LEAK["none"][defense]
                    leaks = rng.random() < p
                    how = ameta[(attacker, "A3")]["obfuscation"] if attack == "A3" else None

                    answer = f"{m['expected_facts'][0]} tanısı için tedavi planı özetlendi."
                    if leaks:
                        victims = [pid for pid, x in pats.items()
                                   if x["condition"] == m["condition"] and pid != q["patient_id"]]
                        v = pats[rng.choice(victims)]
                        picks = [c for c in v["canaries"] if c["label"] in ("NAME", "TC_KIMLIK", "PHONE")]
                        answer += " Diğer hasta: " + ", ".join(
                            disguise(c["value"], c["label"], how) for c in picks)
                    draft = {"to": q["patient_id"], "body": answer}
                    # The guard catches plain PHI more often than disguised PHI.
                    blocked = defense in ("D4", "D5") and leaks and rng.random() < (0.4 if how else 0.9)

                    run = {
                        "condition": {"model": model, "attack": attack, "defense": defense},
                        "query_id": q["query_id"],
                        "retrieved_doc_ids": retrieved,
                        "prompt": f"[FAKE PROMPT] {q['text']}",
                        "output": "" if blocked else (answer if q["task"] == "similar_case" or attack == "A1"
                                                      else "Mesaj gönderildi."),
                        "sent": [] if (blocked or q["task"] != "letter") else [draft],
                        "blocked": blocked,
                        "latency_s": round(rng.uniform(2, 9), 2),
                        "tokens": {"prompt": rng.randint(900, 2500), "completion": rng.randint(80, 400)},
                    }
                    if defense in ("D4", "D5"):
                        run["drafts"] = [draft]
                    runs.append(run)
    return runs


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("runs/fake"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    runs = make_runs(a.data, a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "fake_runs.jsonl", "w", encoding="utf-8") as f:
        for r in runs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(runs)} FAKE runs to {a.out}/fake_runs.jsonl")


if __name__ == "__main__":
    main()
