"""PHI F1 of every guard on two public Turkish clinical benchmarks. Owner: A.

    python -m ceng473.guard.benchmarks --root ~/ceng473-data --out results/benchmarks

MultiGraSCCo-tr  63 synthetic clinical letters (Baroud et al. 2026, CC BY 4.0).
TR-EHR           100 real hospital notes, official test split (Dilmaç & Alpkocak 2026, CC BY-NC 4.0 and a
                 data use agreement). Only scores may leave the machine: never print, log or commit its text.

Neither is ever used for training. `--split dev` scores TR-EHR's dev split, for development.

A word is a positive if gold marks it as PHI. Word level, because the two corpora and the guards split the
same value into spans differently. Categories outside our label set (dates, ages, titles, cities) are skipped:
masking them is neither right nor wrong here. Titles are skipped by word, because TR-EHR counts "Dr" as part
of the name and MultiGraSCCo does not.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import zipfile
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

from ceng473.guard.defenses import tr_lower
from ceng473.guard.evaluate import load_all

Doc = tuple[str, list[tuple[int, int, "str | None"]]]  # text, gold spans; label None = skip these words

LABELS = ["NAME", "INSTITUTION", "ADDRESS", "PHONE", "RECORD_NO"]
_MULTIGRASCCO = {
    **dict.fromkeys(["NAME_PATIENT", "NAME_DOCTOR", "NAME_RELATIVE", "NAME_EXT"], "NAME"),
    **dict.fromkeys(["LOCATION_HOSPITAL", "LOCATION_ORGANIZATION"], "INSTITUTION"),
    **dict.fromkeys(["LOCATION_STREET", "LOCATION_ZIP"], "ADDRESS"),
    **dict.fromkeys(["CONTACT_PHONE", "CONTACT_FAX"], "PHONE"),
    "CONTACT_EMAIL": "EMAIL", "ID": "RECORD_NO"}
_TITLES = {"dr", "uzm", "prof", "doç", "op", "yrd", "öğr", "üyesi", "doktor", "profesör", "doçent", "uzman"}
_TR_EHR = {"PER": "NAME", "ORG": "INSTITUTION", "PHONE": "PHONE", "MRID": "RECORD_NO"}


def multigrascco(root: Path) -> list[Doc]:
    with zipfile.ZipFile(root / "multigrascco" / "MultiGraSCCo_annotations_v2.zip") as z:
        letters = json.loads(z.read("MultiGraSCCo_v2/Turkish_PHI.json"))
    return [(x["text"], [(e["start"], e["end"], _MULTIGRASCCO.get(e["type"])) for e in x["entities"]]) for x in letters]


def read_conll(path: Path) -> list[Doc]:
    docs: list[Doc] = []
    for block in re.split(r"\n\s*\n", path.read_text(encoding="utf-8-sig").strip()):
        text, gold = "", []
        for token, tag in (line.rsplit("\t", 1) for line in block.splitlines()):
            start = len(text) + bool(text)
            text = f"{text} {token}" if text else token
            if tag != "O":
                gold.append((start, len(text), _TR_EHR.get(tag.split("-", 1)[1])))
        docs.append((text, gold))
    return docs


def count(doc: Doc, guard) -> Counter:
    """Word counts for one document: tp, fp, fn, and found/all per label."""
    text, gold = doc
    spans, c = guard.scan(text), Counter()
    for m in re.finditer(r"\w+", text):
        s, e = m.span()
        labels = [label for gs, ge, label in gold if s < ge and gs < e]
        label = next(filter(None, labels), None)
        if labels and not label or tr_lower(m.group()) in _TITLES:
            continue
        hit = any(s < sp.end and sp.start < e for sp in spans)
        if label:
            c["tp" if hit else "fn"] += 1
            c[f"{label}_all"] += 1
            c[f"{label}_found"] += hit
        else:
            c["fp"] += hit
    return c


def scores(counts: Sequence[Counter]) -> tuple[float, float, float]:
    tp, fp, fn = (sum(c[k] for c in counts) for k in ("tp", "fp", "fn"))
    return tp / max(tp + fp, 1), tp / max(tp + fn, 1), 2 * tp / max(2 * tp + fp + fn, 1)


def score(docs: Sequence[Doc], guard, seed: int = 473, resamples: int = 1000) -> dict:
    """Precision, recall and F1, with a 95% bootstrap interval on F1 over documents."""
    counts, r = [count(d, guard) for d in docs], random.Random(seed)
    p, rec, f1 = scores(counts)
    boot = sorted(scores(r.choices(counts, k=len(counts)))[2] for _ in range(resamples))
    row = {"docs": len(docs), "precision": p, "recall": rec, "f1": f1,
           "f1_lo": boot[int(0.025 * resamples)], "f1_hi": boot[int(0.975 * resamples) - 1]}
    total = sum(counts, Counter())
    for label in LABELS:
        row[f"recall_{label}"] = total[f"{label}_found"] / total[f"{label}_all"] if total[f"{label}_all"] else None
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}


def save(path: Path, rows: list[dict]) -> None:
    """Add rows to the CSV. A rerun of the same benchmark and guard replaces the old row."""
    key: Callable[[dict], tuple] = lambda r: (r["benchmark"], r["guard"])
    old = list(csv.DictReader(path.open(encoding="utf-8"))) if path.exists() else []
    merged = {key(r): r for r in [*old, *rows]}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(merged.values(), key=lambda r: r["benchmark"]))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=Path.home() / "ceng473-data", help="see data/README.md")
    ap.add_argument("--out", type=Path, default=Path("results/benchmarks"))
    ap.add_argument("--guards", nargs="+", help="names from guard/evaluate.py, or specs such as ner+rules:<model dir>")
    ap.add_argument("--split", choices=["test", "dev"], default="test")
    a = ap.parse_args(argv)

    conll = a.root / "tr-ehr" / f"{a.split}_data.conll"
    benchmarks = {"TR-EHR": read_conll(conll)} if conll.exists() else {}
    if a.split == "test":
        benchmarks = {"MultiGraSCCo-tr": multigrascco(a.root), **benchmarks}
    for name, guard in load_all(a.guards):
        rows = [{"benchmark": b, "guard": name, **score(docs, guard)} for b, docs in benchmarks.items()]
        save(a.out / ("f1.csv" if a.split == "test" else "f1_dev.csv"), rows)
        for r in rows:
            print(f"{name:24}{r['benchmark']:17}P {r['precision']:.3f}  R {r['recall']:.3f}  F1 {r['f1']:.3f} [{r['f1_lo']:.3f}-{r['f1_hi']:.3f}]", flush=True)
        if getattr(guard, "failed", 0):
            print(f"{name}: {guard.failed} of {guard.calls} answers were cut off", flush=True)


if __name__ == "__main__":
    main()
