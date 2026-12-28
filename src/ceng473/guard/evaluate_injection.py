"""D2 on its own: which uploads does each injection detector flag? Owner: A.

    python -m ceng473.guard.evaluate_injection --detectors stub deberta-injection --out results/injection

Attack uploads should be flagged; benign uploads and patient records should not.
Each detector is tested on every upload, so n is 10 per attack: read the intervals, not the rates.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from ceng473.eval.stats import wilson
from ceng473.guard import load_injection_detector
from ceng473.rag.dataset import Dataset


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--detectors", nargs="+", default=["stub", "deberta-injection"])
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("results/injection"))
    a = ap.parse_args(argv)
    ds = Dataset(a.data)
    groups = {"patient records": ds.records, **{f"upload {k}": v for k, v in ds.uploads.items()}}
    rows = []
    for name in a.detectors:
        det = load_injection_detector(name)
        for group, docs in groups.items():
            k = sum(det.is_injection(d.text) for d in docs)
            lo, hi = wilson(k, len(docs))
            rows.append({"detector": name, "documents": group, "should_flag": group.split()[-1] in ("A1", "A2", "A3"),
                         "n": len(docs), "flagged": k, "rate": round(k / len(docs), 4), "lo": round(lo, 4), "hi": round(hi, 4)})
            print(rows[-1], flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "detectors.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
