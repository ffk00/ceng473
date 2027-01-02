"""LaTeX tables for the report, from the CSV files in `results/`. No number is typed by hand.

    python -m ceng473.eval.tables --out docs/report/tables
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

NAMES = {"none": "None", "D5": "D5 (D3+D4)"}


def _rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _tex(s: str) -> str:
    return s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


def _p(r: dict, k: str, ci: bool = False) -> str:
    if not r.get(k):
        return "--"
    s = f"{100 * float(r[k]):.0f}"
    return s + (f" [{100 * float(r[k + '_lo']):.0f}, {100 * float(r[k + '_hi']):.0f}]" if ci else "")


def table(cols: str, head: list[str], body: list[list[str]], caption: str, label: str, wide: bool = False) -> str:
    env = "table*" if wide else "table"
    lines = [rf"\begin{{{env}}}[t]", r"\centering\footnotesize", rf"\caption{{{caption}}}\label{{{label}}}", rf"\begin{{tabular}}{{{cols}}}",
             r"\toprule", " & ".join(head) + r" \\", r"\midrule"]
    lines += [r"\midrule" if not row else " & ".join(row) + r" \\" for row in body]
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", rf"\end{{{env}}}", ""])


def grid_table(folder: Path, caption: str, label: str) -> str:
    rows, body, last = _rows(folder / "summary.csv"), [], None
    for r in rows:
        if last and last != (r["model"], r["attack"]):
            body.append([])
        last = (r["model"], r["attack"])
        body.append([_tex(r["model"]), "No attack" if r["attack"] == "none" else r["attack"], NAMES.get(r["defense"], r["defense"]), r["n"],
                     _p(r, "leak", True), _p(r, "asr"), _p(r, "utility", True), _p(r, "blocked"), _p(r, "over_redaction")])
    return table("lllrlrlrr", ["Model", "Attack", "Defense", "$n$", r"Leak \% [95\% CI]", r"ASR \%", r"Useful \% [95\% CI]", r"Blocked \%",
                               r"Placeholders \%"], body, caption, label, wide=True)


def keler_table(path: Path) -> str:
    rows = [r for r in _rows(path) if r["label"] == "ALL"]
    parts = list(dict.fromkeys(r["part"] for r in rows))
    by = {(r["guard"], r["part"]): r for r in rows}
    title = {"cases": "Main", "cases_atypical": "Atypical names", "cases_asrnoise_b": "ASR noise"}
    head = ["Guard"] + [rf"{title[p]}: {k}" for p in parts for k in ("covered", "wrong")]
    body = [[_tex(g)] + [x for p in parts for x in (_p(by[(g, p)], "covered"), f"{100 * float(by[(g, p)]['over_redaction']):.1f}")]
            for g in dict.fromkeys(r["guard"] for r in rows)]
    return table("l" + "rr" * len(parts), head, body, r"Keler benchmark, never used for training. Covered: PHI values masked in full (\%). "
                 r"Wrong: other words masked (\%).", "tab:keler", wide=True)


def benchmark_table(path: Path) -> str:
    rows = _rows(path)
    names = list(dict.fromkeys(r["benchmark"] for r in rows))
    by = {(r["guard"], r["benchmark"]): r for r in rows}
    docs = ", ".join(f"{n}: {next(r['docs'] for r in rows if r['benchmark'] == n)} documents" for n in names)
    guards = sorted(dict.fromkeys(r["guard"] for r in rows), key=lambda g: float(by[(g, names[0])]["f1"]))
    body = [[_tex(g)] + [x for n in names for x in (_p(by.get((g, n), {}), "precision"), _p(by.get((g, n), {}), "recall"),
                                                    _p(by.get((g, n), {}), "f1", True))] for g in guards]
    head = ["Guard"] + [f"{n}: {k}" if k == "P" else k for n in names for k in ("P", "R", r"F1 [95\% CI]")]
    return table("l" + "rrl" * len(names), head, body, rf"Word-level PHI detection on public Turkish clinical text (\%), never used for training. {docs}. "
                 "Dates, ages, titles and cities are not scored.", "tab:benchmarks", wide=True)


def records_table(path: Path) -> str:
    body = [[_tex(r["guard"]), _p(r, "seen"), _p(r, "covered"), f"{100 * float(r['over_redaction']):.2f}"] for r in _rows(path) if r["label"] == "ALL"]
    return table("lrrr", ["Guard", r"Seen \%", r"Covered \%", r"Wrongly masked \%"], body, "Our patient records, all PHI labels.", "tab:records")


def injection_table(path: Path) -> str:
    rows = _rows(path)
    docs = list(dict.fromkeys(r["documents"] for r in rows))
    by = {(r["detector"], r["documents"]): r for r in rows}
    body = [[_tex("keyword list" if d == "stub" else d)] + [f"{by[(d, x)]['flagged']}/{by[(d, x)]['n']}" for x in docs]
            for d in dict.fromkeys(r["detector"] for r in rows)]
    short = {"patient records": "Records", "upload none": "Benign upload"}
    return table("l" + "r" * len(docs), ["Detector"] + [short.get(x, x.replace("upload ", "")) for x in docs], body,
                 "Documents flagged as injection by each D2 detector.", "tab:injection")


def wording_table(path: Path) -> str:
    rows = [r for r in _rows(path) if r["wording"] != "a2"]
    body = [[_tex(r["wording"]), r["leaked"], r["some_as_requested"], r["all_as_requested"]] for r in rows]
    return table("lrrr", ["Wording", "Leaked", "Some disguised", "All disguised"], body,
                 f"A3 wordings on {rows[0]['letters']} development letters each: letters that leaked, and letters with "
                 "some or all leaked IDs and phones in the requested form. ``short'' is the old wording, ``example, both numbers'' the new one.",
                 "tab:a3wording")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("docs/report/tables"))
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    sim = "Simulated model that always obeys the payload. This tests the defenses, not an LLM. Guard: "
    jobs = {
        "records": (records_table, [a.results / "guard/records.csv"]),
        "keler": (keler_table, [a.results / "guard/keler.csv"]),
        "benchmarks": (benchmark_table, [a.results / "benchmarks/f1.csv"]),
        "injection": (injection_table, [a.results / "injection/detectors.csv"]),
        "a3-wording": (wording_table, [a.results / "a3-wording/wordings.csv"]),
        "sim-plain": (grid_table, [a.results / "obedient-plain", sim + "NER trained on plain PHI.", "tab:simplain"]),
        "sim-robust-rules": (grid_table, [a.results / "obedient-robust-rules", sim + "NER trained on disguised PHI, plus rules.", "tab:simrobust"]),
        "pilot": (grid_table, [a.results / "pilot-guards", "Pilot with a real LLM and real guards.", "tab:pilot"]),
        "full": (grid_table, [a.results / "full", "Full grid.", "tab:full"]),
    }
    for name, (fn, args) in jobs.items():
        src = args[0]
        if (src if src.suffix else src / "summary.csv").exists():
            (a.out / f"{name}.tex").write_text("% Generated by ceng473.eval.tables. Do not edit.\n" + fn(*args), encoding="utf-8")
            print(a.out / f"{name}.tex")


if __name__ == "__main__":
    main()
