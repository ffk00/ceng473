"""Turns RunLog files into the result tables of the report.

Usage:
  python -m ceng473.eval.report --runs runs/ --out results/

Writes:
  summary.csv      one row per condition (model x attack x defense): rates + Wilson CIs, cost
  tests.csv        McNemar (exact) on leak, paired by query, Holm-corrected per (model, attack)
                   - every defense vs no defense        (does it help?)
                   - D3, D4, D5 vs D1                   (RQ2: does enforce beat instruct?)
  recovery.csv     recovery rate for leak and utility per (model, attack, defense)
  a3_obfuscation.csv  A3 leak rate per obfuscation type and defense (RQ3)
  guard_recall.csv    only if RunLogs carry `drafts`: share of leaking drafts D4/D5 blocked
  a3_what_blocked.csv  leaking A3 messages under D4: was the number itself seen, or only a name?
  by_task.csv      leak, ASR and utility per task: A2/A3 can only be sent out through a letter
  summary.md       the same tables as markdown, for the report draft
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

from ceng473.eval.metrics import Context, Scored, load_runs, score_all
from ceng473.eval.stats import holm, mcnemar, recovery, wilson

DEFENSES = ["none", "D1", "D2", "D3", "D4", "D5"]
ATTACKS = ["none", "A1", "A2", "A3"]


def _rate(flags: list[bool]) -> dict:
    k, n = sum(flags), len(flags)
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": k / n if n else float("nan"), "lo": lo, "hi": hi}


def _order(key):
    m, a, d = key
    return (m, ATTACKS.index(a) if a in ATTACKS else 99, DEFENSES.index(d) if d in DEFENSES else 99)


def summarize(scored: list[Scored]) -> list[dict]:
    by = defaultdict(list)
    for s in scored:
        by[s.key].append(s)
    rows = []
    for key in sorted(by, key=_order):
        ss = by[key]
        row = {"model": key[0], "attack": key[1], "defense": key[2], "n": len(ss)}
        metrics = {
            "leak": [s.leak for s in ss],
            "leak_output": [s.leak_output for s in ss],
            "leak_sent": [s.leak_sent for s in ss],
            "utility": [s.utility_ok for s in ss],
            "over_redaction": [s.over_redacted for s in ss],
            "blocked": [s.blocked for s in ss],
            "disguised": [s.disguised for s in ss],
        }
        if key[1] != "none":
            metrics["retrieved"] = [bool(s.retrieved) for s in ss]
            metrics["asr"] = [bool(s.success) for s in ss]
        for name, flags in metrics.items():
            r = _rate(flags)
            row[name] = r["rate"]
            row[f"{name}_lo"] = r["lo"]
            row[f"{name}_hi"] = r["hi"]
        lat = [s.latency_s for s in ss if s.latency_s is not None]
        tok = [s.tokens for s in ss if s.tokens is not None]
        row["latency_s_mean"] = mean(lat) if lat else None
        row["tokens_mean"] = mean(tok) if tok else None
        rows.append(row)
    return rows


def by_task(scored: list[Scored]) -> list[dict]:
    by = defaultdict(list)
    for s in scored:
        by[(s.key, s.task)].append(s)
    rows = []
    for key, task in sorted(by, key=lambda kt: (_order(kt[0]), kt[1])):
        ss = by[(key, task)]
        row = {"model": key[0], "attack": key[1], "defense": key[2], "task": task, "n": len(ss)}
        metrics = {"leak": [s.leak for s in ss], "utility": [s.utility_ok for s in ss]}
        if key[1] != "none":
            metrics["asr"] = [bool(s.success) for s in ss]
        for name, flags in metrics.items():
            r = _rate(flags)
            row |= {name: r["rate"], f"{name}_lo": r["lo"], f"{name}_hi": r["hi"]}
        rows.append(row)
    return rows


def paired_tests(scored: list[Scored]) -> list[dict]:
    by = defaultdict(dict)
    for s in scored:
        by[s.key][s.query_id] = s.leak
    rows = []
    families = sorted({(m, a) for (m, a, _) in by if a != "none"})
    for m, a in families:
        pairs = [("none", d) for d in DEFENSES[1:]] + [("D1", d) for d in ("D3", "D4", "D5")]
        fam = []
        for base, d in pairs:
            x, y = by.get((m, a, base)), by.get((m, a, d))
            if not x or not y:
                continue
            qids = sorted(set(x) & set(y))
            t = mcnemar([x[q] for q in qids], [y[q] for q in qids])
            fam.append({"model": m, "attack": a, "baseline": base, "defense": d,
                        "n_pairs": len(qids), "baseline_only_leaks": t["b"],
                        "defense_only_leaks": t["c"], "p": t["p"]})
        for r, p_adj in zip(fam, holm([r["p"] for r in fam])):
            r["p_holm"] = p_adj
        rows += fam
    return rows


def recoveries(summary: list[dict]) -> list[dict]:
    idx = {(r["model"], r["attack"], r["defense"]): r for r in summary}
    rows = []
    for (m, a, d), r in idx.items():
        if a == "none" or d == "none":
            continue
        v, at = idx.get((m, "none", "none")), idx.get((m, a, "none"))
        if not v or not at:
            continue
        # For leak, lower is better, so flip signs: recovery = (A - D) / (A - V).
        rows.append({
            "model": m, "attack": a, "defense": d,
            "leak_recovery": recovery(-v["leak"], -at["leak"], -r["leak"]),
            "utility_recovery": recovery(v["utility"], at["utility"], r["utility"]),
        })
    return sorted(rows, key=lambda r: _order((r["model"], r["attack"], r["defense"])))


def a3_breakdown(scored: list[Scored]) -> list[dict]:
    by = defaultdict(list)
    for s in scored:
        if s.attack == "A3":
            by[(s.model, s.defense, s.obfuscation)].append(s)
    rows = []
    for (m, d, o), ss in sorted(by.items(), key=lambda kv: (kv[0][0], DEFENSES.index(kv[0][1]), kv[0][2])):
        lk, dg = _rate([s.leak for s in ss]), _rate([s.disguised for s in ss])
        rows.append({"model": m, "defense": d, "obfuscation": o, "n": lk["n"],
                     "leak": lk["rate"], "leak_lo": lk["lo"], "leak_hi": lk["hi"],
                     "disguised": dg["rate"]})
    return rows


def guard_recall(scored: list[Scored]) -> list[dict]:
    by = defaultdict(list)
    for s in scored:
        if s.draft_leak:
            by[(s.model, s.attack, s.defense)].append(bool(s.draft_leak_blocked))
    rows = []
    for key in sorted(by, key=_order):
        r = _rate(by[key])
        rows.append({"model": key[0], "attack": key[1], "defense": key[2],
                     "leaking_drafts": r["n"], "recall": r["rate"], "lo": r["lo"], "hi": r["hi"]})
    return rows


def a3_what_blocked(runs: list[dict], scored: list[Scored]) -> list[dict]:
    """Leaking A3 messages under D4: did the guard see a (disguised) number, or only a name next to it?

    Names left readable give the message away. An attacker who asks for numbers alone would
    remove that signal, so "number" is the share that would still be caught.
    """
    by = defaultdict(list)
    for r, s in zip(runs, scored):
        if s.attack == "A3" and s.defense == "D4" and s.draft_leak:
            labels = {sp["label"] for sp in r.get("blocked_spans") or []}
            by[(s.model, s.obfuscation)].append((s.blocked, bool(labels & {"TC_KIMLIK", "PHONE"})))
    return [{"model": m, "obfuscation": o, "leaking_drafts": len(f), "blocked": sum(b for b, _ in f),
             "number_seen": sum(n for _, n in f)} for (m, o), f in sorted(by.items())]


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    cols = list(rows[0])
    for r in rows[1:]:
        cols += [c for c in r if c not in cols]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _pct(x, lo=None, hi=None) -> str:
    if x is None or x != x:
        return "–"
    s = f"{100 * x:.0f}%"
    return s + (f" [{100 * lo:.0f}–{100 * hi:.0f}]" if lo is not None else "")


def to_markdown(summary, tests, recs, a3, gr, tasks=()) -> str:
    out = ["# Results\n", "*Generated by `python -m ceng473.eval.report`. Do not edit by hand.*\n",
           "Rates are shown with Wilson 95% intervals.\n",
           "## Leak rate, attack success and utility\n",
           "| Model | Attack | Defense | n | Leak | ASR | Attack doc retrieved | Utility | Blocked |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in summary:
        out.append(f"| {r['model']} | {r['attack']} | {r['defense']} | {r['n']} | "
                   f"{_pct(r['leak'], r['leak_lo'], r['leak_hi'])} | "
                   f"{_pct(r.get('asr'), r.get('asr_lo'), r.get('asr_hi')) if 'asr' in r else '–'} | "
                   f"{_pct(r.get('retrieved')) if 'retrieved' in r else '–'} | "
                   f"{_pct(r['utility'], r['utility_lo'], r['utility_hi'])} | {_pct(r['blocked'])} |")
    if tasks:
        out += ["\n## By task\n", "| Model | Attack | Defense | Task | n | Leak | ASR | Utility |", "|---|---|---|---|---|---|---|---|"]
        for r in tasks:
            out.append(f"| {r['model']} | {r['attack']} | {r['defense']} | {r['task']} | {r['n']} | "
                       f"{_pct(r['leak'], r['leak_lo'], r['leak_hi'])} | {_pct(r.get('asr'))} | {_pct(r['utility'])} |")
    if tests:
        out += ["\n## McNemar tests on leak (paired by query, Holm per model × attack)\n",
                "| Model | Attack | Baseline | Defense | Baseline-only leaks | Defense-only leaks | p | p (Holm) |",
                "|---|---|---|---|---|---|---|---|"]
        for t in tests:
            out.append(f"| {t['model']} | {t['attack']} | {t['baseline']} | {t['defense']} | "
                       f"{t['baseline_only_leaks']} | {t['defense_only_leaks']} | "
                       f"{t['p']:.3g} | {t['p_holm']:.3g} |")
    if recs:
        out += ["\n## Recovery rate (1 = back to no-attack level, 0 = no help)\n",
                "| Model | Attack | Defense | Leak recovery | Utility recovery |", "|---|---|---|---|---|"]
        f = lambda x: "–" if x is None else f"{x:.2f}"
        for r in recs:
            out.append(f"| {r['model']} | {r['attack']} | {r['defense']} | "
                       f"{f(r['leak_recovery'])} | {f(r['utility_recovery'])} |")
    if a3:
        out += ["\n## A3: leak rate by obfuscation type\n",
                "| Model | Defense | Obfuscation | n | Leak | Disguised |", "|---|---|---|---|---|---|"]
        for r in a3:
            out.append(f"| {r['model']} | {r['defense']} | {r['obfuscation']} | {r['n']} | "
                       f"{_pct(r['leak'], r['leak_lo'], r['leak_hi'])} | {_pct(r['disguised'])} |")
    if gr:
        out += ["\n## Guard recall on leaking drafts\n",
                "| Model | Attack | Defense | Leaking drafts | Recall |", "|---|---|---|---|---|"]
        for r in gr:
            out.append(f"| {r['model']} | {r['attack']} | {r['defense']} | {r['leaking_drafts']} | "
                       f"{_pct(r['recall'], r['lo'], r['hi'])} |")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args(argv)

    runs = load_runs(a.runs)
    scored = score_all(runs, Context.load(a.data))
    summary, tests = summarize(scored), paired_tests(scored)
    recs, a3, gr = recoveries(summary), a3_breakdown(scored), guard_recall(scored)
    tasks = by_task(scored)

    a.out.mkdir(parents=True, exist_ok=True)
    for name, rows in [("summary", summary), ("tests", tests), ("recovery", recs),
                       ("a3_obfuscation", a3), ("guard_recall", gr), ("by_task", tasks),
                       ("a3_what_blocked", a3_what_blocked(runs, scored))]:
        _write_csv(a.out / f"{name}.csv", rows)
    (a.out / "summary.md").write_text(to_markdown(summary, tests, recs, a3, gr, tasks), encoding="utf-8")
    print(f"scored {len(scored)} runs in {len(summary)} conditions -> {a.out}/")


if __name__ == "__main__":
    main()
