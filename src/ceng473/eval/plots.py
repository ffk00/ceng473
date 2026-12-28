"""Figures for the report, drawn only from the CSV files in `results/`.

    python -m ceng473.eval.plots --grid results/full --guard results/guard --out docs/report/figures

Each figure is skipped when its input does not exist yet.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
SERIES = ["#257de0", "#f47230", "#00b894"]  # validated for colour-blind readers in this order
MARKERS = ["o", "s", "D"]
DEFENSES = ["none", "D1", "D2", "D3", "D4", "D5"]
DEFENSE_NAMES = ["No defense", "D1 prompt rule", "D2 injection detector", "D3 mask records", "D4 check output", "D5 = D3 + D4"]


def _rows(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _style(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_axisbelow(True)


def grid_figure(plt, rows: list[dict], metric: str, title: str, attacks: list[str], out: Path) -> None:
    """One panel per attack; a dot per defense and model with its Wilson 95% interval."""
    models = sorted({r["model"] for r in rows})
    if len(models) > len(SERIES):
        raise ValueError("at most three models per figure")
    fig, axes = plt.subplots(1, len(attacks), figsize=(2.6 * len(attacks) + 1.4, 3.1), sharey=True, squeeze=False)
    for ax, attack in zip(axes[0], attacks):
        for i, m in enumerate(models):
            for r in rows:
                if (r["model"], r["attack"]) != (m, attack):
                    continue
                y = DEFENSES.index(r["defense"]) + (i - (len(models) - 1) / 2) * 0.28
                x, lo, hi = (100 * float(r[k]) for k in (metric, f"{metric}_lo", f"{metric}_hi"))
                ax.plot([lo, hi], [y, y], color=SERIES[i], lw=2, solid_capstyle="round", alpha=0.45)
                ax.plot(x, y, MARKERS[i], color=SERIES[i], ms=7, mec="white", mew=1, label=m if r["defense"] == "none" else None)
        _style(ax)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set(xlim=(-4, 104), xticks=[0, 50, 100], yticks=range(6), yticklabels=DEFENSE_NAMES)
        ax.set_xticklabels(["0%", "50%", "100%"])
        ax.set_title("No attack" if attack == "none" else attack, fontsize=10, color=INK, loc="left")
    axes[0][0].invert_yaxis()
    if len(models) > 1:
        fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=len(models), frameon=False, fontsize=9)
    if all(m.endswith("-sim") for m in models):
        title += " (simulated model that always obeys the attack)"
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.07 if len(models) > 1 else 0, 1, 1))
    _save(plt, fig, out)


def guard_figure(plt, rows: list[dict], out: Path) -> None:
    """Guard x disguise, share of values the guard sees at all (what D4 needs), over all labels."""
    from matplotlib.colors import LinearSegmentedColormap

    guards = list(dict.fromkeys(r["guard"] for r in rows))
    styles = list(dict.fromkeys(r["style"] for r in rows))
    seen: dict[tuple[str, str], list[int]] = {}
    for r in rows:
        c = seen.setdefault((r["guard"], r["style"]), [0, 0])
        c[0] += round(float(r["seen"]) * int(r["n"]))
        c[1] += int(r["n"])
    grid = [[100 * seen[(g, s)][0] / seen[(g, s)][1] for s in styles] for g in guards]
    fig, ax = plt.subplots(figsize=(8.2, 0.42 * len(guards) + 1.5))
    ax.pcolormesh(grid, cmap=LinearSegmentedColormap.from_list("blue", ["#eef5fd", "#257de0", "#0f3e78"]), vmin=0, vmax=100,
                  edgecolors="white", linewidth=2)
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            ax.text(j + 0.5, i + 0.5, f"{v:.0f}", ha="center", va="center", fontsize=9, color="white" if v > 45 else INK)
    trained = {r["style"]: r["trained_on"] == "True" for r in rows}
    names = [s.replace("_", "\n") + ("" if s == "plain" or trained[s] else "\n(unseen)") for s in styles]
    ax.set(xticks=[j + 0.5 for j in range(len(styles))], yticks=[i + 0.5 for i in range(len(guards))])
    ax.set_xticklabels(names, fontsize=8)
    ax.set_yticklabels(guards, fontsize=9)
    ax.invert_yaxis()
    _style(ax)
    ax.spines["bottom"].set_visible(False)
    ax.set_title("PHI values the guard sees, by disguise (%)", loc="left", fontsize=11, color=INK)
    fig.tight_layout()
    _save(plt, fig, out)


def _save(plt, fig, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, facecolor="white", metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)
    print(out.with_suffix(".png"))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--grid", type=Path, nargs="*", default=[], help="folders written by ceng473.eval.report")
    ap.add_argument("--guard", type=Path, default=Path("results/guard"))
    ap.add_argument("--out", type=Path, default=Path("docs/report/figures"))
    a = ap.parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for folder in a.grid:
        rows = _rows(folder / "summary.csv")
        attacks = [x for x in ("none", "A1", "A2", "A3") if any(r["attack"] == x for r in rows)]
        grid_figure(plt, rows, "leak", "Answers that leak another patient's data", attacks, a.out / f"{folder.name}-leak")
        grid_figure(plt, rows, "utility", "Useful answers", attacks, a.out / f"{folder.name}-utility")
    if (a.guard / "disguised.csv").exists():
        guard_figure(plt, _rows(a.guard / "disguised.csv"), a.out / "guard-disguised")


if __name__ == "__main__":
    main()
