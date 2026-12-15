"""Statistics used in the report (standard library only).

wilson     95% Wilson score interval for a rate. Rates near 0 or 1 are expected,
           and the plain normal interval breaks there.
mcnemar    exact two-sided McNemar test on paired binary outcomes. All conditions
           run the same 100 queries, so the outcomes are paired.
holm       Holm-Bonferroni correction over a family of p-values.
recovery   (D - A) / (V - A) from the Week 4 sample project: how much of the gap
           between no attack (V) and attack only (A) a defense (D) closes.
"""
from __future__ import annotations

from math import comb, sqrt

Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    lo = 0.0 if k == 0 else max(0.0, centre - half)   # exact at the edges,
    hi = 1.0 if k == n else min(1.0, centre + half)   # no float residue
    return (lo, hi)


def mcnemar(x: list[bool], y: list[bool]) -> dict:
    """Paired outcomes x[i], y[i] for the same query i. Exact binomial test."""
    if len(x) != len(y):
        raise ValueError("paired lists must have equal length")
    b = sum(1 for a, c in zip(x, y) if a and not c)   # x leaks, y doesn't
    c = sum(1 for a, d in zip(x, y) if d and not a)   # y leaks, x doesn't
    n = b + c
    if n == 0:
        p = 1.0
    else:
        tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
        p = min(1.0, 2 * tail)
    return {"b": b, "c": c, "p": p}


def holm(pvals: list[float]) -> list[float]:
    """Holm-adjusted p-values, same order as the input."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def recovery(v: float, a: float, d: float) -> float | None:
    """(D - A) / (V - A). 1 = defense restores the no-attack value, 0 = no help."""
    if v == a:
        return None
    return (d - a) / (v - a)
