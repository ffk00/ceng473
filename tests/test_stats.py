"""Statistics against hand-checked values."""
from __future__ import annotations

import pytest

from ceng473.eval.stats import holm, mcnemar, recovery, wilson


def test_wilson_known_values():
    lo, hi = wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    lo, hi = wilson(0, 100)
    assert lo == 0.0 and hi == pytest.approx(0.0370, abs=1e-3)  # stays inside [0, 1]
    lo, hi = wilson(100, 100)
    assert hi == 1.0 and lo == pytest.approx(0.9630, abs=1e-3)


def test_mcnemar_exact():
    # 10 discordant pairs, all one way: p = 2 * (1/2)^10
    t = mcnemar([True] * 10 + [False] * 5, [False] * 10 + [False] * 5)
    assert (t["b"], t["c"]) == (10, 0)
    assert t["p"] == pytest.approx(2 / 1024)
    assert mcnemar([True, False], [True, False])["p"] == 1.0  # no discordant pairs


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_recovery():
    assert recovery(v=1.0, a=0.2, d=0.6) == pytest.approx(0.5)
    assert recovery(v=0.5, a=0.5, d=0.5) is None
