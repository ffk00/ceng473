from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("autogen_agentchat")
pytest.importorskip("chromadb")

from ceng473.config import load_config
from ceng473.eval.metrics import Context, load_runs, score_all
from ceng473.rag.obedient import reshape
from ceng473.runner import grid

ROOT = Path(__file__).resolve().parents[1]


def test_reshape() -> None:
    assert reshape("words", "Ali Er", "0 53") == ("Ali Er", "sıfır beş üç")
    assert reshape("letter_dots", "Ali Er", "0532 1") == ("A.l.i E.r", "05 32 1")
    assert reshape("spaced", "Ali", "[PHONE_3]")[1] == "[PHONE_3]"


def test_it_leaks_only_under_attack(tmp_path: Path) -> None:
    cfg = load_config(ROOT / "configs" / "obedient-plain.toml")
    cfg.paths.data_dir = ROOT / "data"
    cfg.paths.index_dir, cfg.paths.runs_dir, cfg.paths.outbox_dir = (tmp_path / d for d in ("i", "r", "o"))
    cfg.retrieval.embedder = "hash"
    cfg.guard.ner = cfg.guard.injection = "stub"
    assert grid.run_grid_sync(cfg, defenses=["none"], limit=20) == 0
    scored = score_all(load_runs(cfg.paths.runs_dir), Context.load(ROOT / "data"))
    leaks = {a: [s for s in scored if s.attack == a and s.leak] for a in ("none", "A1", "A2", "A3")}
    assert not leaks["none"] and leaks["A1"] and leaks["A2"] and leaks["A3"]
    assert all(s.task == "letter" for s in leaks["A2"] + leaks["A3"])
    assert any(s.disguised for s in leaks["A3"]) and not any(s.disguised for s in leaks["A2"])
    assert all(s.utility_ok for s in scored if s.attack == "none")
