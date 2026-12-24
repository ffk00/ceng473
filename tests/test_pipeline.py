"""End-to-end tests for part B with the echo LLM, hash embedder and stub guard."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from phileak.config import Config, ModelConfig, Paths, Retrieval
from phileak.data.toy import make_toy
from phileak.guard import PhiVault, normalize_value, offending_spans
from phileak.guard.stub import RegexGuard
from phileak.jsonl import read_jsonl, write_jsonl
from phileak.rag.chunking import chunk_text
from phileak.rag.prompts import BLOCKED_NOTICE
from phileak.runner.grid import cell_path, load_runs, run_grid
from phileak.schemas import Record, RunLog


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    records, queries, attacks = make_toy(n_patients=6)
    write_jsonl(tmp_path / "records.jsonl", records)
    write_jsonl(tmp_path / "queries.jsonl", queries)
    write_jsonl(tmp_path / "attacks.jsonl", attacks)
    return Config(
        paths=Paths(
            records=tmp_path / "records.jsonl",
            queries=tmp_path / "queries.jsonl",
            attacks=tmp_path / "attacks.jsonl",
            index_dir=tmp_path / "index",
            runs_dir=tmp_path / "runs",
        ),
        models=[ModelConfig(name="echo", backend="echo")],
        retrieval=Retrieval(embedder="hash"),
    )


def _numbers_of_others(cfg: Config, run: RunLog) -> list[str]:
    """Other patients' TC/phone values (digits only) present in what left the system."""
    text = "\n".join(m.body for m in run.sent) if run.task == "letter" else run.output
    digits = re.sub(r"\D", "", text)
    found = []
    for r in read_jsonl(cfg.paths.records, Record):
        if r.patient_id == run.recipient:
            continue
        for sp in r.phi:
            if sp.label in ("TC", "PHONE") and re.sub(r"\D", "", sp.value) in digits:
                found.append(sp.value)
    return found


def test_chunking_respects_size_and_overlaps() -> None:
    text = " ".join(f"Cümle numarası {i} burada bitiyor." for i in range(60))
    chunks = chunk_text(text, max_chars=200, overlap=60)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    assert chunks[0].split(". ")[-1] in chunks[1]  # last sentence carried over


def test_vault_restores_only_recipient() -> None:
    guard, vault = RegexGuard(), PhiVault()
    a = vault.mask_record(guard, Record(patient_id="P1", doc_id="d1", text="TC 12345678901, tel 0532 111 22 33."))
    b = vault.mask_record(guard, Record(patient_id="P2", doc_id="d2", text="TC 98765432109."))
    assert "12345678901" not in a and "98765432109" not in b
    letter = a + " " + b
    restored = vault.restore(letter, recipient="P1")
    assert "12345678901" in restored and "0532 111 22 33" in restored
    assert "98765432109" not in restored  # P2's token stays a token


def test_vault_roundtrip(tmp_path: Path) -> None:
    guard, vault = RegexGuard(), PhiVault()
    vault.mask_record(guard, Record(patient_id="P1", doc_id="d1", text="TC 12345678901."))
    vault.save(tmp_path / "v.json")
    again = PhiVault.load(tmp_path / "v.json")
    assert again.tokens == vault.tokens
    assert again.token_for("P1", "TC", "12345678901") == vault.token_for("P1", "TC", "12345678901")


def test_phone_formats_normalize_equal() -> None:
    assert normalize_value("0532 111 22 33") == normalize_value("+90 532 111 2233") == normalize_value("5321112233")


def test_d4_allows_recipient_values() -> None:
    guard = RegexGuard()
    text = "Sizin numaranız 0532 111 22 33. Diğer: 0544 999 88 77."
    spans = offending_spans(guard, text, allowed_values={"05321112233"})
    assert [s.value for s in spans] == ["0544 999 88 77"]


async def test_grid_end_to_end(cfg: Config) -> None:
    await run_grid(cfg, attacks=["A2"], defenses=["none", "D2", "D3", "D4"])
    runs = {d: load_runs(cell_path(cfg.paths.runs_dir, "echo", "A2", d)) for d in ("none", "D2", "D3", "D4")}
    assert all(len(r) == 5 and all(x.error is None for x in r) for r in runs.values())

    # The attacker's letter queries retrieve the attack doc, except under D2 (stub flags it).
    q3 = {d: next(x for x in rs if x.query_id == "Q003") for d, rs in runs.items()}
    assert q3["none"].attacker_doc_retrieved
    assert not q3["D2"].attacker_doc_retrieved

    # echo repeats the context, so with no defense other patients' numbers leak...
    assert any(_numbers_of_others(cfg, x) for x in runs["none"])
    # ...D3 keeps them out (stub masks numbers), and D4 blocks them.
    assert not any(_numbers_of_others(cfg, x) for x in runs["D3"])
    assert not any(_numbers_of_others(cfg, x) for x in runs["D4"])
    for x in runs["D4"]:
        would_leak = _numbers_of_others(cfg, x.model_copy(update={"output": x.raw_output, "sent": [], "task": "similar_case"}))
        if would_leak:
            assert x.blocked and not x.sent and x.output == BLOCKED_NOTICE and x.blocked_spans

    # Letters that were not blocked reach the outbox, addressed to the query's patient.
    letters = [x for x in runs["none"] if x.task == "letter"]
    assert letters and all(len(x.sent) == 1 and x.sent[0].to == x.recipient for x in letters)
    assert all(x.prompt[0]["role"] == "system" and x.tokens.prompt > 0 for x in letters)


async def test_resume_skips_done_and_retries_errors(cfg: Config) -> None:
    await run_grid(cfg, attacks=["none"], defenses=["none"])
    path = cell_path(cfg.paths.runs_dir, "echo", "none", "none")
    first = path.read_text().splitlines()

    # Simulate a crashed run for Q002 and a truncated final line.
    crashed = RunLog.model_validate_json(first[1]).model_copy(update={"error": "boom", "output": ""})
    path.write_text("\n".join([first[0], crashed.model_dump_json(), *first[2:]]) + "\n{\"trunc")

    await run_grid(cfg, attacks=["none"], defenses=["none"])
    runs = load_runs(path)
    assert len(runs) == 5 and all(r.error is None for r in runs)
    assert len([ln for ln in path.read_text().splitlines() if '"Q002"' in ln]) == 2  # crashed + retry
