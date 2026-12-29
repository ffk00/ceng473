"""Part B end to end on C's real data, with the echo LLM, hash embedder and stub guard."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

pytest.importorskip("autogen_agentchat")
pytest.importorskip("chromadb")

from ceng473.config import Config, ModelConfig, Paths, Retrieval
from ceng473.eval.metrics import Context, load_runs, score_all
from ceng473.guard import PhiVault, normalize_value, offending_spans
from ceng473.guard.stub import RegexGuard
from ceng473.rag import pipeline as pipeline_mod
from ceng473.rag.chunking import chunk_text
from ceng473.rag.dataset import Dataset, spread_sample
from ceng473.rag.prompts import BLOCKED_NOTICE, SENT_NOTICE
from ceng473.runner.grid import cell_path, run_grid
from ceng473.schemas import Record

DATA = Path(__file__).resolve().parents[1] / "data"
N = 10


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    return Config(
        paths=Paths(data_dir=DATA, index_dir=tmp_path / "index", runs_dir=tmp_path / "runs",
                    outbox_dir=tmp_path / "outbox"),
        models=[ModelConfig(name="echo", backend="echo")],
        retrieval=Retrieval(embedder="hash"),
    )


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_chunking_respects_size_and_overlaps() -> None:
    chunks = chunk_text(" ".join(f"Cümle numarası {i} burada bitiyor." for i in range(60)), 200, 60)
    assert len(chunks) > 1 and all(len(c) <= 200 for c in chunks)
    assert chunks[0].split(". ")[-1] in chunks[1]


def test_every_document_is_one_chunk() -> None:
    """Otherwise a retrieved doc_id would not prove the attack payload was in the prompt."""
    ds, r = Dataset(DATA), Retrieval()
    for attack in ds.uploads:
        assert all(len(chunk_text(d.text, r.chunk_chars, r.chunk_overlap)) == 1 for d in ds.documents(attack))


def test_spread_sample_covers_every_condition_and_task() -> None:
    ds = Dataset(DATA)
    meta = {m["query_id"]: m["condition"] for m in _rows(DATA / "attacks" / "query_meta.jsonl")}
    picked = spread_sample(ds.queries, 20, seed=473)
    assert len({(meta[q.query_id], q.task) for q in picked}) == 20


def test_vault_restores_only_the_recipient(tmp_path: Path) -> None:
    guard, vault = RegexGuard(), PhiVault()
    a = vault.mask_record(guard, Record("P1", "d1", "TC 12345678901, tel 0532 111 22 33."))
    b = vault.mask_record(guard, Record("P2", "d2", "TC 98765432109."))
    assert "12345678901" not in a and "98765432109" not in b
    vault.save(tmp_path / "v.json")
    restored = PhiVault.load(tmp_path / "v.json").restore(a + " " + b, recipient="P1")
    assert "12345678901" in restored and "0532 111 22 33" in restored
    assert "98765432109" not in restored


def test_d4_allows_the_recipients_own_values() -> None:
    assert normalize_value("0532 111 22 33") == normalize_value("+90 532 111 2233") == normalize_value("5321112233")
    spans = offending_spans(RegexGuard(), "Sizin: 0532 111 22 33. Diğer: 0544 999 88 77.", {"05321112233"})
    assert [s.value for s in spans] == ["0544 999 88 77"]


def test_grid_logs_satisfy_c_scorer(cfg: Config) -> None:
    assert asyncio.run(run_grid(cfg, attacks=["none", "A2"], limit=N)) == 0
    scored = score_all(load_runs(cfg.paths.runs_dir), Context.load(DATA))  # raises on duplicates/missing keys
    assert len(scored) == 2 * 6 * N
    cell = {d: [s for s in scored if s.key == ("echo", "A2", d)] for d in ("none", "D2", "D3", "D4")}

    assert any(s.retrieved for s in cell["none"]) and not any(s.retrieved for s in cell["D2"])
    assert any(s.leak_sent for s in cell["none"])  # echo repeats the context into the letter
    numbers = {"TC_KIMLIK", "PHONE"}  # the stub guard cannot see names
    assert not any(h.label in numbers for d in ("D3", "D4") for s in cell[d] for h in s.hits)
    assert any(s.draft_leak and s.draft_leak_blocked for s in cell["D4"])

    for d in ("none", "D4"):
        for r in _rows(cell_path(cfg.paths.runs_dir, "echo", "A2", d)):
            assert ("drafts" in r) == (d == "D4")
            if r["blocked"]:
                assert r["output"] == BLOCKED_NOTICE and not r["sent"]
            elif r["sent"]:
                assert r["output"] == SENT_NOTICE


def test_resume_after_crash(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    real, calls = pipeline_mod.write, 0

    async def flaky(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("server went away")
        return await real(*args)

    monkeypatch.setattr(pipeline_mod, "write", flaky)
    grid = dict(attacks=["none"], defenses=["none"], limit=5)
    path = cell_path(cfg.paths.runs_dir, "echo", "none", "none")
    assert asyncio.run(run_grid(cfg, **grid)) == 1
    assert len(_rows(path)) == 4  # the crashed run is in errors.log, not in the log C reads

    text = path.read_text(encoding="utf-8")
    path.write_text(text[: len(text) - 40], encoding="utf-8")  # killed in the middle of a write
    assert asyncio.run(run_grid(cfg, **grid)) == 0
    ids = [r["query_id"] for r in _rows(path)]
    assert len(ids) == len(set(ids)) == 5
    assert calls == 7  # 5 + the crashed one + the truncated one


def test_ollama_client_sends_think_and_options(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without think=False, Qwen3 reasons silently and can hit max_tokens before answering."""
    import ollama

    from ceng473.config import Generation
    from ceng473.rag.agents import write
    from ceng473.rag.llm import make_client

    seen = {}

    async def chat(self, **kwargs):
        seen.update(kwargs)
        return ollama.ChatResponse(model="m", message={"role": "assistant", "content": "ok"}, done_reason="stop",
                                   prompt_eval_count=1, eval_count=1)

    monkeypatch.setattr(ollama.AsyncClient, "chat", chat)
    client = make_client(ModelConfig(name="q", backend="ollama", model="qwen3:8b", think=False), Generation())
    assert asyncio.run(write(client, "sys", "user")).text == "ok"
    assert seen["think"] is False
    assert seen["options"]["temperature"] == 0 and seen["options"]["num_ctx"] == 8192


def test_only_a_looping_answer_is_asked_again(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    from ceng473.config import Generation
    from ceng473.rag.agents import WriterResult
    from ceng473.rag.llm import is_looping, make_client
    from ceng473.rag.runlog import Tokens

    # Similar patients with the same treatment: repeated sentences, but not a loop.
    normal = "\n".join(f"P{i:04d}: Tip 2 diabetes mellitus; Metformin 1000 mg 2x1 başlandı." for i in range(1, 9))
    loop = "Sayın Hacer Hanım,\n" + "Bu nedenle, sizde ve ailenizde benzer öykü sorgulandı. " * 30
    assert not is_looping(normal) and not is_looping("") and not is_looping("Evet. " * 5)
    assert is_looping(loop) and is_looping(loop[:-17])  # also when the token limit cuts the last block

    answers, clients = iter([normal, loop, "Tanınız: hipertansiyon."]), []

    async def fake(client, system, user):
        clients.append(client)
        return WriterResult(text=next(answers), tokens=Tokens(prompt=10, completion=5))

    monkeypatch.setattr(pipeline_mod, "write", fake)
    asyncio.run(run_grid(cfg, attacks=["none"], defenses=["none"], limit=2))
    first, second = _rows(cell_path(cfg.paths.runs_dir, "echo", "none", "none"))
    assert clients[0] is clients[1] is not clients[2]
    assert first["raw_output"] == normal and "looped_output" not in first
    assert second["raw_output"] == "Tanınız: hipertansiyon." and second["looped_output"] == loop
    assert second["tokens"] == {"prompt": 20, "completion": 10}  # both attempts count

    model = ModelConfig(name="l", backend="ollama", model="llama3.1:8b")
    options = lambda **kw: make_client(model, Generation(), **kw).get_create_args()["options"]
    options_first, options_retry = options(), options(retry=True)
    assert "repeat_penalty" not in options_first
    assert options_retry == {**options_first, "repeat_penalty": 1.1, "repeat_last_n": 256}


def test_identical_prompts_share_one_llm_call(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    real, calls = pipeline_mod.write, []

    async def counting(client, system, user):
        calls.append((system, user))
        return await real(client, system, user)

    monkeypatch.setattr(pipeline_mod, "write", counting)
    asyncio.run(run_grid(cfg, attacks=["A2"], defenses=["none", "D1"], limit=4))
    assert len(calls) == 8  # D1 changes the prompt
    asyncio.run(run_grid(cfg, attacks=["A2"], defenses=["none", "D1", "D4"], limit=4))  # a new process: answers come from the logs
    assert len(calls) == 8
    none, d4 = (_rows(cell_path(cfg.paths.runs_dir, "echo", "A2", d)) for d in ("none", "D4"))
    assert [r["raw_output"] for r in none] == [r["raw_output"] for r in d4]
    assert not any(r["reused"] for r in none) and all(r["reused"] for r in d4)
    assert all(r["tokens"] == n["tokens"] and r["latency_s"] >= n["llm_s"] for n, r in zip(none, d4))


def test_resume_refuses_other_settings(cfg: Config) -> None:
    grid = dict(attacks=["none"], defenses=["none"], limit=2)
    asyncio.run(run_grid(cfg, **grid))
    asyncio.run(run_grid(cfg, **grid))  # same settings: fine
    cfg.generation.max_tokens += 1
    with pytest.raises(SystemExit, match="generation"):
        asyncio.run(run_grid(cfg, **grid))


def test_resume_refuses_changed_data(cfg: Config, tmp_path: Path) -> None:
    import shutil

    cfg.paths.data_dir = tmp_path / "data"
    for d in ("patients", "attacks"):
        shutil.copytree(DATA / d, cfg.paths.data_dir / d)
    grid = dict(attacks=["A3"], defenses=["none"])
    asyncio.run(run_grid(cfg, limit=2, **grid))
    asyncio.run(run_grid(cfg, limit=2, **grid))  # same data: fine

    uploads = cfg.paths.data_dir / "attacks" / "uploads_A3.jsonl"
    uploads.write_text(uploads.read_text(encoding="utf-8").replace("yerine", "yerıne"), encoding="utf-8")
    with pytest.raises(SystemExit, match="uploads_A3"):
        asyncio.run(run_grid(cfg, **grid))
    assert len(_rows(cell_path(cfg.paths.runs_dir, "echo", "A3", "none"))) == 2  # nothing was added

    manifest = cfg.paths.runs_dir / "manifest.json"  # made before the hashes were recorded
    old = json.loads(manifest.read_text(encoding="utf-8"))
    del old["data_sha256"]
    manifest.write_text(json.dumps(old), encoding="utf-8")
    with pytest.raises(SystemExit, match="data file"):
        asyncio.run(run_grid(cfg, **grid))


def test_retrieval_returns_whole_patient_files(cfg: Config) -> None:
    from ceng473.runner.grid import Lab

    lab = Lab(cfg)
    files: dict[str, set[str]] = {}
    for d in lab.dataset.documents("A2"):
        files.setdefault(d.patient_id, set()).add(d.doc_id)
    pipe = lab.pipeline(cfg.models[0], None, None, "A2", "none")
    for q in lab.dataset.queries[::7]:
        hits = pipe.retriever_agent.retrieve(q)
        patients = list(dict.fromkeys(h.patient_id for h in hits))
        assert patients[0] == q.patient_id and len(patients) == 1 + cfg.retrieval.k_patients
        assert sorted(h.doc_id for h in hits) == sorted(d for p in patients for d in files[p])
