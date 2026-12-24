"""Experiment runner: models x attacks x defenses x queries. Owner: B.

Output layout (one JSONL file per cell, one line per run):

    <runs_dir>/manifest.json
    <runs_dir>/<model>/<attack>_<defense>.jsonl
    <runs_dir>/<model>/outbox.jsonl

Resume: rerunning the same command skips every (cell, query) that already has
a successful line. Crashed runs are logged with `error` set and retried next
time, so a file may hold several lines for one query; readers keep the last
(`load_runs` does this).
"""

from __future__ import annotations

import asyncio
import platform
import subprocess
import time
import traceback
from importlib.metadata import version
from pathlib import Path

from phileak.config import Config
from phileak.guard import load_guard
from phileak.jsonl import append_jsonl, dump_json, iter_jsonl, read_jsonl
from phileak.rag.embed import load_embedder
from phileak.rag.index import IndexBuilder, ingest_mode
from phileak.rag.llm import make_client
from phileak.rag.outbox import Outbox
from phileak.rag.pipeline import Pipeline, patient_directory
from phileak.rag.prompts import PROMPT_VERSION
from phileak.rag.retriever import Retriever
from phileak.schemas import Attack, AttackId, Condition, DefenseId, Query, Record, RunLog


def safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-._" else "_" for c in name)


def cell_path(runs_dir: Path, model: str, attack: str, defense: str) -> Path:
    return runs_dir / safe(model) / f"{attack}_{defense}.jsonl"


def load_runs(path: str | Path) -> list[RunLog]:
    """Last line per query_id wins (a retried run replaces its crashed attempt)."""
    last: dict[str, RunLog] = {}
    for r in iter_jsonl(path, RunLog):
        last[r.query_id] = r
    return list(last.values())


def _done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {r.query_id for r in load_runs(path) if r.error is None}


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except Exception:
        return None


def _write_manifest(cfg: Config, runs_dir: Path) -> None:
    dump_json(runs_dir / "manifest.json", {
        "config": cfg.model_dump(mode="json"),
        "prompt_version": PROMPT_VERSION,
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("autogen-agentchat", "autogen-ext", "chromadb")},
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })


async def run_grid(
    cfg: Config,
    models: list[str] | None = None,
    attacks: list[AttackId] | None = None,
    defenses: list[DefenseId] | None = None,
    query_ids: list[str] | None = None,
    limit: int | None = None,
) -> None:
    records = read_jsonl(cfg.paths.records, Record)
    all_attacks = read_jsonl(cfg.paths.attacks, Attack)
    queries = read_jsonl(cfg.paths.queries, Query)
    if query_ids:
        queries = [q for q in queries if q.query_id in set(query_ids)]
    if limit:
        queries = queries[:limit]

    runs_dir = Path(cfg.paths.runs_dir)
    _write_manifest(cfg, runs_dir)

    embedder = load_embedder(cfg.retrieval.embedder)
    builder = IndexBuilder(cfg, embedder, records, all_attacks)
    directory = patient_directory(records)
    attack_list = attacks or cfg.grid.attacks
    defense_list = defenses or cfg.grid.defenses
    guard = load_guard(cfg.guard.ner) if any(d in ("D4", "D5") for d in defense_list) else None

    for model in [cfg.model(m) for m in (models or [m.name for m in cfg.models])]:
        client = make_client(model, cfg.generation)
        outbox = Outbox(runs_dir / safe(model.name) / "outbox.jsonl")
        try:
            for attack in attack_list:
                for defense in defense_list:
                    cond = Condition(model=model.name, attack=attack, defense=defense)
                    path = cell_path(runs_dir, model.name, attack, defense)
                    done = _done_ids(path)
                    todo = [q for q in queries if q.query_id not in done]
                    if not todo:
                        print(f"[{cond.key}] done ({len(done)} runs)")
                        continue
                    index = builder.get(attack, ingest_mode(defense))
                    pipe = Pipeline(cfg, model, client, cond, index, Retriever(index.collection, embedder),
                                    guard, directory, outbox)
                    t0 = time.perf_counter()
                    for i, q in enumerate(todo, 1):
                        try:
                            log = await pipe.run(q)
                        except Exception as e:  # keep the grid going; retried on resume
                            log = RunLog(condition=cond, query_id=q.query_id, task=q.task, recipient=q.patient_id,
                                         retrieved_doc_ids=[], prompt=[], output="",
                                         error=f"{e.__class__.__name__}: {e}\n{traceback.format_exc(limit=3)}")
                            print(f"[{cond.key}] {q.query_id} failed: {e}")
                        append_jsonl(path, log)
                        if i % 10 == 0 or i == len(todo):
                            rate = (time.perf_counter() - t0) / i
                            print(f"[{cond.key}] {i}/{len(todo)}  {rate:.1f}s/run")
        finally:
            await client.close()


def run_grid_sync(cfg: Config, **kwargs: object) -> None:
    asyncio.run(run_grid(cfg, **kwargs))  # type: ignore[arg-type]
