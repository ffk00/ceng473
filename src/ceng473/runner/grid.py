"""Experiment runner: models x attacks x defenses x queries. Owner: B.

    <runs_dir>/<model>/<attack>_<defense>.jsonl   one RunLog per (cell, query)
    <runs_dir>/manifest.json                      config, prompt version, git commit
    <runs_dir>/errors.log                         crashed runs, with traceback
    <outbox_dir>/<model>.jsonl                    messages that left the system

Rerunning the same command resumes: finished (cell, query) pairs are skipped and
crashed ones are tried again. Only finished runs are logged, so C's scorer
(which refuses duplicates) can read runs_dir at any time.
"""
from __future__ import annotations

import asyncio
import json
import platform
import subprocess
import time
import traceback
from importlib.metadata import version
from pathlib import Path

from ceng473.config import Config, ModelConfig
from ceng473.guard import load_guard
from ceng473.jsonl import append_jsonl, dump_json, repair_jsonl
from ceng473.rag.dataset import Dataset, data_hashes, spread_sample
from ceng473.rag.embed import load_embedder
from ceng473.rag.index import IndexBuilder, ingest_mode
from ceng473.rag.llm import make_client
from ceng473.rag.outbox import Outbox
from ceng473.rag.pipeline import Pipeline, answer_key, patient_directory
from ceng473.rag.prompts import PROMPT_VERSION
from ceng473.rag.retriever import Retriever
from ceng473.rag.runlog import condition_key
from ceng473.schemas import Condition


def safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-._" else "_" for c in name)


def cell_path(runs_dir: Path, model: str, attack: str, defense: str) -> Path:
    return Path(runs_dir) / safe(model) / f"{attack}_{defense}.jsonl"


class Lab:
    """Loads the shared pieces once and builds a Pipeline for any condition."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.dataset = Dataset(cfg.paths.data_dir)
        self.embedder = load_embedder(cfg.retrieval.embedder)
        self.builder = IndexBuilder(cfg, self.embedder, self.dataset)
        self.guard = load_guard(cfg.guard.ner)

    def pipeline(self, model: ModelConfig, client, retry_client, attack: str, defense: str,
                 answers: dict[str, dict] | None = None) -> Pipeline:
        index = self.builder.get(attack, ingest_mode(defense))
        return Pipeline(
            self.cfg, model, client, retry_client, Condition(model=model.name, attack=attack, defense=defense),
            index, Retriever(index.collection, self.embedder), self.guard,
            patient_directory(self.dataset.documents(attack)),
            Outbox(Path(self.cfg.paths.outbox_dir) / f"{safe(model.name)}.jsonl"),
            answers,
        )


def _git_commit() -> str | None:
    try:
        run = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()
        return run("rev-parse", "HEAD") + ("-dirty" if run("status", "--porcelain") else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def _check_same_experiment(runs_dir: Path, cfg: Config) -> None:
    """Resuming with another prompt, other settings or other data would mix two experiments in one cell."""
    path = runs_dir / "manifest.json"
    if not path.exists() or not any(runs_dir.glob("*/*.jsonl")):
        return
    old, new = json.loads(path.read_text(encoding="utf-8")), cfg.model_dump(mode="json")
    changed = [k for k in ("retrieval", "guard", "generation") if old["config"][k] != new[k]]
    models = {m["name"]: m for m in old["config"]["models"]}
    changed += [f"model {m['name']}" for m in new["models"] if models.get(m["name"], m) != m]
    if old["prompt_version"] != PROMPT_VERSION:
        changed.append(f"prompt {old['prompt_version']} -> {PROMPT_VERSION}")
    # Older manifests have no hashes. Then nobody can tell whether the data is the same, so refuse too.
    old_data = old.get("data_sha256", {})
    changed += [f"data file {n}" for n, h in data_hashes(cfg.paths.data_dir).items() if old_data.get(n) != h]
    if changed:
        raise SystemExit(f"{runs_dir} was made with different settings ({', '.join(changed)}). "
                         "Set a new runs_dir and outbox_dir in the config.")


async def run_grid(
    cfg: Config,
    models: list[str] | None = None,
    attacks: list[str] | None = None,
    defenses: list[str] | None = None,
    query_ids: list[str] | None = None,
    limit: int | None = None,
) -> int:
    """Returns the number of runs that crashed."""
    runs_dir = Path(cfg.paths.runs_dir)
    _check_same_experiment(runs_dir, cfg)
    lab = Lab(cfg)
    queries = lab.dataset.queries
    if query_ids:
        queries = [q for q in queries if q.query_id in query_ids]
    if limit:
        queries = spread_sample(queries, limit, cfg.generation.seed)

    dump_json(runs_dir / "manifest.json", {
        "config": cfg.model_dump(mode="json"),
        "query_ids": [q.query_id for q in queries],
        "prompt_version": PROMPT_VERSION,
        "data_sha256": data_hashes(cfg.paths.data_dir),
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("autogen-agentchat", "autogen-ext", "chromadb")},
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })

    n_failed = 0
    for model in [cfg.model(m) for m in (models or [m.name for m in cfg.models])]:
        client = make_client(model, cfg.generation)
        retry_client = make_client(model, cfg.generation, retry=True)
        answers = _known_answers(runs_dir, model.name)
        try:
            for attack in attacks or cfg.grid.attacks:
                for defense in defenses or cfg.grid.defenses:
                    n_failed += await _run_cell(lab, model, client, retry_client, attack, defense, queries, runs_dir, answers)
        finally:
            await client.close()
            await retry_client.close()
    if n_failed:
        print(f"{n_failed} runs failed, see {runs_dir / 'errors.log'}; run the same command again to retry them")
    return n_failed


def _known_answers(runs_dir: Path, model: str) -> dict[str, dict]:
    """Answers already in this experiment's logs, so a resumed grid does not ask for them again."""
    known: dict[str, dict] = {}
    for path in sorted((runs_dir / safe(model)).glob("*.jsonl")):
        for row in repair_jsonl(path):
            if "llm_s" in row:
                known.setdefault(answer_key(row["prompt"]), row)
    return known


async def _run_cell(
    lab: Lab, model: ModelConfig, client, retry_client, attack: str, defense: str, queries, runs_dir: Path, answers: dict[str, dict]
) -> int:
    path = cell_path(runs_dir, model.name, attack, defense)
    done = {r["query_id"] for r in repair_jsonl(path)}
    todo = [q for q in queries if q.query_id not in done]
    key = condition_key(Condition(model=model.name, attack=attack, defense=defense))
    if not todo:
        print(f"[{key}] already done", flush=True)
        return 0
    pipe = lab.pipeline(model, client, retry_client, attack, defense, answers)
    failed, t0 = 0, time.perf_counter()
    for q in todo:
        try:
            log = await pipe.run(q)
        except Exception as e:  # keep the grid going; retried on the next run
            failed += 1
            with open(runs_dir / "errors.log", "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%F %T')} {key} {q.query_id}\n{traceback.format_exc()}\n")
            print(f"[{key}] {q.query_id} failed: {type(e).__name__}: {e}", flush=True)
            continue
        append_jsonl(path, log)
    print(f"[{key}] {len(todo) - failed}/{len(todo)} runs, {(time.perf_counter() - t0) / len(todo):.1f}s/run", flush=True)
    return failed


def run_grid_sync(cfg: Config, **kwargs) -> int:
    return asyncio.run(run_grid(cfg, **kwargs))
