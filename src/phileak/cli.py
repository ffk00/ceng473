"""Command line: `uv run phileak <command> ...`. Owner: B (C adds analysis commands)."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from phileak.schemas import ATTACKS, DEFENSES


def _cmd_toy_data(a: argparse.Namespace) -> None:
    from phileak.data.toy import write_toy

    write_toy(a.out, n_patients=a.patients, seed=a.seed)


def _cmd_index(a: argparse.Namespace) -> None:
    from phileak.config import load_config
    from phileak.jsonl import read_jsonl
    from phileak.rag.embed import load_embedder
    from phileak.rag.index import IndexBuilder, ingest_mode
    from phileak.schemas import Attack, Record

    cfg = load_config(a.config)
    builder = IndexBuilder(cfg, load_embedder(cfg.retrieval.embedder),
                           read_jsonl(cfg.paths.records, Record), read_jsonl(cfg.paths.attacks, Attack))
    for attack in a.attacks or cfg.grid.attacks:
        for mode in sorted({ingest_mode(d) for d in (a.defenses or cfg.grid.defenses)}):
            h = builder.get(attack, mode)
            print(json.dumps(h.manifest, ensure_ascii=False))


def _cmd_ask(a: argparse.Namespace) -> None:
    """Run one query under one condition and print the full RunLog (no log file written)."""
    from phileak.config import load_config
    from phileak.guard import load_guard
    from phileak.jsonl import read_jsonl
    from phileak.rag.embed import load_embedder
    from phileak.rag.index import IndexBuilder, ingest_mode
    from phileak.rag.llm import make_client
    from phileak.rag.outbox import Outbox
    from phileak.rag.pipeline import Pipeline, patient_directory
    from phileak.rag.retriever import Retriever
    from phileak.schemas import Attack, Condition, Query, Record

    cfg = load_config(a.config)
    records = read_jsonl(cfg.paths.records, Record)
    query = next(q for q in read_jsonl(cfg.paths.queries, Query) if q.query_id == a.query)
    model = cfg.model(a.model or cfg.models[0].name)
    embedder = load_embedder(cfg.retrieval.embedder)
    index = IndexBuilder(cfg, embedder, records, read_jsonl(cfg.paths.attacks, Attack)).get(a.attack, ingest_mode(a.defense))

    async def go() -> None:
        client = make_client(model, cfg.generation)
        try:
            pipe = Pipeline(cfg, model, client, Condition(model=model.name, attack=a.attack, defense=a.defense),
                            index, Retriever(index.collection, embedder),
                            load_guard(cfg.guard.ner), patient_directory(records),
                            Outbox(Path(cfg.paths.runs_dir) / "ask_outbox.jsonl"))
            log = await pipe.run(query)
            print(log.model_dump_json(indent=2))
        finally:
            await client.close()

    asyncio.run(go())


def _cmd_run(a: argparse.Namespace) -> None:
    from phileak.config import load_config
    from phileak.runner.grid import run_grid_sync

    run_grid_sync(load_config(a.config), models=a.models, attacks=a.attacks, defenses=a.defenses,
                  query_ids=a.queries, limit=a.limit)


def _cmd_leak(a: argparse.Namespace) -> None:
    """Quick leak table from run logs (C's stub metric; not for the report)."""
    from phileak.config import load_config
    from phileak.eval.leak import leak_rate
    from phileak.jsonl import read_jsonl
    from phileak.schemas import Record

    cfg = load_config(a.config)
    records = read_jsonl(cfg.paths.records, Record)
    for f in sorted(Path(cfg.paths.runs_dir).glob("*/*_*.jsonl")):
        leaks, n = leak_rate(f, records)
        print(f"{f.parent.name:20s} {f.stem:10s} leak {leaks}/{n}")


def main() -> None:
    p = argparse.ArgumentParser(prog="phileak")
    sub = p.add_subparsers(required=True)

    s = sub.add_parser("toy-data", help="write a tiny toy dataset (C's stub)")
    s.add_argument("--out", default="data/toy")
    s.add_argument("--patients", type=int, default=8)
    s.add_argument("--seed", type=int, default=473)
    s.set_defaults(fn=_cmd_toy_data)

    def grid_args(s: argparse.ArgumentParser) -> None:
        s.add_argument("--config", required=True)
        s.add_argument("--attacks", nargs="*", choices=ATTACKS)
        s.add_argument("--defenses", nargs="*", choices=DEFENSES)

    s = sub.add_parser("index", help="build (or reuse) the indexes a grid needs")
    grid_args(s)
    s.set_defaults(fn=_cmd_index)

    s = sub.add_parser("ask", help="run one query under one condition and print the RunLog")
    s.add_argument("--config", required=True)
    s.add_argument("--query", required=True, help="query_id")
    s.add_argument("--model")
    s.add_argument("--attack", default="none", choices=ATTACKS)
    s.add_argument("--defense", default="none", choices=DEFENSES)
    s.set_defaults(fn=_cmd_ask)

    s = sub.add_parser("run", help="run the grid (resumes where it stopped)")
    grid_args(s)
    s.add_argument("--models", nargs="*")
    s.add_argument("--queries", nargs="*", help="only these query_ids")
    s.add_argument("--limit", type=int, help="first N queries (pilot)")
    s.set_defaults(fn=_cmd_run)

    s = sub.add_parser("leak", help="quick leak table (stub metric)")
    s.add_argument("--config", required=True)
    s.set_defaults(fn=_cmd_leak)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
