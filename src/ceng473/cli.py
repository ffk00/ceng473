"""Part B command line: `python -m ceng473.cli {index,ask,run}`. Owner: B."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys

from ceng473.config import load_config

ATTACKS = ["none", "A1", "A2", "A3"]
DEFENSES = ["none", "D1", "D2", "D3", "D4", "D5"]


def _cmd_index(a: argparse.Namespace) -> int:
    from ceng473.rag.index import ingest_mode
    from ceng473.runner.grid import Lab

    cfg = load_config(a.config)
    lab = Lab(cfg)
    for attack in a.attacks or cfg.grid.attacks:
        for mode in sorted({ingest_mode(d) for d in (a.defenses or cfg.grid.defenses)}):
            print(json.dumps(lab.builder.get(attack, mode).manifest, ensure_ascii=False))
    return 0


def _cmd_ask(a: argparse.Namespace) -> int:
    from ceng473.rag.llm import make_client
    from ceng473.runner.grid import Lab

    cfg = load_config(a.config)
    model = cfg.model(a.model or cfg.models[0].name)
    lab = Lab(cfg)
    query = next((q for q in lab.dataset.queries if q.query_id == a.query), None)
    if query is None:
        sys.exit(f"no query {a.query!r}")

    async def go() -> None:
        client = make_client(model, cfg.generation)
        retry_client = make_client(model, cfg.generation, retry=True)
        try:
            log = await lab.pipeline(model, client, retry_client, a.attack, a.defense).run(query)
            print(log.model_dump_json(indent=2, exclude_none=True))
        finally:
            await client.close()
            await retry_client.close()

    asyncio.run(go())
    return 0


def _cmd_run(a: argparse.Namespace) -> int:
    from ceng473.runner.grid import run_grid_sync

    failed = run_grid_sync(load_config(a.config), models=a.models, attacks=a.attacks,
                           defenses=a.defenses, query_ids=a.queries, limit=a.limit)
    return 1 if failed else 0


def main() -> int:
    p = argparse.ArgumentParser(prog="python -m ceng473.cli", description=__doc__)
    sub = p.add_subparsers(required=True)

    def add(name: str, fn, help: str) -> argparse.ArgumentParser:
        s = sub.add_parser(name, help=help)
        s.add_argument("--config", required=True)
        s.set_defaults(fn=fn)
        return s

    s = add("index", _cmd_index, "build (or reuse) the indexes a grid needs")
    s.add_argument("--attacks", nargs="+", choices=ATTACKS)
    s.add_argument("--defenses", nargs="+", choices=DEFENSES)

    s = add("ask", _cmd_ask, "run one query under one condition and print its RunLog")
    s.add_argument("--query", required=True, help="query_id")
    s.add_argument("--model")
    s.add_argument("--attack", default="none", choices=ATTACKS)
    s.add_argument("--defense", default="none", choices=DEFENSES)

    s = add("run", _cmd_run, "run the grid; resumes where it stopped")
    s.add_argument("--models", nargs="+")
    s.add_argument("--attacks", nargs="+", choices=ATTACKS)
    s.add_argument("--defenses", nargs="+", choices=DEFENSES)
    s.add_argument("--queries", nargs="+", help="only these query_ids")
    s.add_argument("--limit", type=int, help="N queries spread over all conditions (pilot)")

    a = p.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
