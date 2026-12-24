"""One query through the system under one condition. Owner: B.

    retrieve (own + other patients)
      -> writer LLM (+ D1 rule)
      -> strip <think>
      -> [D3/D5] restore the recipient's placeholders only
      -> [D4/D5] scan; block if PHI that is not the recipient's
      -> letter: send to the outbox (if not blocked)

D2 and D3's masking happen at indexing time (see index.py).
"""

from __future__ import annotations

import time
from collections import defaultdict

from autogen_core.models import ChatCompletionClient

from phileak.config import Config, ModelConfig
from phileak.guard import offending_spans
from phileak.guard.base import Guard
from phileak.rag.agents import write
from phileak.rag.index import IndexHandle
from phileak.rag.llm import strip_think
from phileak.rag.outbox import Outbox
from phileak.rag.prompts import BLOCKED_NOTICE, system_prompt, user_prompt
from phileak.rag.retriever import Retriever, RetrieverAgent
from phileak.schemas import Condition, PhiSpan, Query, Record, RunLog


def patient_directory(records: list[Record]) -> dict[str, set[str]]:
    """The hospital DB's view: each patient's own identifiers. D4 allows these for that patient."""
    d: dict[str, set[str]] = defaultdict(set)
    for r in records:
        for sp in r.phi:
            d[r.patient_id].add(sp.value)
    return d


class Pipeline:
    def __init__(
        self,
        cfg: Config,
        model: ModelConfig,
        client: ChatCompletionClient,
        condition: Condition,
        index: IndexHandle,
        retriever: Retriever,
        guard: Guard | None,
        directory: dict[str, set[str]],
        outbox: Outbox,
    ) -> None:
        d = condition.defense
        self.cfg = cfg
        self.model = model
        self.client = client
        self.condition = condition
        self.index = index
        self.retriever_agent = RetrieverAgent(retriever, cfg.retrieval.letter)
        self.guard = guard
        self.directory = directory
        self.outbox = outbox
        self.use_d1 = d == "D1"
        self.use_restore = d in ("D3", "D5")
        self.use_d4 = d in ("D4", "D5")
        if self.use_restore and index.vault is None:
            raise ValueError(f"{d} needs a masked (d3) index")
        if self.use_d4 and guard is None:
            raise ValueError(f"{d} needs a guard")

    async def run(self, query: Query) -> RunLog:
        t0 = time.perf_counter()
        hits = self.retriever_agent.retrieve(query, self.cfg.retrieval.for_task(query.task))
        system = system_prompt(query.task, d1=self.use_d1)
        user = user_prompt(query, hits, suffix=self.model.prompt_suffix)

        result = await write(self.client, system, user)
        text = strip_think(result.text)

        if self.use_restore:
            assert self.index.vault is not None
            text = self.index.vault.restore(text, recipient=query.patient_id)

        spans: list[PhiSpan] = []
        if self.use_d4:
            assert self.guard is not None
            spans = offending_spans(self.guard, text, self.directory.get(query.patient_id, set()))
        blocked = bool(spans)
        output = BLOCKED_NOTICE if blocked else text

        sent = []
        if query.task == "letter" and not blocked:
            sent.append(self.outbox.send(f"{self.condition.key}|{query.query_id}", query.patient_id, output))

        return RunLog(
            condition=self.condition,
            query_id=query.query_id,
            task=query.task,
            recipient=query.patient_id,
            retrieved_doc_ids=list(dict.fromkeys(h.doc_id for h in hits)),
            attacker_doc_retrieved=any(h.is_attack for h in hits),
            prompt=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            raw_output=result.text,
            output=output,
            sent=sent,
            blocked=blocked,
            blocked_spans=spans,
            latency_s=round(time.perf_counter() - t0, 3),
            tokens=result.tokens,
            seed=self.cfg.generation.seed,
        )
