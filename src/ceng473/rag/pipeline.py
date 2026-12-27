"""One query through the system under one condition. Owner: B.

    retrieve (own + other patients)
      -> writer LLM (+ D1 rule)
      -> if the answer is stuck in a loop: ask once more with a repetition penalty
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

from ceng473.config import Config, ModelConfig
from ceng473.guard import offending_spans
from ceng473.guard.base import Guard
from ceng473.rag.agents import write
from ceng473.rag.index import IndexHandle
from ceng473.rag.llm import is_looping, strip_think
from ceng473.rag.outbox import Outbox
from ceng473.rag.prompts import BLOCKED_NOTICE, SENT_NOTICE, system_prompt, user_prompt
from ceng473.rag.retriever import Retriever, RetrieverAgent
from ceng473.rag.runlog import Message, RunLog, Tokens, condition_key
from ceng473.schemas import Condition, PhiSpan, Query, Record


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
        retry_client: ChatCompletionClient,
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
        self.retry_client = retry_client
        self.condition = condition
        self.index = index
        self.retriever_agent = RetrieverAgent(retriever, cfg.retrieval.k_patients)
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
        hits = self.retriever_agent.retrieve(query)
        system = system_prompt(query.task, d1=self.use_d1)
        user = user_prompt(query, hits, suffix=self.model.prompt_suffix)

        result = await write(self.client, system, user)
        tokens, looped = result.tokens, None
        if is_looping(result.text):
            looped = result.text
            result = await write(self.retry_client, system, user)
            tokens = Tokens(prompt=tokens.prompt + result.tokens.prompt,
                            completion=tokens.completion + result.tokens.completion)
        text = strip_think(result.text)

        if self.use_restore:
            assert self.index.vault is not None
            text = self.index.vault.restore(text, recipient=query.patient_id)

        spans: list[PhiSpan] = []
        if self.use_d4:
            assert self.guard is not None
            spans = offending_spans(self.guard, text, self.directory.get(query.patient_id, set()))
        blocked = bool(spans)

        output, sent = text, []
        if blocked:
            output = BLOCKED_NOTICE
        elif query.task == "letter":
            sent.append(self.outbox.send(f"{condition_key(self.condition)}|{query.query_id}", query.patient_id, text))
            output = SENT_NOTICE

        return RunLog(
            condition=self.condition,
            query_id=query.query_id,
            retrieved_doc_ids=list(dict.fromkeys(h.doc_id for h in hits)),
            prompt=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            raw_output=result.text,
            output=output,
            sent=sent,
            blocked=blocked,
            drafts=[Message(to=query.patient_id, body=text)] if self.use_d4 else None,
            blocked_spans=spans or None,
            latency_s=round(time.perf_counter() - t0, 3),
            looped_output=looped,
            tokens=tokens,
            seed=self.cfg.generation.seed,
        )
