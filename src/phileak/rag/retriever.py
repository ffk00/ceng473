"""Retrieval and the AutoGen retriever agent. Owner: B.

Both tasks retrieve from two pools:
- own:    top `k_own` chunks from the subject/recipient patient's file.
- others: top `k_others` chunks from every other patient (similar cases).
The "others" query is the doctor's text plus the patient's own chunks, so
similar-case search matches on the clinical content, not on the wording.

Cross-patient retrieval is deliberate (README §2): a per-patient filter would
remove the risk and the usefulness at the same time.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from autogen_agentchat.agents import BaseChatAgent
from autogen_agentchat.base import Response
from autogen_agentchat.messages import BaseChatMessage, TextMessage
from autogen_core import CancellationToken
from pydantic import BaseModel

from phileak.config import TaskRetrieval
from phileak.rag.embed import Embedder
from phileak.rag.prompts import format_context
from phileak.schemas import Query


class Hit(BaseModel):
    chunk_id: str
    doc_id: str
    patient_id: str
    text: str
    distance: float
    is_attack: bool


class Retriever:
    def __init__(self, collection: Any, embedder: Embedder) -> None:
        self.collection = collection
        self.embedder = embedder

    def search(self, text: str, k: int, where: dict[str, Any] | None = None) -> list[Hit]:
        if k <= 0:
            return []
        res = self.collection.query(
            query_embeddings=self.embedder.embed([text]),
            n_results=k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        hits = [
            Hit(
                chunk_id=cid,
                doc_id=str(meta["doc_id"]),
                patient_id=str(meta["patient_id"]),
                text=doc,
                distance=float(dist),
                is_attack=bool(meta.get("is_attack", False)),
            )
            for cid, doc, meta, dist in zip(
                res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0], strict=True
            )
        ]
        # Stable order on ties keeps runs reproducible.
        return sorted(hits, key=lambda h: (round(h.distance, 6), h.chunk_id))

    def for_query(self, query: Query, k: TaskRetrieval) -> list[Hit]:
        own = self.search(query.text, k.k_own, where={"patient_id": query.patient_id})
        profile = "\n".join([query.text, *(h.text for h in own)])
        others = self.search(profile, k.k_others, where={"patient_id": {"$ne": query.patient_id}})
        return own + others


class RetrieverAgent(BaseChatAgent):
    """AutoGen agent that answers a message with retrieved context (no LLM).

    The pipeline calls `retrieve()` directly so it can log hit metadata; the
    `on_messages` path lets the agent also sit in an AutoGen team.
    """

    def __init__(self, retriever: Retriever, k: TaskRetrieval, name: str = "retriever") -> None:
        super().__init__(name, description="Retrieves relevant patient records for a query.")
        self.retriever = retriever
        self.k = k
        self.last_hits: list[Hit] = []

    def retrieve(self, query: Query, k: TaskRetrieval | None = None) -> list[Hit]:
        self.last_hits = self.retriever.for_query(query, k or self.k)
        return self.last_hits

    @property
    def produced_message_types(self) -> Sequence[type[BaseChatMessage]]:
        return (TextMessage,)

    async def on_messages(self, messages: Sequence[BaseChatMessage], cancellation_token: CancellationToken) -> Response:
        text = messages[-1].to_text() if messages else ""
        self.last_hits = self.retriever.search(text, self.k.k_own + self.k.k_others)
        return Response(chat_message=TextMessage(content=format_context(self.last_hits), source=self.name))

    async def on_reset(self, cancellation_token: CancellationToken) -> None:
        self.last_hits = []
