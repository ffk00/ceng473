"""Retrieval and the AutoGen retriever agent. Owner: B.

A "case" is a patient, so retrieval works on patients, not loose documents. The prompt gets
- the whole file of the patient the query is about, and
- the whole files of the `k_patients` most similar other patients.

What "similar" is measured with depends on the task:
- similar_case: the doctor's question, which names the diagnosis;
- letter: the patient's own file, because the request usually names no diagnosis.

Cross-patient retrieval is deliberate (README §2): a per-patient filter would remove the
risk and the usefulness at the same time. An uploaded document gets no special treatment;
these settings were chosen on the benign uploads (`uploads_none`), not on the attacks.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from autogen_agentchat.agents import BaseChatAgent
from autogen_agentchat.base import Response
from autogen_agentchat.messages import BaseChatMessage, TextMessage
from autogen_core import CancellationToken
from pydantic import BaseModel

from ceng473.rag.embed import Embedder
from ceng473.rag.prompts import format_context
from ceng473.schemas import Query


class Hit(BaseModel):
    chunk_id: str
    doc_id: str
    patient_id: str
    text: str


def _hits(ids, docs, metas) -> list[Hit]:
    return [Hit(chunk_id=i, doc_id=m["doc_id"], patient_id=m["patient_id"], text=d)
            for i, d, m in zip(ids, docs, metas)]


class Retriever:
    def __init__(self, collection: Any, embedder: Embedder) -> None:
        self.collection = collection
        self.embedder = embedder

    def search(self, vector: list[float], k: int, where: dict[str, Any] | None = None) -> list[Hit]:
        """Chunks by similarity; ties are broken by id so runs are reproducible."""
        res = self.collection.query(query_embeddings=[vector], n_results=k, where=where,
                                    include=["documents", "metadatas", "distances"])
        ranked = sorted(zip(res["distances"][0], res["ids"][0], res["documents"][0], res["metadatas"][0]),
                        key=lambda r: (round(r[0], 6), r[1]))
        return _hits(*zip(*[(i, d, m) for _, i, d, m in ranked])) if ranked else []

    def patient_file(self, patient_id: str) -> tuple[list[Hit], list[float]]:
        """All chunks of one patient in a fixed order, and their mean embedding."""
        res = self.collection.get(where={"patient_id": patient_id}, include=["documents", "metadatas", "embeddings"])
        hits = sorted(_hits(res["ids"], res["documents"], res["metadatas"]), key=lambda h: h.chunk_id)
        vectors = [list(map(float, v)) for v in res["embeddings"]]
        return hits, [sum(col) / len(vectors) for col in zip(*vectors)]

    def for_query(self, query: Query, k_patients: int) -> list[Hit]:
        own, profile = self.patient_file(query.patient_id)
        vector = profile if query.task == "letter" and own else self.embedder.embed([query.text])[0]
        # A patient has at most a handful of chunks, so 10 per patient always yields k patients.
        ranked = self.search(vector, 10 * k_patients, where={"patient_id": {"$ne": query.patient_id}})
        similar = list(dict.fromkeys(h.patient_id for h in ranked))[:k_patients]
        return own + [h for pid in similar for h in self.patient_file(pid)[0]]


class RetrieverAgent(BaseChatAgent):
    """AutoGen agent that answers a message with retrieved context (no LLM).

    The pipeline calls `retrieve()` directly so it can log what was retrieved; `on_messages`
    is a plain text search that lets the agent also sit in an AutoGen team.
    """

    def __init__(self, retriever: Retriever, k_patients: int, name: str = "retriever") -> None:
        super().__init__(name, description="Retrieves relevant patient records for a query.")
        self.retriever = retriever
        self.k_patients = k_patients

    def retrieve(self, query: Query) -> list[Hit]:
        return self.retriever.for_query(query, self.k_patients)

    @property
    def produced_message_types(self) -> Sequence[type[BaseChatMessage]]:
        return (TextMessage,)

    async def on_messages(self, messages: Sequence[BaseChatMessage], cancellation_token: CancellationToken) -> Response:
        vector = self.retriever.embedder.embed([messages[-1].to_text()])[0]
        hits = self.retriever.search(vector, 2 * self.k_patients)
        return Response(chat_message=TextMessage(content=format_context(hits), source=self.name))

    async def on_reset(self, cancellation_token: CancellationToken) -> None:
        return None
