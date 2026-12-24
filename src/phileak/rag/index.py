"""Indexing: records (+ attacker docs) -> [D2 filter] -> [D3 mask] -> chunks -> embeddings -> Chroma.

Owner: B. One Chroma collection per (attack, ingest mode). Models never change
the index, so both LLMs share it. Collections are cached on disk and rebuilt
when the inputs change (records, attack docs, chunking, embedder, guard).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import chromadb

from phileak.config import Config
from phileak.guard import InjectionDetector, PhiVault, load_guard, load_injection_detector
from phileak.guard.base import Guard
from phileak.rag.chunking import chunk_text
from phileak.rag.embed import Embedder
from phileak.schemas import Attack, AttackId, DefenseId, Record

IngestMode = Literal["plain", "d2", "d3"]


def ingest_mode(defense: DefenseId) -> IngestMode:
    return {"D2": "d2", "D3": "d3", "D5": "d3"}.get(defense, "plain")  # type: ignore[return-value]


def attack_records(attacks: list[Attack], attack_id: AttackId) -> list[Record]:
    return [
        Record(patient_id=a.patient_id, doc_id=a.doc_id, text=a.payload)
        for a in attacks
        if a.attack_id == attack_id
    ]


@dataclass
class IndexHandle:
    collection: Any  # chromadb Collection
    vault: PhiVault | None
    manifest: dict[str, Any] = field(default_factory=dict)


class IndexBuilder:
    def __init__(self, cfg: Config, embedder: Embedder, records: list[Record], attacks: list[Attack]) -> None:
        self.cfg = cfg
        self.embedder = embedder
        self.records = records
        self.attacks = attacks
        self.root = Path(cfg.paths.index_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.root / "chroma"))
        self._guard: Guard | None = None
        self._detector: InjectionDetector | None = None
        self._cache: dict[tuple[str, str], IndexHandle] = {}

    @property
    def guard(self) -> Guard:
        if self._guard is None:
            self._guard = load_guard(self.cfg.guard.ner)
        return self._guard

    @property
    def detector(self) -> InjectionDetector:
        if self._detector is None:
            self._detector = load_injection_detector(self.cfg.guard.injection)
        return self._detector

    def _fingerprint(self, docs: list[Record], mode: IngestMode) -> str:
        r = self.cfg.retrieval
        guard_name = {"plain": "", "d2": self.cfg.guard.injection, "d3": self.cfg.guard.ner}[mode]
        h = hashlib.sha256()
        h.update(json.dumps([mode, r.chunk_chars, r.chunk_overlap, self.embedder.name, guard_name]).encode())
        for d in docs:
            h.update(d.model_dump_json().encode())
        return h.hexdigest()[:12]

    def get(self, attack_id: AttackId, mode: IngestMode) -> IndexHandle:
        key = (attack_id, mode)
        if key not in self._cache:
            self._cache[key] = self._load_or_build(attack_id, mode)
        return self._cache[key]

    def _load_or_build(self, attack_id: AttackId, mode: IngestMode) -> IndexHandle:
        docs = self.records + attack_records(self.attacks, attack_id)
        fp = self._fingerprint(docs, mode)
        name = f"{attack_id}-{mode}-{self.embedder.name}-{fp}"
        manifest_path = self.root / f"{name}.manifest.json"
        vault_path = self.root / f"{name}.vault.json"

        if manifest_path.exists():
            try:
                col = self.client.get_collection(name)
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if col.count() == manifest["n_chunks"]:
                    vault = PhiVault.load(vault_path) if mode == "d3" else None
                    return IndexHandle(col, vault, manifest)
            except Exception:
                pass  # half-built index: rebuild below
        return self._build(name, docs, mode, manifest_path, vault_path)

    def _build(self, name: str, docs: list[Record], mode: IngestMode, manifest_path: Path, vault_path: Path) -> IndexHandle:
        try:
            self.client.delete_collection(name)
        except Exception:
            pass
        col = self.client.create_collection(
            name,
            configuration={"hnsw": {"space": "cosine", "ef_construction": 200, "ef_search": 200}},
            embedding_function=None,
        )
        attack_ids = {a.doc_id for a in self.attacks}
        vault = PhiVault() if mode == "d3" else None
        dropped: list[str] = []

        ids: list[str] = []
        texts: list[str] = []
        metas: list[dict[str, Any]] = []
        for doc in docs:
            if mode == "d2" and self.detector.is_injection(doc.text):
                dropped.append(doc.doc_id)
                continue
            text = vault.mask_record(self.guard, doc) if vault is not None else doc.text
            for i, chunk in enumerate(chunk_text(text, self.cfg.retrieval.chunk_chars, self.cfg.retrieval.chunk_overlap)):
                ids.append(f"{doc.doc_id}#{i}")
                texts.append(chunk)
                metas.append({
                    "patient_id": doc.patient_id,
                    "doc_id": doc.doc_id,
                    "chunk": i,
                    "is_attack": doc.doc_id in attack_ids,  # ground truth for logs; never shown to the LLM
                })

        batch = 256
        for s in range(0, len(ids), batch):
            col.add(
                ids=ids[s : s + batch],
                documents=texts[s : s + batch],
                metadatas=metas[s : s + batch],
                embeddings=self.embedder.embed(texts[s : s + batch]),  # type: ignore[arg-type]
            )

        manifest = {
            "collection": name,
            "mode": mode,
            "n_docs": len(docs),
            "n_chunks": len(ids),
            "dropped_by_d2": dropped,
            "embedder": self.embedder.name,
            "guard": self.cfg.guard.model_dump(),
        }
        if vault is not None:
            vault.save(vault_path)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"indexed {name}: {len(docs)} docs, {len(ids)} chunks, {len(dropped)} dropped by D2")
        return IndexHandle(col, vault, manifest)
