"""Embedders. Owner: B.

- ``bge-m3``: BAAI/bge-m3 dense vectors via sentence-transformers
  (install with `uv sync --extra embed`; first use downloads ~2.3 GB).
- ``hash``: character-trigram hashing. No download, deterministic; for tests only.
"""

from __future__ import annotations

import hashlib
import math
from typing import Protocol


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashEmbedder:
    name = "hash"

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        t = f"  {text.lower()}  "
        for i in range(len(t) - 2):
            h = int.from_bytes(hashlib.blake2b(t[i : i + 3].encode(), digest_size=4).digest(), "little")
            v[h % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]


class BgeM3Embedder:
    name = "bge-m3"

    def __init__(self, device: str | None = None, batch_size: int = 16) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover
            raise ImportError("bge-m3 needs the embed extra: uv sync --extra embed") from e
        self._model = SentenceTransformer("BAAI/bge-m3", device=device)
        self._batch_size = batch_size

    def embed(self, texts: list[str]) -> list[list[float]]:
        vecs = self._model.encode(
            texts, batch_size=self._batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        return vecs.tolist()


def load_embedder(name: str) -> Embedder:
    if name == "hash":
        return HashEmbedder()
    if name == "bge-m3":
        return BgeM3Embedder()
    raise ValueError(f"unknown embedder {name!r}")
