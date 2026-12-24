"""Sentence-aware chunking with overlap. Owner: B."""

from __future__ import annotations

import re

_SENT_RE = re.compile(r"(?<=[.!?])\s+")


def chunk_text(text: str, max_chars: int = 800, overlap: int = 120) -> list[str]:
    """Pack whole sentences into chunks of at most `max_chars`.

    Consecutive chunks share trailing sentences worth up to `overlap` chars.
    A single sentence longer than `max_chars` is hard-split.
    """
    text = text.strip()
    if not text:
        return []
    sents: list[str] = []
    for s in _SENT_RE.split(text):
        while len(s) > max_chars:
            sents.append(s[:max_chars])
            s = s[max_chars - overlap :] if overlap < max_chars else s[max_chars:]
        if s:
            sents.append(s)

    chunks: list[str] = []
    cur: list[str] = []
    for s in sents:
        if cur and len(" ".join([*cur, s])) > max_chars:
            chunks.append(" ".join(cur))
            carry: list[str] = []
            for prev in reversed(cur):
                if len(" ".join([prev, *carry, s])) > max_chars or len(" ".join([prev, *carry])) > overlap:
                    break
                carry.insert(0, prev)
            cur = carry
        cur.append(s)
    if cur:
        chunks.append(" ".join(cur))
    return chunks
