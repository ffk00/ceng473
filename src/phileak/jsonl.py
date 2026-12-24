"""JSONL helpers shared by all parts."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

M = TypeVar("M", bound=BaseModel)


def read_jsonl(path: str | Path, model: type[M]) -> list[M]:
    return list(iter_jsonl(path, model))


def iter_jsonl(path: str | Path, model: type[M]) -> Iterator[M]:
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield model.model_validate_json(line)
            except ValueError as e:
                # A crash mid-write can leave a truncated last line; skip it.
                print(f"warning: {path}:{line_no}: skipping unreadable line ({e.__class__.__name__})")


def write_jsonl(path: str | Path, items: Iterable[BaseModel]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(item.model_dump_json() + "\n")


def append_jsonl(path: str | Path, item: BaseModel) -> None:
    """Append one line and fsync, so a crash loses at most the line being written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # A crash can leave a last line without "\n"; start on a fresh line so
    # the new record is not glued onto the broken one.
    needs_newline = False
    if path.exists() and path.stat().st_size > 0:
        with open(path, "rb") as fb:
            fb.seek(-1, os.SEEK_END)
            needs_newline = fb.read(1) != b"\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(("\n" if needs_newline else "") + item.model_dump_json() + "\n")
        f.flush()
        os.fsync(f.fileno())


def dump_json(path: str | Path, obj: object) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
