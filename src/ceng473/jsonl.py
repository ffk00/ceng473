"""Crash-safe JSONL for run logs. Owner: B."""
from __future__ import annotations

import json
import os
from pathlib import Path

from pydantic import BaseModel


def append_jsonl(path: str | Path, item: BaseModel) -> None:
    """Append one line and fsync, so a crash loses at most the line being written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(item.model_dump_json(exclude_none=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def repair_jsonl(path: str | Path) -> list[dict]:
    """Read all rows; if a crash left a half-written last line, drop it from the file.

    A broken line anywhere else is not a crash artefact, so it raises.
    """
    path = Path(path)
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    lines = [ln for ln in text.split("\n") if ln.strip()]
    rows = []
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise ValueError(f"{path}: line {i + 1} is not valid JSON") from None
            lines = lines[:-1]
    fixed = "".join(ln + "\n" for ln in lines)
    if fixed != text:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(fixed, encoding="utf-8")
        os.replace(tmp, path)
    return rows


def dump_json(path: str | Path, obj: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
