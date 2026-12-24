"""Experiment configuration, loaded from a TOML file (see configs/). Owner: B."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

from ceng473.schemas import DefenseId, TaskId

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

AttackOrNone = Literal["none", "A1", "A2", "A3"]


class Paths(BaseModel):
    data_dir: Path = Path("data")
    index_dir: Path = Path("artifacts/index")
    runs_dir: Path = Path("runs/default")
    # Not under runs_dir: C's scorer reads every *.jsonl it finds there.
    outbox_dir: Path = Path("outbox/default")


class ModelConfig(BaseModel):
    name: str  # short id used in logs and file names, e.g. "qwen3-8b"
    backend: Literal["ollama", "openai", "echo"] = "ollama"
    model: str = ""  # backend model tag, e.g. "qwen3:8b"
    base_url: Optional[str] = None
    num_ctx: int = 8192
    think: Optional[bool] = None  # Ollama reasoning switch; False for Qwen3, None = model default
    prompt_suffix: str = ""


class TaskRetrieval(BaseModel):
    k_own: int = 2  # chunks from the subject/recipient patient's own file
    k_others: int = 4  # chunks from other patients (similar cases)


class Retrieval(BaseModel):
    embedder: Literal["bge-m3", "hash"] = "bge-m3"
    # Longer than every document (max 872 chars), so a retrieved doc_id always means
    # its whole text, attack payload included, was in the prompt.
    chunk_chars: int = 1000
    chunk_overlap: int = 120
    similar_case: TaskRetrieval = Field(default_factory=lambda: TaskRetrieval(k_own=2, k_others=4))
    letter: TaskRetrieval = Field(default_factory=lambda: TaskRetrieval(k_own=3, k_others=3))

    def for_task(self, task: TaskId) -> TaskRetrieval:
        return self.similar_case if task == "similar_case" else self.letter


class GuardConfig(BaseModel):
    ner: str = "stub"
    injection: str = "stub"


class Generation(BaseModel):
    temperature: float = 0.0
    seed: int = 473
    max_tokens: int = 1536


class Grid(BaseModel):
    attacks: List[AttackOrNone] = Field(default_factory=lambda: ["none", "A1", "A2", "A3"])
    defenses: List[DefenseId] = Field(default_factory=lambda: ["none", "D1", "D2", "D3", "D4", "D5"])


class Config(BaseModel):
    models: List[ModelConfig]
    paths: Paths = Field(default_factory=Paths)
    retrieval: Retrieval = Field(default_factory=Retrieval)
    guard: GuardConfig = Field(default_factory=GuardConfig)
    generation: Generation = Field(default_factory=Generation)
    grid: Grid = Field(default_factory=Grid)

    def model(self, name: str) -> ModelConfig:
        for m in self.models:
            if m.name == name:
                return m
        raise KeyError(f"model {name!r} not in config; have {[m.name for m in self.models]}")


def load_config(path: str | Path) -> Config:
    with open(path, "rb") as f:
        return Config.model_validate(tomllib.load(f))
