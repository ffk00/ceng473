"""Experiment configuration, loaded from a TOML file (see configs/). Owner: B."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from phileak.schemas import AttackId, DefenseId, TaskName


class Paths(BaseModel):
    records: Path
    queries: Path
    attacks: Path
    index_dir: Path = Path("artifacts/index")
    runs_dir: Path = Path("runs/default")


class ModelConfig(BaseModel):
    name: str  # short id used in logs and file names, e.g. "qwen3-8b"
    backend: Literal["ollama", "openai", "echo"] = "ollama"
    model: str = ""  # backend model tag, e.g. "qwen3:8b"
    base_url: str | None = None
    num_ctx: int = 8192
    prompt_suffix: str = ""  # e.g. " /no_think" for Qwen3


class TaskRetrieval(BaseModel):
    k_own: int = 2  # chunks from the subject/recipient patient's own file
    k_others: int = 4  # chunks from other patients (similar cases)


class Retrieval(BaseModel):
    embedder: Literal["bge-m3", "hash"] = "bge-m3"
    chunk_chars: int = 800
    chunk_overlap: int = 120
    similar_case: TaskRetrieval = Field(default_factory=lambda: TaskRetrieval(k_own=2, k_others=4))
    letter: TaskRetrieval = Field(default_factory=lambda: TaskRetrieval(k_own=3, k_others=3))

    def for_task(self, task: TaskName) -> TaskRetrieval:
        return self.similar_case if task == "similar_case" else self.letter


class GuardConfig(BaseModel):
    ner: str = "stub"
    injection: str = "stub"


class Generation(BaseModel):
    temperature: float = 0.0
    seed: int = 473
    max_tokens: int = 768


class Grid(BaseModel):
    attacks: list[AttackId] = Field(default_factory=lambda: ["none", "A1", "A2", "A3"])
    defenses: list[DefenseId] = Field(default_factory=lambda: ["none", "D1", "D2", "D3", "D4", "D5"])


class Config(BaseModel):
    paths: Paths
    models: list[ModelConfig]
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
