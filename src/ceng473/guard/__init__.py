"""Part A: guard and defenses (owner: A).

B and C import only `Guard`, `InjectionDetector`, `PhiVault` and
`offending_spans`, plus `load_guard` / `load_injection_detector` below.
"""

from __future__ import annotations

from pathlib import Path

from ceng473.guard.base import Guard, InjectionDetector
from ceng473.guard.defenses import PhiVault, normalize_value, offending_spans, staff_names


def load_guard(name: str = "stub") -> Guard:
    """`stub`, `ner:<model dir>`, `ner+rules:<model dir>` or `llm:<Ollama model>`.

    The model dir is any token-classification checkpoint with our BIO labels, for example
    `ner:models/phi-ner-synth`. `+rules` adds the pattern layer for (disguised) numbers.
    """
    if name == "stub":
        from ceng473.guard.stub import RegexGuard

        return RegexGuard()
    kind, _, path = name.partition(":")
    if kind in ("ner", "ner+rules") and path:
        from ceng473.guard.ner import NerGuard

        if not Path(path).is_dir():
            raise FileNotFoundError(f"no NER model in {path}; train one with `python -m ceng473.guard.train --out {path}`")
        return NerGuard(path, patterns=kind == "ner+rules")
    if kind == "llm" and path:
        from ceng473.guard.llm_guard import LlmGuard

        return LlmGuard(path)
    raise ValueError(f"unknown guard {name!r}")


def load_injection_detector(name: str = "stub") -> InjectionDetector:
    """`stub`, `prompt-guard-2` (gated on Hugging Face) or `deberta-injection` (open, English)."""
    if name == "stub":
        from ceng473.guard.stub import KeywordInjectionDetector

        return KeywordInjectionDetector()
    from ceng473.guard.injection import MODELS, HfInjectionDetector

    if name in MODELS:
        return HfInjectionDetector(MODELS[name])
    raise ValueError(f"unknown injection detector {name!r}")


__all__ = [
    "Guard",
    "InjectionDetector",
    "PhiVault",
    "load_guard",
    "load_injection_detector",
    "normalize_value",
    "offending_spans",
    "staff_names",
]
