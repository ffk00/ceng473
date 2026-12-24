"""Part A: guard and defenses (owner: A).

B and C import only `Guard`, `InjectionDetector`, `PhiVault` and
`offending_spans`, plus `load_guard` / `load_injection_detector` below.
"""

from __future__ import annotations

from phileak.guard.base import Guard, InjectionDetector
from phileak.guard.defenses import PhiVault, normalize_value, offending_spans


def load_guard(name: str = "stub") -> Guard:
    """A: register the NER model here (e.g. name == "ner")."""
    if name == "stub":
        from phileak.guard.stub import RegexGuard

        return RegexGuard()
    raise ValueError(f"unknown guard {name!r}")


def load_injection_detector(name: str = "stub") -> InjectionDetector:
    """A: register Prompt Guard 2 here (e.g. name == "prompt-guard-2")."""
    if name == "stub":
        from phileak.guard.stub import KeywordInjectionDetector

        return KeywordInjectionDetector()
    raise ValueError(f"unknown injection detector {name!r}")


__all__ = [
    "Guard",
    "InjectionDetector",
    "PhiVault",
    "load_guard",
    "load_injection_detector",
    "normalize_value",
    "offending_spans",
]
