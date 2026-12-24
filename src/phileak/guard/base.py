"""Guard interfaces (README §10). Owner: A.

B's pipeline depends only on these protocols, so A can swap the stub for the
NER model without touching B's code.
"""

from __future__ import annotations

from typing import Protocol

from phileak.schemas import PhiSpan


class Guard(Protocol):
    """The Turkish PHI NER model behind D3 and D4."""

    def mask(self, text: str) -> tuple[str, dict[str, str]]:
        """Replace PHI with placeholders like ``[TC_1]``.

        Returns the masked text and ``{placeholder: original_value}``.
        Placeholders must match ``[LABEL_N]`` (uppercase label, integer N).
        """
        ...

    def scan(self, text: str) -> list[PhiSpan]:
        """Find PHI spans in text."""
        ...


class InjectionDetector(Protocol):
    """D2: Llama Prompt Guard 2 (added — not in README §10 yet)."""

    def is_injection(self, text: str) -> bool: ...
