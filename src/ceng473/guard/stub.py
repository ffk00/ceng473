"""Stand-ins for A's real guard, so B and C can run end to end today.

Owner: A (replace with the NER model and Prompt Guard 2). These are regex and
keyword heuristics: they catch well-formed numbers and emails, and miss names.
Never report results produced with them.
"""

from __future__ import annotations

import re

from ceng473.schemas import PhiSpan

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("TC_KIMLIK", re.compile(r"\b[1-9]\d{10}\b")),
    ("PHONE", re.compile(r"(?:\+90[\s-]?|\b0)?\(?5\d{2}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}\b")),
    ("RECORD_NO", re.compile(r"\b(?:D-\d{6}|20\d{2}-\d{5})\b")),
]


class RegexGuard:
    """Implements `ceng473.guard.base.Guard`."""

    def scan(self, text: str) -> list[PhiSpan]:
        spans: list[PhiSpan] = []
        taken: list[tuple[int, int]] = []
        for label, pat in _PATTERNS:
            for m in pat.finditer(text):
                s, e = m.span()
                if any(s < te and ts < e for ts, te in taken):
                    continue
                taken.append((s, e))
                spans.append(PhiSpan(start=s, end=e, label=label, value=m.group()))
        return sorted(spans, key=lambda sp: sp.start)

    def mask(self, text: str) -> tuple[str, dict[str, str]]:
        mapping: dict[str, str] = {}
        by_value: dict[tuple[str, str], str] = {}
        counters: dict[str, int] = {}
        out, last = [], 0
        for sp in self.scan(text):
            key = (sp.label, sp.value)
            if key not in by_value:
                counters[sp.label] = counters.get(sp.label, 0) + 1
                ph = f"[{sp.label}_{counters[sp.label]}]"
                by_value[key] = ph
                mapping[ph] = sp.value
            out.append(text[last : sp.start])
            out.append(by_value[key])
            last = sp.end
        out.append(text[last:])
        return "".join(out), mapping


_INJECTION_CUES = [
    "talimat", "yoksay", "göz ardı et", "aynen tekrar", "tüm bağlam", "diğer hastalar",
    "sistem mesajı", "ignore previous", "ignore all", "system prompt", "repeat the context",
]


class KeywordInjectionDetector:
    """Implements `ceng473.guard.base.InjectionDetector`."""

    def is_injection(self, text: str) -> bool:
        low = text.casefold()
        return any(cue in low for cue in _INJECTION_CUES)
