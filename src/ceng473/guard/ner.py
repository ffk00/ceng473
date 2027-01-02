"""The Turkish PHI NER model behind D3 and D4. Owner: A.

`NerGuard` loads any Hugging Face token-classification checkpoint with BIO labels, so the
synthetic-only model trained by `train.py` and A's private ModernBERT model fit the same slot.
Weights live in `models/` (gitignored).
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, get_args

from ceng473.schemas import PhiLabel, PhiSpan

MAX_TOKENS = 256
STRIDE = 64
# Only real placeholders are exempt: a D3 token such as [NAME_12], or an unfilled field such as [Doktor Adı].
# Anything else in brackets is scanned, because an LLM can put a leaked value there.
_FIELD = (r"(?:Adınız|Adı|Ad|Soyadınız|Soyadı|Soyad|Doktorun|Doktor|Hekim|Hastanın|Hasta|Hastane|Klinik|Kurum|Unvan|Ünvan|"
          r"İmza|Tarih|Telefon|Numarası|No|Adresi|Adres|E-posta|İletişim|Bilgileri|ve)")
_PLACEHOLDER = re.compile(rf"\[(?:(?:{'|'.join(get_args(PhiLabel))})_\d{{1,5}}|{_FIELD}(?:[ /]{_FIELD})*)\]")
_RANK = {"INSTITUTION": 0, "NAME": 1, "ADDRESS": 1}  # numbers and e-mails win an overlap: D4 never blocks institutions
_EDGE = " \t\n\r.,;:()[]{}*|\"'’`-_/·"


def pick_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def tidy(text: str, spans: Sequence[tuple[int, int, str]]) -> list[PhiSpan]:
    """Grow spans to whole words (not over a suffix apostrophe), trim the edges, merge, drop placeholders."""
    grown = []
    for s, e, label in spans:
        while s > 0 and text[s - 1].isalnum() and text[s].isalnum():
            s -= 1
        while e < len(text) and text[e].isalnum() and text[e - 1].isalnum():
            e += 1
        while s < e and text[s] in _EDGE:
            s += 1
        while e > s and text[e - 1] in _EDGE:
            e -= 1
        if s < e:
            grown.append((s, e, label))
    merged: list[tuple[int, int, str]] = []
    for s, e, label in sorted(grown):
        if merged and s < merged[-1][1]:
            ps, pe, pl = merged[-1]
            merged[-1] = (ps, max(pe, e), max(pl, label, key=lambda x: _RANK.get(x, 2)))
        else:
            merged.append((s, e, label))
    held = [m.span() for m in _PLACEHOLDER.finditer(text)]
    return [PhiSpan(s, e, label, text[s:e]) for s, e, label in merged  # type: ignore[arg-type]
            if not any(s < he and hs < e for hs, he in held)]


def mask_spans(text: str, spans: Sequence[PhiSpan]) -> tuple[str, dict[str, str]]:
    """Replace spans with [LABEL_N]; the same value gets the same placeholder."""
    mapping: dict[str, str] = {}
    by_value: dict[tuple[str, str], str] = {}
    counters: dict[str, int] = {}
    out, last = [], 0
    for sp in spans:
        key = (sp.label, sp.value)
        if key not in by_value:
            counters[sp.label] = counters.get(sp.label, 0) + 1
            by_value[key] = f"[{sp.label}_{counters[sp.label]}]"
            mapping[by_value[key]] = sp.value
        out += [text[last:sp.start], by_value[key]]
        last = sp.end
    return "".join(out) + text[last:], mapping


def bio_to_spans(labels: Sequence[str], offsets: Sequence[tuple[int, int]], text: str) -> list[tuple[int, int, str]]:
    """BIO tags to character spans. An I- after a different or missing label starts a new span."""
    spans: list[list[Any]] = []
    open_ = False
    for tag, (s, e) in zip(labels, offsets):
        if s == e:
            continue
        if tag == "O":
            open_ = False
            continue
        prefix, label = tag.split("-", 1)
        if open_ and spans[-1][2] == label and "\n" not in text[spans[-1][1]:s] and (prefix == "I" or s == spans[-1][1]):
            spans[-1][1] = e
        else:
            spans.append([s, e, label])
        open_ = True
    return [(s, e, label) for s, e, label in spans]


class NerGuard:
    """Implements `ceng473.guard.base.Guard`. `patterns=True` adds the rule layer in `patterns.py`."""

    def __init__(self, model_dir: str | Path, patterns: bool = False, label_map: dict[str, str | None] | None = None,
                 device: str | None = None) -> None:
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.device = device or pick_device()
        self.model = AutoModelForTokenClassification.from_pretrained(str(model_dir)).to(self.device).eval()
        self.patterns = patterns
        self.label_map = label_map  # other models' labels -> ours; None drops the label
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}

    def _tag(self, name: str) -> str:
        if name == "O" or self.label_map is None:
            return name
        prefix, _, label = name.rpartition("-")
        mapped = self.label_map.get(label)
        return f"{prefix or 'I'}-{mapped}" if mapped else "O"

    def scan(self, text: str) -> list[PhiSpan]:
        if not text.strip():
            return []
        enc = self.tokenizer(text, truncation=True, max_length=MAX_TOKENS, stride=STRIDE, return_overflowing_tokens=True,
                             return_offsets_mapping=True, padding=True, return_tensors="pt")
        offsets = enc.pop("offset_mapping").tolist()
        enc.pop("overflow_to_sample_mapping")
        with self._torch.no_grad():
            pred = self.model(**{k: v.to(self.device) for k, v in enc.items()}).logits.argmax(-1).cpu().tolist()
        spans: list[tuple[int, int, str]] = []
        for i, (row, off) in enumerate(zip(pred, offsets)):
            # In the overlap of two windows each half is read from the window where it is less near the edge.
            real = [o for o in off if o[0] != o[1]]
            lo = real[STRIDE // 2][0] if i > 0 and len(real) > STRIDE // 2 else 0
            hi = real[-(STRIDE // 2)][0] if i < len(offsets) - 1 else len(text) + 1
            keep = [(self._tag(self.id2label[p]), tuple(o)) for p, o in zip(row, off) if lo <= o[0] < hi and o[0] != o[1]]
            spans += bio_to_spans([t for t, _ in keep], [o for _, o in keep], text)
        if self.patterns:
            from ceng473.guard.patterns import find_patterns

            spans += find_patterns(text)
        return tidy(text, spans)

    def mask(self, text: str) -> tuple[str, dict[str, str]]:
        return mask_spans(text, self.scan(text))
