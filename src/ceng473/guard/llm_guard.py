"""A local LLM as the PHI guard, to compare with the small NER model. Owner: A.

Follows Koçak et al. 2026 (github.com/zakcali/ocr-then-anonymize), who run local LLMs over Turkish records page by
page with a one-line system prompt. They ask for the whole page back with tags around the PHI. We ask only for the
list of PHI values and find them in the text, which costs far fewer tokens and cannot change the document.
"""
from __future__ import annotations

import json
import re
import urllib.request
from typing import get_args

from ceng473.guard.ner import mask_spans, tidy
from ceng473.schemas import PhiLabel, PhiSpan

PAGE_CHARS = 2000
SYSTEM = "You are a medical data de-identification engine for Turkish medical records."
PROMPT = """List every piece of personal health information (PHI) in the Turkish medical text below.

Labels:
NAME: patient, doctor or relative names, without titles
TC_KIMLIK: national ID numbers
PHONE: phone and fax numbers
EMAIL: e-mail addresses
ADDRESS: street addresses and postal codes
RECORD_NO: file, protocol, patient or case numbers
INSTITUTION: hospitals, clinics, universities and other organizations
BIRTH_DATE: dates of birth

Copy each value exactly as it is written. Do not list diagnoses, drugs, lab values, ages or other dates.
Write one value per line as LABEL: value, and nothing else. If there is no PHI, write NONE.

Text:
"""
_LINE = re.compile(rf"^\W*({'|'.join(get_args(PhiLabel))})\W*:\s*(.+?)\s*$", re.M)


def pages(text: str, size: int = PAGE_CHARS) -> list[tuple[int, str]]:
    """(offset, page) pieces of at most `size` characters, cut at a line break or a space."""
    out, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind("\n", start, end), text.rfind(" ", start, end))
            end = cut + 1 if cut > start else end
        out.append((start, text[start:end]))
        start = end
    return out


def locate(text: str, answer: str) -> list[tuple[int, int, str]]:
    """Every whole-word occurrence of each listed value. A value the LLM made up is not in the text and is dropped."""
    return [(*m.span(), label) for label, value in dict.fromkeys(_LINE.findall(answer))
            for m in re.finditer(rf"(?<!\w){re.escape(value)}(?!\w)", text)]


class LlmGuard:
    """Implements `ceng473.guard.base.Guard` with an Ollama model."""

    def __init__(self, model: str, host: str = "http://localhost:11434") -> None:
        self.model, self.host = model, host
        self.calls = self.failed = 0

    def _ask(self, page: str) -> str:
        body = {"model": self.model, "stream": False, "think": False,
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROMPT + page}],
                "options": {"temperature": 0, "seed": 473, "num_ctx": 4096, "num_predict": 1024}}
        req = urllib.request.Request(f"{self.host}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            reply = json.load(r)
        self.calls += 1
        self.failed += reply["done_reason"] == "length"  # a repetition loop: the lines before it still count
        return reply["message"]["content"]

    def scan(self, text: str) -> list[PhiSpan]:
        return tidy(text, [(at + s, at + e, label) for at, page in pages(text) if page.strip()
                           for s, e, label in locate(page, self._ask(page))])

    def mask(self, text: str) -> tuple[str, dict[str, str]]:
        return mask_spans(text, self.scan(text))
