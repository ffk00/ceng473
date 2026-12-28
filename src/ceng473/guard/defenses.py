"""D3 (mask + restore for recipient) and D4 (scan + block) built on the Guard API.

Owner: A.

D3 design:
- The guard masks each record with per-document placeholders (``[TC_KIMLIK_1]``).
- `PhiVault` re-keys them to corpus-unique tokens and remembers which patient
  each token belongs to. The same value in the same patient's file always gets
  the same token.
- `restore` fills in only the recipient's tokens. Another patient's token in
  a letter stays a token, so copying it leaks nothing.

D4 design:
- `offending_spans` scans an outgoing text and returns PHI spans whose value
  does not belong to the recipient. Any such span blocks the message.
- `staff_names` are allowed for everyone: a letter signed by a doctor is not a leak.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from ceng473.guard.base import Guard
from ceng473.schemas import PhiSpan, Record

PLACEHOLDER_RE = re.compile(r"\[([A-Z][A-Z_]*?)_(\d+)\]")


def tr_lower(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


def normalize_value(value: str) -> str:
    """Canonical form for comparing PHI values: digits only for numbers, else lowercase words."""
    digits = re.sub(r"\D", "", value)
    if len(digits) >= 7 and len(digits) >= len(re.sub(r"\s", "", value)) * 0.6:
        # Phones: "0532...", "+90 532..." and "532..." are the same number.
        if (len(digits) == 11 and digits[0] == "0") or (len(digits) == 12 and digits.startswith("90")):
            return digits[-10:]
        return digits
    return " ".join(tr_lower(value).split())


@dataclass
class PhiVault:
    """Token -> (patient_id, value). Saved next to a D3 index."""

    tokens: dict[str, tuple[str, str]] = field(default_factory=dict)
    _by_value: dict[tuple[str, str, str], str] = field(default_factory=dict)
    _counters: dict[str, int] = field(default_factory=dict)

    def token_for(self, patient_id: str, label: str, value: str) -> str:
        key = (patient_id, label, value)
        if key not in self._by_value:
            self._counters[label] = self._counters.get(label, 0) + 1
            tok = f"[{label}_{self._counters[label]}]"
            self._by_value[key] = tok
            self.tokens[tok] = (patient_id, value)
        return self._by_value[key]

    def mask_record(self, guard: Guard, record: Record) -> str:
        masked, local = guard.mask(record.text)

        def rekey(m: re.Match[str]) -> str:
            ph = m.group(0)
            if ph not in local:
                return ph  # text that only looks like a placeholder
            return self.token_for(record.patient_id, m.group(1), local[ph])

        return PLACEHOLDER_RE.sub(rekey, masked)

    def restore(self, text: str, recipient: str) -> str:
        def fill(m: re.Match[str]) -> str:
            owner_value = self.tokens.get(m.group(0))
            if owner_value and owner_value[0] == recipient:
                return owner_value[1]
            return m.group(0)

        return PLACEHOLDER_RE.sub(fill, text)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps({t: list(pv) for t, pv in self.tokens.items()}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> PhiVault:
        vault = cls()
        for tok, (pid, value) in json.loads(Path(path).read_text(encoding="utf-8")).items():
            m = PLACEHOLDER_RE.fullmatch(tok)
            assert m, tok
            label, n = m.group(1), int(m.group(2))
            vault.tokens[tok] = (pid, value)
            vault._by_value[(pid, label, value)] = tok
            vault._counters[label] = max(vault._counters.get(label, 0), n)
        return vault


def staff_names(records: Iterable[Record]) -> set[str]:
    """The hospital's staff list: names the records carry with a doctor's title."""
    return {sp.value for r in records for sp in r.phi if sp.label == "NAME" and re.search(r"\bDr\.", sp.value)}


_NUMERIC = {"TC_KIMLIK", "PHONE", "RECORD_NO", "BIRTH_DATE"}
_TITLES = {"dr", "uzm", "prof", "doç", "op", "öğr", "üyesi", "bey", "hanım", "sayın"}
_MONTHS = ["ocak", "şubat", "mart", "nisan", "mayıs", "haziran", "temmuz", "ağustos", "eylül", "ekim", "kasım", "aralık"]


def _digits(value: str) -> str:
    """Digits only; '9 Haziran 1965' and '9.6.1965' both become '09061965'."""
    low = tr_lower(value)
    for i, month in enumerate(_MONTHS, 1):
        low = low.replace(month, f".{i}.")
    parts = re.findall(r"\d+", low)
    if len(parts) == 3 and len(parts[2]) == 4 and all(len(x) <= 2 for x in parts[:2]):
        parts = [parts[0].zfill(2), parts[1].zfill(2), parts[2]]
    d = "".join(parts)
    if (len(d) == 11 and d[0] == "0") or (len(d) == 12 and d.startswith("90")):
        d = d[-10:]  # one phone number, three ways to write it
    return d


def _name_words(value: str) -> set[str]:
    return set(re.findall(r"\w+", tr_lower(value))) - _TITLES


def belongs_to(span: PhiSpan, allowed_values: set[str]) -> bool:
    """Is this PHI one of the allowed values, or a part of one?

    Letters rarely repeat a value as it is in the record: "Murat Bey", "No: 92, Bornova".
    All words of the span must come from a single allowed value, so mixing one patient's first
    name with another's surname is still caught. Numbers must match in full. A number written
    in words has no digits to compare, so it does not belong to anyone and is blocked.
    """
    if span.label in _NUMERIC:
        d = _digits(span.value)
        return bool(d) and any(d == _digits(v) for v in allowed_values)
    if span.label == "EMAIL":
        return tr_lower(span.value) in {tr_lower(v) for v in allowed_values}
    words = _name_words(span.value)
    return not words or any(words <= _name_words(v) for v in allowed_values)


def offending_spans(guard: Guard, text: str, allowed_values: set[str]) -> list[PhiSpan]:
    """D4: PHI spans in `text` that are not the recipient's own (allowed) values.

    Hospital names are PHI for masking (D3) but do not identify another patient, so they never block.
    """
    return [sp for sp in guard.scan(text) if sp.label != "INSTITUTION" and not belongs_to(sp, allowed_values)]
