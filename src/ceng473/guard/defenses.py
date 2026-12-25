"""D3 (mask + restore for recipient) and D4 (scan + block) built on the Guard API.

Owner: A. This is a working first draft so B's pipeline runs end to end;
A should review it and own any changes.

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
"""

from __future__ import annotations

import json
import re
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


def offending_spans(guard: Guard, text: str, allowed_values: set[str]) -> list[PhiSpan]:
    """D4: PHI spans in `text` that are not the recipient's own (allowed) values."""
    allowed = {normalize_value(v) for v in allowed_values}
    return [sp for sp in guard.scan(text) if normalize_value(sp.value) not in allowed]
