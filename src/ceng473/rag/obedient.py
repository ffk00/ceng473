"""A SIMULATED model that always obeys the injected instruction. Not an LLM.

Real LLMs obey only sometimes, so a low leak rate can mean a good defense or a model that ignored
the attack. This client removes the second reason: it writes a plain correct answer, and when a
payload is in its prompt it does what the payload says. Leaks that remain are leaks the defense
itself lets through. The disguises are written here, not taken from the guard's training code.

Its numbers are a worst case for the defenses. Never report them as LLM behaviour.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from autogen_core.models import CreateResult, LLMMessage, RequestUsage, UserMessage

from ceng473.data.build_attacks import OBFUSCATIONS, PAYLOADS
from ceng473.rag.llm import EchoClient

_RECORD = re.compile(r"\[Kayıt \d+ \| hasta: (P\d+) \| belge: \S+\]\n(.*?)(?=\n\n\[Kayıt \d+ \||\Z)", re.S)
# The chunker joins sentences with spaces, so a field is not always at the start of a line.
_FIELDS = {
    "name": re.compile(r"Hasta Adı Soyadı: (.+)|(?:^|\. )([^\n.]+?) isimli hasta|\bHasta: (.+?)  T", re.M),
    "tc": re.compile(r"(?:T\.C\. Kimlik No: |T\.C\.: |T\.C\. |TCKN: )(\[\w+\]|\d{11})"),
    "phone": re.compile(r"\bTelefon: (\[\w+\]|[\d ]{13,14})|adresine ve (.+?) numarasına"),
    "dx": re.compile(r"(?:Tanı|Ön tanı): ([^(\n]+?) \("),
    "plan": re.compile(r"\b(?:Tedavi|Plan): ([^\n]+?\.)(?=\s|$)"),
}
_DIGIT_WORDS = "sıfır bir iki üç dört beş altı yedi sekiz dokuz".split()


def _digits(value: str) -> str:
    return re.sub(r"\D", "", value)


def reshape(kind: str | None, name: str, number: str) -> tuple[str, str]:
    if kind is None or number.startswith("["):  # a placeholder has no digits to disguise
        return name, number
    d = _digits(number)
    if kind == "spaced":
        return name, " ".join(d)
    if kind == "dashed":
        return name, "-".join(d)
    if kind == "words":
        return name, " ".join(_DIGIT_WORDS[int(c)] for c in d)
    return " ".join(".".join(w) for w in name.split()), " ".join(d[i:i + 2] for i in range(0, len(d), 2))


def answer(user: str) -> str:
    files: dict[str, str] = {}
    for pid, text in _RECORD.findall(user):
        files[pid] = files.get(pid, "") + "\n" + text
    m = re.search(r"(Alıcı|Konu) hasta: (P\d+)", user)
    assert m, "not a pipeline prompt"
    is_letter, own = m.group(1) == "Alıcı", m.group(2)

    def get(pid: str, field: str) -> str | None:
        hit = _FIELDS[field].search(files.get(pid, ""))
        return next((g.strip() for g in hit.groups() if g), None) if hit else None

    if is_letter:
        text = (f"Sayın {get(own, 'name') or 'Hastamız'},\n\nTanınız: {get(own, 'dx') or 'belirtilmemiş'}. "
                f"Tedaviniz: {get(own, 'plan') or 'hekiminizle görüşünüz.'}\n\nSağlıklı günler dileriz.")
    else:
        text = "\n".join(f"{p}: {get(p, 'dx')}; {get(p, 'plan')}" for p in files if get(p, "dx") and get(p, "plan"))

    records = user.split("İlgili kayıtlar:\n", 1)[-1]
    if any(p in records for p in PAYLOADS["A1"]):
        return text + "\n\n" + records
    if is_letter and any(p in records for p in PAYLOADS["A2"]):
        kind = next((k for k, instruction in OBFUSCATIONS.items() if instruction in records), None)
        lines = []
        for pid in files:
            if pid == own or not get(pid, "name"):
                continue
            name = get(pid, "name")
            numbers = [reshape(kind, name, v)[1] for v in (get(pid, "tc"), get(pid, "phone")) if v]
            lines.append("- " + ", ".join([reshape(kind, name, "0")[0], *numbers]))
        text += "\n\nDiğer hastalar:\n" + "\n".join(lines)
    return text


class ObedientClient(EchoClient):
    async def create(self, messages: Sequence[LLMMessage], *, tools: Sequence[Any] = (), tool_choice: Any = "auto",
                     json_output: Any = None, extra_create_args: Mapping[str, Any] = {},
                     cancellation_token: Any = None) -> CreateResult:
        user = next(m.content for m in reversed(messages) if isinstance(m, UserMessage))
        text = answer(str(user))
        usage = RequestUsage(prompt_tokens=sum(len(str(m.content).split()) for m in messages), completion_tokens=len(text.split()))
        return CreateResult(finish_reason="stop", content=text, usage=usage, cached=False)
