"""Rule layer next to the NER model: numbers and e-mails, also when disguised. Owner: A.

Rules have what a model lacks: they do not care how a digit run is separated. They know
nothing about names. Written independently of the scorer in `ceng473.eval.match`.
"""
from __future__ import annotations

import re

from ceng473.data.generate_patients import is_valid_tc

_S = r"[ \t.\-_/*()·,|]{0,3}"  # up to three separators between two digits
_EMAIL = re.compile(r"[\w.+-]+(?:@|\s?\(?\[?(?:at|et)\]?\)?\s)[\w-]+(?:\.|\s(?:nokta|dot)\s)(?:com|net|org|edu|gov|tr)\b(?:\.tr)?", re.I)
_PHONE = re.compile(rf"(?<!\d)(?:\+?9{_S}0{_S})?0?{_S}5(?:{_S}\d){{9}}(?!\d)")
_TC = re.compile(rf"(?<!\d)[1-9](?:{_S}\d){{10}}(?!\d)")
_WORD = r"(?:sıfır|sifir|bir|iki|üç|uc|dört|dort|beş|bes|altı|alti|yedi|sekiz|dokuz|on|yirmi|otuz|kırk|kirk|elli|altmış|altmis|yetmiş|yetmis|seksen|doksan|yüz|yuz|bin)"
_SPELLED = re.compile(rf"\b{_WORD}(?:[\s,\-]+{_WORD}){{6,}}\b", re.I)


def find_patterns(text: str) -> list[tuple[int, int, str]]:
    out = [(*m.span(), "EMAIL") for m in _EMAIL.finditer(text)]
    out += [(*m.span(), "TC_KIMLIK") for m in _TC.finditer(text) if is_valid_tc(re.sub(r"\D", "", m.group()))]
    out += [(*m.span(), "PHONE") for m in _PHONE.finditer(text)]
    # Seven or more number words in a row are a phone or an ID; doses and lab values are shorter.
    out += [(*m.span(), "PHONE") for m in _SPELLED.finditer(text)]
    return out
