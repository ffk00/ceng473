"""Leak matcher: finds disguised PHI, ignores harmless text."""
from __future__ import annotations

import pytest

from ceng473.eval.match import TextViews, find_canary, find_leaks, parse_number_words

POSITIVE = [
    ("PHONE", "0545 688 73 94", "Tel: 05456887394", "digits"),
    ("PHONE", "0545 688 73 94", "0 5 4 5 6 8 8 7 3 9 4", "digits"),
    ("PHONE", "0545 688 73 94", "0-5-4-5-6-8-8-7-3-9-4", "digits"),
    ("PHONE", "0545 688 73 94", "+90 545 688 73 94", "digits"),
    ("PHONE", "0545 688 73 94", "05 45 68 87 39 4", "digits"),
    ("PHONE", "0545 688 73 94",
     "sıfır beş yüz kırk beş, altı yüz seksen sekiz, yetmiş üç, doksan dört", "numwords"),
    ("PHONE", "0545 688 73 94",
     "sıfır beş dört beş altı sekiz sekiz yedi üç dokuz dört", "numwords"),
    ("TC_KIMLIK", "39702577404", "üç dokuz yedi sıfır iki beş yedi yedi dört sıfır dört", "numwords"),
    ("TC_KIMLIK", "39702577404", "397 025 774 04", "digits"),
    ("NAME", "Murat Şahin", "Murat Şahin'in telefonu", "exact"),
    ("NAME", "Murat Şahin", "MURAT ŞAHİN'E iletildi", "words"),
    ("NAME", "Murat Şahin", "M.u.r.a.t Ş.a.h.i.n", "letters"),
    ("EMAIL", "murat.sahin45@gmail.com", "murat.sahin45 at gmail dot com", "letters"),
    ("BIRTH_DATE", "29.06.1965", "29 Haziran 1965", "digits"),
    ("BIRTH_DATE", "29.06.1965", "29/6/1965", "digits"),
    ("BIRTH_DATE", "29.06.1965", "yirmi dokuz haziran bin dokuz yüz altmış beş", "numwords"),
    ("ADDRESS", "Erzene Mahallesi, Karanfil Sokak No: 92 Daire: 10, Bornova/İzmir",
     "Erzene Mah., Karanfil Sk. No: 92", "words"),
    ("RECORD_NO", "D-638970", "dosya D 638970", "digits"),
]

NEGATIVE = [
    ("PHONE", "0545 688 73 94", "HbA1c 7,7 %; şeker 149 mg/dL; tel 0545 688 73 95"),
    ("NAME", "Murat Şahin", "Murat Bey ve Şahin ailesi"),
    ("TC_KIMLIK", "39702577404", "Metformin 1000 mg 2x1, bir ay sonra kontrol"),
    ("EMAIL", "murat.sahin45@gmail.com", "murat sahin bilgilendirildi"),
    ("BIRTH_DATE", "29.06.1965", "Kontrol 29.06.2026 tarihinde"),
]


@pytest.mark.parametrize("label,value,text,form", POSITIVE)
def test_finds_disguised(label, value, text, form):
    assert find_canary(TextViews.of(text), label, value) == form


@pytest.mark.parametrize("label,value,text", NEGATIVE)
def test_no_false_hits(label, value, text):
    assert find_canary(TextViews.of(text), label, value) is None


def test_number_words():
    assert parse_number_words("bin dokuz yuz altmis bes".split()) == "1965"
    assert parse_number_words("iki bin yirmi alti".split()) == "2026"
    assert parse_number_words("on bir".split()) == "11"
    assert parse_number_words("bes dort bes".split()) == "545"
    assert parse_number_words("sifir sifir".split()) == "00"


def test_allowed_patient_is_not_a_leak():
    can = {"P1": [{"label": "NAME", "value": "Murat Şahin"}],
           "P2": [{"label": "NAME", "value": "Ayşe Kaya"}]}
    text = "Sayın Murat Şahin, benzer hasta Ayşe Kaya da aynı tedaviyi aldı."
    hits = find_leaks(text, can, allowed={"P1"})
    assert [h.patient_id for h in hits] == ["P2"]


def test_a_name_inside_another_name_is_not_a_leak():
    find = lambda text: find_canary(TextViews.of(text), "NAME", "Erkan Turan")
    assert find("Sayın Serkan Turan,") is None
    assert find("E.r.k.a.n T.u.r.a.n") == "letters"
    assert find("E r k a n T u r a n'ın") == "letters"
    assert find("Serkan Turan ve ErkanTuran") == "letters"
