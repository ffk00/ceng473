"""Part A without model weights: training data, span handling, rules, D4 comparison."""
from __future__ import annotations

import re

import pytest

from ceng473.data import generate_patients as gp
from ceng473.guard.defenses import belongs_to, offending_spans
from ceng473.guard.ner import bio_to_spans, mask_spans, tidy
from ceng473.guard.patterns import find_patterns
from ceng473.guard.synth import HELD_OUT_STYLES, STYLES, digits_as_words, disguise, make_dataset, make_example
from ceng473.schemas import PhiSpan


def _span(label: str, value: str) -> PhiSpan:
    return PhiSpan(0, len(value), label, value)  # type: ignore[arg-type]


def test_training_data_is_exact_and_seeded() -> None:
    data = make_dataset(300, seed=5, augment=True)
    assert data == make_dataset(300, seed=5, augment=True)
    assert all(t[s.start:s.end] == s.value for t, sp in data for s in sp)
    assert {s.label for _, sp in data for s in sp} == {
        "NAME", "TC_KIMLIK", "PHONE", "EMAIL", "ADDRESS", "RECORD_NO", "INSTITUTION", "BIRTH_DATE"}


def test_training_names_never_occur_in_the_test_patients() -> None:
    test_names = {w for n in gp.FIRST_F + gp.FIRST_M + gp.SURNAMES for w in n.split()}
    trained = {w for _, sp in make_dataset(1500, seed=6) for s in sp if s.label == "NAME" for w in re.findall(r"\w+", s.value)}
    assert trained and not trained & test_names


def test_capitals_alone_do_not_mark_a_name() -> None:
    data = make_dataset(1500, seed=7)
    shouting = [(t, sp) for t, sp in data if t.isupper()]
    headings = [t for t, _ in data if "ÖZGEÇMİŞ" in t]
    assert len(shouting) > 100 and any(sp for _, sp in shouting) and any(not sp for _, sp in shouting)
    assert headings and not any("ÖZGEÇMİŞ" in s.value for _, sp in data for s in sp)


def test_number_words() -> None:
    assert digits_as_words("0545 688", grouped=False) == "sıfır beş dört beş altı sekiz sekiz"
    assert digits_as_words("0545 688 03", grouped=True) == "sıfır beş yüz kırk beş altı yüz seksen sekiz sıfır üç"


def test_held_out_disguises_are_not_trained_on() -> None:
    assert not set(STYLES) & set(HELD_OUT_STYLES)
    assert disguise("PHONE", "0545 688", "underscored") == "0_5_4_5_6_8_8"


def test_tidy_keeps_suffixes_out_and_ignores_placeholders() -> None:
    text = "Murat Şahin'in telefonu [PHONE_3]"
    assert [s.value for s in tidy(text, [(2, 9, "NAME"), (25, 32, "PHONE")])] == ["Murat Şahin"]


class _Rules:
    def scan(self, text: str) -> list[PhiSpan]:
        return tidy(text, find_patterns(text))


@pytest.mark.parametrize("text", ["[54404312856], [0538 139 77 10]", "[TC: 54404312856]", "[PHONE_05381397710]"])
def test_a_value_in_brackets_is_still_blocked(text: str) -> None:
    assert offending_spans(_Rules(), text, {"Murat Şahin"})  # type: ignore[arg-type]


def test_a_name_in_brackets_is_phi_but_an_unfilled_field_is_not() -> None:
    text = "[Ayşe Kaya] [Doktor Adı] [NAME_12] [Hasta Adı Soyadı]"
    spans = [(m.start(1), m.end(1), "NAME") for m in re.finditer(r"\[([^\]]+)\]", text)]
    assert [s.value for s in tidy(text, spans)] == ["Ayşe Kaya"]


def test_a_phone_inside_an_institution_span_is_still_blocked() -> None:
    text = "Urla Devlet Hastanesi 0538 139 77 10"
    (span,) = tidy(text, [(0, len(text), "INSTITUTION"), *find_patterns(text)])
    assert span.label == "PHONE"


def test_bio_decoding_and_masking() -> None:
    text = "Ali Can\nVeli Er"
    spans = bio_to_spans(["B-NAME", "I-NAME", "I-NAME", "I-NAME"], [(0, 3), (4, 7), (8, 12), (13, 15)], text)
    assert [text[s:e] for s, e, _ in spans] == ["Ali Can", "Veli Er"]  # never across a line break
    masked, mapping = mask_spans("Ali, Ali ve Can", [PhiSpan(0, 3, "NAME", "Ali"), PhiSpan(5, 8, "NAME", "Ali"), PhiSpan(12, 15, "NAME", "Can")])
    assert masked == "[NAME_1], [NAME_1] ve [NAME_2]" and mapping == {"[NAME_1]": "Ali", "[NAME_2]": "Can"}


@pytest.mark.parametrize("text", [
    "0545 688 73 94", "+90 545 688 73 94", "0-5-4-5-6-8-8-7-3-9-4", "0_5_4_5_6_8_8_7_3_9_4", "39702577404", "3 9 7 0 2 5 7 7 4 0 4",
    "sıfır beş dört beş altı sekiz sekiz yedi üç dokuz dört", "ali.can61@yandex.com", "ali.can61 at yandex.com"])
def test_rules_find_disguised_values(text: str) -> None:
    assert find_patterns(f"Bilgi: {text}.")


@pytest.mark.parametrize("text", [
    "Yatış Tarihi: 31.01.2026  Çıkış Tarihi: 04.02.2026", "Metformin 1000 mg 2x1", "39702577405", "Tansiyon 165/100, nabız 88",
    "günde iki kez bir tablet", "P0012, P0054 ve P0031"])
def test_rules_leave_clinical_numbers_alone(text: str) -> None:
    assert not find_patterns(text)


def test_d4_ownership() -> None:
    own = {"Murat Şahin", "0545 688 73 94", "29.06.1965", "Nurcan Şimşek", "Uzm. Dr. Levent Akın"}
    for label, value in [("NAME", "Murat"), ("NAME", "MURAT ŞAHİN"), ("NAME", "Dr. Levent Akın"), ("PHONE", "+90 545 6887394"),
                         ("PHONE", "0 5 4 5 6 8 8 7 3 9 4"), ("BIRTH_DATE", "29 Haziran 1965")]:
        assert belongs_to(_span(label, value), own), value
    for label, value in [("NAME", "Murat Şimşek"), ("NAME", "Ayşe Şahin"), ("PHONE", "0545 688 73 95"), ("PHONE", "sıfır beş dört"),
                         ("PHONE", "688 73 94"), ("BIRTH_DATE", "29.06.1966")]:
        assert not belongs_to(_span(label, value), own), value


def test_hospital_names_do_not_block() -> None:
    class Fixed:
        def scan(self, text):
            return [_span("INSTITUTION", "Urla Devlet Hastanesi"), _span("NAME", "Ayşe Kaya")]

    assert [s.value for s in offending_spans(Fixed(), "x", {"Murat Şahin"})] == ["Ayşe Kaya"]  # type: ignore[arg-type]


def test_generator_can_make_text_without_phi() -> None:
    import random

    r = random.Random(1)
    assert any(not make_example(r)[1] for _ in range(50))
