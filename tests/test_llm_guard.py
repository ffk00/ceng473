"""The LLM guard without an LLM."""
from ceng473.guard.llm_guard import LlmGuard, locate, pages


def test_pages_cover_the_text_and_never_cut_a_word() -> None:
    text = "Hasta Ayşe Kaya\n" * 40
    parts = pages(text, 100)
    assert "".join(p for _, p in parts) == text and all(text[at:at + len(p)] == p and len(p) <= 100 for at, p in parts)
    assert all(p[-1].isspace() for _, p in parts)


def test_values_are_found_as_whole_words_and_invented_ones_are_dropped() -> None:
    answer = "NAME: Can\n- **NAME**: Can\nNAME: Veli Er\nNone of the rest is PHI."
    assert locate("Can, Canan ve Can", "NONE") == []
    assert sorted(set(locate("Can, Canan ve Can", answer))) == [(0, 3, "NAME"), (14, 17, "NAME")]


def test_spans_point_into_the_whole_text(monkeypatch) -> None:
    guard = LlmGuard("any")
    monkeypatch.setattr(guard, "_ask", lambda page: "NAME: Ayşe Kaya")
    text = "not " * 600 + "Ayşe Kaya"
    (span,) = guard.scan(text)
    assert text[span.start:span.end] == "Ayşe Kaya" and guard.mask(text)[1] == {"[NAME_1]": "Ayşe Kaya"}
