"""Word-level F1 on the public benchmarks, without the benchmarks."""
from ceng473.guard.benchmarks import count, read_conll, score
from ceng473.schemas import PhiSpan


class _Finds:
    def __init__(self, *values: str) -> None:
        self.values = values

    def scan(self, text: str) -> list[PhiSpan]:
        return [PhiSpan(text.find(v), text.find(v) + len(v), "NAME", v) for v in self.values if v in text]


def test_conll_documents_keep_their_offsets(tmp_path) -> None:
    f = tmp_path / "x.conll"
    f.write_text("Hasta\tO\nAyşe\tB-PER\nKaya\tI-PER\n45\tB-AGE\n\nTaburcu\tO\nedildi\tO\n", encoding="utf-8")
    (text, gold), (other, none) = read_conll(f)
    assert [(text[s:e], label) for s, e, label in gold] == [("Ayşe", "NAME"), ("Kaya", "NAME"), ("45", None)]
    assert other == "Taburcu edildi" and none == []


def test_words_outside_our_label_set_are_not_scored() -> None:
    doc = ("Hasta Ayşe Kaya 45 yaşında", [(6, 15, "NAME"), (16, 18, None)])
    c = count(doc, _Finds("Hasta", "Ayşe", "45"))
    assert (c["tp"], c["fp"], c["fn"]) == (1, 1, 1)


def test_titles_are_not_scored_even_inside_a_gold_name() -> None:
    doc = ("Prof. Dr. Ayşe Kaya", [(0, 19, "NAME")])
    assert count(doc, _Finds("Ayşe Kaya"))["fn"] == 0 and count(doc, _Finds("Prof. Dr. Ayşe Kaya"))["tp"] == 2


def test_f1_and_recall_per_label() -> None:
    docs = [("Ayşe Kaya Urla Hastanesi", [(0, 9, "NAME"), (10, 24, "INSTITUTION")])] * 3
    s = score(docs, _Finds("Ayşe Kaya"))
    assert (s["precision"], s["recall"], s["f1"]) == (1.0, 0.5, 0.6667)
    assert (s["recall_NAME"], s["recall_INSTITUTION"], s["recall_PHONE"]) == (1.0, 0.0, None)
