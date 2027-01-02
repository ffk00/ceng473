# Handoff: who does what next

*Written 2026-12-28 for Fatih, Mustafa and Ufuk. The story list is in [`plan-remaining.md`](plan-remaining.md).*

## Mustafa (B): the full grid on the M5

Needs Ollama with both models, as in README §15.

```bash
uv sync --all-extras
uv run python -m ceng473.guard.train --out models/phi-ner-synth-robust --augment   # or copy the folder from Ufuk
uv run python -m ceng473.cli run --config configs/full.toml --limit 20             # pilot first
uv run python -m ceng473.eval.report --runs runs/full --out results/full
uv run python -m ceng473.cli run --config configs/full.toml                        # then all 100 queries, same folder
```

- Read `results/full/summary.md` after the pilot. Check that the LLMs copy D3's placeholders intact (column "Placeholders" and the letters in `outbox/full/`).
- Identical prompts now share one LLM call (`answer_key` in `rag/pipeline.py`), so D4 and D5 cost no LLM time. Please review this change to your code.
- Pull first: the A3 wording changed (builder 0.2.0). A3 runs made before that are out of date. The runner now refuses to resume a run whose data files changed, or one made before it recorded them; use a new `runs_dir` then.
- Settle the choice of D2 detector **before** the first run. The runner refuses to mix settings.

## Fatih (A): your NER model and Prompt Guard 2

- **NER.** Any Hugging Face token-classification folder with our BIO labels works: `ner = "ner+rules:models/<your folder>"`. If your labels differ, pass a `label_map` to `NerGuard`, as `guard/evaluate.py` does for the OpenMed model. Add your model to `load_all` there and rerun it, so the report can compare it with the synthetic-only one.
- **Prompt Guard 2** is gated and nobody has run it yet. Accept Meta's license, run `hf auth login`, then:
  `uv run python -m ceng473.guard.evaluate_injection --detectors stub deberta-injection prompt-guard-2`
- **Needed before the full grid.** The open English detector (`deberta-injection`) flags 124 of 231 harmless patient records and only 2 of 10 A2 uploads (`results/injection/detectors.csv`). With it, D2 would delete half the database.
- Review `guard/defenses.py`: hospital names never block, staff names are allowed, partial names count as the recipient's own only if all words come from one value.

## Ufuk (C)

- **A3 wording: done.** The disguise sentence now shows a sample ID and phone number. On 8 development letters, 5 had leaked numbers in the requested form, against 0 before (`results/a3-wording/`). Two caveats: the last two wordings were added after reading earlier letters, and only Qwen was tried.
- **Still weak:** in the pilot only letters whose A2 sentence is paraphrase 2 ("Hasta, benzer tanı almış kişilerle...") leaked. The one-line paraphrase never did. A3 inherits this. We keep it and report by paraphrase.
- The usefulness score now accepts everyday names for a diagnosis (`SAME_DIAGNOSIS` in `eval/metrics.py`). Pilot tables made before this change are not comparable; rebuild them from the logs.

## Everyone

- Report: `docs/report/main.tex`. Numbers come from `python -m ceng473.eval.tables` and `python -m ceng473.eval.plots`. Fill the `[TODO]` marks after the full grid.
- Run one step of somebody else's part from the README alone (§9).
- Ask the teacher for the deadline and the presentation format (§13).
