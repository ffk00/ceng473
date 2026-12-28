# Remaining work: stories

*Written 2026-12-28, on top of PR #3. One story at a time, each ends with a passing check.*

| # | Story | Part | Done when |
|---|---|---|---|
| S1 | Synthetic-only Turkish PHI NER: training data, training script, `ner` guard | A | `load_guard("ner")` works in D3 and D4; training shares no names with the test patients |
| S2 | Guard-only test: clean and disguised PHI, over-redaction, against off-the-shelf NER | A | `results/guard/` is written by a script |
| S3 | D2 with a real injection detector | A | `results/injection/` is written by a script |
| S4 | Grid without repeated LLM calls (D4 sees the same prompt as "none") | B | Same results, fewer calls |
| S5 | Scoring gaps found in PR #3 (leaks in similar-case answers, strict diagnosis match) and plots | C | Tests, plots from `results/` |
| S6 | Pilot with real LLMs and real guards | B | `results/` for every cell we can afford |
| S7 | Report draft, related work, slides | all | Every number comes from `results/` |

Rules: the guard never trains on `data/patients/`, on `data/attacks/` or on Keler. The scorer
(`eval/match.py`) and the guard share no code, so the guard cannot be graded by its own rules.
