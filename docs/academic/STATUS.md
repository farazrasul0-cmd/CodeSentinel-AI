# Academic project status

**Phase 05 · PASS · 22 December 2026**

The local branch `academic/web-data-mining` continues from the accepted [Phase 04](phases/04.md) commit `9846edc607e14d15ee149bd089ab66d5c31b3808`. Completed the 280-fit comparative supervised learning experiment (`phase05-dev`, 145,516 development OOF predictions) across **KC1** and **JM1**, `group_cv` vs. `conventional_cv`, and 7 frozen classifiers (`M0`–`M6`). `M5_RandomForest` ranked #1 by mean fold AP on both KC1 (`0.4729`) and JM1 (`0.4166`). Reproducibility run `phase05-dev-repro` matched with `0.0` score/AP difference. All **103 automated tests** pass (72 backend + 22 research + 9 frontend).

Working CLI command:
- `python -m ml_engine.research compare --dataset all --run-id phase05-dev-v2 --figures-dir docs/academic/figures/phase05`

[Experiments](EXPERIMENTS.md) · [Model comparison](MODEL_COMPARISON.md) · [Preprocessing](PREPROCESSING.md) · [Protocol](PROTOCOL.md) · [Decisions](DECISIONS.md) · [Evidence register](EVIDENCE.md) · [Phase 05](phases/05.md)

Next step: Phase 06 (mine and validate association rules) — awaiting explicit supervisory approval. Final holdout remains **LOCKED** until Phase 11.
