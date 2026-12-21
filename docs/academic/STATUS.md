# Academic project status

**Phase 06 · PASS · 22 December 2026**

The local branch `academic/web-data-mining` continues from the verified [Phase 05](phases/05.md) commit `ddbb1931d347a45f983d20c9857951973e00166d`. Completed Phase 06 association rule mining and validation (`phase06-dev`) across all 20 `group_cv` dataset-fold pairs for **KC1** and **JM1** with 100% Apriori / FP-Growth / exhaustive parity, deterministic reproducibility (`phase06-dev-repro`), and all **107 automated tests** passing (72 backend + 26 research + 9 frontend).

Working CLI command:
- `python -m ml_engine.research rules --dataset all --run-id phase06-dev --figures-dir docs/academic/figures/phase06`

[Association rules](ASSOCIATION_RULES.md) · [Experiments](EXPERIMENTS.md) · [Model comparison](MODEL_COMPARISON.md) · [Protocol](PROTOCOL.md) · [Decisions](DECISIONS.md) · [Evidence register](EVIDENCE.md) · [Phase 06](phases/06.md)

Next step: Phase 07 (evaluate 20% LOC review effort and TreeSHAP explanations) — awaiting explicit supervisory approval. Final holdout remains **LOCKED** until Phase 11.
