# Academic project status

**Phase 03 · PASS · 21 December 2026**

The local branch `academic/web-data-mining` continues from the accepted [Phase 02](phases/02.md) commit `b360486a28275b77258615f7fb963a884ab857ff`. Authentic **KC1** (OpenML 1067 v1, 2,109 rows) and **JM1** (OpenML 1053 v1, 10,885 rows) datasets have been acquired, checksum-verified, and audited offline. All 79 backend/research tests and 9 frontend tests pass, and the 7-file scanner smoke check retains 51.7.

Working CLI commands:
- `python -m ml_engine.research data fetch --dataset kc1` (and `jm1`)
- `python -m ml_engine.research data verify --dataset all`
- `python -m ml_engine.research data audit --dataset all --figures-dir docs/academic/figures/phase03`

[Datasets](DATASETS.md) · [Data dictionary](DATA_DICTIONARY.md) · [Data quality](DATA_QUALITY.md) · [Decisions](DECISIONS.md) · [Evidence register](EVIDENCE.md) · [Execution record](phases/03.md)

Next step: Phase 04 (freeze splits, preprocessing, and evaluation rules) — awaiting explicit approval. No splits, transformations, or models have been fitted.
