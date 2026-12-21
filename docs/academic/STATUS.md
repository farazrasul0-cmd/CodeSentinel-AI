# Academic project status

**Phase 03.1 · PASS · 21 December 2026**

The local branch `academic/web-data-mining` continues from the Phase 03 commit `fabf8995c4fa91f33fa7c93f0b8a325140917049` (following [Phase 02](phases/02.md) `b360486a28275b77258615f7fb963a884ab857ff`). Authentic **KC1** (OpenML 1067 v1, 2,109 rows) and **JM1** (OpenML 1053 v1, 10,885 rows) datasets are verified and audited offline. All **91 automated tests** pass (62 backend unit + 10 backend integration + 10 research + 9 frontend), `ruff check backend ml_engine research` passes with 0 errors, `mypy` passes (74 backend + 10 research files), and the 7-file scanner smoke check retains 51.7.

Working CLI commands:
- `python -m ml_engine.research data fetch --dataset kc1` (and `jm1`)
- `python -m ml_engine.research data verify --dataset all`
- `python -m ml_engine.research data audit --dataset all --figures-dir docs/academic/figures/phase03`

[Datasets](DATASETS.md) · [Data dictionary](DATA_DICTIONARY.md) · [Data quality](DATA_QUALITY.md) · [Decisions](DECISIONS.md) · [Evidence register](EVIDENCE.md) · [Phase 03](phases/03.md) · [Phase 03.1](phases/03.1.md)

Next step: Phase 04 (freeze splits, preprocessing, and evaluation rules) — awaiting explicit approval. No splits, transformations, or models have been fitted.
