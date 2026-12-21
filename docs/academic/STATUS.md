# Academic project status

**Phase 04 · PASS · 21 December 2026**

The local branch `academic/web-data-mining` continues from the accepted [Phase 03.1](phases/03.1.md) commit `7572244fde3e7d9efabf0a4c689ab16b1b4bf68a`. Leakage-safe group-aware primary partitions (~80% development / ~20% `final_holdout_LOCKED`) and 10-fold group-aware development CV splits have been frozen for **KC1** and **JM1** with `seed=42`, zero group overlap, and conventional `StratifiedKFold` leakage audited for RQ5. All **97 automated tests** pass (62 backend unit + 10 backend integration + 16 research + 9 frontend).

Working CLI command:
- `python -m ml_engine.research prepare --dataset all --seed 42`

[Protocol](PROTOCOL.md) · [Datasets](DATASETS.md) · [Data dictionary](DATA_DICTIONARY.md) · [Data quality](DATA_QUALITY.md) · [Decisions](DECISIONS.md) · [Evidence register](EVIDENCE.md) · [Phase 04](phases/04.md)

Next step: Phase 05 (compare six classifiers fairly on development folds) — awaiting independent review and explicit approval. Final holdout remains **LOCKED** until Phase 11.
