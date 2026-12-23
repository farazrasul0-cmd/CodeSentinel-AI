# Academic project status

**Phase 08 · PASS · 23 December 2026**

The local branch `academic/web-data-mining` continues from the accepted [Phase 07](phases/07.md) commit `a9bf9a44f66b392a8c8d5b881e6af701bc51657f`. Completed Phase 06 & 07 preflight verification and Phase 08 exploratory clustering (K-means `k=2..8` across 5 seeds and DBSCAN `min_samples in [5, 10, 20]` at 80th/90th/95th `k`-distance percentiles) on development-only data (`phase08-dev`) for **KC1** (`1,687` rows) and **JM1** (`8,707` rows).

Working CLI command:
- `python -m ml_engine.research cluster --dataset all --run-id phase08-dev --figures-dir docs/academic/figures/phase08 --repro-run-id phase08-dev-repro`

[Clustering](../CLUSTERING.md) · [Review effort & SHAP](REVIEW_EFFORT_AND_SHAP.md) · [Association rules](ASSOCIATION_RULES.md) · [Experiments](EXPERIMENTS.md) · [Model comparison](MODEL_COMPARISON.md) · [Protocol](PROTOCOL.md) · [Decisions](DECISIONS.md) · [Evidence register](EVIDENCE.md) · [Phase 08](phases/08.md)

Next step: Phase 09 (analytical SQLite store & read-only API) — awaiting explicit supervisory approval. Final holdout remains **LOCKED** until Phase 11.
