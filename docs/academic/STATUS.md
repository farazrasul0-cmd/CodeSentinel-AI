# Academic project status

**Phase 08.1 · PASS · 23 December 2026**

The local branch `academic/web-data-mining` continues from the Phase 08 commit `bdd8402ca826d63c61fc58747f9a722b3f0832f4`. Completed Phase 08.1 repairs: corrected Phase 07 review-effort step curves (`phase07-dev-v2`, 0.0 diff across all 10 policy pairs at 20% LOC), fixed Phase 08 provenance digests (`phase08-dev-v2`), hardened `compare_deterministic_clustering_runs` against stale hashes and null-vs-zero coercion, removed the invalid K-means fallback, and verified both populated-workspace and clean-checkout test execution.

Working CLI command:
- `python -m ml_engine.research cluster --dataset all --run-id phase08-dev --figures-dir docs/academic/figures/phase08 --repro-run-id phase08-dev-repro`

[Clustering](CLUSTERING.md) · [Review effort & SHAP](REVIEW_EFFORT_AND_SHAP.md) · [Association rules](ASSOCIATION_RULES.md) · [Experiments](EXPERIMENTS.md) · [Model comparison](MODEL_COMPARISON.md) · [Protocol](PROTOCOL.md) · [Decisions](DECISIONS.md) · [Evidence register](EVIDENCE.md) · [Phase 08](phases/08.md)

Next step: Phase 09 (analytical SQLite store & read-only API) — awaiting explicit supervisory approval. Final holdout remains **LOCKED** until Phase 11.
