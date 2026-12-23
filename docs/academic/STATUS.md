# Academic project status

**Phase 10.1 · PASS · 24 December 2026**

The local branch `academic/web-data-mining` continues from Phase 10 commit `a695e0e18086d1a12b0fcf10cddbdc93b715a5b6`. Fixed complete association-rule fold pagination (`467` KC1 + `510` JM1 = `977` rows across all `113` patterns verified by `CodeSentinel-Phase10.1-Rule-Check.py` with `0` missing/extra/mismatched counts), dynamic effort conclusions and exact 10-fold random expectations (`51.419` KC1, `336.167` JM1) with fractional LOC (`6,679.1 / 34,456.1`), shared runtime identity/bounds validation, secondary Retry recovery, keyboard fold selection, and `390×844` narrow-screen navigation.

Working CLI commands:
- `python -m ml_engine.research cluster --dataset all --run-id phase08-dev-v2 --supersedes-run-id phase08-dev --repro-run-id phase08-dev-v2-repro`
- `python -m ml_engine.research warehouse ingest --collection-id dev-v1`
- `python -m ml_engine.research warehouse verify --collection-id dev-v1`

[Dashboard Guide](DASHBOARD.md) · [Warehouse & API](WAREHOUSE_AND_API.md) · [Clustering](CLUSTERING.md) · [Review effort & SHAP](REVIEW_EFFORT_AND_SHAP.md) · [Association rules](ASSOCIATION_RULES.md) · [Experiments](EXPERIMENTS.md) · [Model comparison](MODEL_COMPARISON.md) · [Protocol](PROTOCOL.md) · [Decisions](DECISIONS.md) · [Evidence register](EVIDENCE.md) · [Phase 10.1](phases/10.1.md)

Next step: Phase 11 — awaiting explicit supervisory approval. Final holdout remains **LOCKED** until Phase 11.
