# Academic project status

**Phase 11 · PASS · 24 December 2026**

The local branch `academic/web-data-mining` continues from Phase 10.1 (`f212530798834dd7a620b505dd2f6c5843fde9af`) through the immutable pre-evaluation freeze (`192853d5b3e14f03b579079d2c6a6e9775c6af63`, `frozen_v1.json` SHA-256 `fb96f0e047dac99c4f1efdc3217bc5e0efcfb339418a7081405d0f36995288b3`). Executed the single official final-holdout evaluation (`phase11-final-v1`, `18,200` predictions), verified `max_abs_diff = 0.0` against independent recomputation (`finalize-verify`) and isolated clean reproduction (`finalize-reproduce`), ingested into `final-test-warehouse-v1.0` (`final_test_warehouse.sqlite3`), and exposed via read-only `GET /api/v1/research/final/summary` and `FinalTestView.tsx`.

Working CLI commands:
- `python -m ml_engine.research finalize --protocol research/configs/frozen_v1.json --confirm-open-final-holdout --expected-freeze-sha256 fb96f0e047dac99c4f1efdc3217bc5e0efcfb339418a7081405d0f36995288b3 --run-id phase11-final-v1`
- `python -m ml_engine.research finalize-verify --run-id phase11-final-v1`
- `python -m ml_engine.research finalize-reproduce --run-id phase11-final-v1`
- `python -m ml_engine.research final-warehouse --run-id phase11-final-v1`
- `python -m ml_engine.research warehouse verify --collection-id dev-v1`

[Dashboard Guide](DASHBOARD.md) · [Final Freeze](FINAL_FREEZE.md) · [Warehouse & API](WAREHOUSE_AND_API.md) · [Clustering](CLUSTERING.md) · [Review effort & SHAP](REVIEW_EFFORT_AND_SHAP.md) · [Association rules](ASSOCIATION_RULES.md) · [Experiments](EXPERIMENTS.md) · [Model comparison](MODEL_COMPARISON.md) · [Protocol](PROTOCOL.md) · [Decisions](DECISIONS.md) · [Evidence register](EVIDENCE.md) · [Phase 11](phases/11.md)

Next step: Phase 12 — final report synthesis and presentation packaging.
