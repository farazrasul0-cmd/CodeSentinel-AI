# Academic project status

**Phase 10 · PASS · 24 December 2026**

The local branch `academic/web-data-mining` continues from Phase 09.2 commit `62f4e3d413fbceb4c0b105f8e3b3615d90a42b93`. Built the interactive Web Data Mining Research Dashboard (`ResearchDashboard.tsx` and 6 sub-views) wired to the read-only `research-warehouse-v1.1` FastAPI endpoints, keeping Scanner, Live Scorecard, and Fixture Demo isolated. Verified configured MyPy (`0` errors across 76 backend and 25 research files), `18` Vitest tests, Vite build, Ruff, populated pytest, warehouse replay, 36-check reconciliation, and live Playwright browser API-to-UI parity (`15/15` checks + full paginated cluster membership CSV parity).

Working CLI commands:
- `python -m ml_engine.research cluster --dataset all --run-id phase08-dev-v2 --supersedes-run-id phase08-dev --repro-run-id phase08-dev-v2-repro`
- `python -m ml_engine.research warehouse ingest --collection-id dev-v1`
- `python -m ml_engine.research warehouse verify --collection-id dev-v1`

[Dashboard Guide](DASHBOARD.md) · [Warehouse & API](WAREHOUSE_AND_API.md) · [Clustering](CLUSTERING.md) · [Review effort & SHAP](REVIEW_EFFORT_AND_SHAP.md) · [Association rules](ASSOCIATION_RULES.md) · [Experiments](EXPERIMENTS.md) · [Model comparison](MODEL_COMPARISON.md) · [Protocol](PROTOCOL.md) · [Decisions](DECISIONS.md) · [Evidence register](EVIDENCE.md) · [Phase 10](phases/10.md)

Next step: Phase 11 — awaiting explicit supervisory approval. Final holdout remains **LOCKED** until Phase 11.
