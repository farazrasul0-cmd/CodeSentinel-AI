# Academic project decisions

**Software Defect Prediction and Association Rule Mining Using Software Engineering Metrics**

Web Data Mining · Sichuan University · 16 December 2026

## Preserve the scanner baseline

The academic branch starts at [standard main 967613fe](https://github.com/farazrasul0-cmd/CodeSentinel-AI/commit/967613fe944d21ba6088d10629ec192a8893d8ff). Its FastAPI service, SQLite fallback, AST analysis, vector search, nine-feature file predictor, TreeSHAP explanations, scoring, exports, benchmark fixtures, React dashboard and tests are prior work. They provide a local application and regression controls. Commercial is outside the project.

The new work in Phase 01 is limited to restoring repeatable builds, fixing test imports, extending branch coverage and recording evidence. Codex assisted with the audit, repairs, verification and documentation. The student should confirm the rules for prior work and AI assistance with Prof. Li before submission and identify their own analyses and interpretation separately.

## Reproduce the shipped runtime

Use Python 3.12 and Node 20 as in CI. Request SQLAlchemy's asyncio extra because both the app and tests import its async engine. Keep the scikit-learn runtime at the version embedded in the existing model. A fresh environment with 1.10.0 could not deserialize that artifact. Never regenerate the model to make a check pass.

Use the version constraints in [constraints-py312.txt](../../backend/constraints-py312.txt) for repeatable local and CI installations and the existing npm lockfile for the frontend. The constraints cover the tested Linux resolution and a Windows x64 wheel resolution. They pin versions, without guaranteeing package availability or byte-for-byte wheel integrity. See the [verification record](phases/01.md).

## Keep research claims separate

The existing synthetic training paths and fixture benchmark cannot support claims about unseen software. The proposed study will compare six classifiers with a prevalence baseline, examine association rules and measure whole-module recall under a 20% LOC review budget. These questions remain open.

The approved design calls for explicit CLI experiments on verified, project-specific module data, with grouped splits, training-only transformations and an untouched final holdout until Phase 11. Future research results belong in versioned artifacts and a separate analytical store with read-only access. Clustering is optional. Do not equate scanner features with dataset columns or present fixture scores as empirical results. No study data, training, mining, research API or dashboard was introduced in Phase 01.

## Phase 02 · 17 December 2026

Use the [evidence register](EVIDENCE.md) to interpret every scanner claim. The 2,000-row implicit fallback was retired because file absence must never cause a write. Preserve explicit 2,500-row training as an isolated demo only. Preserve the legacy API paths, field names and response sections. Missing measurement fields now return null and detection methods are empty. Consumers must check availability before displaying metrics. No historical database migration was performed.

Use a stored scan snapshot and versioned live recomputation with the same input contract. Rounding belongs at the presentation boundary. Codex assisted with implementation, regression tests, execution and documentation. No empirical experiment was conducted.
