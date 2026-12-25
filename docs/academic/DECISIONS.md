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

## Phase 03 · 21 December 2026

Acquired and verified authentic OpenML **KC1** (ID 1067 v1, 2,109 rows, SHA-256 `fe0ea9ab...`) and **JM1** (ID 1053 v1, 10,885 rows, SHA-256 `8f3795e8...`) datasets using a pure-Python ARFF parser (`arff-purepy-v1.0`) with atomic temp-file downloads, MD5/SHA-256 verification, and offline local import support. Documented four discrepancies between OpenML prose descriptions and actual file contents (including JM1's swapped class counts and 25 missing cells).

Duplicate and conflicting-label observations (KC1: 20 conflicting groups / 253 rows; JM1: 88 conflicting groups / 889 rows) are preserved without majority voting and assigned canonical predictor `group_id` values for Phase 04 group-aware splitting. Raw datasets and interim caches remain gitignored; only provenance manifests, descriptive tables/figures, tests, and documentation are tracked. No splits, transformations, or models were fitted.

## Phase 04 · 21 December 2026

Froze experimental protocol `1.0.0` (`research/configs/protocol_v1.json`) and generated independent, leakage-safe partitions for KC1 and JM1 with `seed=42` using `StratifiedGroupKFold` on canonical predictor `group_id`. Both datasets achieved 79.99% development / 20.01% locked holdout and 10-fold group-aware development CV with **0** group overlap. Conventional `StratifiedKFold` on development data leaked 51.10% of KC1 development observations (136/142 repeated groups) and 24.19% of JM1 development observations (501/538 repeated groups) across folds, motivating the RQ5 comparator. No imputation, scaling, resampling, or model fitting was performed.

## Phase 05 · 22 December 2026

Executed the full 280-fit development CV experiment (`phase05-dev`, 145,516 OOF predictions) across KC1 and JM1, `group_cv` vs. `conventional_cv`, and all 7 frozen classifiers (`M0`–`M6`) with fold-local median imputation, constant-feature filtering, and training-only scaling for `M3_KNN5` and `M4_RBF_SVC`. `M5_RandomForest` (`n_estimators=200`, `n_jobs=1`, `random_state=42`) ranked #1 by mean fold AP on both KC1 (`0.4729 ± 0.0693`) and JM1 (`0.4166 ± 0.0267`). Conventional CV inflated `M5_RandomForest` AP (+2.55 pp on KC1, +4.17 pp on JM1) while reducing `M3_KNN5` AP (-3.95 pp on KC1, -1.24 pp on JM1), demonstrating that duplicate leakage interacts non-uniformly with classifier structure and conflicting-label prevalence. Final holdout remains locked until Phase 11.

## Phase 06 · 22 December 2026

Froze association rule protocol `rules_v1.json` over six native metrics (`loc`, `v(g)`, `ev(g)`, `v`, `d`, `e`) using fold-local training tertiles and mined all 20 `group_cv` dataset-fold pairs with both pure-Python **Apriori** and **FP-Growth**. Both algorithms achieved 100% frequent-itemset parity against an independent exhaustive counter across all 20 pairs (FP-Growth ~6.8× faster on KC1, ~11.5× faster on JM1). Stable non-redundant rules (`ev(g)=HIGH & loc=HIGH => defects=1` on KC1 with median val lift `2.6614`; `ev(g)=HIGH & loc=HIGH & v(g)=HIGH => defects=1` on JM1 with median val lift `2.0062`) transferred across all 10 validation folds. Final holdout remains locked until Phase 11.

## Phase 07 · 22 December 2026

Froze `effort_v1.json` (20% positive LOC budget, whole-module prefix stopping, ascending `row_id` tie-breaker) and evaluated 5 policies on `phase05-dev-v2` `M5_RandomForest` OOF scores. On KC1, `rf_score_per_loc` achieved `37.11%` mean recall (97/261 modules) vs. `33.72%` for `smallest_first` and `19.70%` random. On JM1, `smallest_first` (`35.63%`, 5,272 modules) slightly outperformed `rf_score_per_loc` (`35.16%`, 3,393 modules), reported plainly without tuning. Refitted `M5_RandomForest` reproduced saved OOF scores (`0.00e+00` diff) and TreeSHAP passed additivity (`8.48e-13` max diff). Final holdout remains locked until Phase 11.

## Phase 08 · 23 December 2026

Froze `clustering_v1.json` (native 21 predictors, median imputation, constant removal, `log1p` + `StandardScaler`, K-means `k=2..8` × 5 seeds, DBSCAN `min_samples in [5, 10, 20]` × `[80, 90, 95]` `k`-distance percentiles, 2D PCA visualization only) and persisted/hashed label-free memberships before joining `defects`. On KC1 (`1,687` dev rows), K-means selected `k=2` (silhouette `0.4886`, ARI `1.0000`) and DBSCAN selected `ms=20, p80` (`88.56%` coverage, non-noise silhouette `0.3415`, duplicate-dominated C1 with `54.89%` from a single group). On JM1 (`8,707` dev rows), K-means selected `k=3` (silhouette `0.3969`, ARI `0.9993`) and DBSCAN selected `ms=20, p90` (`95.59%` coverage, non-noise silhouette `0.4960`, `50.00%` defect prevalence in noise `-1`). All cluster totals reconcile to `261` KC1 and `1,684` JM1 positives; final holdout remains locked until Phase 11.

## Phase 08.1 · 23 December 2026

Replaced interpolated effort curves and the diagonal random baseline in `effort.py` with exact whole-module prefix evaluations at every 1% LOC grid point (`phase07-dev-v2`, reusing verified `phase07-dev` TreeSHAP), bringing all 10 `recall_vs_loc_curve.csv` 20%-LOC points into exact `0.0` agreement with `effort_summary.csv`. Repaired `partition_manifest_sha256` and `compare_deterministic_clustering_runs` in `clustering.py` (`phase08-dev-v2`, validating file hashes, null masks, and partition ARI `== 1.0`), removed the collapsed K-means fallback, and verified both populated-workspace and clean-checkout test suites.

## Phase 09 · 23 December 2026

Built the separate gitignored SQLite analytical warehouse (`research-warehouse-v1.0`, `research/warehouse/research_warehouse.sqlite3`) and mounted the read-only FastAPI research router under `/api/v1/research/...`. Collection `dev-v1` atomically ingests `phase05-dev-v2`, `phase06-dev`, `phase07-dev-v2`, and `phase08-dev-v2` after byte-level SHA-256 verification and 101-budget effort recomputation, keeping `final_holdout_LOCKED` excluded everywhere and leaving existing scanner, benchmark, scorecard, and export routes unchanged.

## Phase 09.1 · 23 December 2026

Hardened `warehouse.py` and `__main__.py` to eliminate pre-validation unlinking, enforce `logical_content_sha256` verification on `verify` and `noop`, verify all partition CSVs and in-memory bytes, validate OOF folds/targets/confusion counts and all 101 deterministic/random effort curves, fix `audit_repeated_group_rows` (`1,094` KC1, `2,730` JM1), add typed Pydantic response models in `backend/app/schemas/research.py`, and commit `warehouse reconcile`.

## Phase 09.2 · 23 December 2026

Bumped the warehouse contract to `research-warehouse-v1.1` (rejecting both earlier `v1.0` layouts), expanded `COLLECTION_SCOPED_TABLES` to cover all 32 collection-scoped tables in one shared integrity check, refused `rebuild --replace` when unrelated collections exist, bound Phase 05 `protocol_sha256` to the frozen partition manifests, and restored all 36 derived Source-SQL-API checks in `reconcile.py`.

## Phase 10 · 24 December 2026

Built the interactive Web Data Mining Research Dashboard in React/TypeScript/TanStack Query/Recharts (`ResearchDashboard.tsx` and 6 modular views) consuming the read-only `research-warehouse-v1.1` FastAPI endpoints. Enforced client-side `research-warehouse-v1.1` and `development_only` boundary validation, `AbortSignal` cancellation, `500`-row pagination clamping, `0` vs. `null` distinction, CSV/JSON provenance exports, and strict separation from the 9-feature Scanner and Fixture Demo (`AcademicBenchmarksViewer`). Final holdout remains locked until Phase 11.

## Phase 10.1 · 24 December 2026

Replaced the 200-row truncated rule fetch with validated full-dataset pagination (`getAllRulesForDataset`, `limit=500`, duplicate/stall/total checks), replaced hard-coded effort conclusions with dynamic `buildEffortConclusion` and `computeExactRandom20Pct`, added shared `collection_id`/`dataset_id`/ratio/pagination runtime guards, added Retry recovery on secondary endpoints, fixed narrow `390×844` navigation wrapping, and verified all 977 rendered rule fold rows across 113 patterns against `rules_fold_evaluation.csv`.

## Phase 11 · 24 December 2026

Committed the immutable pre-evaluation freeze (`192853d5b3e14f03b579079d2c6a6e9775c6af63`, `frozen_v1.json` SHA-256 `fb96f0e047dac99c4f1efdc3217bc5e0efcfb339418a7081405d0f36995288b3`), then executed the single official final-holdout evaluation (`phase11-final-v1`, `18,200` predictions across KC1 `422` and JM1 `2,178` holdout rows). `M5_RandomForest` beat `M0_DummyPrior` in AP on both projects (`+0.3172` KC1 95% CI `[0.1849, 0.4550]`; `+0.2054` JM1 95% CI `[0.1612, 0.2528]`), and `rf_score_per_loc` exceeded `smallest_first` at 20% LOC in point estimates (`43.08%` vs. `33.85%` KC1; `36.49%` vs. `33.41%` JM1), though both paired group-bootstrap 95% CIs spanned zero. Verified `max_abs_diff = 0.0` via `finalize-verify` and `finalize-reproduce`, and exposed results strictly read-only via `final-test-warehouse-v1.0` and `FinalTestView.tsx`.

## Phase 11.1 · 24 December 2026

Audited the existing `phase11-final-v1` CSVs (`a6a6c12b...`), logs (`task-1857`, `1868`, `1875`, `1880`, `1884`), and freeze digests (`fb96f0e0...` CRLF vs. `706e34b4...` Git LF) without rerunning evaluation or touching raw holdout data. Documented the four-attempt chronology and unretained same-workspace replay honestly, hardened `final_eval.py` (fail-closed guard, artifact-only `verify_final_run`, 10-CSV `reproduce_final_run`) and `final_warehouse.py` (refuse DB overwrite), and refined the development/final dashboard indicators and selected-model handling.

## Phase 12 · 24 December 2026

Fixed UTF-8 BOM (`utf-8-sig`) receipt reading in `verify_final_run`, verified `CodeSentinel-Phase11.1-Check.py` and artifact-only `finalize-verify` on `phase11-final-v1`, generated deterministic tables and figures under `docs/academic/handoff/`, produced the student README, report outline, claim index, offline demo guide, and 5-minute walkthrough/Q&A, and verified an isolated offline app launch. Kept submission readiness at **HOLD** pending student confirmation of prior-work reuse and AI disclosure with Prof. Li.
