# Exploratory Clustering of Software Modules (Phase 08)

## 1. Research Question and Scope

**Exploratory Question:** Do software modules form reproducible groups in native software-metric space, and how does observed defect prevalence vary across those groups after membership is fixed?

**Strict Boundaries:**
- **Development-only scope:** Uses only Phase 04 `development` partitions (`KC1`: 1,687 rows; `JM1`: 8,707 rows). `final_holdout_LOCKED` remains excluded until Phase 11.
- **Project isolation:** `KC1` and `JM1` are analyzed independently and never combined.
- **Native 21-feature allowlist:** Uses only the 21 McCabe/Halstead metrics (`loc`, `v(g)`, `ev(g)`, `iv(g)`, `n`, `v`, `l`, `d`, `i`, `e`, `b`, `t`, `lOCode`, `lOComment`, `lOBlank`, `locCodeAndComment`, `uniq_Op`, `uniq_Opnd`, `total_Op`, `total_Opnd`, `branchCount`). Excludes `defects`, `row_id`, `group_id`, fold assignments, scanner features, predictions, SHAP values, and rules.
- **Duplicates preserved:** Repeated predictor vectors and conflicting-label groups are preserved in the feature matrix and audited post-freeze via `distinct_predictor_groups` and `largest_group_share`.
- **Frozen config:** `research/configs/clustering_v1.json` (SHA-256 `c09a78bdbf804dd588fd7af478a7ad6007572d46fd7129ab1f9d85cd55745fcb`).

---

## 2. Label-Free Preprocessing

For this descriptive analysis, preprocessing is fitted on each project's full development feature matrix (never reused in supervised CV):
1. Median imputation (`SimpleImputer(strategy="median")`): `KC1` had `0` missing cells; `JM1` had `25` missing cells (`5` rows across `5` Halstead/LOC columns).
2. Constant feature removal (`VarianceThreshold(0.0)`): `0` features removed in either project (`21` retained).
3. Skew transformation: `np.log1p` applied to all `21` verified nonnegative features.
4. Standardization: `StandardScaler` (`z`-score in log-transformed space).

Label-free transformed matrix checksums (`transformed_matrix_sha256`), `k`-distance tables, sweep grids, and row memberships are persisted and hashed **before** joining `defects` for descriptive profiling.

---

## 3. K-means Results (`k = 2..8`, 5 Seeds `[42..46]`)

All fits used `init="k-means++"`, `n_init=10`, `max_iter=300`, Euclidean distance. Selection rule: highest mean silhouette across all 5 valid fits, breaking ties by higher mean pairwise ARI, then smaller `k`; representative seed chosen by highest mean ARI with the other 4 seeds, then smaller seed.

### KC1 K-means Sweep

| `k` | Mean Silhouette ± SD | Mean Pairwise ARI | Min Smallest Cluster Fraction | Selected |
|---:|---:|---:|---:|---|
| **2** | **0.4886 ± 0.0000** | **1.0000** | 0.3545 | **Yes (seed 42)** |
| 3 | 0.4251 ± 0.0004 | 0.9939 | 0.1618 | |
| 4 | 0.4384 ± 0.0002 | 0.9934 | 0.0794 | |
| 5 | 0.4183 ± 0.0001 | 0.9835 | 0.0794 | |
| 6 | 0.3705 ± 0.0126 | 0.8142 | 0.0409 | |
| 7 | 0.3687 ± 0.0019 | 0.9420 | 0.0178 | |
| 8 | 0.3710 ± 0.0099 | 0.8399 | 0.0142 | |

### JM1 K-means Sweep

| `k` | Mean Silhouette ± SD | Mean Pairwise ARI | Min Smallest Cluster Fraction | Selected |
|---:|---:|---:|---:|---|
| 2 | 0.3633 ± 0.0000 | 1.0000 | 0.4394 | |
| **3** | **0.3969 ± 0.0000** | **0.9993** | 0.1279 | **Yes (seed 42)** |
| 4 | 0.3669 ± 0.0001 | 0.9991 | 0.1278 | |
| 5 | 0.3305 ± 0.0000 | 1.0000 | 0.0822 | |
| 6 | 0.2934 ± 0.0006 | 0.9839 | 0.0463 | |
| 7 | 0.2823 ± 0.0005 | 0.9870 | 0.0463 | |
| 8 | 0.2850 ± 0.0011 | 0.9785 | 0.0395 | |

---

## 4. DBSCAN Results (`min_samples in [5, 10, 20]`, `eps` at 80th/90th/95th `k`-dist percentiles)

Non-noise silhouette is computed only when `2 <= n_clusters < n_non_noise`. Main-figure selection requires `non_noise_coverage >= 0.80` and chooses highest non-noise silhouette, then higher coverage, then smaller `min_samples` and `eps`.

- **KC1 Selected:** `min_samples=20`, `p80` (`eps=1.8201`), `2` clusters + `193` noise (`11.44%`), coverage `88.56%`, non-noise silhouette `0.3415`.
- **JM1 Selected:** `min_samples=20`, `p90` (`eps=1.7905`), `2` clusters + `384` noise (`4.41%`), coverage `95.59%`, non-noise silhouette `0.4960`.

Note: Non-noise silhouettes across different retained populations (varying coverage) are not directly comparable as universal cluster quality rankings.

---

## 5. Post-Freeze Cluster Profiles & Baseline Reconciliation

### KC1 (Baseline: `261 / 1,687 = 15.47%`)

| Method | Cluster | Rows | Distinct Groups | Largest Group Share | Defective | Prevalence | Ratio vs Baseline | Median `loc` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| K-means (`k=2, s=42`) | C0 | 1,089 | 405 | 9.55% | 74 | 6.80% | 0.44× | 4.0 |
| K-means (`k=2, s=42`) | C1 | 598 | 550 | 1.67% | 187 | 31.27% | 2.02× | 35.0 |
| **K-means Total** | | **1,687** | | | **261** | **15.47%** | | |
| DBSCAN (`ms=20, p80`) | Noise (-1) | 193 | 169 | 5.18% | 60 | 31.09% | 2.01× | 52.0 |
| DBSCAN (`ms=20, p80`) | C0 | 1,361 | 753 | 7.64% | 196 | 14.40% | 0.93× | 8.0 |
| DBSCAN (`ms=20, p80`) | C1 | 133 | 33 | **54.89%** | 5 | 3.76% | 0.24× | 3.0 |
| **DBSCAN Total** | | **1,687** | | | **261** | **15.47%** | | |

### JM1 (Baseline: `1,684 / 8,707 = 19.34%`)

| Method | Cluster | Rows | Distinct Groups | Largest Group Share | Defective | Prevalence | Ratio vs Baseline | Median `loc` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| K-means (`k=3, s=42`) | C0 | 3,113 | 3,023 | 0.26% | 921 | 29.59% | 1.53× | 53.0 |
| K-means (`k=3, s=42`) | C1 | 4,480 | 3,285 | 2.79% | 510 | 11.38% | 0.59× | 12.0 |
| K-means (`k=3, s=42`) | C2 | 1,114 | 757 | 2.42% | 253 | 22.71% | 1.17× | 27.0 |
| **K-means Total** | | **8,707** | | | **1,684** | **19.34%** | | |
| DBSCAN (`ms=20, p90`) | Noise (-1) | 384 | 381 | 0.52% | 192 | 50.00% | 2.59× | 184.5 |
| DBSCAN (`ms=20, p90`) | C0 | 7,213 | 5,931 | 1.73% | 1,240 | 17.19% | 0.89× | 20.0 |
| DBSCAN (`ms=20, p90`) | C1 | 1,110 | 753 | 2.43% | 252 | 22.70% | 1.17× | 27.0 |
| **DBSCAN Total** | | **8,707** | | | **1,684** | **19.34%** | | |

---

## 6. Methodological Interpretation and Limitations

1. **Duplicate-dominated density clusters:** In `KC1`, DBSCAN Cluster 1 (`n=133`) has only `33` distinct predictor groups and a single repeated vector accounts for `54.89%` (`73/133`) of the cluster (`v=0, d=0, e=0` small stubs).
2. **Zero-Halstead subpopulation in JM1:** Both `JM1` K-means C2 (`n=1,114`) and DBSCAN C1 (`n=1,110`) isolate modules with `loc` ~ `27` whose recorded Halstead `v, d, e, b, t` values are `0.0` (`22.7%` defect prevalence). This is reported strictly as an empirical observation in the source dataset; whether it reflects a measurement or tooling artifact is an unverified hypothesis outside the scope of this dataset.
3. **High-complexity outliers:** DBSCAN noise (`-1`) captures high-LOC, high-complexity modules (`KC1` `31.09%` prevalence; `JM1` `50.00%` prevalence), but these are sparse tail points rather than a dense cluster.
4. **No causal or predictive claims:** Moderate silhouettes (`0.34–0.50`) reflect continuous, strongly right-skewed and collinear software metrics rather than sharply separated discrete classes. High silhouette alone does not establish risk groups, and these exploratory results do not alter RQ1–RQ3.

---

## 7. Figures and Source CSVs (`docs/academic/figures/phase08/`)

- `fig1_kmeans_quality_stability.png` / `.csv`
- `fig2_dbscan_k_distances.png` / `.csv`
- `fig3_dbscan_coverage_noise.png` / `.csv`
- `fig4_pca_projections.png` / `.csv`
- `fig5_cluster_profiles.png` / `.csv`
