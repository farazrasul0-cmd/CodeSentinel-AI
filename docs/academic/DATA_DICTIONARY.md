# Data Dictionary & Compatibility Matrix · Phase 03

All 21 predictor attributes in **KC1** (OpenML 1067 v1) and **JM1** (OpenML 1053 v1) are numeric McCabe and Halstead static software metrics, followed by the binary nominal target `defects` (`{false,true}`). Missing values in the raw ARFF files are encoded as `?`.

## 1. Native Schema (KC1 and JM1)

| # | Feature Name | Family | Unit | Description | KC1 Range (Min–Max) | KC1 Distinct | JM1 Range (Min–Max) | JM1 Distinct |
|---|---|---|---|---|---|---|---|---|
| 1 | `loc` | McCabe | lines | McCabe line count of code | 1.0 – 288.0 | 139 | 1.0 – 3442.0 | 365 |
| 2 | `v(g)` | McCabe | count | Cyclomatic complexity | 1.0 – 45.0 | 31 | 1.0 – 470.0 | 108 |
| 3 | `ev(g)` | McCabe | count | Essential complexity | 1.0 – 26.0 | 21 | 1.0 – 165.0 | 74 |
| 4 | `iv(g)` | McCabe | count | Design complexity | 1.0 – 45.0 | 26 | 1.0 – 402.0 | 82 |
| 5 | `n` | Halstead base | count | Total operators + operands ($N = N_1 + N_2$) | 0.0 – 1106.0 | 278 | 0.0 – 8441.0 | 806 |
| 6 | `v` | Halstead derived | bits (approx.) | Halstead volume ($V = N \log_2 \mu$) | 0.0 – 7918.82 | 729 | 0.0 – 80843.08 | 3991 |
| 7 | `l` | Halstead derived | ratio | Program length ($L = V^* / N$) | 0.0 – 2.0 | 52 | 0.0 – 1.3 | 55 |
| 8 | `d` | Halstead derived | ratio | Difficulty ($D = 1 / L$) | 0.0 – 53.75 | 548 | 0.0 – 418.2 | 2695 |
| 9 | `i` | Halstead derived | bits (approx.) | Intelligence ($I = L' \cdot V'$) | 0.0 – 193.06 | 893 | 0.0 – 569.78 | 4268 |
| 10 | `e` | Halstead derived | discriminations | Effort ($E = V / L$) | 0.0 – 324803.51 | 961 | 0.0 – 31079782.27 | 6978 |
| 11 | `b` | Halstead derived | est. count | Delivered bugs estimate | 0.0 – 2.64 | 92 | 0.0 – 26.95 | 310 |
| 12 | `t` | Halstead derived | seconds | Time estimator ($T = E / 18$) | 0.0 – 18044.64 | 947 | 0.0 – 1726654.57 | 6761 |
| 13 | `lOCode` | Line count | lines | Halstead executable lines of code | 0.0 – 262.0 | 121 | 0.0 – 2824.0 | 291 |
| 14 | `lOComment` | Line count | lines | Halstead comment lines | 0.0 – 44.0 | 28 | 0.0 – 344.0 | 88 |
| 15 | `lOBlank` | Line count | lines | Halstead blank lines | 0.0 – 58.0 | 31 | 0.0 – 447.0 | 95 |
| 16 | `locCodeAndComment` | Line count | lines | Lines with both code and comment | 0.0 – 12.0 | 12 | 0.0 – 108.0 | 30 |
| 17 | `uniq_Op` | Halstead base | count | Unique operators ($\mu_1$) | 0.0 – 37.0 | 34 | 0.0 – 411.0 | 68 |
| 18 | `uniq_Opnd` | Halstead base | count | Unique operands ($\mu_2$) | 0.0 – 120.0 | 73 | 0.0 – 1026.0 | 171 |
| 19 | `total_Op` | Halstead base | count | Total operators ($N_1$) | 0.0 – 678.0 | 207 | 0.0 – 5420.0 | 581 |
| 20 | `total_Opnd` | Halstead base | count | Total operands ($N_2$) | 0.0 – 428.0 | 153 | 0.0 – 3021.0 | 468 |
| 21 | `branchCount` | McCabe / flowgraph | count | Control-flow graph branch count | 1.0 – 89.0 | 44 | 1.0 – 826.0 | 146 |
| 22 | `defects` (Target) | Outcome | binary `{0,1}` | `false` → `0` (non-defective), `true` → `1` (defective) | 0 / 1 | 2 | 0 / 1 | 2 |

## 2. Target Label Interpretation

- `defects` represents **binary module defect presence** (`0` = no reported defects, `1` = one or more reported defects).
- It does **not** represent defect counts or defect severity.
- Normalization uses explicit string matching (`true`/`1`/`yes` → `1`, `false`/`0`/`no` → `0`), never Python truthiness.

## 3. Cross-Dataset & Scanner Compatibility Matrix

| Comparison | Status | Notes |
|---|---|---|
| KC1 vs. JM1 (21 features + `defects`) | **Directly compatible schemas** | Identical 21 feature names, order, and target encoding; however, project scales and distributions differ (e.g., JM1 max LOC = 3,442 vs. KC1 max LOC = 288). Keep models project-specific. |
| KC1/JM1 vs. Scanner 9-feature schema | **Incompatible** | Scanner expects 9 file-level features (`sloc`, `cyclomatic_complexity`, `cognitive_complexity`, `halstead_volume`, `halstead_difficulty`, `halstead_effort`, `function_count`, `class_count`, `maintainability_index`). Module-level NASA `loc`/`v(g)` must never be equated with file-level scanner features. |
| Derived Halstead ratios (`l`, `d`, `e`, `t`, `b`) | **Collinear / zero-value caveat** | `0.0` appears in `n`, `v`, `l`, `d`, `i`, `e`, `t` when modules have zero operands/operators; `e = v/l` and `t = e/18` are deterministically coupled. |
