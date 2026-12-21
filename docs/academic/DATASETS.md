# Research Datasets · Phase 03

**Acquisition Date:** 21 December 2026  
**Scope:** Empirical software defect prediction and association rule mining (module-level static metrics).  
**Isolation:** Raw datasets, manifests, and audits are stored under `research/` and are completely separate from the scanner's nine-feature synthetic model (`ml_engine/serialized/defect_model_v1.joblib`).

## 1. Acquired Datasets

| Property | KC1 (Primary) | JM1 (Secondary) |
|---|---|---|
| OpenML ID | `1067` | `1053` |
| Version | `1` | `1` |
| Source Provider | OpenML / NASA MDP (PROMISE) | OpenML / NASA MDP (PROMISE) |
| Metadata URL | https://www.openml.org/api/v1/json/data/1067 | https://www.openml.org/api/v1/json/data/1053 |
| Download URL | https://openml.org/data/v1/download/53950/kc1.arff | https://openml.org/data/v1/download/53936/jm1.arff |
| Format | ARFF | ARFF |
| Raw File Size | 167,423 bytes | 861,589 bytes |
| Upstream Checksum | `md5:bcc004464934075ecaf54d84e45c427a` | `md5:0c19aefce52ccb955d0de57e4c0fe8bf` |
| Local SHA-256 | `fe0ea9ab3977bf3d2411dc72eefed2462ef4bf750a77668bdcf2acbb351c521d` | `8f3795e84e8755f1b21b4820c9f3286e60843d3f0a9751c595e0c47e786a7b52` |
| Target Column | `defects` (`{false,true}`) | `defects` (`{false,true}`) |
| Observations | 2,109 | 10,885 |
| Predictor Features | 21 | 21 |
| License / Terms | Public (OpenML / NASA MDP PROMISE) | Public (OpenML / NASA MDP PROMISE) |

## 2. Citations

- Sayyad Shirabad, J. and Menzies, T.J. (2005) *The PROMISE Repository of Software Engineering Databases*. School of Information Technology and Engineering, University of Ottawa, Canada.
- Shepperd, M., Song, Q., Sun, Z., and Mair, C. (2013) *Data Quality: Some Comments on the NASA Software Defect Datasets*. IEEE Transactions on Software Engineering, 39(9), 1208–1215.

## 3. Metadata vs. File Discrepancies

1. **KC1 Target Name:** OpenML prose Attribute 22 lists `problems : {false,true}`, whereas `default_target_attribute` and the actual ARFF `@attribute` header use `defects`.
2. **KC1 & JM1 Feature Spelling:** OpenML prose Attribute 16 lists `lOCodeAndComment` (capital `O`), whereas the actual ARFF header and OpenML feature metadata use `locCodeAndComment` (lowercase `o`).
3. **JM1 Missing Values:** OpenML prose states `Missing attributes: None`, whereas the actual ARFF file and feature metadata contain 5 missing values (`?`) in each of `uniq_Op`, `uniq_Opnd`, `total_Op`, `total_Opnd`, and `branchCount` (25 missing cells across 5 observations).
4. **JM1 Class Distribution:** OpenML prose lists `false: 2106 = 19.35%, true: 8779 = 80.65%`, which swaps the labels. Actual counts in `jm1.arff` are `false: 8,779 (80.65%)` and `true: 2,106 (19.35%)`.

## 4. Acquisition & Offline Verification Commands

```powershell
# Online fetch (downloads to .part temp file, verifies MD5 + ARFF schema, commits atomically)
python -m ml_engine.research data fetch --dataset kc1
python -m ml_engine.research data fetch --dataset jm1

# Offline verification against manifest & SHA-256
python -m ml_engine.research data verify --dataset all

# Offline local import from an existing verified ARFF file
python -m ml_engine.research data import --dataset kc1 --path path\to\kc1.arff

# Deterministic audit and figure generation
python -m ml_engine.research data audit --dataset all --figures-dir docs/academic/figures/phase03
```

## 5. Redistribution & Storage Policy

Raw ARFF files (`research/data/raw/`) and interim audit tables (`research/data/interim/`) are gitignored. Machine-readable provenance manifests (`research/manifests/kc1.manifest.json`, `research/manifests/jm1.manifest.json`) and descriptive aggregate tables/figures (`docs/academic/figures/phase03/`) are tracked in Git.
