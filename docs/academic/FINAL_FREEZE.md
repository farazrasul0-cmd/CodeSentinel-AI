# Phase 11 Frozen Evaluation Protocol & Rationale

- **Schema Version:** `phase11-freeze-v1.0`
- **Config File:** `research/configs/frozen_v1.json`
- **Freeze SHA-256:** `fb96f0e047dac99c4f1efdc3217bc5e0efcfb339418a7081405d0f36995288b3`
- **Seed:** `42`

## Predeclared Choices (Development-Only)
- **RQ1 (Supervised Classification):** Seven frozen pipelines (`M0`–`M6`) refitted on each project's full development cohort (`1,687` KC1, `8,707` JM1). Selected candidate from `phase05-dev-v2` (`group_cv` mean AP): `M5_RandomForest` for both KC1 and JM1.
- **RQ2 (Association Rules):** Fixed 6-feature tertile binning (`loc`, `v(g)`, `ev(g)`, `v`, `d`, `e`) learned on full development only; evaluate the 5 frozen Phase 06 shortlist patterns per project on the locked test set without backfilling or selecting replacements.
- **RQ3 (Review Effort):** Fixed `M5_RandomForest` test predictions under 20% eligible positive LOC budget, whole-module stop-before-overflow, ascending `row_id` tie-break, 101 grid points, and 1,000-permutation random baseline (`seed=42`).
- **Uncertainty:** 1,000 paired group-bootstrap draws (`seed=42`) over test `group_id`s with multiplicity; conditional on fitted pipelines and these projects.
