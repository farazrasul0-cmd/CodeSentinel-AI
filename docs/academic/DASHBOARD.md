# Research Dashboard Usage & Classroom Walkthrough

## Local Startup (Reproducible)

1. **Verify the analytical warehouse** (from repository root):
   ```powershell
   python -m ml_engine.research warehouse verify --collection-id dev-v1
   python -m ml_engine.research warehouse reconcile --collection-id dev-v1
   ```
   Confirm `verified: true` (`research-warehouse-v1.1`) and `checks_passed: 36`.

2. **Start the read-only FastAPI backend** (port `8000`):
   ```powershell
   cd backend
   $env:CODESENTINEL_RESEARCH_DB_PATH = (Resolve-Path ..\research\warehouse\research_warehouse.sqlite3).Path
   python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```

3. **Start the Vite React frontend** (port `5173`):
   ```powershell
   cd frontend
   npm run dev -- --host 127.0.0.1 --port 5173
   ```

4. Open `http://127.0.0.1:5173/` and select **Research** in the top navigation bar.

## Short Classroom Walkthrough (5 Minutes)

1. **Landing View — Review Effort (20% LOC):**
   - Point out the top bar badges (`development_only`, `final_holdout_LOCKED`) and project selector (`KC1` vs. `JM1`).
   - On **KC1** (`1,687` dev rows, `261` defective), show that **RF Score / LOC** finds **97 / 261** defective modules in **482** modules (`37.16%` pooled recall) vs. **88 / 261** in **1,121** modules for **Smallest First**, and **51.419 / 261** expected under **Random** (`1,000` permutations/fold).
   - Switch to **JM1** (`8,707` dev rows, `1,684` defective) and highlight the trade-off: **Smallest First** finds **600 / 1,684** across **5,272** modules vs. **592 / 1,684** across **3,393** modules for **RF Score / LOC** (noting that module count alone does not prove less elapsed review time).
2. **Data Quality & Provenance:**
   - Show why identical 21-feature predictor vectors are grouped (`1,094` repeated-group rows in KC1, `2,730` in JM1) and how raw audit counts remain distinct from development cohort counts.
3. **Model Comparison (RQ1 & RQ5):**
   - Show the 7-classifier table under `group_cv`, inspect the Random Forest confusion matrix (`TP 80, FP 93, TN 1,333, FN 181`), and toggle **Conventional Stratified CV (RQ5 Leakage Comparator)** to illustrate duplicate leakage.
4. **Association Rules (RQ2) & TreeSHAP Explanations:**
   - Filter **Association Rules** to the shortlist (`ev(g)=HIGH & loc=HIGH => defects=1`: `10` folds, `81/216` pooled confidence `37.50%`, `41.07%` median fold confidence; JM1 `ev(g)=HIGH & loc=HIGH & v(g)=HIGH => defects=1`: `10` folds, `576/1,491`, `38.74%` median) and toggle `Show Cut Points (exact_rule_id)` to inspect fold-specific thresholds.
   - Open **TreeSHAP Explanations** to inspect global mean `|SHAP|` and the saved TP, FP, FN validation examples (noting collinearity and non-causality).
5. **Exploratory Clustering:**
   - On **JM1**, show DBSCAN noise (`192 / 384` defective modules) and load a 200-row paginated PCA projection on demand.
6. **Fixture Demo Separation:**
   - Click **Fixture Demo** in the top bar to confirm the legacy hand-authored fixture illustration remains isolated from the empirical study.
