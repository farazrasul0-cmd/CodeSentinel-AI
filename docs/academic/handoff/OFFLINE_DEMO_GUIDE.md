# Reproducibility & Offline Demonstration Startup Guide

> **Restoring the App vs. Rerunning the Study:** Launching the backend and frontend against the pre-built read-only SQLite databases (`research_warehouse.sqlite3` and `final_test_warehouse.sqlite3`) demonstrates the completed study **without** reading raw ARFFs, fitting models, or rerunning evaluation. Never invoke `finalize` or `finalize-reproduce` on real data.

---

## 1. Prerequisites & Offline Cache
- **Python:** `3.12.10` (`backend/constraints-py312.txt`, pre-installed offline virtualenv/wheelhouse)
- **Node:** `20.x` (`frontend/package-lock.json`, pre-installed `frontend/node_modules/` for offline use)
- **Read-Only Databases (local, gitignored):**
  - `research/warehouse/research_warehouse.sqlite3` (`research-warehouse-v1.1`, `dev-v1`)
  - `research/warehouse/final_test_warehouse.sqlite3` (`final-test-warehouse-v1.0`, `phase11-final-v1`)
- No network access, external fonts, CDNs, or implicit downloads are required.

---

## 2. Launch Commands (Windows PowerShell — Tested)

**Terminal 1 (FastAPI Backend on `127.0.0.1:8000`):**
```powershell
$repo = (Get-Location).Path
$env:PYTHONPATH = "$repo;$repo\backend"
$env:CODESENTINEL_RESEARCH_DB_PATH = "$repo\research\warehouse\research_warehouse.sqlite3"
$env:CODESENTINEL_FINAL_RESEARCH_DB_PATH = "$repo\research\warehouse\final_test_warehouse.sqlite3"
Set-Location backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 (Vite Frontend on `127.0.0.1:5173`):**
```powershell
Set-Location frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

---

## 3. Launch Commands (POSIX / bash — Reviewed, Not Executed on Windows)

```bash
export PYTHONPATH="$PWD:$PWD/backend"
export CODESENTINEL_RESEARCH_DB_PATH="$PWD/research/warehouse/research_warehouse.sqlite3"
export CODESENTINEL_FINAL_RESEARCH_DB_PATH="$PWD/research/warehouse/final_test_warehouse.sqlite3"
(cd backend && python -m uvicorn app.main:app --host 127.0.0.1 --port 8000) &
(cd frontend && npm run dev -- --host 127.0.0.1 --port 5173)
```

---

## 4. Health Checks, Routing & Shutdown
- **API Health:** `http://127.0.0.1:8000/api/v1/research/collections` (expects `200 OK`, `dev-v1`) and `http://127.0.0.1:8000/api/v1/research/final/summary?dataset_id=kc1` (expects `200 OK`, `final-test-warehouse-v1.0`).
- **UI Entry:** Open `http://127.0.0.1:5173/` -> click **Research** in the top navigation -> switch between **Review Effort**, **Model Comparison**, **Association Rules**, **Explanations**, **Clustering**, and **Final Test (Phase 11)**.
- **Shutdown:** Press `Ctrl+C` in both terminals.
- **Troubleshooting:** If `Final Test (Phase 11)` shows `503` / `final_holdout (unavailable)`, verify `CODESENTINEL_FINAL_RESEARCH_DB_PATH` points to an existing `final-test-warehouse-v1.0` SQLite file.
