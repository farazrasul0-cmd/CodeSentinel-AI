<div align="center">

# CodeSentinel

**Static AST security analysis, repository quality scoring, and an academic Web Data Mining study on effort-aware software defect prediction.**

[![Python](https://img.shields.io/badge/python-3.12-387baf?style=flat-square)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?style=flat-square)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/react-18-61dafb?style=flat-square&logo=react&logoColor=black)](https://react.dev)
[![TypeScript](https://img.shields.io/badge/typescript-5.2-3178c6?style=flat-square)](https://www.typescriptlang.org)
[![SARIF](https://img.shields.io/badge/SARIF-v2.1.0-orange?style=flat-square)](https://docs.oasis-open.org/sarif/sarif/v2.1.0/sarif-v2.1.0.html)
[![License](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)

<br/>

[Overview](#overview) • [Web Data Mining Study](#web-data-mining-research-study) • [Quickstart (Windows PowerShell)](#quickstart-windows-powershell) • [Clean Clone vs. Private Demo](#clean-clone-vs-privately-populated-demo) • [Architecture](#architecture) • [API Usage](#api-usage) • [Tests & Checks](#running-tests--checks)

</div>

---

## Overview

CodeSentinel combines two strictly separated scopes inside one repository:

1. **Code Quality & Security Scanner (9-Feature Demonstration + Static AST):** Deterministic AST checks (`CWE-89`, `CWE-78`, `CWE-502`, `CWE-798`, `CWE-327`), McCabe/Halstead metrics, Tarjan's Strongly Connected Components cycle detection, heuristic fixture suppression, a 0–100 Repository Quality Index (RQI), and OASIS SARIF v2.1.0 export. Its bundled synthetic nine-feature demonstration model (`defect_model_v1.joblib`) is kept strictly separate from the academic study.
2. **Web Data Mining Research Study (21-Feature Empirical Pipeline & Dashboard):** A leakage-safe empirical investigation on OpenML **KC1** (`1067 v1`) and **JM1** (`1053 v1`) asking: *"If a reviewer can inspect at most 20% of a project's lines of code, how many defective modules can they find with a learned ranking, and which combinations of code metrics co-occur with defects?"*

---

## Web Data Mining Research Study

### Key Verified Findings (21 Predictors)

- **Separate Cohorts:** KC1 has `2,109` modules (`1,687` development, `422` final holdout); JM1 has `10,885` modules (`8,707` development, `2,178` final holdout). Across both final holdouts (`2,600` modules), `7` frozen classifiers produce `18,200` predictions.
- **Classification Ranking (RQ1):** `M5_RandomForest` achieved final Average Precision (AP) of **`0.471181`** vs. **`0.154028`** prior baseline on KC1, and **`0.399130`** vs. **`0.193756`** on JM1.
- **20% LOC Whole-Module Review Effort (RQ3):** `RF Score / LOC` reached **`28/65`** (`43.08%`) vs. **`22/65`** (`33.85%`) for `smallest_first` on KC1, and **`154/422`** (`36.49%`) vs. **`141/422`** (`33.41%`) on JM1. Paired 1,000-draw group-bootstrap 95% intervals are **`+9.23 pp`** (`[−6.78, +26.32]`) on KC1 and **`+3.08 pp`** (`[−2.00, +8.02]`) on JM1—both include zero, so neither superiority nor equivalence over `smallest_first` is established.
- **Association Rule Mining (RQ2):** Apriori and FP-Growth achieved 100% frequent-itemset parity across all 20 development folds; frozen rules transferred with lift `2.1641` on KC1 (`15/45 = 33.33%`) and `1.9456` on JM1 (`144/382 = 37.70%`).
- **Evaluation Disclosure:** During final evaluation, KC1 was scored across prior attempts that failed later on JM1; attempt state was reset between runs while recorded model choices, thresholds, and splits remained fixed. A same-workspace replay matched 8 CSVs per project without PR/ROC curves and was not retained, so independent clean scoring reproduction remains unverified.

| Final Evaluation AP Comparison | Final Whole-Module 20% LOC Effort Curves |
| :---: | :---: |
| ![Final Evaluation Average Precision Comparison](docs/academic/handoff/figures/fig1_final_model_ap_comparison.png) | ![Final Whole-Module Review Effort Curves](docs/academic/handoff/figures/fig2_final_effort_curves.png) |
| *Final Average Precision across all seven frozen classifiers vs. prior baseline on KC1 and JM1.* | *Whole-module prefix recall from 0% to 100% LOC with the 20% budget marker.* |

### Study Documentation & Static Results

- **Clean-Clone Static Results:** [Static Aggregate Results](docs/academic/RESULTS.md) (built from versioned CSVs and figures; requires no SQLite warehouses)
- **Study Overview & Handoff:** [Academic Status](docs/academic/STATUS.md) · [Handoff Index](docs/academic/handoff/README.md) · [Evidence Register](docs/academic/EVIDENCE.md) · [Decision Log](docs/academic/DECISIONS.md)
- **Data & Protocol:** [Dataset Provenance](docs/academic/DATASETS.md) · [Data Dictionary](docs/academic/DATA_DICTIONARY.md) · [Data Quality Audit](docs/academic/DATA_QUALITY.md) · [Experimental Protocol](docs/academic/PROTOCOL.md) · [Preprocessing](docs/academic/PREPROCESSING.md) · [Final Freeze](docs/academic/FINAL_FREEZE.md)
- **Experiments & Analysis:** [Model Comparison](docs/academic/MODEL_COMPARISON.md) · [Association Rules](docs/academic/ASSOCIATION_RULES.md) · [Review Effort & TreeSHAP](docs/academic/REVIEW_EFFORT_AND_SHAP.md) · [Exploratory Clustering](docs/academic/CLUSTERING.md)
- **Platform & Demo:** [Warehouse & Read-Only API](docs/academic/WAREHOUSE_AND_API.md) · [Research Dashboard](docs/academic/DASHBOARD.md) · [Offline Demo Guide](docs/academic/handoff/OFFLINE_DEMO_GUIDE.md)

---

## Clean Clone vs. Privately Populated Demo

Raw ARFF files, run directories (`research/runs/`), and the two SQLite analytical warehouses (`research_warehouse.sqlite3` and `final_test_warehouse.sqlite3`) are intentionally excluded from public Git.

| Capability | Public Clean Clone | Privately Populated Demo (With Local Warehouses) |
| :--- | :--- | :--- |
| **Static AST Scanner & Scorecard** | Works out of the box | Works out of the box |
| **Fixture Benchmarks Demo** | Works out of the box (synthetic 9-feature demo) | Works out of the box |
| **Static Aggregate Study Results** | Viewable in [docs/academic/RESULTS.md](docs/academic/RESULTS.md) | Viewable in [docs/academic/RESULTS.md](docs/academic/RESULTS.md) |
| **Live Research Dashboard (`/api/v1/research/*`)** | Returns an explicit `unavailable` evidence state (never substitutes fixtures) | Serves verified `dev-v1` and `phase11-final-v1` views read-only |

---

## Quickstart (Windows PowerShell)

Tested on **Windows 11 / PowerShell**, **Python 3.12**, and **Node.js 20**.

### 1. Backend

```powershell
git clone https://github.com/farazrasul0-cmd/CodeSentinel-AI.git
cd CodeSentinel-AI\backend

python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -c constraints-py312.txt -r requirements.txt -r requirements-dev.txt

python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 2. Frontend (New PowerShell Terminal)

```powershell
cd CodeSentinel-AI\frontend
npm ci
npm run dev
```

Open **`http://localhost:5173`** in your browser (`http://127.0.0.1:8000/docs` for OpenAPI).

### Troubleshooting

- **Research tab shows unavailable evidence on a clean clone:** This is expected because the SQLite warehouses are not committed. Inspect [docs/academic/RESULTS.md](docs/academic/RESULTS.md) or point `CODESENTINEL_RESEARCH_DB_PATH` / `CODESENTINEL_FINAL_RESEARCH_DB_PATH` to authorized local read-only copies per [OFFLINE_DEMO_GUIDE.md](docs/academic/handoff/OFFLINE_DEMO_GUIDE.md).
- **`ModuleNotFoundError: No module named 'matplotlib'` when running `research/tests`:** Install `requirements-dev.txt` (`pip install -c constraints-py312.txt -r requirements.txt -r requirements-dev.txt`).
- **Docker Compose (optional):** `docker compose up -d --build` (FastAPI `:8000`, Vite `:5173`, Qdrant `:6333`).

---

## Architecture

```mermaid
flowchart LR
    subgraph Input["1. Ingestion"]
        Repo["Git Repo / Local Code"]
    end

    subgraph Analysis["2. Analysis Engines"]
        AST["AST Security Scanner<br/>(CWE-89, 78, 502, 798, 327)"]
        Metrics["Code Metrics Engine<br/>(McCabe, Halstead, SLOC)"]
        Tarjan["Architecture Engine<br/>(Tarjan's SCC for Cycles)"]
        ML["ML Defect Engine<br/>(Random Forest + TreeSHAP)"]
        Filter["Context Filter<br/>(Fixture & Mock Suppression)"]
    end

    subgraph Output["3. Output & Delivery"]
        RQI["Quality Scorecard<br/>(0–100 RQI)"]
        SARIF["SARIF v2.1.0<br/>(GitHub Code Scanning)"]
        UI["Web Dashboard<br/>(React + Research Views)"]
        PR["PR Review Bot<br/>(Inline Diffs & Comments)"]
    end

    Repo --> AST & Metrics & Tarjan
    Metrics --> ML
    AST & ML --> Filter
    Filter & Tarjan --> RQI
    RQI --> SARIF & UI & PR
```

## How Scoring Works

The Repository Quality Index (RQI) is a heuristic weighted score: Security 35%, Maintainability 30%, Architecture 20%, and Testing 15% (using file names and relative size as proxies rather than executed coverage). The bundled scanner model (`ml_engine/models/defect_model_v1.joblib`) is a synthetic nine-feature demonstration; keep it separate from the 21-feature study. See [EVIDENCE.md](docs/academic/EVIDENCE.md).

## API Usage

```powershell
# Health check
curl.exe -s http://127.0.0.1:8000/api/v1/health

# Research warehouse status (reports unavailable on clean clone without DBs)
curl.exe -s http://127.0.0.1:8000/api/v1/research/collections
```

---

## Running Tests & Checks

From the repository root (with your Python 3.12 environment active):

```powershell
ruff check backend ml_engine research
```

From `backend\`:

```powershell
python -m mypy app
python -m mypy --follow-imports=silent ../ml_engine/research
python -m pytest -v tests/unit tests/integration ../research/tests
```

From `frontend\`:

```powershell
npm ci
npm run typecheck
npm run test:run
npm run build
```

---

## License

Distributed under the [MIT License](LICENSE).
