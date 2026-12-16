<div align="center">

# CodeSentinel

**A modern code quality and security analysis platform combining static AST checks, ML defect risk prediction, and PR review.**

[![Python](https://img.shields.io/badge/python-3.12-387baf?style=flat-square)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?style=flat-square)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/react-18-61dafb?style=flat-square&logo=react&logoColor=black)](https://react.dev)
[![TypeScript](https://img.shields.io/badge/typescript-5.2-3178c6?style=flat-square)](https://www.typescriptlang.org)
[![SARIF](https://img.shields.io/badge/SARIF-v2.1.0-orange?style=flat-square)](https://docs.oasis-open.org/sarif/sarif/v2.1.0/sarif-v2.1.0.html)
[![License](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](LICENSE)

<br/>

[Overview](#overview) • [Features](#key-features) • [Quickstart](#quickstart) • [Architecture](#architecture) • [Scoring Model](#how-scoring-works) • [Benchmarks](#benchmarks--evaluation) • [API Usage](#api-usage)

</div>

---

## Overview

Static analysis tools often flood engineering teams with hundreds of low-priority warnings, while pure LLM reviewers can miss project-wide context or hallucinate syntax.

**CodeSentinel** takes a pragmatic, hybrid approach:

1. **Static AST Analysis**: Deterministic checks for common security vulnerabilities (SQL injection, command execution, hardcoded secrets) and maintainability metrics (McCabe cyclomatic complexity, Halstead volume).
2. **Defect Risk Scoring**: A synthetic Random Forest demonstration with uncalibrated file scores.
3. **Context-Aware Filtering**: Differentiates production code from test fixtures, unit mocks, and dummy keys using heuristic review rules.
4. **Unified Scorecard**: Summarizes repository health into a 0–100 **Repository Quality Index (RQI)** across Security, Maintainability, Architecture, and test file presence.

---

## Key Features

- **AST Security Scanning**: Catches critical flaws including SQL injection (`CWE-89`), OS command execution (`CWE-78`), unsafe deserialization (`CWE-502`), hardcoded credentials (`CWE-798`), and broken cryptography (`CWE-327`).
- **Defect Prediction with Explainability**: TreeSHAP attributes the raw demo class score to nine file metrics. These associations do not establish causation.
- **Noise Reduction**: Uses heuristic fixture markers and review decisions. False alarms and missed issues remain possible.
- **Circular Dependency Detection**: Analyzes module import graphs using Tarjan's Strongly Connected Components (SCC) algorithm to flag tight architectural coupling and import loops.
- **GitHub & CI/CD Ready**: Exports standard **OASIS SARIF v2.1.0** reports for direct ingestion into GitHub Advanced Security code scanning, plus PR-ready Markdown summaries and printable HTML reports.
- **Zero-Dependency Local Mode**: Runs out of the box with SQLite (WAL mode) and local in-memory embeddings—no Docker or cloud accounts required. Or scale up with the included multi-container Docker Compose stack.

---

## Quickstart

### Option 1: Docker Compose (Full Stack)

Clone the repository and spin up all services:

```bash
git clone https://github.com/farazrasul0-cmd/CodeSentinel-AI.git
cd CodeSentinel-AI

docker compose up -d --build
```

Services will be available at:
- **Web Dashboard**: [http://localhost:5173](http://localhost:5173)
- **FastAPI Backend & Interactive Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **Qdrant Vector DB**: `localhost:6333`

To stop:
```bash
docker compose down
```

---

### Option 2: Local Development (Standalone)

You can run CodeSentinel locally using SQLite and in-memory search without running PostgreSQL or Redis.

#### 1. Backend
```bash
cd backend

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate    # On Windows: .\.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt

# Start the FastAPI server
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

#### 2. Frontend
```bash
cd frontend

npm install
npm run dev
```

Open **`http://localhost:5173`** in your browser.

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
        UI["Web Dashboard<br/>(React + Recharts Radar)"]
        PR["PR Review Bot<br/>(Inline Diffs & Comments)"]
    end

    Repo --> AST & Metrics & Tarjan
    Metrics --> ML
    AST & ML --> Filter
    Filter & Tarjan --> RQI
    RQI --> SARIF & UI & PR
```

### Component Summary

| Component | Stack | Role |
| :--- | :--- | :--- |
| **API Gateway** | FastAPI, Pydantic v2 | REST endpoints, SSE event streams, security webhooks |
| **Frontend** | React 18, TypeScript, Tailwind CSS, Vite | Live scorecard, 5-axis radar chart, PR diff viewer |
| **Task Queue** | Celery, Redis | Background repository cloning, AST traversal, and ML scoring |
| **Database** | PostgreSQL 16 / SQLite (WAL) | Scan history, file metrics, vulnerabilities, and quality scores |
| **Vector Search** | Qdrant / Local In-Memory | Code chunk embeddings for semantic retrieval |
| **ML Engine** | Scikit-Learn, TreeSHAP | Demo risk scoring and feature attribution |

---

## How Scoring Works

The Repository Quality Index is a project heuristic. Security contributes 35%, maintainability 30%, architecture 20% and testing 15%. Testing uses file names and relative size as proxies. The scanner does not measure executed test coverage. The API reports one decimal place.

The stored scan captures the original review state. The live scorecard and exports use current review decisions. Historical summaries retain their original values. See the [scoring contract and evidence register](docs/academic/EVIDENCE.md).

## Benchmarks & Evaluation

**Fixture Benchmarks** shows hand-authored labels. The oracle sorts by known defects per declared source line and counts complete files within a 20% line budget. This illustrates label concentration only. Detection comparisons, random review results, suppression rates and empirical performance are unavailable.

The bundled model is a synthetic demonstration with incomplete historical provenance. The API retains legacy probability field names for compatibility. Treat their values as uncalibrated scores. Keep the shipped model in place. Starting the scanner never fits a replacement.

## API Usage

The FastAPI backend provides an interactive OpenAPI reference at `/docs` (and `/redoc`).

```bash
# 1. Health check
curl -s http://localhost:8000/api/v1/health

# 2. Onboard a repository
curl -X POST http://localhost:8000/api/v1/repositories/onboard \
  -H "Content-Type: application/json" \
  -d '{"url": "https://github.com/fastapi/fastapi", "default_branch": "master"}'

# 3. Trigger an analysis scan
curl -X POST http://localhost:8000/api/v1/analysis/trigger \
  -H "Content-Type: application/json" \
  -d '{"repository_id": "<REPO_ID>", "branch": "master"}'

# 4. Stream real-time progress via Server-Sent Events (SSE)
curl -N http://localhost:8000/api/v1/events/sse/jobs/<JOB_ID>

# 5. Export an OASIS SARIF v2.1.0 report
curl -s http://localhost:8000/api/v1/reports/<REPORT_ID>/export/sarif -o report.sarif
```

---

## Project Structure

```
.
├── backend/                  # FastAPI service and analysis pipeline
│   ├── app/
│   │   ├── api/v1/           # API endpoints (health, repos, analysis, reports, benchmarks)
│   │   ├── core/             # App config, database session, sandbox limits
│   │   ├── domain/           # SQLAlchemy models and Pydantic schemas
│   │   ├── services/         # AST parser, static analyzer, scoring engine, SARIF exporter
│   │   └── workers/          # Celery async background tasks
│   └── tests/                # Automated pytest test suite (72 tests)
├── frontend/                 # React 18 + Vite + TypeScript dashboard
│   ├── src/
│   │   ├── components/       # Radar chart, file heatmap, diff viewer, benchmark modal
│   │   ├── hooks/            # TanStack Query hooks & SSE listeners
│   │   └── pages/            # Scanner dashboard, live scorecard, review views
├── ml_engine/                # Defect risk classifier & explainability
│   ├── models/               # Trained Random Forest model
│   ├── extractors/           # Software metric extraction (McCabe, Halstead)
│   └── explainers/           # TreeSHAP feature importance attribution
├── docker-compose.yml        # 6-service Docker Compose configuration
└── README.md
```

---

## Running Tests & Checks

```bash
# Backend test suite (72 tests)
cd backend
pytest -v

# Code style and static type checking
ruff check app ../ml_engine
mypy app

# Frontend type checking and unit tests
cd ../frontend
npm run typecheck
npm run test:run
```

---

## Contributing

Contributions, feedback, and issue reports are welcome. Please feel free to open an issue or submit a pull request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feat/my-feature`)
3. Run tests (`pytest && npm run test:run`)
4. Commit your changes (`git commit -m 'feat: add my feature'`)
5. Push to the branch (`git push origin feat/my-feature`)
6. Open a Pull Request

---

## License

Distributed under the [MIT License](LICENSE).
