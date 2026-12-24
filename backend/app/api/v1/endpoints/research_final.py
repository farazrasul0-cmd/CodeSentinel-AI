"""Read-only FastAPI endpoints for the Phase 11 final-holdout SQLite store."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

EXPECTED_FINAL_SCHEMA_VERSION = "final-test-warehouse-v1.0"
ALLOWED_DATASETS = {"kc1", "jm1"}

router = APIRouter(prefix="/research/final", tags=["Research Final"])


def get_final_db_path() -> Path:
    override = os.environ.get("CODESENTINEL_FINAL_RESEARCH_DB_PATH")
    if override:
        return Path(override)
    repo_root = Path(__file__).resolve().parents[4]
    return repo_root / "research" / "warehouse" / "final_test_warehouse.sqlite3"


def _open_readonly_final_db(db_path: Path) -> sqlite3.Connection:
    if not db_path.exists():
        raise HTTPException(
            status_code=503,
            detail={
                "error": "final_research_store_unavailable",
                "message": "Phase 11 final test analytical store is not available.",
            },
        )
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
        row = conn.execute(
            "SELECT value FROM schema_metadata WHERE key = 'schema_version'"
        ).fetchone()
    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "incompatible_final_schema",
                "message": f"Final research store could not be verified: {exc}",
            },
        ) from exc

    if row is None or row["value"] != EXPECTED_FINAL_SCHEMA_VERSION:
        conn.close()
        raise HTTPException(
            status_code=503,
            detail={
                "error": "incompatible_final_schema",
                "message": "Final research store schema version is incompatible.",
            },
        )
    return conn


@router.get("/summary")
def get_final_summary(
    dataset_id: str = Query(default="kc1"),
    db_path: Path = Depends(get_final_db_path),
) -> dict[str, Any]:
    ds = dataset_id.strip().lower()
    if ds not in ALLOWED_DATASETS:
        raise HTTPException(status_code=400, detail=f"Unsupported dataset_id: {dataset_id}")

    conn = _open_readonly_final_db(db_path)
    try:
        run_row = conn.execute(
            "SELECT * FROM final_runs WHERE status = 'completed' AND evidence_scope = 'final_holdout' ORDER BY created_at_utc DESC LIMIT 1"
        ).fetchone()
        if run_row is None:
            raise HTTPException(
                status_code=503,
                detail="No completed final_holdout run available in final warehouse.",
            )
        run_id = str(run_row["run_id"])
        models = [
            {**dict(r), "is_selected_model": bool(r["is_selected_model"])}
            for r in conn.execute(
                "SELECT * FROM final_model_metrics WHERE run_id = ? AND dataset_id = ? ORDER BY average_precision DESC, model_id ASC",
                (run_id, ds),
            ).fetchall()
        ]
        rules = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM final_rule_results WHERE run_id = ? AND dataset_id = ? ORDER BY shortlist_rank ASC",
                (run_id, ds),
            ).fetchall()
        ]
        effort_summaries = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM final_effort_summary WHERE run_id = ? AND dataset_id = ?",
                (run_id, ds),
            ).fetchall()
        ]
        effort_curves = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM final_effort_curves WHERE run_id = ? AND dataset_id = ? ORDER BY policy ASC, loc_fraction ASC",
                (run_id, ds),
            ).fetchall()
        ]
        bootstrap = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM final_bootstrap_summary WHERE run_id = ? AND dataset_id = ?",
                (run_id, ds),
            ).fetchall()
        ]
        return {
            "schema_version": EXPECTED_FINAL_SCHEMA_VERSION,
            "evidence_scope": "final_holdout",
            "dataset_id": ds,
            "run_meta": dict(run_row),
            "models": models,
            "rules": rules,
            "effort_summaries": effort_summaries,
            "effort_curves": effort_curves,
            "bootstrap": bootstrap,
        }
    finally:
        conn.close()
