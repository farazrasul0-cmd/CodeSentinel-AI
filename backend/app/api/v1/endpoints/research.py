"""Read-only FastAPI endpoints for the Phase 09 SQLite research analytical warehouse."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, cast

from fastapi import APIRouter, Depends, HTTPException, Query

from app.schemas.research import (
    ClassificationCurvesResponse,
    ClustersResponse,
    CollectionsListResponse,
    EffortResponse,
    ExplanationsResponse,
    ModelComparisonResponse,
    ModelFoldsResponse,
    OofPredictionsResponse,
    ProvenanceResponse,
    RulesResponse,
)

EXPECTED_SCHEMA_VERSION = "research-warehouse-v1.1"
ALLOWED_PROTOCOLS = frozenset({"group_cv", "conventional_cv"})
ALLOWED_MODEL_SORT = frozenset(
    {
        "rank_by_mean_ap",
        "average_precision_mean",
        "pooled_average_precision",
        "f1_mean",
        "pooled_f1",
        "recall_mean",
        "model_id",
    }
)
ALLOWED_POLICIES = frozenset(
    {
        "rf_score_per_loc",
        "rf_raw_score",
        "smallest_first",
        "largest_first",
        "random_baseline",
    }
)
ALLOWED_CURVE_TYPES = frozenset({"pr", "roc"})

router = APIRouter(prefix="/research", tags=["Research"])


def get_research_db_path() -> Path:
    """Resolve the read-only SQLite warehouse path without creating any file."""
    override = os.environ.get("CODESENTINEL_RESEARCH_DB_PATH")
    if override:
        return Path(override)
    repo_root = Path(__file__).resolve().parents[5]
    return repo_root / "research" / "warehouse" / "research_warehouse.sqlite3"


def _open_readonly_db(db_path: Path) -> sqlite3.Connection:
    if not db_path.is_file():
        raise HTTPException(
            status_code=503,
            detail={
                "error": "research_store_unavailable",
                "message": "Research analytical store is not available.",
            },
        )
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON;")
        row = conn.execute("SELECT schema_version FROM schema_metadata LIMIT 1").fetchone()
    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "incompatible_research_schema",
                "message": f"Research store could not be verified: {exc}",
            },
        ) from exc
    if row is None or row["schema_version"] != EXPECTED_SCHEMA_VERSION:
        conn.close()
        raise HTTPException(
            status_code=503,
            detail={
                "error": "incompatible_research_schema",
                "message": "Research store schema version is incompatible.",
            },
        )
    return conn


def _get_collection_or_404(conn: sqlite3.Connection, collection_id: str) -> sqlite3.Row:
    row = conn.execute(
        """SELECT collection_id, collection_version, status, evidence_scope,
                  holdout_excluded, has_clustering, manifest_sha256, created_at, description
           FROM dim_collections
           WHERE collection_id = ? AND status = 'completed'""",
        (collection_id,),
    ).fetchone()
    if row is None:
        raise HTTPException(
            status_code=404,
            detail={
                "error": "collection_not_found",
                "collection_id": collection_id,
            },
        )
    return cast(sqlite3.Row, row)


def _validate_dataset_filter(
    conn: sqlite3.Connection, collection_id: str, dataset_id: str | None
) -> str | None:
    if dataset_id is None:
        return None
    ds_rows = conn.execute(
        "SELECT dataset_id FROM dim_datasets WHERE collection_id = ?",
        (collection_id,),
    ).fetchall()
    allowed = {r["dataset_id"] for r in ds_rows}
    if dataset_id not in allowed:
        raise HTTPException(
            status_code=400,
            detail={"error": "invalid_filter", "field": "dataset_id", "allowed": sorted(allowed)},
        )
    return dataset_id


def _validate_protocol_filter(protocol_id: str | None) -> str | None:
    if protocol_id is None:
        return None
    if protocol_id not in ALLOWED_PROTOCOLS:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "invalid_filter",
                "field": "protocol_id",
                "allowed": sorted(ALLOWED_PROTOCOLS),
            },
        )
    return protocol_id


@router.get("/collections", response_model=CollectionsListResponse)
def list_collections(
    db_path: Path = Depends(get_research_db_path),
) -> dict[str, Any]:
    """List completed, verified development research collections."""
    conn = _open_readonly_db(db_path)
    try:
        cols = conn.execute(
            """SELECT collection_id, collection_version, status, evidence_scope,
                      holdout_excluded, has_clustering, manifest_sha256, created_at, description
               FROM dim_collections
               WHERE status = 'completed'
               ORDER BY created_at DESC, collection_id ASC"""
        ).fetchall()
        items: list[dict[str, Any]] = []
        for c in cols:
            runs = conn.execute(
                """SELECT stage, run_id, manifest_filename, manifest_sha256, status,
                          code_revision, source_digest, supersedes_run_id,
                          source_oof_run_id, reused_shap_from_run_id, config_sha256, created_at
                   FROM dim_component_runs
                   WHERE collection_id = ?
                   ORDER BY stage ASC""",
                (c["collection_id"],),
            ).fetchall()
            items.append(
                {
                    "collection_id": c["collection_id"],
                    "collection_version": c["collection_version"],
                    "status": c["status"],
                    "evidence_scope": c["evidence_scope"],
                    "holdout_excluded": bool(c["holdout_excluded"]),
                    "has_clustering": bool(c["has_clustering"]),
                    "manifest_sha256": c["manifest_sha256"],
                    "created_at": c["created_at"],
                    "description": c["description"],
                    "component_runs": [dict(r) for r in runs],
                }
            )
        return {"schema_version": EXPECTED_SCHEMA_VERSION, "collections": items}
    finally:
        conn.close()


@router.get("/collections/{collection_id}/provenance", response_model=ProvenanceResponse)
def get_collection_provenance(
    collection_id: str,
    db_path: Path = Depends(get_research_db_path),
) -> dict[str, Any]:
    """Return dataset provenance, cohort totals, audit counts, and component run digests."""
    conn = _open_readonly_db(db_path)
    try:
        col = _get_collection_or_404(conn, collection_id)
        runs = conn.execute(
            """SELECT stage, run_id, manifest_filename, manifest_sha256, status,
                      code_revision, source_digest, supersedes_run_id,
                      source_oof_run_id, reused_shap_from_run_id, config_sha256, created_at
               FROM dim_component_runs
               WHERE collection_id = ?
               ORDER BY stage ASC""",
            (collection_id,),
        ).fetchall()
        datasets = conn.execute(
            """SELECT dataset_id, dataset_name, openml_id, dataset_version, raw_sha256,
                      raw_row_count, valid_row_count, dev_row_count, dev_positive_count,
                      dev_group_count, holdout_locked_row_count,
                      partition_manifest_git_sha256, partition_manifest_disk_sha256,
                      protocol_sha256, audit_missing_cells, audit_repeated_group_rows,
                      audit_conflicting_groups, audit_availability_reason
               FROM dim_datasets
               WHERE collection_id = ?
               ORDER BY dataset_id ASC""",
            (collection_id,),
        ).fetchall()
        protocols = conn.execute(
            """SELECT protocol_id, protocol_sha256, is_primary, description
               FROM dim_protocols
               WHERE collection_id = ?
               ORDER BY is_primary DESC, protocol_id ASC""",
            (collection_id,),
        ).fetchall()
        digests = conn.execute(
            """SELECT stage, run_id, relative_path, sha256, byte_size
               FROM dim_artifact_digests
               WHERE collection_id = ?
               ORDER BY stage ASC, relative_path ASC""",
            (collection_id,),
        ).fetchall()
        return {
            "collection_id": col["collection_id"],
            "evidence_scope": col["evidence_scope"],
            "holdout_excluded": bool(col["holdout_excluded"]),
            "has_clustering": bool(col["has_clustering"]),
            "component_runs": [dict(r) for r in runs],
            "datasets": [dict(d) for d in datasets],
            "protocols": [
                {**dict(p), "is_primary": bool(p["is_primary"])} for p in protocols
            ],
            "artifact_digests": [dict(a) for a in digests],
        }
    finally:
        conn.close()


@router.get("/collections/{collection_id}/models/comparison", response_model=ModelComparisonResponse)
def get_model_comparison(
    collection_id: str,
    dataset_id: str | None = Query(default=None),
    protocol_id: str | None = Query(default=None),
    model_id: str | None = Query(default=None),
    sort_by: str = Query(default="rank_by_mean_ap"),
    db_path: Path = Depends(get_research_db_path),
) -> dict[str, Any]:
    """Return Phase 05 model comparison summaries, pooled counts, and RQ5 protocol deltas."""
    if sort_by not in ALLOWED_MODEL_SORT:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "invalid_sort",
                "field": "sort_by",
                "allowed": sorted(ALLOWED_MODEL_SORT),
            },
        )
    conn = _open_readonly_db(db_path)
    try:
        col = _get_collection_or_404(conn, collection_id)
        _validate_dataset_filter(conn, collection_id, dataset_id)
        _validate_protocol_filter(protocol_id)

        clauses = ["s.collection_id = ?"]
        params: list[Any] = [collection_id]
        if dataset_id is not None:
            clauses.append("s.dataset_id = ?")
            params.append(dataset_id)
        if protocol_id is not None:
            clauses.append("s.protocol_id = ?")
            params.append(protocol_id)
        if model_id is not None:
            clauses.append("s.model_id = ?")
            params.append(model_id)

        order_dir = "ASC" if sort_by in {"rank_by_mean_ap", "model_id"} else "DESC"
        sql = f"""
            SELECT s.*, r.sum_tp, r.sum_fp, r.sum_tn, r.sum_fn,
                   r.recomputed_pooled_precision, r.recomputed_pooled_recall
            FROM fact_model_summaries s
            JOIN vw_model_comparison_rollup r
              ON s.collection_id = r.collection_id
             AND s.run_id = r.run_id
             AND s.dataset_id = r.dataset_id
             AND s.protocol_id = r.protocol_id
             AND s.model_id = r.model_id
            WHERE {' AND '.join(clauses)}
            ORDER BY s.dataset_id ASC, s.protocol_id ASC, s.{sort_by} {order_dir}, s.model_id ASC
        """
        summaries = [dict(r) for r in conn.execute(sql, params).fetchall()]

        rq5_clauses = ["collection_id = ?"]
        rq5_params: list[Any] = [collection_id]
        if dataset_id is not None:
            rq5_clauses.append("dataset_id = ?")
            rq5_params.append(dataset_id)
        if model_id is not None:
            rq5_clauses.append("model_id = ?")
            rq5_params.append(model_id)
        rq5_rows = [
            dict(r)
            for r in conn.execute(
                f"""SELECT * FROM fact_protocol_comparison
                    WHERE {' AND '.join(rq5_clauses)}
                    ORDER BY dataset_id ASC, model_id ASC""",
                rq5_params,
            ).fetchall()
        ]
        return {
            "collection_id": col["collection_id"],
            "evidence_scope": col["evidence_scope"],
            "units": {"metrics": "ratio_0_to_1", "delta_pp": "percentage_points"},
            "summaries": summaries,
            "protocol_comparison_rq5": rq5_rows,
        }
    finally:
        conn.close()


@router.get("/collections/{collection_id}/models/folds", response_model=ModelFoldsResponse)
def get_model_folds(
    collection_id: str,
    dataset_id: str | None = Query(default=None),
    protocol_id: str | None = Query(default=None),
    model_id: str | None = Query(default=None),
    fold: int | None = Query(default=None, ge=0),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db_path: Path = Depends(get_research_db_path),
) -> dict[str, Any]:
    """Return paginated fold-level model metrics and confusion counts."""
    conn = _open_readonly_db(db_path)
    try:
        col = _get_collection_or_404(conn, collection_id)
        _validate_dataset_filter(conn, collection_id, dataset_id)
        _validate_protocol_filter(protocol_id)

        clauses = ["collection_id = ?"]
        params: list[Any] = [collection_id]
        if dataset_id is not None:
            clauses.append("dataset_id = ?")
            params.append(dataset_id)
        if protocol_id is not None:
            clauses.append("protocol_id = ?")
            params.append(protocol_id)
        if model_id is not None:
            clauses.append("model_id = ?")
            params.append(model_id)
        if fold is not None:
            clauses.append("fold = ?")
            params.append(fold)

        where_sql = " AND ".join(clauses)
        total = conn.execute(
            f"SELECT COUNT(*) FROM fact_model_fold_metrics WHERE {where_sql}",
            params,
        ).fetchone()[0]
        rows = [
            dict(r)
            for r in conn.execute(
                f"""SELECT * FROM fact_model_fold_metrics
                    WHERE {where_sql}
                    ORDER BY dataset_id ASC, protocol_id ASC, model_id ASC, fold ASC
                    LIMIT ? OFFSET ?""",
                [*params, limit, offset],
            ).fetchall()
        ]
        return {
            "collection_id": col["collection_id"],
            "evidence_scope": col["evidence_scope"],
            "total": total,
            "limit": limit,
            "offset": offset,
            "folds": rows,
        }
    finally:
        conn.close()


@router.get("/collections/{collection_id}/models/curves", response_model=ClassificationCurvesResponse)
def get_classification_curves(
    collection_id: str,
    dataset_id: str | None = Query(default=None),
    protocol_id: str | None = Query(default=None),
    model_id: str | None = Query(default=None),
    curve_type: str | None = Query(default=None),
    db_path: Path = Depends(get_research_db_path),
) -> dict[str, Any]:
    """Return PR and ROC curve coordinates."""
    if curve_type is not None and curve_type not in ALLOWED_CURVE_TYPES:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "invalid_filter",
                "field": "curve_type",
                "allowed": sorted(ALLOWED_CURVE_TYPES),
            },
        )
    conn = _open_readonly_db(db_path)
    try:
        col = _get_collection_or_404(conn, collection_id)
        _validate_dataset_filter(conn, collection_id, dataset_id)
        _validate_protocol_filter(protocol_id)

        clauses = ["collection_id = ?"]
        params: list[Any] = [collection_id]
        if dataset_id is not None:
            clauses.append("dataset_id = ?")
            params.append(dataset_id)
        if protocol_id is not None:
            clauses.append("protocol_id = ?")
            params.append(protocol_id)
        if model_id is not None:
            clauses.append("model_id = ?")
            params.append(model_id)
        if curve_type is not None:
            clauses.append("curve_type = ?")
            params.append(curve_type)

        rows = [
            dict(r)
            for r in conn.execute(
                f"""SELECT dataset_id, protocol_id, model_id, curve_type, point_index, x_val, y_val
                    FROM fact_classification_curves
                    WHERE {' AND '.join(clauses)}
                    ORDER BY dataset_id ASC, protocol_id ASC, model_id ASC, curve_type ASC, point_index ASC""",
                params,
            ).fetchall()
        ]
        return {
            "collection_id": col["collection_id"],
            "evidence_scope": col["evidence_scope"],
            "points": rows,
        }
    finally:
        conn.close()


@router.get("/collections/{collection_id}/models/oof", response_model=OofPredictionsResponse)
def get_oof_predictions(
    collection_id: str,
    dataset_id: str | None = Query(default=None),
    protocol_id: str | None = Query(default=None),
    model_id: str | None = Query(default=None),
    fold: int | None = Query(default=None, ge=0),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db_path: Path = Depends(get_research_db_path),
) -> dict[str, Any]:
    """Return bounded paginated out-of-fold predictions."""
    conn = _open_readonly_db(db_path)
    try:
        col = _get_collection_or_404(conn, collection_id)
        _validate_dataset_filter(conn, collection_id, dataset_id)
        _validate_protocol_filter(protocol_id)

        clauses = ["collection_id = ?"]
        params: list[Any] = [collection_id]
        if dataset_id is not None:
            clauses.append("dataset_id = ?")
            params.append(dataset_id)
        if protocol_id is not None:
            clauses.append("protocol_id = ?")
            params.append(protocol_id)
        if model_id is not None:
            clauses.append("model_id = ?")
            params.append(model_id)
        if fold is not None:
            clauses.append("fold = ?")
            params.append(fold)

        where_sql = " AND ".join(clauses)
        total = conn.execute(
            f"SELECT COUNT(*) FROM fact_oof_predictions WHERE {where_sql}",
            params,
        ).fetchone()[0]
        rows = [
            {**dict(r), "train_group_overlap": bool(r["train_group_overlap"])}
            for r in conn.execute(
                f"""SELECT dataset_id, row_id, group_id, fold, model_id, protocol_id,
                           true_target, pred_target, positive_score, score_type, train_group_overlap
                    FROM fact_oof_predictions
                    WHERE {where_sql}
                    ORDER BY dataset_id ASC, protocol_id ASC, model_id ASC, fold ASC, row_id ASC
                    LIMIT ? OFFSET ?""",
                [*params, limit, offset],
            ).fetchall()
        ]
        return {
            "collection_id": col["collection_id"],
            "evidence_scope": col["evidence_scope"],
            "total": total,
            "limit": limit,
            "offset": offset,
            "predictions": rows,
        }
    finally:
        conn.close()


@router.get("/collections/{collection_id}/rules", response_model=RulesResponse)
def get_rules(
    collection_id: str,
    dataset_id: str | None = Query(default=None),
    pattern_id: str | None = Query(default=None),
    fold: int | None = Query(default=None, ge=0),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db_path: Path = Depends(get_research_db_path),
) -> dict[str, Any]:
    """Return Phase 06 rule stability, shortlist, itemset parity, runtime, and fold evaluations."""
    conn = _open_readonly_db(db_path)
    try:
        col = _get_collection_or_404(conn, collection_id)
        _validate_dataset_filter(conn, collection_id, dataset_id)

        ds_clauses = ["collection_id = ?"]
        ds_params: list[Any] = [collection_id]
        if dataset_id is not None:
            ds_clauses.append("dataset_id = ?")
            ds_params.append(dataset_id)

        st_clauses = list(ds_clauses)
        st_params = list(ds_params)
        if pattern_id is not None:
            st_clauses.append("pattern_id = ?")
            st_params.append(pattern_id)

        stability = [
            dict(r)
            for r in conn.execute(
                f"""SELECT * FROM vw_rule_stability_rollup
                    WHERE {' AND '.join(st_clauses)}
                    ORDER BY dataset_id ASC, training_fold_count DESC, median_val_lift DESC, pattern_id ASC""",
                st_params,
            ).fetchall()
        ]
        shortlist = [
            {
                "dataset_id": r["dataset_id"],
                "shortlist_rank": r["shortlist_rank"],
                "pattern_id": r["pattern_id"],
                "details": json.loads(r["record_json"]),
            }
            for r in conn.execute(
                f"""SELECT dataset_id, shortlist_rank, pattern_id, record_json
                    FROM fact_rule_shortlist
                    WHERE {' AND '.join(ds_clauses)}
                    ORDER BY dataset_id ASC, shortlist_rank ASC""",
                ds_params,
            ).fetchall()
        ]
        parity = [
            {**dict(r), "exact_parity": bool(r["exact_parity"])}
            for r in conn.execute(
                f"""SELECT * FROM fact_itemset_parity
                    WHERE {' AND '.join(ds_clauses)}
                    ORDER BY dataset_id ASC, fold ASC""",
                ds_params,
            ).fetchall()
        ]
        runtime = [
            dict(r)
            for r in conn.execute(
                f"""SELECT * FROM fact_rule_runtime
                    WHERE {' AND '.join(ds_clauses)}
                    ORDER BY dataset_id ASC, fold ASC""",
                ds_params,
            ).fetchall()
        ]

        ev_clauses = list(st_clauses)
        ev_params = list(st_params)
        if fold is not None:
            ev_clauses.append("fold = ?")
            ev_params.append(fold)
        ev_where = " AND ".join(ev_clauses)
        ev_total = conn.execute(
            f"SELECT COUNT(*) FROM fact_rules_fold_evaluation WHERE {ev_where}",
            ev_params,
        ).fetchone()[0]
        fold_evals = [
            {**dict(r), "is_redundant": bool(r["is_redundant"])}
            for r in conn.execute(
                f"""SELECT * FROM fact_rules_fold_evaluation
                    WHERE {ev_where}
                    ORDER BY dataset_id ASC, fold ASC, pattern_id ASC, exact_rule_id ASC
                    LIMIT ? OFFSET ?""",
                [*ev_params, limit, offset],
            ).fetchall()
        ]

        return {
            "collection_id": col["collection_id"],
            "evidence_scope": col["evidence_scope"],
            "shortlist": shortlist,
            "stability": stability,
            "itemset_parity": parity,
            "runtime_summary": runtime,
            "fold_evaluations_total": ev_total,
            "fold_evaluations_limit": limit,
            "fold_evaluations_offset": offset,
            "fold_evaluations": fold_evals,
        }
    finally:
        conn.close()


@router.get("/collections/{collection_id}/effort", response_model=EffortResponse)
def get_effort(
    collection_id: str,
    dataset_id: str | None = Query(default=None),
    policy: str | None = Query(default=None),
    loc_fraction: float | None = Query(default=None, ge=0.0, le=1.0),
    db_path: Path = Depends(get_research_db_path),
) -> dict[str, Any]:
    """Return Phase 07 review-effort summaries, fold results, and 101-point curves."""
    if policy is not None and policy not in ALLOWED_POLICIES:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "invalid_filter",
                "field": "policy",
                "allowed": sorted(ALLOWED_POLICIES),
            },
        )
    conn = _open_readonly_db(db_path)
    try:
        col = _get_collection_or_404(conn, collection_id)
        _validate_dataset_filter(conn, collection_id, dataset_id)

        clauses = ["collection_id = ?"]
        params: list[Any] = [collection_id]
        if dataset_id is not None:
            clauses.append("dataset_id = ?")
            params.append(dataset_id)
        if policy is not None:
            clauses.append("policy = ?")
            params.append(policy)

        where_sql = " AND ".join(clauses)
        summaries = [
            dict(r)
            for r in conn.execute(
                f"""SELECT * FROM fact_effort_summaries
                    WHERE {where_sql}
                    ORDER BY dataset_id ASC, policy ASC""",
                params,
            ).fetchall()
        ]
        folds = [
            dict(r)
            for r in conn.execute(
                f"""SELECT * FROM fact_effort_fold_results
                    WHERE {where_sql}
                    ORDER BY dataset_id ASC, policy ASC, fold ASC""",
                params,
            ).fetchall()
        ]

        c_clauses = list(clauses)
        c_params = list(params)
        if loc_fraction is not None:
            c_clauses.append("ABS(loc_fraction - ?) < 1e-9")
            c_params.append(loc_fraction)
        curves = [
            dict(r)
            for r in conn.execute(
                f"""SELECT * FROM fact_effort_curves
                    WHERE {' AND '.join(c_clauses)}
                    ORDER BY dataset_id ASC, policy ASC, loc_fraction ASC""",
                c_params,
            ).fetchall()
        ]

        r_clauses = ["collection_id = ?"]
        r_params: list[Any] = [collection_id]
        if dataset_id is not None:
            r_clauses.append("dataset_id = ?")
            r_params.append(dataset_id)
        if loc_fraction is not None:
            r_clauses.append("ABS(loc_fraction - ?) < 1e-9")
            r_params.append(loc_fraction)
        rand_details = [
            dict(r)
            for r in conn.execute(
                f"""SELECT * FROM fact_random_fold_curve_details
                    WHERE {' AND '.join(r_clauses)}
                    ORDER BY dataset_id ASC, fold ASC, loc_fraction ASC""",
                r_params,
            ).fetchall()
        ]

        return {
            "collection_id": col["collection_id"],
            "evidence_scope": col["evidence_scope"],
            "units": {"budget_fraction": 0.20, "target_definition": "defective_modules"},
            "summaries": summaries,
            "fold_results": folds,
            "curves": curves,
            "random_fold_details": rand_details,
        }
    finally:
        conn.close()


@router.get("/collections/{collection_id}/explanations", response_model=ExplanationsResponse)
def get_explanations(
    collection_id: str,
    dataset_id: str | None = Query(default=None),
    db_path: Path = Depends(get_research_db_path),
) -> dict[str, Any]:
    """Return Phase 07 TreeSHAP global importance, fold importance, and local examples."""
    conn = _open_readonly_db(db_path)
    try:
        col = _get_collection_or_404(conn, collection_id)
        _validate_dataset_filter(conn, collection_id, dataset_id)

        clauses = ["collection_id = ?"]
        params: list[Any] = [collection_id]
        if dataset_id is not None:
            clauses.append("dataset_id = ?")
            params.append(dataset_id)
        where_sql = " AND ".join(clauses)

        global_imp = [
            dict(r)
            for r in conn.execute(
                f"""SELECT * FROM fact_shap_global_importance
                    WHERE {where_sql}
                    ORDER BY dataset_id ASC, rank ASC""",
                params,
            ).fetchall()
        ]
        fold_imp = [
            dict(r)
            for r in conn.execute(
                f"""SELECT * FROM fact_shap_fold_importance
                    WHERE {where_sql}
                    ORDER BY dataset_id ASC, fold ASC, feature_name ASC""",
                params,
            ).fetchall()
        ]
        examples = [
            {
                **{k: v for k, v in dict(r).items() if k != "shap_vector_json"},
                "shap_vector": json.loads(r["shap_vector_json"]),
            }
            for r in conn.execute(
                f"""SELECT * FROM fact_shap_local_examples
                    WHERE {where_sql}
                    ORDER BY dataset_id ASC, example_role ASC""",
                params,
            ).fetchall()
        ]
        return {
            "collection_id": col["collection_id"],
            "evidence_scope": col["evidence_scope"],
            "non_causal_note": "TreeSHAP attributions reflect model credit under collinearity and are not causal.",
            "global_importance": global_imp,
            "fold_importance": fold_imp,
            "local_examples": examples,
        }
    finally:
        conn.close()


@router.get("/collections/{collection_id}/clusters", response_model=ClustersResponse)
def get_clusters(
    collection_id: str,
    dataset_id: str | None = Query(default=None),
    include_pca: bool = Query(default=False),
    include_memberships: bool = Query(default=False),
    limit: int = Query(default=200, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db_path: Path = Depends(get_research_db_path),
) -> dict[str, Any]:
    """Return optional Phase 08 exploratory clustering sweeps, profiles, and PCA coords."""
    conn = _open_readonly_db(db_path)
    try:
        col = _get_collection_or_404(conn, collection_id)
        _validate_dataset_filter(conn, collection_id, dataset_id)

        if not bool(col["has_clustering"]):
            return {
                "collection_id": col["collection_id"],
                "evidence_scope": col["evidence_scope"],
                "available": False,
                "reason": "clustering_not_included_in_collection",
                "kmeans_by_k": [],
                "kmeans_per_fit": [],
                "dbscan_grid": [],
                "profiles": [],
                "pca_coords": [],
            }

        clauses = ["collection_id = ?"]
        params: list[Any] = [collection_id]
        if dataset_id is not None:
            clauses.append("dataset_id = ?")
            params.append(dataset_id)
        where_sql = " AND ".join(clauses)

        km_k = [
            {**dict(r), "all_seeds_valid": bool(r["all_seeds_valid"])}
            for r in conn.execute(
                f"SELECT * FROM fact_kmeans_by_k WHERE {where_sql} ORDER BY dataset_id ASC, k ASC",
                params,
            ).fetchall()
        ]
        km_fit = [
            {**dict(r), "collapsed": bool(r["collapsed"])}
            for r in conn.execute(
                f"SELECT * FROM fact_kmeans_per_fit WHERE {where_sql} ORDER BY dataset_id ASC, k ASC, seed ASC",
                params,
            ).fetchall()
        ]
        db_grid = [
            {
                **dict(r),
                "meets_coverage_threshold": bool(r["meets_coverage_threshold"]),
            }
            for r in conn.execute(
                f"""SELECT * FROM fact_dbscan_grid
                    WHERE {where_sql}
                    ORDER BY dataset_id ASC, min_samples ASC, eps_percentile ASC""",
                params,
            ).fetchall()
        ]
        profiles = [
            {
                **{k: v for k, v in dict(r).items() if k != "medians_json"},
                "is_noise": bool(r["is_noise"]),
                "medians": json.loads(r["medians_json"]),
            }
            for r in conn.execute(
                f"""SELECT * FROM fact_cluster_profiles
                    WHERE {where_sql}
                    ORDER BY dataset_id ASC, algorithm ASC, cluster_id ASC""",
                params,
            ).fetchall()
        ]
        pca_coords: list[dict[str, Any]] = []
        pca_total = 0
        if include_pca:
            pca_total = conn.execute(
                f"SELECT COUNT(*) FROM fact_cluster_pca_coords WHERE {where_sql}",
                params,
            ).fetchone()[0]
            pca_coords = [
                dict(r)
                for r in conn.execute(
                    f"""SELECT dataset_id, row_id, pc1, pc2, kmeans_cluster, dbscan_cluster
                        FROM fact_cluster_pca_coords
                        WHERE {where_sql}
                        ORDER BY dataset_id ASC, row_id ASC
                        LIMIT ? OFFSET ?""",
                    [*params, limit, offset],
                ).fetchall()
            ]
        membership_total = conn.execute(
            f"SELECT COUNT(*) FROM fact_cluster_memberships WHERE {where_sql}",
            params,
        ).fetchone()[0]
        memberships: list[dict[str, Any]] = []
        if include_memberships:
            memberships = [
                {**dict(r), "dbscan_is_qualified_main": bool(r["dbscan_is_qualified_main"])}
                for r in conn.execute(
                    f"""SELECT dataset_id, row_id, kmeans_k, kmeans_seed, kmeans_cluster,
                               dbscan_is_qualified_main, dbscan_cluster
                        FROM fact_cluster_memberships
                        WHERE {where_sql}
                        ORDER BY dataset_id ASC, row_id ASC
                        LIMIT ? OFFSET ?""",
                    [*params, limit, offset],
                ).fetchall()
            ]
        return {
            "collection_id": col["collection_id"],
            "evidence_scope": col["evidence_scope"],
            "available": True,
            "kmeans_by_k": km_k,
            "kmeans_per_fit": km_fit,
            "dbscan_grid": db_grid,
            "profiles": profiles,
            "pca_total": pca_total,
            "pca_coords": pca_coords,
            "membership_total": membership_total,
            "memberships": memberships,
        }
    finally:
        conn.close()
