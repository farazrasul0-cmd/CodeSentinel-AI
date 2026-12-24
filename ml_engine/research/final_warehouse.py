"""Separate read-only SQLite store for verified Phase 11 final-holdout evaluation results."""

from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

from ml_engine.research.data.provenance import ResearchPaths
from ml_engine.research.final_eval import verify_final_run


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

FINAL_WAREHOUSE_SCHEMA_VERSION = "final-test-warehouse-v1.0"
DEFAULT_FINAL_DB_NAME = "final_test_warehouse.sqlite3"


def default_final_warehouse_db_path(paths: ResearchPaths | None = None) -> Path:
    resolved = paths or ResearchPaths.default()
    return resolved.root / "warehouse" / DEFAULT_FINAL_DB_NAME


def _create_final_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE schema_metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE final_runs (
            run_id TEXT PRIMARY KEY,
            schema_version TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status = 'completed'),
            evidence_scope TEXT NOT NULL CHECK (evidence_scope = 'final_holdout'),
            freeze_sha256 TEXT NOT NULL,
            freeze_git_commit TEXT NOT NULL,
            manifest_sha256 TEXT NOT NULL,
            created_at_utc TEXT NOT NULL
        );
        CREATE TABLE final_model_metrics (
            run_id TEXT NOT NULL,
            dataset_id TEXT NOT NULL,
            model_id TEXT NOT NULL,
            display_name TEXT NOT NULL,
            score_type TEXT NOT NULL,
            is_selected_model INTEGER NOT NULL,
            n_samples INTEGER NOT NULL,
            positive_count INTEGER NOT NULL,
            negative_count INTEGER NOT NULL,
            positive_prevalence REAL NOT NULL,
            tp INTEGER NOT NULL,
            fp INTEGER NOT NULL,
            tn INTEGER NOT NULL,
            fn INTEGER NOT NULL,
            average_precision REAL,
            roc_auc REAL,
            accuracy REAL,
            balanced_accuracy REAL,
            precision REAL NOT NULL,
            recall REAL NOT NULL,
            f1 REAL NOT NULL,
            mcc REAL NOT NULL,
            fit_time_s REAL NOT NULL,
            pred_time_s REAL NOT NULL,
            PRIMARY KEY (run_id, dataset_id, model_id)
        );
        CREATE TABLE final_rule_results (
            run_id TEXT NOT NULL,
            dataset_id TEXT NOT NULL,
            shortlist_rank INTEGER NOT NULL,
            pattern_id TEXT NOT NULL,
            exact_rule_id TEXT,
            status TEXT NOT NULL,
            status_reason TEXT NOT NULL,
            dev_count_x INTEGER,
            dev_count_x_pos INTEGER,
            dev_confidence REAL,
            dev_lift REAL,
            test_n INTEGER NOT NULL,
            test_positives INTEGER NOT NULL,
            test_count_x INTEGER,
            test_count_x_pos INTEGER,
            test_coverage REAL,
            test_support REAL,
            test_confidence REAL,
            test_lift REAL,
            test_largest_group_frac REAL,
            test_undefined_reason TEXT NOT NULL,
            PRIMARY KEY (run_id, dataset_id, shortlist_rank)
        );
        CREATE TABLE final_effort_summary (
            run_id TEXT NOT NULL,
            dataset_id TEXT NOT NULL,
            policy TEXT NOT NULL,
            eligible_modules INTEGER NOT NULL,
            excluded_nonpositive_loc INTEGER NOT NULL,
            eligible_loc REAL NOT NULL,
            budget_loc REAL NOT NULL,
            eligible_defective_modules INTEGER NOT NULL,
            modules_reviewed INTEGER NOT NULL,
            spent_loc REAL NOT NULL,
            found_defective_modules REAL NOT NULL,
            recall_at_20pct_loc REAL,
            PRIMARY KEY (run_id, dataset_id, policy)
        );
        CREATE TABLE final_effort_curves (
            run_id TEXT NOT NULL,
            dataset_id TEXT NOT NULL,
            policy TEXT NOT NULL,
            loc_fraction REAL NOT NULL,
            recall REAL,
            PRIMARY KEY (run_id, dataset_id, policy, loc_fraction)
        );
        CREATE TABLE final_bootstrap_summary (
            run_id TEXT NOT NULL,
            dataset_id TEXT NOT NULL,
            metric_name TEXT NOT NULL,
            point_estimate REAL,
            ci_low_95 REAL,
            ci_high_95 REAL,
            attempted_draws INTEGER NOT NULL,
            valid_draws INTEGER NOT NULL,
            invalid_reasons TEXT NOT NULL,
            PRIMARY KEY (run_id, dataset_id, metric_name)
        );
        """
    )


def _opt_float(val: str | None) -> float | None:
    if val is None or val == "" or val == "None":
        return None
    return float(val)


def _opt_int(val: str | None) -> int | None:
    if val is None or val == "" or val == "None":
        return None
    return int(val)


def ingest_final_run_to_warehouse(
    run_dir: Path,
    db_path: Path | None = None,
    paths: ResearchPaths | None = None,
) -> dict[str, Any]:
    """Atomically ingest a verified Phase 11 final run into a separate read-only SQLite store."""
    manifest_path = run_dir / "final_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "completed" or manifest.get("evidence_scope") != "final_holdout":
        raise ValueError("Refusing to ingest incomplete or non-final_holdout run")

    for ds_id, ds_meta in manifest["datasets"].items():
        for rel, expected_sha in ds_meta["artifacts"].items():
            actual = sha256_file(run_dir / ds_id / rel)
            if actual != expected_sha:
                raise ValueError(f"Checksum mismatch for {ds_id}/{rel}")

    verify_final_run(run_dir, paths=paths)

    target_db = db_path or default_final_warehouse_db_path(paths)
    if target_db.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing database at {target_db}; specify a fresh output path."
        )
    target_db.parent.mkdir(parents=True, exist_ok=True)
    run_id = str(manifest["run_id"])
    manifest_sha = sha256_file(manifest_path)

    with tempfile.NamedTemporaryFile(
        dir=str(target_db.parent),
        prefix=".tmp_final_wh_",
        suffix=".sqlite3",
        delete=False,
    ) as tmp:
        tmp_path = Path(tmp.name)

    try:
        conn = sqlite3.connect(str(tmp_path))
        try:
            _create_final_schema(conn)
            conn.execute(
                "INSERT INTO schema_metadata (key, value) VALUES ('schema_version', ?)",
                (FINAL_WAREHOUSE_SCHEMA_VERSION,),
            )
            conn.execute(
                """INSERT INTO final_runs
                   (run_id, schema_version, status, evidence_scope, freeze_sha256, freeze_git_commit, manifest_sha256, created_at_utc)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    run_id,
                    FINAL_WAREHOUSE_SCHEMA_VERSION,
                    "completed",
                    "final_holdout",
                    str(manifest["freeze_sha256"]),
                    str(manifest["freeze_git_commit"]),
                    manifest_sha,
                    str(manifest["created_at_utc"]),
                ),
            )
            for ds_id in ("kc1", "jm1"):
                ds_dir = run_dir / ds_id
                with (ds_dir / "final_model_metrics.csv").open("r", encoding="utf-8", newline="") as f:
                    for r in csv.DictReader(f):
                        conn.execute(
                            """INSERT INTO final_model_metrics VALUES
                               (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                            (
                                run_id,
                                r["dataset_id"],
                                r["model_id"],
                                r["display_name"],
                                r["score_type"],
                                1 if r["is_selected_model"] == "True" else 0,
                                int(r["n_samples"]),
                                int(r["positive_count"]),
                                int(r["negative_count"]),
                                float(r["positive_prevalence"]),
                                int(r["tp"]),
                                int(r["fp"]),
                                int(r["tn"]),
                                int(r["fn"]),
                                _opt_float(r["average_precision"]),
                                _opt_float(r["roc_auc"]),
                                _opt_float(r["accuracy"]),
                                _opt_float(r["balanced_accuracy"]),
                                float(r["precision"]),
                                float(r["recall"]),
                                float(r["f1"]),
                                float(r["mcc"]),
                                float(r["fit_time_s"]),
                                float(r["pred_time_s"]),
                            ),
                        )
                with (ds_dir / "final_rule_results.csv").open("r", encoding="utf-8", newline="") as f:
                    for r in csv.DictReader(f):
                        conn.execute(
                            """INSERT INTO final_rule_results VALUES
                               (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                            (
                                run_id,
                                r["dataset_id"],
                                int(r["shortlist_rank"]),
                                r["pattern_id"],
                                r["exact_rule_id"] or None,
                                r["status"],
                                r["status_reason"],
                                _opt_int(r["dev_count_x"]),
                                _opt_int(r["dev_count_x_pos"]),
                                _opt_float(r["dev_confidence"]),
                                _opt_float(r["dev_lift"]),
                                int(r["test_n"]),
                                int(r["test_positives"]),
                                _opt_int(r["test_count_x"]),
                                _opt_int(r["test_count_x_pos"]),
                                _opt_float(r["test_coverage"]),
                                _opt_float(r["test_support"]),
                                _opt_float(r["test_confidence"]),
                                _opt_float(r["test_lift"]),
                                _opt_float(r["test_largest_group_frac"]),
                                r["test_undefined_reason"],
                            ),
                        )
                with (ds_dir / "final_effort_summary.csv").open("r", encoding="utf-8", newline="") as f:
                    for r in csv.DictReader(f):
                        conn.execute(
                            """INSERT INTO final_effort_summary VALUES
                               (?,?,?,?,?,?,?,?,?,?,?,?)""",
                            (
                                run_id,
                                r["dataset_id"],
                                r["policy"],
                                int(r["eligible_modules"]),
                                int(r["excluded_nonpositive_loc"]),
                                float(r["eligible_loc"]),
                                float(r["budget_loc"]),
                                int(r["eligible_defective_modules"]),
                                int(r["modules_reviewed"]),
                                float(r["spent_loc"]),
                                float(r["found_defective_modules"]),
                                _opt_float(r["recall_at_20pct_loc"]),
                            ),
                        )
                with (ds_dir / "final_effort_curves.csv").open("r", encoding="utf-8", newline="") as f:
                    for r in csv.DictReader(f):
                        conn.execute(
                            "INSERT INTO final_effort_curves VALUES (?,?,?,?,?)",
                            (
                                run_id,
                                r["dataset_id"],
                                r["policy"],
                                float(r["loc_fraction"]),
                                _opt_float(r["recall"]),
                            ),
                        )
                with (ds_dir / "final_bootstrap_summary.csv").open("r", encoding="utf-8", newline="") as f:
                    for r in csv.DictReader(f):
                        conn.execute(
                            "INSERT INTO final_bootstrap_summary VALUES (?,?,?,?,?,?,?,?,?)",
                            (
                                run_id,
                                r["dataset_id"],
                                r["metric_name"],
                                _opt_float(r["point_estimate"]),
                                _opt_float(r["ci_low_95"]),
                                _opt_float(r["ci_high_95"]),
                                int(r["attempted_draws"]),
                                int(r["valid_draws"]),
                                r["invalid_reasons"],
                            ),
                        )
            conn.commit()
        finally:
            conn.close()
        tmp_path.replace(target_db)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return {"ingested": True, "run_id": run_id, "db_path": str(target_db), "schema_version": FINAL_WAREHOUSE_SCHEMA_VERSION}
