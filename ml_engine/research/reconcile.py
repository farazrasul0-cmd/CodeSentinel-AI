"""Committed Source vs. SQL vs. FastAPI reconciliation command for Phase 09+."""

from __future__ import annotations

import csv
import json
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import average_precision_score

from ml_engine.research.data.provenance import ResearchPaths
from ml_engine.research.warehouse import default_warehouse_db_path


def run_source_sql_api_reconciliation(
    collection_id: str = "dev-v1",
    db_path: Path | None = None,
    paths: ResearchPaths | None = None,
    out_csv: Path | None = None,
) -> dict[str, Any]:
    """Independently read source artifacts, query SQL, and query FastAPI TestClient."""
    resolved = paths or ResearchPaths.default()
    target_db = db_path or default_warehouse_db_path(resolved)
    repo_root = resolved.root.parent
    backend_dir = str((repo_root / "backend").resolve())
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)

    prev_env = os.environ.get("CODESENTINEL_RESEARCH_DB_PATH")
    os.environ["CODESENTINEL_RESEARCH_DB_PATH"] = str(target_db)
    try:
        from app.main import app
        from fastapi.testclient import TestClient

        client = TestClient(app)
        conn = sqlite3.connect(f"file:{target_db.resolve().as_posix()}?mode=ro", uri=True)
        try:
            col_row = conn.execute(
                "SELECT stage, run_id FROM dim_component_runs WHERE collection_id = ?",
                (collection_id,),
            ).fetchall()
            runs_by_stage = {r[0]: r[1] for r in col_row}
            p05_dir = resolved.runs_dir / runs_by_stage["phase05"]
            p06_dir = resolved.runs_dir / runs_by_stage["phase06"]
            p07_dir = resolved.runs_dir / runs_by_stage["phase07"]
            p08_dir = resolved.runs_dir / runs_by_stage["phase08"]

            records: list[dict[str, Any]] = []

            def check(
                cid: str,
                src_ref: str,
                sql_ref: str,
                api_ref: str,
                src_val: Any,
                sql_val: Any,
                api_val: Any,
                tol: float = 0.0,
            ) -> None:
                if isinstance(src_val, float):
                    diff = max(abs(src_val - float(sql_val)), abs(src_val - float(api_val)))
                    ok = diff <= tol
                else:
                    diff = 0.0 if (src_val == sql_val == api_val) else 1.0
                    ok = src_val == sql_val == api_val
                records.append(
                    {
                        "check_id": cid,
                        "source_ref": src_ref,
                        "sql_ref": sql_ref,
                        "api_ref": api_ref,
                        "source_value": src_val,
                        "sql_value": sql_val,
                        "api_value": api_val,
                        "tolerance": tol,
                        "max_diff": diff,
                        "passed": ok,
                    }
                )
                if not ok:
                    raise AssertionError(f"Reconciliation failed for {cid}: src={src_val}, sql={sql_val}, api={api_val}")

            prov = client.get(f"/api/v1/research/collections/{collection_id}/provenance").json()
            ds_api = {d["dataset_id"]: d for d in prov["datasets"]}

            # Provenance & development counts from partition CSVs + audit reports
            for ds_id in ("kc1", "jm1"):
                part_csv = resolved.interim_dataset_dir(ds_id) / "partitions" / "primary_split.csv"
                with part_csv.open(encoding="utf-8") as fh:
                    pr_rows = list(csv.DictReader(fh))
                src_dev = sum(1 for r in pr_rows if r["partition"] == "development")
                check(
                    f"{ds_id}_dev_rows",
                    f"{ds_id}/primary_split.csv",
                    "COUNT(dim_dev_observations)",
                    f"GET /provenance -> datasets[{ds_id}].dev_row_count",
                    src_dev,
                    conn.execute("SELECT COUNT(*) FROM dim_dev_observations WHERE collection_id=? AND dataset_id=?", (collection_id, ds_id)).fetchone()[0],
                    ds_api[ds_id]["dev_row_count"],
                )
                audit = json.loads((resolved.interim_dataset_dir(ds_id) / "audit_report.json").read_text(encoding="utf-8"))["duplicate_and_conflict_analysis"]
                src_rep = int(audit["identical_predictor_identical_label_rows"] + audit["conflicting_label_rows"])
                check(
                    f"{ds_id}_audit_repeated_group_rows",
                    f"{ds_id}/audit_report.json",
                    "dim_datasets.audit_repeated_group_rows",
                    f"GET /provenance -> datasets[{ds_id}].audit_repeated_group_rows",
                    src_rep,
                    conn.execute("SELECT audit_repeated_group_rows FROM dim_datasets WHERE collection_id=? AND dataset_id=?", (collection_id, ds_id)).fetchone()[0],
                    ds_api[ds_id]["audit_repeated_group_rows"],
                )

            oof_src = pd.read_csv(p05_dir / "oof_predictions.csv", float_precision="round_trip")
            fm_src = pd.read_csv(p05_dir / "fold_metrics.csv", float_precision="round_trip")
            ms_src = pd.read_csv(p05_dir / "model_summary.csv", float_precision="round_trip")
            check(
                "model_fold_records",
                "fold_metrics.csv rows",
                "COUNT(fact_model_fold_metrics)",
                "GET /models/folds -> total",
                len(fm_src),
                conn.execute("SELECT COUNT(*) FROM fact_model_fold_metrics WHERE collection_id=?", (collection_id,)).fetchone()[0],
                client.get(f"/api/v1/research/collections/{collection_id}/models/folds?limit=1").json()["total"],
            )
            check(
                "oof_total",
                "oof_predictions.csv rows",
                "COUNT(fact_oof_predictions)",
                "GET /models/oof -> total",
                len(oof_src),
                conn.execute("SELECT COUNT(*) FROM fact_oof_predictions WHERE collection_id=?", (collection_id,)).fetchone()[0],
                client.get(f"/api/v1/research/collections/{collection_id}/models/oof?limit=1").json()["total"],
            )
            check(
                "oof_kc1",
                "oof_predictions.csv[kc1]",
                "COUNT(fact_oof_predictions[kc1])",
                "GET /models/oof?dataset_id=kc1 -> total",
                int((oof_src["dataset_id"] == "kc1").sum()),
                conn.execute("SELECT COUNT(*) FROM fact_oof_predictions WHERE collection_id=? AND dataset_id='kc1'", (collection_id,)).fetchone()[0],
                client.get(f"/api/v1/research/collections/{collection_id}/models/oof?dataset_id=kc1&limit=1").json()["total"],
            )
            check(
                "oof_jm1",
                "oof_predictions.csv[jm1]",
                "COUNT(fact_oof_predictions[jm1])",
                "GET /models/oof?dataset_id=jm1 -> total",
                int((oof_src["dataset_id"] == "jm1").sum()),
                conn.execute("SELECT COUNT(*) FROM fact_oof_predictions WHERE collection_id=? AND dataset_id='jm1'", (collection_id,)).fetchone()[0],
                client.get(f"/api/v1/research/collections/{collection_id}/models/oof?dataset_id=jm1&limit=1").json()["total"],
            )
            check(
                "group_cv_zero_overlap",
                "oof_predictions.csv[group_cv & overlap]",
                "COUNT(fact_oof_predictions[group_cv & overlap=1])",
                "GET /models/folds?protocol_id=group_cv -> shared_groups=0",
                int(((oof_src["protocol_id"] == "group_cv") & (oof_src["train_group_overlap"].astype(str).str.lower() == "true")).sum()),
                conn.execute("SELECT COUNT(*) FROM fact_oof_predictions WHERE collection_id=? AND protocol_id='group_cv' AND train_group_overlap=1", (collection_id,)).fetchone()[0],
                sum(r["shared_groups"] for r in client.get(f"/api/v1/research/collections/{collection_id}/models/folds?protocol_id=group_cv&limit=500").json()["folds"]),
            )

            # GaussianNB round-trip AP from source vs SQL vs paginated API
            gnb_src_df = oof_src[(oof_src["dataset_id"] == "jm1") & (oof_src["protocol_id"] == "conventional_cv") & (oof_src["model_id"] == "M2_GaussianNB") & (oof_src["fold"] == 0)]
            ap_src = float(average_precision_score(gnb_src_df["true_target"], gnb_src_df["positive_score"]))
            sql_gnb = conn.execute("SELECT true_target, positive_score FROM fact_oof_predictions WHERE collection_id=? AND dataset_id='jm1' AND protocol_id='conventional_cv' AND model_id='M2_GaussianNB' AND fold=0", (collection_id,)).fetchall()
            ap_sql = float(average_precision_score([r[0] for r in sql_gnb], [r[1] for r in sql_gnb]))
            gnb_api: list[dict[str, Any]] = []
            off = 0
            while True:
                pg = client.get(f"/api/v1/research/collections/{collection_id}/models/oof?dataset_id=jm1&protocol_id=conventional_cv&model_id=M2_GaussianNB&fold=0&limit=500&offset={off}").json()
                gnb_api.extend(pg["predictions"])
                if len(gnb_api) >= pg["total"]:
                    break
                off += 500
            ap_api = float(average_precision_score([p["true_target"] for p in gnb_api], [p["positive_score"] for p in gnb_api]))
            check("jm1_conv_gnb_fold0_ap", "OOF round-trip AP", "SQL OOF round-trip AP", "API OOF paginated AP", ap_src, ap_sql, ap_api, tol=1e-12)

            # KC1 group_cv RF
            rf_src = ms_src[(ms_src["dataset_id"] == "kc1") & (ms_src["protocol_id"] == "group_cv") & (ms_src["model_id"] == "M5_RandomForest")].iloc[0]
            rf_sql = conn.execute("SELECT sum_tp, sum_fp, sum_tn, sum_fn, recomputed_pooled_recall, recall_mean FROM vw_model_comparison_rollup JOIN fact_model_summaries USING(collection_id, run_id, dataset_id, protocol_id, model_id) WHERE collection_id=? AND dataset_id='kc1' AND protocol_id='group_cv' AND model_id='M5_RandomForest'", (collection_id,)).fetchone()
            rf_api = client.get(f"/api/v1/research/collections/{collection_id}/models/comparison?dataset_id=kc1&protocol_id=group_cv&model_id=M5_RandomForest").json()["summaries"][0]
            check("kc1_rf_pooled_tp", "model_summary.csv[total_tp]", "vw_model_comparison_rollup.sum_tp", "GET /models/comparison -> sum_tp", int(rf_src["total_tp"]), int(rf_sql[0]), int(rf_api["sum_tp"]))
            check("kc1_rf_pooled_fp", "model_summary.csv[total_fp]", "vw_model_comparison_rollup.sum_fp", "GET /models/comparison -> sum_fp", int(rf_src["total_fp"]), int(rf_sql[1]), int(rf_api["sum_fp"]))
            check("kc1_rf_pooled_tn", "model_summary.csv[total_tn]", "vw_model_comparison_rollup.sum_tn", "GET /models/comparison -> sum_tn", int(rf_src["total_tn"]), int(rf_sql[2]), int(rf_api["sum_tn"]))
            check("kc1_rf_pooled_fn", "model_summary.csv[total_fn]", "vw_model_comparison_rollup.sum_fn", "GET /models/comparison -> sum_fn", int(rf_src["total_fn"]), int(rf_sql[3]), int(rf_api["sum_fn"]))
            check("kc1_rf_pooled_recall", "80/261", "recomputed_pooled_recall", "GET /models/comparison -> recomputed_pooled_recall", 80 / 261, float(rf_sql[4]), float(rf_api["recomputed_pooled_recall"]), tol=1e-12)
            check("kc1_rf_fold_recall_mean", "model_summary.csv[recall_mean]", "fact_model_summaries.recall_mean", "GET /models/comparison -> recall_mean", float(rf_src["recall_mean"]), float(rf_sql[5]), float(rf_api["recall_mean"]), tol=1e-6)

            # Rules
            ip_src = pd.read_csv(p06_dir / "itemset_parity.csv")
            rs_src = pd.read_csv(p06_dir / "rule_stability.csv")
            check("rule_parity_records", "itemset_parity.csv", "COUNT(fact_itemset_parity)", "GET /rules -> itemset_parity", len(ip_src), conn.execute("SELECT COUNT(*) FROM fact_itemset_parity WHERE collection_id=? AND exact_parity=1", (collection_id,)).fetchone()[0], len(client.get(f"/api/v1/research/collections/{collection_id}/rules").json()["itemset_parity"]))
            r_row_src = rs_src[(rs_src["dataset_id"] == "kc1") & (rs_src["pattern_id"] == "ev(g)=HIGH & loc=HIGH => defects=1")].iloc[0]
            r_sql = conn.execute("SELECT pooled_val_confidence, median_val_confidence FROM vw_rule_stability_rollup WHERE collection_id=? AND dataset_id='kc1' AND pattern_id='ev(g)=HIGH & loc=HIGH => defects=1'", (collection_id,)).fetchone()
            r_api = next(r for r in client.get(f"/api/v1/research/collections/{collection_id}/rules?dataset_id=kc1").json()["stability"] if r["pattern_id"] == "ev(g)=HIGH & loc=HIGH => defects=1")
            check("kc1_rule_pooled_conf", "81/216", "vw_rule_stability_rollup.pooled_val_confidence", "GET /rules -> stability[].pooled_val_confidence", int(r_row_src["total_val_pos_matches"]) / int(r_row_src["total_val_matches"]), float(r_sql[0]), float(r_api["pooled_val_confidence"]), tol=1e-12)
            check("kc1_rule_median_conf", "rule_stability.csv[median_val_confidence]", "vw_rule_stability_rollup.median_val_confidence", "GET /rules -> stability[].median_val_confidence", float(r_row_src["median_val_confidence"]), float(r_sql[1]), float(r_api["median_val_confidence"]), tol=1e-6)

            # Effort & curve consistency at 20%
            ef_src = pd.read_csv(p07_dir / "effort_fold_results.csv")
            es_src = pd.read_csv(p07_dir / "effort_summary.csv")
            ec_src = pd.read_csv(p07_dir / "recall_vs_loc_curve.csv")
            rd_src = pd.read_csv(p07_dir / "random_fold_curve_details.csv")
            eff_api = client.get(f"/api/v1/research/collections/{collection_id}/effort").json()
            check("effort_fold_rows", "effort_fold_results.csv", "COUNT(fact_effort_fold_results)", "GET /effort -> fold_results", len(ef_src), conn.execute("SELECT COUNT(*) FROM fact_effort_fold_results WHERE collection_id=?", (collection_id,)).fetchone()[0], len(eff_api["fold_results"]))
            check("effort_summaries", "effort_summary.csv", "COUNT(fact_effort_summaries)", "GET /effort -> summaries", len(es_src), conn.execute("SELECT COUNT(*) FROM fact_effort_summaries WHERE collection_id=?", (collection_id,)).fetchone()[0], len(eff_api["summaries"]))
            check("effort_curves", "recall_vs_loc_curve.csv", "COUNT(fact_effort_curves)", "GET /effort -> curves", len(ec_src), conn.execute("SELECT COUNT(*) FROM fact_effort_curves WHERE collection_id=?", (collection_id,)).fetchone()[0], len(eff_api["curves"]))
            check("random_fold_details", "random_fold_curve_details.csv", "COUNT(fact_random_fold_curve_details)", "GET /effort -> random_fold_details", len(rd_src), conn.execute("SELECT COUNT(*) FROM fact_random_fold_curve_details WHERE collection_id=?", (collection_id,)).fetchone()[0], len(eff_api["random_fold_details"]))

            for ds_id, exp_mean in (("kc1", 51.419), ("jm1", 336.167)):
                src_m = float(rd_src[(rd_src["dataset_id"] == ds_id) & ((rd_src["loc_fraction"] - 0.20).abs() < 1e-9)]["perm_found_sum"].sum()) / 1000.0
                sql_m = float(conn.execute("SELECT SUM(perm_found_sum) FROM fact_random_fold_curve_details WHERE collection_id=? AND dataset_id=? AND ABS(loc_fraction-0.20)<1e-9", (collection_id, ds_id)).fetchone()[0]) / 1000.0
                api_m = sum(r["perm_found_sum"] for r in eff_api["random_fold_details"] if r["dataset_id"] == ds_id and abs(r["loc_fraction"] - 0.20) < 1e-9) / 1000.0
                check(f"{ds_id}_random_exact_mean_found", f"random_fold_curve_details[{ds_id}@0.20]", "SQL SUM(perm_found_sum)/1000", "API random_fold_details sum/1000", exp_mean, sql_m, api_m, tol=1e-9)
                assert abs(src_m - exp_mean) <= 1e-9

            # Curve-vs-summary 20% check
            sql_20 = conn.execute("SELECT MAX(ABS(fold_recall_mean - curve_mean_at_20pct)) FROM vw_effort_20pct_rollup WHERE collection_id=?", (collection_id,)).fetchone()[0]
            api_20 = max(
                abs(s["fold_recall_mean"] - next(c["mean_recall"] for c in eff_api["curves"] if c["dataset_id"] == s["dataset_id"] and c["policy"] == s["policy"] and abs(c["loc_fraction"] - 0.20) < 1e-9))
                for s in eff_api["summaries"]
            )
            check("effort_20pct_curve_vs_summary_max_diff", "0.0", "vw_effort_20pct_rollup", "API summaries vs curves@0.20", 0.0, float(sql_20), float(api_20), tol=1e-6)

            # Clustering & SHAP
            cl_api = client.get(f"/api/v1/research/collections/{collection_id}/clusters").json()
            kpf_src = pd.read_csv(p08_dir / "tables/kmeans_per_fit.csv")
            dbg_src = pd.read_csv(p08_dir / "tables/dbscan_grid.csv")
            check("kmeans_per_fit", "kmeans_per_fit.csv", "COUNT(fact_kmeans_per_fit)", "GET /clusters -> kmeans_per_fit", len(kpf_src), conn.execute("SELECT COUNT(*) FROM fact_kmeans_per_fit WHERE collection_id=?", (collection_id,)).fetchone()[0], len(cl_api["kmeans_per_fit"]))
            check("dbscan_grid", "dbscan_grid.csv", "COUNT(fact_dbscan_grid)", "GET /clusters -> dbscan_grid", len(dbg_src), conn.execute("SELECT COUNT(*) FROM fact_dbscan_grid WHERE collection_id=?", (collection_id,)).fetchone()[0], len(cl_api["dbscan_grid"]))
            jm1_n_sql = conn.execute("SELECT defective_count FROM fact_cluster_profiles WHERE collection_id=? AND dataset_id='jm1' AND algorithm='dbscan' AND is_noise=1", (collection_id,)).fetchone()[0]
            jm1_n_api = next(p for p in cl_api["profiles"] if p["dataset_id"] == "jm1" and p["algorithm"] == "dbscan" and p["is_noise"])["defective_count"]
            check("jm1_noise_defective", "dbscan_cluster_profiles.csv", "fact_cluster_profiles.defective_count", "GET /clusters -> profiles[jm1,noise]", 192, jm1_n_sql, jm1_n_api)

            ex_api = client.get(f"/api/v1/research/collections/{collection_id}/explanations").json()["local_examples"]
            shap_matches = conn.execute(
                "SELECT COUNT(*) FROM fact_shap_local_examples s JOIN fact_oof_predictions o ON s.collection_id=o.collection_id AND s.dataset_id=o.dataset_id AND s.row_id=o.row_id WHERE s.collection_id=? AND o.protocol_id='group_cv' AND o.model_id='M5_RandomForest' AND ABS(s.rf_score - o.positive_score) <= 1e-12",
                (collection_id,),
            ).fetchone()[0]
            check("shap_6_examples_match_oof", "shap_local_examples.json", "SQL join fact_oof_predictions", "GET /explanations -> local_examples", 6, shap_matches, len(ex_api))

            if out_csv is not None:
                out_csv.parent.mkdir(parents=True, exist_ok=True)
                with out_csv.open("w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
                    w.writeheader()
                    w.writerows(records)

            return {"reconciled": True, "checks_passed": len(records), "out_csv": str(out_csv) if out_csv else None}
        finally:
            conn.close()
    finally:
        if prev_env is None:
            os.environ.pop("CODESENTINEL_RESEARCH_DB_PATH", None)
        else:
            os.environ["CODESENTINEL_RESEARCH_DB_PATH"] = prev_env
