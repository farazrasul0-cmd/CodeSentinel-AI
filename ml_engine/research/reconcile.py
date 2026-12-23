"""Committed Source vs. SQL vs. FastAPI reconciliation command for Phase 09.2+."""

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

from ml_engine.research.data.acquisition import verify_dataset
from ml_engine.research.data.loaders import parse_arff
from ml_engine.research.data.provenance import ResearchPaths
from ml_engine.research.data.registry import get_dataset_spec
from ml_engine.research.data.validation import normalize_target_label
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
                    raise AssertionError(
                        f"Reconciliation failed for {cid}: src={src_val}, sql={sql_val}, api={api_val}"
                    )

            prov = client.get(f"/api/v1/research/collections/{collection_id}/provenance").json()
            ds_api = {d["dataset_id"]: d for d in prov["datasets"]}

            for ds_id in ("kc1", "jm1"):
                spec = get_dataset_spec(ds_id)
                ver = verify_dataset(ds_id, paths=resolved, verify_upstream_md5=True)
                part_csv = resolved.interim_dataset_dir(ds_id) / "partitions" / "primary_split.csv"
                with part_csv.open(encoding="utf-8") as fh:
                    pr_rows = list(csv.DictReader(fh))
                dev_ids = {r["row_id"] for r in pr_rows if r["partition"] == "development"}
                arff = parse_arff(ver.raw_file_path.read_bytes(), source_name=str(ver.raw_file_path))
                tgt_idx = arff.attribute_names.index(spec.expected_target_column)
                src_pos = sum(
                    int(normalize_target_label(raw_r[tgt_idx]) or 0)
                    for idx, raw_r in enumerate(arff.rows, start=1)
                    if f"{spec.dataset_id}:v{spec.dataset_version}:row:{idx:06d}" in dev_ids
                )
                check(
                    f"{ds_id}_dev_rows",
                    f"{ds_id}/primary_split.csv",
                    "COUNT(dim_dev_observations)",
                    f"GET /provenance -> datasets[{ds_id}].dev_row_count",
                    len(dev_ids),
                    conn.execute("SELECT COUNT(*) FROM dim_dev_observations WHERE collection_id=? AND dataset_id=?", (collection_id, ds_id)).fetchone()[0],
                    ds_api[ds_id]["dev_row_count"],
                )
                check(
                    f"{ds_id}_dev_positives",
                    f"{ds_id}.arff[development] + primary_split.csv",
                    "SUM(dim_dev_observations.target)",
                    f"GET /provenance -> datasets[{ds_id}].dev_positive_count",
                    src_pos,
                    conn.execute("SELECT SUM(target) FROM dim_dev_observations WHERE collection_id=? AND dataset_id=?", (collection_id, ds_id)).fetchone()[0],
                    ds_api[ds_id]["dev_positive_count"],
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

            rf_src = ms_src[(ms_src["dataset_id"] == "kc1") & (ms_src["protocol_id"] == "group_cv") & (ms_src["model_id"] == "M5_RandomForest")].iloc[0]
            rf_sql = conn.execute("SELECT sum_tp, sum_fp, sum_tn, sum_fn, recomputed_pooled_recall, recall_mean FROM vw_model_comparison_rollup JOIN fact_model_summaries USING(collection_id, run_id, dataset_id, protocol_id, model_id) WHERE collection_id=? AND dataset_id='kc1' AND protocol_id='group_cv' AND model_id='M5_RandomForest'", (collection_id,)).fetchone()
            rf_api = client.get(f"/api/v1/research/collections/{collection_id}/models/comparison?dataset_id=kc1&protocol_id=group_cv&model_id=M5_RandomForest").json()["summaries"][0]
            src_tp, src_fp, src_tn, src_fn = int(rf_src["total_tp"]), int(rf_src["total_fp"]), int(rf_src["total_tn"]), int(rf_src["total_fn"])
            check("kc1_rf_pooled_tp", "model_summary.csv[total_tp]", "vw_model_comparison_rollup.sum_tp", "GET /models/comparison -> sum_tp", src_tp, int(rf_sql[0]), int(rf_api["sum_tp"]))
            check("kc1_rf_pooled_fp", "model_summary.csv[total_fp]", "vw_model_comparison_rollup.sum_fp", "GET /models/comparison -> sum_fp", src_fp, int(rf_sql[1]), int(rf_api["sum_fp"]))
            check("kc1_rf_pooled_tn", "model_summary.csv[total_tn]", "vw_model_comparison_rollup.sum_tn", "GET /models/comparison -> sum_tn", src_tn, int(rf_sql[2]), int(rf_api["sum_tn"]))
            check("kc1_rf_pooled_fn", "model_summary.csv[total_fn]", "vw_model_comparison_rollup.sum_fn", "GET /models/comparison -> sum_fn", src_fn, int(rf_sql[3]), int(rf_api["sum_fn"]))
            check("kc1_rf_pooled_recall", "total_tp / (total_tp + total_fn)", "recomputed_pooled_recall", "GET /models/comparison -> recomputed_pooled_recall", src_tp / (src_tp + src_fn), float(rf_sql[4]), float(rf_api["recomputed_pooled_recall"]), tol=1e-12)
            check("kc1_rf_fold_recall_mean", "model_summary.csv[recall_mean]", "fact_model_summaries.recall_mean", "GET /models/comparison -> recall_mean", float(rf_src["recall_mean"]), float(rf_sql[5]), float(rf_api["recall_mean"]), tol=1e-6)

            ip_src = pd.read_csv(p06_dir / "itemset_parity.csv")
            rs_src = pd.read_csv(p06_dir / "rule_stability.csv")
            re_src = pd.read_csv(p06_dir / "rules_fold_evaluation.csv")
            check("rule_parity_records", "itemset_parity.csv", "COUNT(fact_itemset_parity)", "GET /rules -> itemset_parity", len(ip_src), conn.execute("SELECT COUNT(*) FROM fact_itemset_parity WHERE collection_id=? AND exact_parity=1", (collection_id,)).fetchone()[0], len(client.get(f"/api/v1/research/collections/{collection_id}/rules").json()["itemset_parity"]))
            r_eval_sub = re_src[(re_src["dataset_id"] == "kc1") & (re_src["pattern_id"] == "ev(g)=HIGH & loc=HIGH => defects=1")]
            src_rule_pooled = float(r_eval_sub["val_count_x_pos"].sum() / r_eval_sub["val_count_x"].sum())
            r_row_src = rs_src[(rs_src["dataset_id"] == "kc1") & (rs_src["pattern_id"] == "ev(g)=HIGH & loc=HIGH => defects=1")].iloc[0]
            r_sql = conn.execute("SELECT pooled_val_confidence, median_val_confidence FROM vw_rule_stability_rollup WHERE collection_id=? AND dataset_id='kc1' AND pattern_id='ev(g)=HIGH & loc=HIGH => defects=1'", (collection_id,)).fetchone()
            r_api = next(r for r in client.get(f"/api/v1/research/collections/{collection_id}/rules?dataset_id=kc1").json()["stability"] if r["pattern_id"] == "ev(g)=HIGH & loc=HIGH => defects=1")
            check("kc1_rule_pooled_conf", "rules_fold_evaluation.csv SUM(val_count_x_pos)/SUM(val_count_x)", "vw_rule_stability_rollup.pooled_val_confidence", "GET /rules -> stability[].pooled_val_confidence", src_rule_pooled, float(r_sql[0]), float(r_api["pooled_val_confidence"]), tol=1e-12)
            check("kc1_rule_median_conf", "rule_stability.csv[median_val_confidence]", "vw_rule_stability_rollup.median_val_confidence", "GET /rules -> stability[].median_val_confidence", float(r_row_src["median_val_confidence"]), float(r_sql[1]), float(r_api["median_val_confidence"]), tol=1e-6)

            ef_src = pd.read_csv(p07_dir / "effort_fold_results.csv")
            es_src = pd.read_csv(p07_dir / "effort_summary.csv")
            ec_src = pd.read_csv(p07_dir / "recall_vs_loc_curve.csv")
            rd_src = pd.read_csv(p07_dir / "random_fold_curve_details.csv")
            eff_api = client.get(f"/api/v1/research/collections/{collection_id}/effort").json()
            check("effort_fold_rows", "effort_fold_results.csv", "COUNT(fact_effort_fold_results)", "GET /effort -> fold_results", len(ef_src), conn.execute("SELECT COUNT(*) FROM fact_effort_fold_results WHERE collection_id=?", (collection_id,)).fetchone()[0], len(eff_api["fold_results"]))
            check("effort_summaries", "effort_summary.csv", "COUNT(fact_effort_summaries)", "GET /effort -> summaries", len(es_src), conn.execute("SELECT COUNT(*) FROM fact_effort_summaries WHERE collection_id=?", (collection_id,)).fetchone()[0], len(eff_api["summaries"]))
            check("effort_curves", "recall_vs_loc_curve.csv", "COUNT(fact_effort_curves)", "GET /effort -> curves", len(ec_src), conn.execute("SELECT COUNT(*) FROM fact_effort_curves WHERE collection_id=?", (collection_id,)).fetchone()[0], len(eff_api["curves"]))
            check("random_fold_details", "random_fold_curve_details.csv", "COUNT(fact_random_fold_curve_details)", "GET /effort -> random_fold_details", len(rd_src), conn.execute("SELECT COUNT(*) FROM fact_random_fold_curve_details WHERE collection_id=?", (collection_id,)).fetchone()[0], len(eff_api["random_fold_details"]))

            for ds_id in ("kc1", "jm1"):
                sub_rd = rd_src[(rd_src["dataset_id"] == ds_id) & ((rd_src["loc_fraction"] - 0.20).abs() < 1e-9)]
                n_perms_val = int(sub_rd["n_permutations"].iloc[0])
                src_m = float(sub_rd["perm_found_sum"].sum()) / n_perms_val
                sql_m = float(conn.execute("SELECT SUM(perm_found_sum) FROM fact_random_fold_curve_details WHERE collection_id=? AND dataset_id=? AND ABS(loc_fraction-0.20)<1e-9", (collection_id, ds_id)).fetchone()[0]) / n_perms_val
                api_m = sum(r["perm_found_sum"] for r in eff_api["random_fold_details"] if r["dataset_id"] == ds_id and abs(r["loc_fraction"] - 0.20) < 1e-9) / n_perms_val
                check(f"{ds_id}_random_exact_mean_found", f"random_fold_curve_details[{ds_id}@0.20] sum/n_perms", "SQL SUM(perm_found_sum)/n_perms", "API random_fold_details sum/n_perms", src_m, sql_m, api_m, tol=1e-9)

            # Curve-vs-summary 20% check (BOTH mean and sample SD)
            src_20 = ec_src[(ec_src["loc_fraction"] - 0.20).abs() < 1e-9].merge(es_src, on=["dataset_id", "policy"])
            src_20_diff = float(
                max(
                    (src_20["mean_recall"] - src_20["fold_recall_mean"]).abs().max(),
                    (src_20["std_recall"] - src_20["fold_recall_std"]).abs().max(),
                )
            )
            sql_20 = float(conn.execute("SELECT MAX(MAX(ABS(fold_recall_mean - curve_mean_at_20pct), ABS(fold_recall_std - (SELECT std_recall FROM fact_effort_curves c WHERE c.collection_id=vw_effort_20pct_rollup.collection_id AND c.dataset_id=vw_effort_20pct_rollup.dataset_id AND c.policy=vw_effort_20pct_rollup.policy AND ABS(c.loc_fraction-0.20)<1e-9)))) FROM vw_effort_20pct_rollup WHERE collection_id=?", (collection_id,)).fetchone()[0])
            api_20 = max(
                max(
                    abs(s["fold_recall_mean"] - next(c["mean_recall"] for c in eff_api["curves"] if c["dataset_id"] == s["dataset_id"] and c["policy"] == s["policy"] and abs(c["loc_fraction"] - 0.20) < 1e-9)),
                    abs(s["fold_recall_std"] - next(c["std_recall"] for c in eff_api["curves"] if c["dataset_id"] == s["dataset_id"] and c["policy"] == s["policy"] and abs(c["loc_fraction"] - 0.20) < 1e-9)),
                )
                for s in eff_api["summaries"]
            )
            check("effort_20pct_curve_vs_summary_max_diff", "effort_summary vs recall_vs_loc_curve@0.20 (mean & SD)", "vw_effort_20pct_rollup (mean & SD)", "API summaries vs curves@0.20 (mean & SD)", src_20_diff, sql_20, api_20, tol=1e-6)

            # Clustering & memberships
            cl_api = client.get(f"/api/v1/research/collections/{collection_id}/clusters").json()
            kpf_src = pd.read_csv(p08_dir / "tables/kmeans_per_fit.csv")
            dbg_src = pd.read_csv(p08_dir / "tables/dbscan_grid.csv")
            km_prof_src = pd.read_csv(p08_dir / "tables/kmeans_cluster_profiles.csv")
            db_prof_src = pd.read_csv(p08_dir / "tables/dbscan_cluster_profiles.csv")
            src_mem_total = sum(
                len(pd.read_csv(p08_dir / f"tables/{ds_id}_memberships.csv"))
                for ds_id in ("kc1", "jm1")
            )
            check("cluster_memberships", "kc1+jm1_memberships.csv rows", "COUNT(fact_cluster_memberships)", "GET /clusters -> membership_total", src_mem_total, conn.execute("SELECT COUNT(*) FROM fact_cluster_memberships WHERE collection_id=?", (collection_id,)).fetchone()[0], int(cl_api["membership_total"]))
            check("kmeans_per_fit", "kmeans_per_fit.csv", "COUNT(fact_kmeans_per_fit)", "GET /clusters -> kmeans_per_fit", len(kpf_src), conn.execute("SELECT COUNT(*) FROM fact_kmeans_per_fit WHERE collection_id=?", (collection_id,)).fetchone()[0], len(cl_api["kmeans_per_fit"]))
            check("dbscan_grid", "dbscan_grid.csv", "COUNT(fact_dbscan_grid)", "GET /clusters -> dbscan_grid", len(dbg_src), conn.execute("SELECT COUNT(*) FROM fact_dbscan_grid WHERE collection_id=?", (collection_id,)).fetchone()[0], len(cl_api["dbscan_grid"]))
            check("kmeans_profiles", "kmeans_cluster_profiles.csv", "COUNT(fact_cluster_profiles[kmeans])", "GET /clusters -> profiles[kmeans]", len(km_prof_src), conn.execute("SELECT COUNT(*) FROM fact_cluster_profiles WHERE collection_id=? AND algorithm='kmeans'", (collection_id,)).fetchone()[0], sum(1 for p in cl_api["profiles"] if p["algorithm"] == "kmeans"))
            check("dbscan_profiles", "dbscan_cluster_profiles.csv", "COUNT(fact_cluster_profiles[dbscan])", "GET /clusters -> profiles[dbscan]", len(db_prof_src), conn.execute("SELECT COUNT(*) FROM fact_cluster_profiles WHERE collection_id=? AND algorithm='dbscan'", (collection_id,)).fetchone()[0], sum(1 for p in cl_api["profiles"] if p["algorithm"] == "dbscan"))

            jm1_n_src_row = db_prof_src[(db_prof_src["dataset_id"] == "jm1") & (db_prof_src["is_noise"].astype(str).str.lower() == "true")].iloc[0]
            jm1_n_sql = conn.execute("SELECT defective_count, row_count FROM fact_cluster_profiles WHERE collection_id=? AND dataset_id='jm1' AND algorithm='dbscan' AND is_noise=1", (collection_id,)).fetchone()
            jm1_n_api = next(p for p in cl_api["profiles"] if p["dataset_id"] == "jm1" and p["algorithm"] == "dbscan" and p["is_noise"])
            check("jm1_noise_defective", "dbscan_cluster_profiles.csv[jm1,noise].defective_count", "fact_cluster_profiles.defective_count", "GET /clusters -> profiles[jm1,noise].defective_count", int(jm1_n_src_row["defective_count"]), int(jm1_n_sql[0]), int(jm1_n_api["defective_count"]))
            check("jm1_noise_total", "dbscan_cluster_profiles.csv[jm1,noise].row_count", "fact_cluster_profiles.row_count", "GET /clusters -> profiles[jm1,noise].row_count", int(jm1_n_src_row["row_count"]), int(jm1_n_sql[1]), int(jm1_n_api["row_count"]))

            # Independently match all 6 SHAP local examples against group_cv RF OOF in Source, SQL, and API
            ex_src_json = json.loads((p07_dir / "shap_local_examples.json").read_text(encoding="utf-8"))
            ex_api_list = client.get(f"/api/v1/research/collections/{collection_id}/explanations").json()["local_examples"]
            ex_api_map = {(e["dataset_id"], e["example_role"]): e for e in ex_api_list}
            oof_rf_src = oof_src[(oof_src["protocol_id"] == "group_cv") & (oof_src["model_id"] == "M5_RandomForest")]

            matched_src = 0
            matched_sql = 0
            matched_api = 0
            for ds_id_k, role_map in ex_src_json.items():
                for role_k, rec in role_map.items():
                    if rec is None:
                        continue
                    rid = rec["row_id"]
                    f_i = int(rec["fold"])
                    o_src = oof_rf_src[(oof_rf_src["dataset_id"] == ds_id_k) & (oof_rf_src["row_id"] == rid)].iloc[0]
                    if (
                        int(o_src["fold"]) == f_i
                        and int(o_src["true_target"]) == int(rec["true_target"])
                        and int(o_src["pred_target"]) == int(rec["pred_target"])
                        and abs(float(o_src["positive_score"]) - float(rec["rf_score"])) <= 1e-12
                    ):
                        matched_src += 1
                    sql_row = conn.execute(
                        "SELECT s.rf_score, o.positive_score, s.true_target, o.true_target, s.pred_target, o.pred_target FROM fact_shap_local_examples s JOIN fact_oof_predictions o ON s.collection_id=o.collection_id AND s.dataset_id=o.dataset_id AND s.row_id=o.row_id AND s.fold=o.fold WHERE s.collection_id=? AND s.dataset_id=? AND s.example_role=? AND o.protocol_id='group_cv' AND o.model_id='M5_RandomForest'",
                        (collection_id, ds_id_k, role_k),
                    ).fetchone()
                    if (
                        sql_row is not None
                        and abs(float(sql_row[0]) - float(sql_row[1])) <= 1e-12
                        and sql_row[2] == sql_row[3]
                        and sql_row[4] == sql_row[5]
                    ):
                        matched_sql += 1
                    e_api = ex_api_map[(ds_id_k, role_k)]
                    o_api_pg = client.get(
                        f"/api/v1/research/collections/{collection_id}/models/oof?dataset_id={ds_id_k}&protocol_id=group_cv&model_id=M5_RandomForest&fold={f_i}&limit=500"
                    ).json()["predictions"]
                    o_api_row = next((p for p in o_api_pg if p["row_id"] == rid), None)
                    if o_api_row is None:
                        # Handle folds > 500 rows via offset pagination
                        off_e = 500
                        while o_api_row is None:
                            pg_e = client.get(
                                f"/api/v1/research/collections/{collection_id}/models/oof?dataset_id={ds_id_k}&protocol_id=group_cv&model_id=M5_RandomForest&fold={f_i}&limit=500&offset={off_e}"
                            ).json()
                            o_api_row = next((p for p in pg_e["predictions"] if p["row_id"] == rid), None)
                            if not pg_e["predictions"]:
                                break
                            off_e += 500
                    if (
                        o_api_row is not None
                        and abs(float(e_api["rf_score"]) - float(o_api_row["positive_score"])) <= 1e-12
                        and int(e_api["true_target"]) == int(o_api_row["true_target"])
                        and int(e_api["pred_target"]) == int(o_api_row["pred_target"])
                    ):
                        matched_api += 1

            expected_examples = sum(1 for rm in ex_src_json.values() for r in rm.values() if r is not None)
            check("shap_6_examples_match_oof", f"{expected_examples} examples vs oof_predictions.csv", "SQL join fact_shap_local_examples & fact_oof_predictions", "API /explanations vs /models/oof", matched_src, matched_sql, matched_api)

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
