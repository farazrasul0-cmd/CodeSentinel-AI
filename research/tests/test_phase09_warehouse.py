"""Offline and real-data tests for Phase 09 SQLite analytical warehouse."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from ml_engine.research.data.provenance import ResearchPaths, compute_sha256
from ml_engine.research.data.registry import NASA_MCCABE_HALSTEAD_FEATURES
from ml_engine.research.warehouse import (
    ALLOWED_PHASE05_ARTIFACTS,
    ALLOWED_PHASE06_ARTIFACTS,
    ALLOWED_PHASE07_ARTIFACTS,
    default_warehouse_db_path,
    ingest_collection,
    verify_warehouse_collection,
)


def _write_arff_and_partitions(paths: ResearchPaths) -> None:
    """Create minimal valid KC1 offline ARFF + manifest + partition files (3 dev + 1 holdout)."""
    paths.raw_dataset_dir("kc1").mkdir(parents=True, exist_ok=True)
    paths.manifests_dir.mkdir(parents=True, exist_ok=True)
    part_dir = paths.interim_dataset_dir("kc1") / "partitions"
    part_dir.mkdir(parents=True, exist_ok=True)

    attrs = "\n".join(f"@attribute {f} numeric" for f in NASA_MCCABE_HALSTEAD_FEATURES)
    data_lines = [
        ",".join(["10"] + ["1"] * 20) + ",true",
        ",".join(["20"] + ["2"] * 20) + ",false",
        ",".join(["30"] + ["3"] * 20) + ",false",
        ",".join(["99"] + ["9"] * 20) + ",true",
    ]
    arff_bytes = (
        "@relation kc1\n"
        + attrs
        + "\n@attribute defects {false,true}\n@data\n"
        + "\n".join(data_lines)
        + "\n"
    ).encode("utf-8")
    arff_path = paths.raw_file_path("kc1", "kc1.arff")
    arff_path.write_bytes(arff_bytes)

    raw_md5 = hashlib.md5(arff_bytes).hexdigest()
    raw_sha = compute_sha256(arff_bytes)
    manifest = {
        "schema_version": "research-manifest-v1.0",
        "dataset_id": "kc1",
        "openml_id": 1067,
        "dataset_name": "kc1",
        "dataset_version": 1,
        "source_provider": "OpenML",
        "source_url": "https://www.openml.org/d/1067",
        "download_url": "https://www.openml.org/data/v1/download/53950/kc1.arff",
        "original_filename": "kc1.arff",
        "file_format": "arff",
        "retrieval_timestamp": "2026-12-23T00:00:00Z",
        "upstream_checksum": raw_md5,
        "local_md5": raw_md5,
        "local_sha256": raw_sha,
        "raw_file_size": len(arff_bytes),
        "parser_version": "arff-purepy-v1.0",
        "target_column": "defects",
        "positive_class": "true",
        "feature_names": list(NASA_MCCABE_HALSTEAD_FEATURES),
        "feature_count": 21,
        "row_count": 4,
        "citation": "PROMISE",
        "license_or_usage_status": "public",
        "verification_status": "verified_local_offline",
    }
    paths.manifest_path("kc1").write_text(json.dumps(manifest), encoding="utf-8")

    (part_dir / "primary_split.csv").write_text(
        "row_id,group_id,partition\n"
        "kc1:v1:row:000001,g1,development\n"
        "kc1:v1:row:000002,g2,development\n"
        "kc1:v1:row:000003,g3,development\n"
        "kc1:v1:row:000004,g4,final_holdout_LOCKED\n",
        encoding="utf-8",
    )
    (part_dir / "dev_group_cv_folds.csv").write_text(
        "row_id,group_id,fold\n"
        "kc1:v1:row:000001,g1,0\n"
        "kc1:v1:row:000002,g2,0\n"
        "kc1:v1:row:000003,g3,0\n",
        encoding="utf-8",
    )
    (part_dir / "dev_conventional_cv_folds.csv").write_text(
        "row_id,group_id,fold\n"
        "kc1:v1:row:000001,g1,0\n"
        "kc1:v1:row:000002,g2,0\n"
        "kc1:v1:row:000003,g3,0\n",
        encoding="utf-8",
    )
    pm = {
        "dataset_id": "kc1",
        "dataset_sha256": raw_sha,
        "protocol_sha256": "proto123",
        "artifacts": {
            "primary_split": {"sha256": compute_sha256((part_dir / "primary_split.csv").read_bytes())},
        },
    }
    (paths.manifests_dir / "kc1.partition.manifest.json").write_text(json.dumps(pm), encoding="utf-8")


def _write_minimal_runs(paths: ResearchPaths) -> None:
    """Create minimal valid Phase 05, 06, 07 runs matching the 3 KC1 dev rows."""
    r5 = paths.runs_dir / "p05-test"
    r5.mkdir(parents=True, exist_ok=True)
    p5_files: dict[str, bytes] = {
        "candidate_selection.json": b"{}",
        "confusion_matrices.csv": b"run_id,dataset_id,protocol_id,model_id,display_name,total_val_samples,tp,fp,tn,fn\np05-test,kc1,group_cv,M5_RandomForest,RF,3,1,0,2,0\n",
        "curves.json": json.dumps({"kc1:M5_RandomForest": {"pr": [{"recall": 1.0, "precision": 1.0}], "roc": [{"fpr": 0.0, "tpr": 1.0}]}}).encode("utf-8"),
        "error_analysis.json": b"{}",
        "fold_metrics.csv": b"run_id,dataset_id,protocol_id,model_id,fold,train_obs,val_obs,train_groups,val_groups,shared_groups,train_positives,val_positives,feature_count_after_prep,config_sha256,fit_time_s,pred_time_s,status,n_samples,positive_count,negative_count,positive_prevalence,tp,fp,tn,fn,average_precision,roc_auc,accuracy,balanced_accuracy,precision,recall,f1,mcc\np05-test,kc1,group_cv,M5_RandomForest,0,10,3,5,3,0,2,1,21,cfg,0.1,0.01,ok,3,1,2,0.3333,1,0,2,0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0\n",
        "leakage_subgroups.csv": b"dataset_id,model_id,display_name,subgroup,n_samples,positive_count,negative_count,positive_prevalence,tp,fp,tn,fn,average_precision,roc_auc,accuracy,balanced_accuracy,precision,recall,f1,mcc\nkc1,M5_RandomForest,RF,all,3,1,2,0.3333,1,0,2,0,1.0,1.0,1.0,1.0,1.0,1.0,1.0,1.0\n",
        "model_summary.csv": b"run_id,dataset_id,protocol_id,model_id,display_name,score_type,positive_prevalence,n_folds,total_val_samples,total_positives,total_tp,total_fp,total_tn,total_fn,mean_fit_time_s,mean_pred_time_s,total_fit_time_s,total_pred_time_s,average_precision_mean,average_precision_std,roc_auc_mean,roc_auc_std,accuracy_mean,accuracy_std,balanced_accuracy_mean,balanced_accuracy_std,precision_mean,precision_std,recall_mean,recall_std,f1_mean,f1_std,mcc_mean,mcc_std,pooled_average_precision,pooled_roc_auc,pooled_f1,pooled_precision,pooled_recall,pooled_mcc,rank_by_mean_ap\np05-test,kc1,group_cv,M5_RandomForest,RF,probability,0.3333,1,3,1,1,0,2,0,0.1,0.01,0.1,0.01,1.0,0.0,1.0,0.0,1.0,0.0,1.0,0.0,1.0,0.0,1.0,0.0,1.0,0.0,1.0,0.0,1.0,1.0,1.0,1.0,1.0,1.0,1\n",
        "oof_predictions.csv": (
            b"dataset_id,row_id,group_id,fold,model_id,protocol_id,true_target,pred_target,positive_score,score_type,train_group_overlap,run_id\n"
            b"kc1,kc1:v1:row:000001,g1,0,M5_RandomForest,group_cv,1,1,0.9,probability,False,p05-test\n"
            b"kc1,kc1:v1:row:000002,g2,0,M5_RandomForest,group_cv,0,0,0.2,probability,False,p05-test\n"
            b"kc1,kc1:v1:row:000003,g3,0,M5_RandomForest,group_cv,0,0,0.1,probability,False,p05-test\n"
        ),
        "protocol_comparison.csv": b"dataset_id,model_id,display_name,group_average_precision_mean,conv_average_precision_mean,delta_average_precision,delta_average_precision_pp,group_roc_auc_mean,conv_roc_auc_mean,delta_roc_auc,delta_roc_auc_pp,group_f1_mean,conv_f1_mean,delta_f1,delta_f1_pp,group_precision_mean,conv_precision_mean,delta_precision,delta_precision_pp,group_recall_mean,conv_recall_mean,delta_recall,delta_recall_pp,group_balanced_accuracy_mean,conv_balanced_accuracy_mean,delta_balanced_accuracy,delta_balanced_accuracy_pp,group_mcc_mean,conv_mcc_mean,delta_mcc,delta_mcc_pp\nkc1,M5_RandomForest,RF,1.0,1.0,0.0,0.0,1.0,1.0,0.0,0.0,1.0,1.0,0.0,0.0,1.0,1.0,0.0,0.0,1.0,1.0,0.0,0.0,1.0,1.0,0.0,0.0,1.0,1.0,0.0,0.0\n",
        "timing_summary.csv": b"run_id,dataset_id,protocol_id,model_id,display_name,mean_fit_time_s,mean_pred_time_s,total_fit_time_s,total_pred_time_s\np05-test,kc1,group_cv,M5_RandomForest,RF,0.1,0.01,0.1,0.01\n",
    }
    assert set(p5_files) == ALLOWED_PHASE05_ARTIFACTS
    a5 = {}
    for k, b in p5_files.items():
        (r5 / k).write_bytes(b)
        a5[k] = compute_sha256(b)
    (r5 / "experiment_manifest.json").write_text(
        json.dumps(
            {
                "run_id": "p05-test",
                "status": "completed",
                "holdout_status": "LOCKED_UNTIL_PHASE_11",
                "created_at": "2026-12-23T00:00:00Z",
                "code_revision": "rev1",
                "protocol_sha256": "proto123",
                "datasets": {"kc1": {}},
                "model_configs": {},
                "artifacts": a5,
            }
        ),
        encoding="utf-8",
    )

    r6 = paths.runs_dir / "p06-test"
    r6.mkdir(parents=True, exist_ok=True)
    p6_files: dict[str, bytes] = {
        "bin_definitions.csv": b'dataset_id,fold,feature_name,mode,cut_points,intervals,train_min,train_max\nkc1,0,loc,3bin,"[10.0,20.0]",LOW/MED/HIGH,10.0,30.0\n',
        "itemset_parity.csv": b"dataset_id,fold,n_train,effective_min_count,apriori_itemsets,fpgrowth_itemsets,exhaustive_itemsets,exact_parity\nkc1,0,3,1,2,2,2,True\n",
        "rule_stability.csv": b"dataset_id,pattern_id,antecedent_size,training_fold_count,evaluable_val_folds,non_redundant_folds,distinct_exact_rules,median_train_lift,median_val_confidence,median_val_lift,iqr_val_lift,median_val_coverage,frac_evaluable_lift_gt1,total_val_matches,total_val_pos_matches\nkc1,loc=LOW => defects=1,1,1,1,1,1,2.0,1.0,3.0,0.0,0.3333,1.0,1,1\n",
        "rules_fold_evaluation.csv": b"dataset_id,fold,pattern_id,exact_rule_id,antecedent_size,is_redundant,train_n,train_positives,train_count_x,train_count_x_pos,train_coverage,train_support,train_confidence,train_lift,train_conf_gain,train_covered_groups,train_largest_group_frac,val_n,val_positives,val_count_x,val_count_x_pos,val_coverage,val_support,val_confidence,val_lift,val_conf_gain,val_covered_groups,val_largest_group_frac,val_undefined_reason\nkc1,0,loc=LOW => defects=1,r1,1,False,3,1,1,1,0.3333,0.3333,1.0,3.0,0.6667,1,1.0,3,1,1,1,0.3333,0.3333,1.0,3.0,0.6667,1,1.0,\n",
        "runtime_summary.csv": b"dataset_id,fold,n_train,encoding_time_s,apriori_median_s,apriori_iqr_s,fpgrowth_median_s,fpgrowth_iqr_s\nkc1,0,3,0.01,0.01,0.0,0.01,0.0\n",
        "shortlist.json": json.dumps({"kc1": [{"pattern_id": "loc=LOW => defects=1"}]}).encode("utf-8"),
    }
    assert set(p6_files) == ALLOWED_PHASE06_ARTIFACTS
    a6 = {}
    for k, b in p6_files.items():
        (r6 / k).write_bytes(b)
        a6[k] = compute_sha256(b)
    (r6 / "rules_manifest.json").write_text(
        json.dumps(
            {
                "run_id": "p06-test",
                "status": "completed",
                "holdout_status": "LOCKED_UNTIL_PHASE_11",
                "created_at": "2026-12-23T00:00:00Z",
                "code_revision": "rev1",
                "rules_config_sha256": "rcfg1",
                "datasets": {"kc1": {}},
                "artifacts": a6,
            }
        ),
        encoding="utf-8",
    )

    r7 = paths.runs_dir / "p07-test"
    r7.mkdir(parents=True, exist_ok=True)
    curve_lines = ["dataset_id,policy,loc_fraction,mean_recall,std_recall,null_reason"]
    for pol in ("rf_score_per_loc", "rf_raw_score", "smallest_first", "largest_first", "random_baseline"):
        for g in range(101):
            frac = round(g / 100.0, 2)
            if pol == "largest_first":
                mr = 1.0 if g == 100 else 0.0
            else:
                mr = 1.0 if g >= 17 else 0.0
            curve_lines.append(f"kc1,{pol},{frac},{mr},0.0,")
    rand_lines = [
        "dataset_id,fold,loc_fraction,n_permutations,eligible_defective_modules,perm_found_sum,fold_mean_recall,empirical_min_recall,empirical_max_recall"
    ]
    for g in range(101):
        frac = round(g / 100.0, 2)
        pfound = 1 if g >= 17 else 0
        rand_lines.append(f"kc1,0,{frac},1,1,{pfound},{float(pfound)},{float(pfound)},{float(pfound)}")

    p7_files: dict[str, bytes] = {
        "effort_fold_results.csv": b"dataset_id,fold,policy,eligible_modules,eligible_loc,budget_loc,eligible_defective_modules,modules_reviewed,spent_loc,spent_loc_pct,found_defective_modules,recall_at_20pct_loc\nkc1,0,rf_score_per_loc,3,60.0,12.0,1,1,10.0,16.67,1,1.0\n",
        "effort_summary.csv": b"dataset_id,policy,fold_recall_mean,fold_recall_std,pooled_recall_at_20pct_loc,pooled_modules_reviewed,pooled_eligible_modules,pooled_spent_loc,pooled_eligible_loc,pooled_found_defective,pooled_eligible_defective\nkc1,rf_score_per_loc,1.0,0.0,1.0,1.0,3,10.0,60.0,1.0,1\n",
        "exclusions.json": b"[]",
        "random_fold_curve_details.csv": ("\n".join(rand_lines) + "\n").encode("utf-8"),
        "recall_vs_loc_curve.csv": ("\n".join(curve_lines) + "\n").encode("utf-8"),
        "shap_fold_importance.csv": b"dataset_id,fold,feature_name,mean_abs_shap\nkc1,0,loc,0.1\n",
        "shap_global_importance.csv": b"dataset_id,feature_name,folds_present,mean_abs_shap,std_abs_shap,rank\nkc1,loc,1,0.1,0.0,1\n",
        "shap_local_examples.json": json.dumps(
            {
                "kc1": {
                    "true_positive": {
                        "row_id": "kc1:v1:row:000001",
                        "group_id": "g1",
                        "fold": 0,
                        "true_target": 1,
                        "pred_target": 1,
                        "rf_score": 0.9,
                        "loc": 10.0,
                        "base_value": 0.5,
                        "shap_sum": 0.4,
                        "top_feature": "loc",
                        "top_feature_shap": 0.4,
                        "shap_vector": {"loc": 0.4},
                    }
                }
            }
        ).encode("utf-8"),
    }
    assert set(p7_files) == ALLOWED_PHASE07_ARTIFACTS
    a7 = {}
    for k, b in p7_files.items():
        (r7 / k).write_bytes(b)
        a7[k] = compute_sha256(b)
    (r7 / "effort_manifest.json").write_text(
        json.dumps(
            {
                "run_id": "p07-test",
                "status": "completed",
                "holdout_status": "LOCKED_UNTIL_PHASE_11",
                "created_at": "2026-12-23T00:00:00Z",
                "code_revision": "rev1",
                "effort_config_sha256": "ecfg1",
                "source_oof_run_id": "p05-test",
                "datasets": {"kc1": {}},
                "artifacts": a7,
            }
        ),
        encoding="utf-8",
    )


def test_offline_ingest_idempotency_conflicts_and_optional_clustering(tmp_path: Path) -> None:
    paths = ResearchPaths(root=tmp_path / "research")
    _write_arff_and_partitions(paths)
    _write_minimal_runs(paths)
    db_path = tmp_path / "warehouse.sqlite3"

    res1 = ingest_collection(
        collection_id="col-offline",
        phase05_run_id="p05-test",
        phase06_run_id="p06-test",
        phase07_run_id="p07-test",
        phase08_run_id=None,
        paths=paths,
        db_path=db_path,
        verify_upstream_md5=False,
    )
    assert res1["status"] == "ingested"
    assert res1["has_clustering"] is False
    ver = verify_warehouse_collection("col-offline", db_path=db_path, paths=paths)
    assert ver["counts"]["dev_observations"] == 3
    assert ver["counts"]["oof_predictions"] == 3
    assert ver["counts"]["cluster_memberships"] == 0

    res2 = ingest_collection(
        collection_id="col-offline",
        phase05_run_id="p05-test",
        phase06_run_id="p06-test",
        phase07_run_id="p07-test",
        phase08_run_id=None,
        paths=paths,
        db_path=db_path,
        verify_upstream_md5=False,
    )
    assert res2["status"] == "noop"

    m06_path = paths.runs_dir / "p06-test" / "rules_manifest.json"
    m06_orig = m06_path.read_text(encoding="utf-8")
    m06_mod = json.loads(m06_orig)
    m06_mod["code_revision"] = "rev2"
    m06_path.write_text(json.dumps(m06_mod), encoding="utf-8")
    with pytest.raises(ValueError, match="conflicting manifest SHA-256"):
        ingest_collection(
            collection_id="col-offline",
            phase05_run_id="p05-test",
            phase06_run_id="p06-test",
            phase07_run_id="p07-test",
            phase08_run_id=None,
            paths=paths,
            db_path=db_path,
            verify_upstream_md5=False,
        )
    m06_path.write_text(m06_orig, encoding="utf-8")
    assert verify_warehouse_collection("col-offline", db_path=db_path, paths=paths)["verified"] is True


def test_offline_rejects_holdout_leakage_tampered_bytes_duplicate_oof_and_extra_artifact(tmp_path: Path) -> None:
    paths = ResearchPaths(root=tmp_path / "research")
    _write_arff_and_partitions(paths)
    _write_minimal_runs(paths)
    db_path = tmp_path / "wh_err.sqlite3"

    oof_p = paths.runs_dir / "p05-test" / "oof_predictions.csv"
    m05_p = paths.runs_dir / "p05-test" / "experiment_manifest.json"
    orig_oof = oof_p.read_bytes()
    orig_m05 = m05_p.read_bytes()

    leak_oof = orig_oof + b"kc1,kc1:v1:row:000004,g4,0,M5_RandomForest,group_cv,1,1,0.95,probability,False,p05-test\n"
    oof_p.write_bytes(leak_oof)
    m05_d = json.loads(orig_m05.decode("utf-8"))
    m05_d["artifacts"]["oof_predictions.csv"] = compute_sha256(leak_oof)
    m05_p.write_text(json.dumps(m05_d), encoding="utf-8")
    with pytest.raises(ValueError, match="development-only contract"):
        ingest_collection("col-leak", "p05-test", "p06-test", "p07-test", None, paths=paths, db_path=db_path, verify_upstream_md5=False)

    dup_oof = orig_oof + b"kc1,kc1:v1:row:000001,g1,1,M5_RandomForest,group_cv,1,1,0.8,probability,False,p05-test\n"
    oof_p.write_bytes(dup_oof)
    m05_d["artifacts"]["oof_predictions.csv"] = compute_sha256(dup_oof)
    m05_p.write_text(json.dumps(m05_d), encoding="utf-8")
    with pytest.raises(sqlite3.IntegrityError):
        ingest_collection("col-dup", "p05-test", "p06-test", "p07-test", None, paths=paths, db_path=db_path, verify_upstream_md5=False)

    oof_p.write_bytes(orig_oof)
    m05_p.write_bytes(orig_m05)

    oof_p.write_bytes(orig_oof + b"\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        ingest_collection("col-tamper", "p05-test", "p06-test", "p07-test", None, paths=paths, db_path=db_path, verify_upstream_md5=False)
    oof_p.write_bytes(orig_oof)

    m05_d = json.loads(orig_m05.decode("utf-8"))
    m05_d["artifacts"]["extra.csv"] = "0" * 64
    m05_p.write_text(json.dumps(m05_d), encoding="utf-8")
    with pytest.raises(ValueError, match="artifact set mismatch"):
        ingest_collection("col-extra", "p05-test", "p06-test", "p07-test", None, paths=paths, db_path=db_path, verify_upstream_md5=False)
    m05_p.write_bytes(orig_m05)

    m07_p = paths.runs_dir / "p07-test" / "effort_manifest.json"
    m07_d = json.loads(m07_p.read_text(encoding="utf-8"))
    m07_d["source_oof_run_id"] = "other-run"
    m07_p.write_text(json.dumps(m07_d), encoding="utf-8")
    with pytest.raises(ValueError, match="source_oof_run_id"):
        ingest_collection("col-link", "p05-test", "p06-test", "p07-test", None, paths=paths, db_path=db_path, verify_upstream_md5=False)


def test_real_warehouse_dev_v1_if_present() -> None:
    db = default_warehouse_db_path()
    if not db.exists():
        pytest.skip("research_warehouse.sqlite3 not present in clean offline checkout")
    ver = verify_warehouse_collection("dev-v1", db_path=db)
    assert ver["verified"] is True
    assert ver["counts"]["dev_observations"] == 10394
    assert ver["counts"]["oof_predictions"] == 145516
    assert ver["counts"]["model_fold_metrics"] == 280
    assert ver["counts"]["effort_curves"] == 1010
    assert ver["counts"]["random_fold_curve_details"] == 2020
    assert ver["counts"]["cluster_memberships"] == 10394
