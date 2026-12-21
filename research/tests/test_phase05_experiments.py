"""Offline tests for Phase 05 preprocessing, 7 classifiers, OOF metrics, and RQ5."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from ml_engine.research.data.acquisition import import_local_dataset
from ml_engine.research.data.partitioning import prepare_dataset_partitions
from ml_engine.research.data.provenance import ResearchPaths
from ml_engine.research.data.registry import NASA_MCCABE_HALSTEAD_FEATURES
from ml_engine.research.experiments import (
    _load_development_inputs,
    _selection_sort_key,
    compare_deterministic_runs,
    run_comparison_experiment,
)
from ml_engine.research.metrics import compute_classification_metrics
from ml_engine.research.models import (
    MODEL_SPECS,
    extract_positive_score,
    get_model_config_snapshot,
)
from ml_engine.research.preprocessing import build_fold_preprocessor

REPO_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_SRC = REPO_ROOT / "research" / "configs" / "protocol_v1.json"
SCANNER_MODEL_PATH = REPO_ROOT / "ml_engine" / "serialized" / "defect_model_v1.joblib"
EXPECTED_SCANNER_MODEL_SHA256 = (
    "c666769811c6e4bcfe61ee877017ec3a35f7c604d22262d3ea5c850b02a93ee6"
)


def _build_fixture_arff(rows: list[str]) -> bytes:
    lines = ["@relation kc1_phase05_fixture"]
    for feat in NASA_MCCABE_HALSTEAD_FEATURES:
        lines.append(f"@attribute {feat} numeric")
    lines.append("@attribute defects {false,true}")
    lines.append("@data")
    lines.extend(rows)
    return ("\n".join(lines) + "\n").encode("utf-8")


def _make_fixture_rows() -> list[str]:
    rows: list[str] = []
    # 50 groups: 20 positive, 30 negative, with some repeated groups and missing values
    for g in range(1, 51):
        label = "true" if g <= 20 else "false"
        vals = [str(g * (i + 1)) for i in range(21)]
        if g == 50:
            vals[16] = "?"  # missing in one row
        vec = ",".join(vals)
        rows.append(f"{vec},{label}")
        if g <= 10:
            rows.append(f"{vec},{label}")  # repeated predictor vector
    return rows


def _setup_prepared_workspace(tmp_path: Path) -> ResearchPaths:
    paths = ResearchPaths(root=tmp_path / "research")
    paths.configs_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PROTOCOL_SRC, paths.configs_dir / "protocol_v1.json")
    arff_path = tmp_path / "kc1_fixture.arff"
    arff_path.write_bytes(_build_fixture_arff(_make_fixture_rows()))
    import_local_dataset("kc1", arff_path, paths=paths, verify_upstream_md5=False)
    prepare_dataset_partitions("kc1", seed=42, paths=paths, verify_upstream_md5=False)
    return paths


def test_training_only_imputation_constant_removal_and_scaling() -> None:
    x_train = np.array(
        [
            [1.0, 5.0, 10.0],
            [2.0, 5.0, 20.0],
            [np.nan, 5.0, 30.0],
            [4.0, 5.0, 40.0],
        ],
        dtype=np.float64,
    )
    # Validation has extreme outlier, missing value in col 2 (not missing in train), and non-constant col 1
    x_val = np.array(
        [
            [1e9, 999.0, np.nan],
            [3.0, 5.0, 25.0],
        ],
        dtype=np.float64,
    )
    prep = build_fold_preprocessor(requires_scaling=True)
    x_tr_t = prep.fit_transform(x_train)
    # Constant col 1 removed -> 2 features remain
    assert x_tr_t.shape == (4, 2)
    # Fitted median for col 0 is 2.0 (from [1, 2, 4]) regardless of x_val
    assert prep.named_steps["imputer"].statistics_[0] == 2.0
    assert prep.named_steps["imputer"].statistics_[2] == 25.0

    x_va_t = prep.transform(x_val)
    assert x_va_t.shape == (2, 2)
    assert np.all(np.isfinite(x_va_t))


def test_model_configs_and_positive_score_extraction() -> None:
    assert len(MODEL_SPECS) == 7
    ids = [m.model_id for m in MODEL_SPECS]
    assert ids == [
        "M0_DummyPrior",
        "M1_DecisionTree",
        "M2_GaussianNB",
        "M3_KNN5",
        "M4_RBF_SVC",
        "M5_RandomForest",
        "M6_AdaBoost",
    ]
    snaps = [get_model_config_snapshot(m) for m in MODEL_SPECS]
    assert all(len(s["config_sha256"]) == 64 for s in snaps)

    # SVM uses decision_function (not probability)
    x_tr = np.array([[0.0, 0.0], [0.1, 0.1], [5.0, 5.0], [5.1, 5.1]])
    y_tr = np.array([0, 0, 1, 1])
    svc = MODEL_SPECS[4].factory()
    svc.fit(x_tr, y_tr)
    scores = extract_positive_score(svc, x_tr, "decision_function")
    assert scores.shape == (4,)
    assert scores[3] > scores[0]


def test_metrics_ap_and_confusion_reconciliation() -> None:
    y_true = np.array([0, 1, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 0, 1])
    y_score = np.array([0.1, 0.9, 0.6, 0.3, 0.8])
    m = compute_classification_metrics(y_true, y_pred, y_score)
    assert m["tp"] == 2
    assert m["fp"] == 1
    assert m["tn"] == 1
    assert m["fn"] == 1
    assert m["tp"] + m["fp"] + m["tn"] + m["fn"] == len(y_true)
    assert m["average_precision"] == round(float(average_precision_score(y_true, y_score)), 6)


def test_holdout_lock_rejects_holdout_row_in_cv(tmp_path: Path) -> None:
    paths = _setup_prepared_workspace(tmp_path)
    part_dir = paths.interim_dataset_dir("kc1") / "partitions"
    primary = pd.read_csv(part_dir / "primary_split.csv")
    holdout_row = primary[primary["partition"] == "final_holdout_LOCKED"].iloc[0]["row_id"]

    gcv_path = part_dir / "dev_group_cv_folds.csv"
    gcv = pd.read_csv(gcv_path)
    gcv.loc[0, "row_id"] = holdout_row
    gcv.to_csv(gcv_path, index=False)

    # Update manifest checksum to pass checksum check and hit the holdout lock assertion
    mpath = paths.manifests_dir / "kc1.partition.manifest.json"
    m = json.loads(mpath.read_text(encoding="utf-8"))
    m["artifacts"]["dev_group_cv_folds_csv"]["sha256"] = hashlib.sha256(gcv_path.read_bytes()).hexdigest()
    mpath.write_text(json.dumps(m), encoding="utf-8")

    with pytest.raises(AssertionError, match="Holdout leakage detected"):
        _load_development_inputs("kc1", paths, verify_upstream_md5=False)


def test_end_to_end_experiment_determinism_and_no_overwrite(tmp_path: Path) -> None:
    paths = _setup_prepared_workspace(tmp_path)
    m1 = run_comparison_experiment(["kc1"], "run-a", paths=paths, verify_upstream_md5=False)
    run_comparison_experiment(["kc1"], "run-b", paths=paths, verify_upstream_md5=False)

    assert m1["status"] == "completed"
    assert m1["holdout_status"] == "LOCKED_UNTIL_PHASE_11"
    # 1 dataset * 2 protocols * 7 models * actual_n_splits
    part_m = json.loads((paths.manifests_dir / "kc1.partition.manifest.json").read_text(encoding="utf-8"))
    n_folds = part_m["development_group_cv"]["actual_n_splits"]
    n_dev = part_m["primary_split"]["development"]["observations"]
    assert m1["counts"]["total_fits"] == 2 * 7 * n_folds
    assert m1["counts"]["total_oof_predictions"] == 2 * 7 * n_dev

    repro = compare_deterministic_runs(paths.runs_dir / "run-a", paths.runs_dir / "run-b")
    assert repro["deterministic_match"] is True

    # Cannot overwrite existing run
    with pytest.raises(FileExistsError, match="already exists"):
        run_comparison_experiment(["kc1"], "run-a", paths=paths, verify_upstream_md5=False)

    # Leakage subgroup counts sum to n_dev per model
    sub_df = pd.read_csv(paths.runs_dir / "run-a" / "leakage_subgroups.csv")
    for mid in [s.model_id for s in MODEL_SPECS]:
        assert int(sub_df[sub_df["model_id"] == mid]["n_samples"].sum()) == n_dev

    # Protocol comparison arithmetic check
    comp_df = pd.read_csv(paths.runs_dir / "run-a" / "protocol_comparison.csv")
    r0 = comp_df.iloc[0]
    assert np.isclose(r0["delta_average_precision"], r0["conv_average_precision_mean"] - r0["group_average_precision_mean"], atol=1e-5)

    # OOF CSV preserves full-precision scores matching fold_metrics within 1e-6
    oof_df = pd.read_csv(paths.runs_dir / "run-a" / "oof_predictions.csv")
    fm_df = pd.read_csv(paths.runs_dir / "run-a" / "fold_metrics.csv")
    for (ds, proto, mid, fld), grp in oof_df.groupby(["dataset_id", "protocol_id", "model_id", "fold"]):
        ap_recomp = float(average_precision_score(grp["true_target"], grp["positive_score"]))
        ap_saved = float(
            fm_df[
                (fm_df["dataset_id"] == ds)
                & (fm_df["protocol_id"] == proto)
                & (fm_df["model_id"] == mid)
                & (fm_df["fold"] == fld)
            ]["average_precision"].iloc[0]
        )
        assert abs(ap_recomp - ap_saved) <= 1e-6

    # Scanner model SHA-256 unchanged
    assert hashlib.sha256(SCANNER_MODEL_PATH.read_bytes()).hexdigest() == EXPECTED_SCANNER_MODEL_SHA256


def test_candidate_tie_breaking_policy() -> None:
    r1 = {"model_id": "M5_RandomForest", "average_precision_mean": 0.5, "f1_mean": 0.4, "recall_mean": 0.3}
    r2 = {"model_id": "M4_RBF_SVC", "average_precision_mean": 0.5, "f1_mean": 0.45, "recall_mean": 0.3}
    ranked = sorted([r1, r2], key=_selection_sort_key)
    assert ranked[0]["model_id"] == "M4_RBF_SVC"
