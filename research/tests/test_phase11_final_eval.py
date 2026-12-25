"""Phase 11 synthetic-fixture tests for freeze, finalization guards, verification, and reproduction."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from ml_engine.research.data.provenance import ResearchPaths


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
from ml_engine.research.final_eval import (
    CONFIRM_UNLOCK_TOKEN,
    finalize_evaluation,
    prepare_freeze,
    reproduce_final_run,
    verify_final_run,
)
from ml_engine.research.final_warehouse import ingest_final_run_to_warehouse


def _write_synthetic_workspace(root: Path, flip_holdout_labels: bool = False) -> ResearchPaths:
    paths = ResearchPaths(root=root)
    for d in (paths.raw_dir, paths.manifests_dir, paths.interim_dir, paths.configs_dir, paths.runs_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Copy configs from repo or write minimal coherent configs
    (paths.configs_dir / "protocol_v1.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "feature_allowlist": [
                    "loc", "v(g)", "ev(g)", "iv(g)", "n", "v", "l", "d", "i", "e", "b", "t",
                    "lOCode", "lOComment", "lOBlank", "locCodeAndComment", "uniq_Op", "uniq_Opnd",
                    "total_Op", "total_Opnd", "branchCount",
                ],
            }
        ),
        encoding="utf-8",
    )
    (paths.configs_dir / "rules_v1.json").write_text(
        json.dumps(
            {
                "features": ["loc", "v(g)", "ev(g)", "v", "d", "e"],
                "min_support": 0.02,
                "min_joint_count": 3,
                "min_confidence": 0.25,
                "min_lift": 1.1,
            }
        ),
        encoding="utf-8",
    )
    (paths.configs_dir / "effort_v1.json").write_text(
        json.dumps(
            {
                "budget_fraction": 0.20,
                "deterministic_policies": ["rf_score_per_loc", "rf_raw_score", "smallest_first", "largest_first"],
                "random_permutations": 20,
                "random_seed": 42,
            }
        ),
        encoding="utf-8",
    )

    # Minimal phase05-dev-v2 selection summary & phase06-dev shortlist
    p05 = paths.runs_dir / "phase05-dev-v2"
    p05.mkdir(parents=True, exist_ok=True)
    with (p05 / "model_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset_id", "protocol_id", "model_id", "average_precision_mean", "f1_mean", "recall_mean"])
        w.writeheader()
        for ds in ("kc1", "jm1"):
            for mid, ap in (
                ("M0_DummyPrior", 0.2), ("M1_DecisionTree", 0.3), ("M2_GaussianNB", 0.31),
                ("M3_KNN5", 0.32), ("M4_RBF_SVC", 0.33), ("M5_RandomForest", 0.55), ("M6_AdaBoost", 0.34),
            ):
                w.writerow({"dataset_id": ds, "protocol_id": "group_cv", "model_id": mid, "average_precision_mean": ap, "f1_mean": ap, "recall_mean": ap})

    p06 = paths.runs_dir / "phase06-dev" / "tables"
    p06.mkdir(parents=True, exist_ok=True)
    with (p06 / "rule_shortlist.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset_id", "shortlist_rank", "pattern_id", "antecedent_size", "training_fold_count", "evaluable_val_folds", "non_redundant_folds"])
        w.writeheader()
        for ds in ("kc1", "jm1"):
            for r in range(1, 6):
                pid = "ev(g)=HIGH & loc=HIGH => defects=1" if r == 1 else "loc=HIGH & v(g)=HIGH => defects=1" if r == 2 else "d=HIGH => defects=1" if r == 3 else "e=HIGH => defects=1" if r == 4 else "nonexistent_bin=HIGH => defects=1"
                w.writerow({"dataset_id": ds, "shortlist_rank": r, "pattern_id": pid, "antecedent_size": 1, "training_fold_count": 10, "evaluable_val_folds": 10, "non_redundant_folds": 10})

    # Synthetic ARFF + manifests + primary splits for kc1 & jm1
    attrs = [
        "loc", "v(g)", "ev(g)", "iv(g)", "n", "v", "l", "d", "i", "e", "b", "t",
        "lOCode", "lOComment", "lOBlank", "locCodeAndComment", "uniq_Op", "uniq_Opnd",
        "total_Op", "total_Opnd", "branchCount",
    ]
    for ds_id, openml_id in (("kc1", 1067), ("jm1", 1053)):
        arff_lines = [f"@relation {ds_id}"] + [f"@attribute {a} numeric" for a in attrs] + ["@attribute defects {false,true}", "@data"]
        split_rows: list[dict[str, str]] = []
        for idx in range(60):
            is_holdout = idx >= 46
            gid = f"g_{idx // 2}"  # Repeated predictor groups (2 modules per group)
            if idx == 59:
                loc_v = 0.0  # Non-positive LOC edge case in holdout
            elif idx == 58:
                loc_v = 12.5  # Fractional LOC edge case
            else:
                loc_v = float((idx % 15) + 1) * 5.0
            vals = [loc_v if a == "loc" else float((idx % 10) + 1) for a in attrs]
            lbl = idx % 3 == 0
            if is_holdout and flip_holdout_labels:
                lbl = not lbl
            arff_lines.append(",".join([str(v) for v in vals] + ["true" if lbl else "false"]))
            split_rows.append(
                {
                    "row_id": f"{ds_id}_{idx}",
                    "group_id": gid,
                    "partition": "final_holdout_LOCKED" if is_holdout else "development",
                }
            )
        arff_p = paths.raw_file_path(ds_id, f"{ds_id}.arff")
        arff_p.parent.mkdir(parents=True, exist_ok=True)
        arff_p.write_text("\n".join(arff_lines) + "\n", encoding="utf-8")
        raw_sha = sha256_file(arff_p)
        paths.manifest_path(ds_id).write_text(
            json.dumps(
                {
                    "dataset_id": ds_id,
                    "dataset_name": ds_id.upper(),
                    "openml_id": openml_id,
                    "dataset_version": 1,
                    "source_provider": "synthetic",
                    "source_url": "synthetic://local",
                    "download_url": "synthetic://local",
                    "original_filename": f"{ds_id}.arff",
                    "file_format": "arff",
                    "retrieval_timestamp": "2026-12-24T00:00:00Z",
                    "upstream_checksum": "0" * 32,
                    "local_md5": "0" * 32,
                    "local_sha256": raw_sha,
                    "raw_file_size": arff_p.stat().st_size,
                    "parser_version": "arff-purepy-v1.0",
                    "schema_version": "research-manifest-v1.0",
                    "target_column": "defects",
                    "positive_class": "true",
                    "feature_names": attrs,
                    "feature_count": 21,
                    "row_count": 60,
                    "citation": "synthetic",
                    "license_or_usage_status": "test",
                    "verification_status": "verified",
                }
            ),
            encoding="utf-8",
        )
        part_dir = paths.interim_dataset_dir(ds_id) / "partitions"
        part_dir.mkdir(parents=True, exist_ok=True)
        p_csv = part_dir / "primary_split.csv"
        with p_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["row_id", "group_id", "partition"])
            w.writeheader()
            w.writerows(split_rows)
        g_csv = part_dir / "dev_group_cv_folds.csv"
        g_csv.write_text("row_id,group_id,fold\n", encoding="utf-8")
        (paths.manifests_dir / f"{ds_id}.partition.manifest.json").write_text(
            json.dumps(
                {
                    "dataset_id": ds_id,
                    "dataset_sha256": raw_sha,
                    "primary_split": {
                        "development": {"observations": 46},
                        "final_holdout_LOCKED": {"observations": 14},
                    },
                }
            ),
            encoding="utf-8",
        )
    return paths


def test_phase11_freeze_is_label_blind_and_finalize_guards_work(tmp_path: Path) -> None:
    p1 = _write_synthetic_workspace(tmp_path / "w1", flip_holdout_labels=False)
    p2 = _write_synthetic_workspace(tmp_path / "w2", flip_holdout_labels=True)

    f1 = prepare_freeze(paths=p1, out_config=tmp_path / "f1.json", out_rationale=tmp_path / "r1.md", verify_upstream_md5=False)
    prepare_freeze(paths=p2, out_config=tmp_path / "f2.json", out_rationale=tmp_path / "r2.md", verify_upstream_md5=False)

    # Changing holdout labels must NOT alter freeze protocol, selection, or shortlist
    j1 = json.loads((tmp_path / "f1.json").read_text(encoding="utf-8"))
    j2 = json.loads((tmp_path / "f2.json").read_text(encoding="utf-8"))
    j1["created_at_utc"] = j2["created_at_utc"] = "fixed"
    j1["datasets"]["kc1"]["raw_sha256"] = j2["datasets"]["kc1"]["raw_sha256"] = "fixed"
    j1["datasets"]["jm1"]["raw_sha256"] = j2["datasets"]["jm1"]["raw_sha256"] = "fixed"
    j1["datasets"]["kc1"]["partition_manifest_sha256"] = j2["datasets"]["kc1"]["partition_manifest_sha256"] = "fixed"
    j1["datasets"]["jm1"]["partition_manifest_sha256"] = j2["datasets"]["jm1"]["partition_manifest_sha256"] = "fixed"
    assert j1 == j2

    # Wrong confirm token or wrong freeze SHA-256 rejected
    with pytest.raises(PermissionError):
        finalize_evaluation(
            freeze_path=tmp_path / "f1.json",
            expected_freeze_sha256=f1["freeze_sha256"],
            confirm_unlock="NO",
            paths=p1,
            require_clean_git=False,
            verify_upstream_md5=False,
        )
    with pytest.raises(ValueError, match="Freeze SHA-256 mismatch"):
        finalize_evaluation(
            freeze_path=tmp_path / "f1.json",
            expected_freeze_sha256="0" * 64,
            confirm_unlock=CONFIRM_UNLOCK_TOKEN,
            paths=p1,
            require_clean_git=False,
            verify_upstream_md5=False,
        )

    # Speed up synthetic bootstrap test while keeping production default 1000
    f1_obj = json.loads((tmp_path / "f1.json").read_text(encoding="utf-8"))
    f1_obj["uncertainty"]["n_draws"] = 50
    (tmp_path / "f1.json").write_text(json.dumps(f1_obj), encoding="utf-8")
    fast_sha = sha256_file(tmp_path / "f1.json")

    # Official synthetic evaluation succeeds, verifies, reproduces, and blocks re-entry
    manifest = finalize_evaluation(
        freeze_path=tmp_path / "f1.json",
        expected_freeze_sha256=fast_sha,
        confirm_unlock=CONFIRM_UNLOCK_TOKEN,
        run_id="syn-final-1",
        paths=p1,
        require_clean_git=False,
        verify_upstream_md5=False,
    )
    assert manifest["status"] == "completed"
    ver = verify_final_run(p1.runs_dir / "syn-final-1", paths=p1)
    assert ver["verified"] is True
    assert ver["total_predictions"] == 196  # 2 projects * 14 holdout * 7 models

    repro = reproduce_final_run(
        official_dir=p1.runs_dir / "syn-final-1",
        repro_dir=tmp_path / "repro_out",
        freeze_path=tmp_path / "f1.json",
        paths=p1,
        verify_upstream_md5=False,
    )
    assert repro["reproduced"] is True

    # Re-entry blocked even under a new run_id
    with pytest.raises(RuntimeError, match="fail-closed guard"):
        finalize_evaluation(
            freeze_path=tmp_path / "f1.json",
            expected_freeze_sha256=fast_sha,
            confirm_unlock=CONFIRM_UNLOCK_TOKEN,
            run_id="syn-final-2",
            paths=p1,
            require_clean_git=False,
            verify_upstream_md5=False,
        )

    # Active exclusive lock blocks concurrent invocation
    lock_file = p1.runs_dir / ".phase11_eval.lock"
    lock_file.write_text("locked", encoding="utf-8")
    with pytest.raises(RuntimeError, match="lock already held"):
        finalize_evaluation(
            freeze_path=tmp_path / "f1.json",
            expected_freeze_sha256=fast_sha,
            confirm_unlock=CONFIRM_UNLOCK_TOKEN,
            run_id="syn-final-3",
            paths=p1,
            require_clean_git=False,
            verify_upstream_md5=False,
        )
    lock_file.unlink()

    # Ingest into separate final warehouse and refuse overwrite of existing DB
    wh = ingest_final_run_to_warehouse(p1.runs_dir / "syn-final-1", db_path=tmp_path / "final_wh.sqlite3", paths=p1)
    assert wh["ingested"] is True
    with pytest.raises(FileExistsError, match="Refusing to overwrite existing database"):
        ingest_final_run_to_warehouse(p1.runs_dir / "syn-final-1", db_path=tmp_path / "final_wh.sqlite3", paths=p1)


def test_phase11_fail_closed_interruption_and_artifact_only_verification(tmp_path: Path) -> None:
    p_int = _write_synthetic_workspace(tmp_path / "w_int", flip_holdout_labels=False)
    f_int = prepare_freeze(paths=p_int, out_config=tmp_path / "f_int.json", out_rationale=tmp_path / "r_int.md", verify_upstream_md5=False)
    # Simulated kc1 in_progress interruption blocks subsequent entry
    study_path = p_int.runs_dir / "phase11_study_record.json"
    study_path.write_text(
        json.dumps({"schema_version": "phase11-final-v1.0", "projects": {"kc1": {"status": "in_progress", "run_id": "prev"}}}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="fail-closed guard"):
        finalize_evaluation(
            freeze_path=tmp_path / "f_int.json",
            expected_freeze_sha256=f_int["freeze_sha256"],
            confirm_unlock=CONFIRM_UNLOCK_TOKEN,
            run_id="syn-retry",
            paths=p_int,
            require_clean_git=False,
            verify_upstream_md5=False,
        )

    # Run a clean synthetic evaluation and verify artifact-only verification works WITHOUT raw ARFFs
    p_art = _write_synthetic_workspace(tmp_path / "w_art", flip_holdout_labels=False)
    prepare_freeze(paths=p_art, out_config=tmp_path / "f_art.json", out_rationale=tmp_path / "r_art.md", verify_upstream_md5=False)
    f_obj = json.loads((tmp_path / "f_art.json").read_text(encoding="utf-8"))
    f_obj["uncertainty"]["n_draws"] = 20
    (tmp_path / "f_art.json").write_text(json.dumps(f_obj), encoding="utf-8")
    f_sha = sha256_file(tmp_path / "f_art.json")
    run_dir = p_art.runs_dir / "syn-art"
    finalize_evaluation(
        freeze_path=tmp_path / "f_art.json",
        expected_freeze_sha256=f_sha,
        confirm_unlock=CONFIRM_UNLOCK_TOKEN,
        run_id="syn-art",
        paths=p_art,
        require_clean_git=False,
        verify_upstream_md5=False,
    )
    # Remove raw ARFFs to prove verify_final_run never touches raw holdout data
    for ds_id in ("kc1", "jm1"):
        (p_art.raw_dataset_dir(ds_id) / f"{ds_id}.arff").unlink()
    assert verify_final_run(run_dir, paths=p_art)["verified"] is True

    # Empty datasets object rejected
    manifest_p = run_dir / "final_manifest.json"
    orig_manifest = manifest_p.read_text(encoding="utf-8")
    bad_empty = json.loads(orig_manifest)
    bad_empty["datasets"] = {}
    manifest_p.write_text(json.dumps(bad_empty), encoding="utf-8")
    with pytest.raises(AssertionError, match="exact datasets"):
        verify_final_run(run_dir, paths=p_art)

    # Incomplete project set rejected
    bad_one = json.loads(orig_manifest)
    del bad_one["datasets"]["jm1"]
    manifest_p.write_text(json.dumps(bad_one), encoding="utf-8")
    with pytest.raises(AssertionError, match="exact datasets"):
        verify_final_run(run_dir, paths=p_art)

    # Extra/missing artifact key rejected
    bad_art = json.loads(orig_manifest)
    bad_art["datasets"]["kc1"]["artifacts"]["extra.csv"] = "0" * 64
    manifest_p.write_text(json.dumps(bad_art), encoding="utf-8")
    with pytest.raises(AssertionError, match="artifact set mismatch"):
        verify_final_run(run_dir, paths=p_art)
    manifest_p.write_text(orig_manifest, encoding="utf-8")

    # Duplicate prediction row_id rejected (with updated manifest sha so we hit row check)
    pred_p = run_dir / "kc1" / "final_predictions.csv"
    orig_pred = pred_p.read_text(encoding="utf-8")
    lines = orig_pred.splitlines()
    pred_p.write_text("\n".join(lines + [lines[1]]) + "\n", encoding="utf-8")
    bad_cnt = json.loads(orig_manifest)
    bad_cnt["datasets"]["kc1"]["artifacts"]["final_predictions.csv"] = sha256_file(pred_p)
    bad_cnt["datasets"]["kc1"]["predictions_count"] = len(lines)
    manifest_p.write_text(json.dumps(bad_cnt), encoding="utf-8")
    with pytest.raises(AssertionError, match="duplicate row_id"):
        verify_final_run(run_dir, paths=p_art)
    pred_p.write_text(orig_pred, encoding="utf-8")
    manifest_p.write_text(orig_manifest, encoding="utf-8")


def test_verify_final_run_receipt_bom_and_rejection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p_art = _write_synthetic_workspace(tmp_path / "w_bom", flip_holdout_labels=False)
    prepare_freeze(paths=p_art, out_config=tmp_path / "f_bom.json", out_rationale=tmp_path / "r_bom.md", verify_upstream_md5=False)
    f_obj = json.loads((tmp_path / "f_bom.json").read_text(encoding="utf-8"))
    f_obj["uncertainty"]["n_draws"] = 10
    (tmp_path / "f_bom.json").write_text(json.dumps(f_obj), encoding="utf-8")
    f_sha = sha256_file(tmp_path / "f_bom.json")
    run_dir = p_art.runs_dir / "syn-bom"
    finalize_evaluation(
        freeze_path=tmp_path / "f_bom.json",
        expected_freeze_sha256=f_sha,
        confirm_unlock=CONFIRM_UNLOCK_TOKEN,
        run_id="syn-bom",
        paths=p_art,
        require_clean_git=False,
        verify_upstream_md5=False,
    )
    for ds_id in ("kc1", "jm1"):
        (p_art.raw_dataset_dir(ds_id) / f"{ds_id}.arff").unlink()

    # Ensure verify_final_run never touches parse_arff
    import ml_engine.research.final_eval as fe_mod
    monkeypatch.setattr(fe_mod, "parse_arff", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("raw ARFF read forbidden")))

    receipt_p = p_art.runs_dir / "phase11_freeze_receipt.json"
    receipt_json = json.dumps({"schema_version": "phase11-freeze-receipt-v1.0", "freeze_sha256": f_sha})

    # 1. Plain UTF-8 receipt passes
    receipt_p.write_bytes(receipt_json.encode("utf-8"))
    assert verify_final_run(run_dir, paths=p_art)["verified"] is True

    # 2. UTF-8 with BOM (EF BB BF) passes and preserves original bytes
    bom_bytes = b"\xef\xbb\xbf" + receipt_json.encode("utf-8")
    receipt_p.write_bytes(bom_bytes)
    assert verify_final_run(run_dir, paths=p_art)["verified"] is True
    assert receipt_p.read_bytes() == bom_bytes

    # 3. Malformed JSON rejected
    receipt_p.write_bytes(b"\xef\xbb\xbf{bad json")
    with pytest.raises(json.JSONDecodeError):
        verify_final_run(run_dir, paths=p_art)

    # 4. Mismatched freeze_sha256 rejected
    receipt_p.write_bytes(b"\xef\xbb\xbf" + json.dumps({"freeze_sha256": "0" * 64}).encode("utf-8"))
    with pytest.raises(AssertionError, match="disagrees"):
        verify_final_run(run_dir, paths=p_art)
