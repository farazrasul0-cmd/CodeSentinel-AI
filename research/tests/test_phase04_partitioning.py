"""Offline tests for Phase 04 leakage-safe partitioning and protocol integrity."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import pytest

from ml_engine.research.data.acquisition import import_local_dataset
from ml_engine.research.data.fingerprints import FingerprintedRow
from ml_engine.research.data.partitioning import (
    _build_dev_group_cv,
    _select_primary_split,
    prepare_dataset_partitions,
)
from ml_engine.research.data.provenance import ResearchPaths, compute_sha256
from ml_engine.research.data.registry import NASA_MCCABE_HALSTEAD_FEATURES

REPO_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_SRC = REPO_ROOT / "research" / "configs" / "protocol_v1.json"


def _build_fixture_arff(rows: list[str]) -> bytes:
    lines = ["@relation kc1_phase04_fixture"]
    for feat in NASA_MCCABE_HALSTEAD_FEATURES:
        lines.append(f"@attribute {feat} numeric")
    lines.append("@attribute defects {false,true}")
    lines.append("@data")
    lines.extend(rows)
    return ("\n".join(lines) + "\n").encode("utf-8")


def _make_rich_fixture_rows() -> list[str]:
    rows: list[str] = []
    # 30 distinct groups: 10 positive, 18 negative, 2 conflicting-label groups with repeats
    for g in range(1, 29):
        label = "true" if g <= 10 else "false"
        vec = ",".join(str(g * (i + 1)) for i in range(21))
        rows.append(f"{vec},{label}")
        if g <= 6:
            # Repeated predictor vector with identical label
            rows.append(f"{vec},{label}")
    # Conflicting-label group A (3 rows: 2 false, 1 true)
    vec_a = ",".join(str(100 + i) for i in range(21))
    rows.extend([f"{vec_a},false", f"{vec_a},false", f"{vec_a},true"])
    # Conflicting-label group B (2 rows: 1 false, 1 true)
    vec_b = ",".join(str(200 + i) for i in range(21))
    rows.extend([f"{vec_b},false", f"{vec_b},true"])
    return rows


def _setup_workspace(tmp_path: Path, dataset_id: str = "kc1") -> ResearchPaths:
    paths = ResearchPaths(root=tmp_path / "research")
    paths.configs_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PROTOCOL_SRC, paths.configs_dir / "protocol_v1.json")
    arff_path = tmp_path / f"{dataset_id}_fixture.arff"
    arff_path.write_bytes(_build_fixture_arff(_make_rich_fixture_rows()))
    import_local_dataset(dataset_id, arff_path, paths=paths, verify_upstream_md5=False)
    return paths


def test_primary_and_cv_group_separation_and_conflicting_groups(tmp_path: Path) -> None:
    paths = _setup_workspace(tmp_path, "kc1")
    manifest = prepare_dataset_partitions(
        "kc1",
        seed=42,
        paths=paths,
        verify_upstream_md5=False,
    )
    assert manifest["holdout_status"] == "LOCKED_UNTIL_PHASE_11"
    assert manifest["primary_split"]["group_overlap_between_dev_and_holdout"] == 0
    assert manifest["development_group_cv"]["group_overlap_across_folds"] == 0

    part_dir = paths.interim_dataset_dir("kc1") / "partitions"
    primary_rows = list(csv.DictReader((part_dir / "primary_split.csv").open()))
    dev_groups = {r["group_id"] for r in primary_rows if r["partition"] == "development"}
    holdout_groups = {r["group_id"] for r in primary_rows if r["partition"] == "final_holdout_LOCKED"}
    assert dev_groups.isdisjoint(holdout_groups)
    assert len(primary_rows) == len(_make_rich_fixture_rows())

    cv_rows = list(csv.DictReader((part_dir / "dev_group_cv_folds.csv").open()))
    assert len(cv_rows) == manifest["primary_split"]["development"]["observations"]
    seen_row_ids = [r["row_id"] for r in cv_rows]
    assert len(seen_row_ids) == len(set(seen_row_ids))

    group_to_folds: dict[str, set[str]] = {}
    for r in cv_rows:
        group_to_folds.setdefault(r["group_id"], set()).add(r["fold"])
    assert all(len(folds) == 1 for folds in group_to_folds.values())


def test_conventional_cv_reports_group_overlap_and_manifest_checksums(tmp_path: Path) -> None:
    paths = _setup_workspace(tmp_path, "kc1")
    manifest = prepare_dataset_partitions(
        "kc1",
        seed=42,
        paths=paths,
        verify_upstream_md5=False,
    )
    ov = manifest["conventional_stratified_cv_comparator"]["overlap_audit"]
    assert ov["repeated_predictor_groups_in_dev"] > 0
    assert ov["leaking_groups_crossing_folds"] > 0
    assert ov["leaking_observations_in_crossing_groups"] > 0

    # Checksums match generated CSV files and protocol
    assert manifest["protocol_sha256"] == compute_sha256(
        (paths.configs_dir / "protocol_v1.json").read_bytes()
    )
    for info in manifest["artifacts"].values():
        rel = Path(info["relative_path"]).relative_to("research")
        file_path = paths.root / rel
        assert compute_sha256(file_path.read_bytes()) == info["sha256"]


def test_deterministic_partition_assignments(tmp_path: Path) -> None:
    paths1 = _setup_workspace(tmp_path / "run1", "kc1")
    paths2 = _setup_workspace(tmp_path / "run2", "kc1")
    m1 = prepare_dataset_partitions("kc1", seed=42, paths=paths1, verify_upstream_md5=False)
    m2 = prepare_dataset_partitions("kc1", seed=42, paths=paths2, verify_upstream_md5=False)
    assert m1["artifacts"] == m2["artifacts"]
    assert m1["primary_split"] == m2["primary_split"]
    assert m1["development_group_cv"] == m2["development_group_cv"]


def test_dataset_independence(tmp_path: Path) -> None:
    paths = _setup_workspace(tmp_path, "kc1")
    jm1_arff = tmp_path / "jm1_fixture.arff"
    jm1_arff.write_bytes(_build_fixture_arff(_make_rich_fixture_rows()))
    import_local_dataset("jm1", jm1_arff, paths=paths, verify_upstream_md5=False)

    m_kc1 = prepare_dataset_partitions("kc1", seed=42, paths=paths, verify_upstream_md5=False)
    m_jm1 = prepare_dataset_partitions("jm1", seed=42, paths=paths, verify_upstream_md5=False)
    assert m_kc1["dataset_id"] == "kc1"
    assert m_jm1["dataset_id"] == "jm1"

    kc1_ids = {
        r["row_id"]
        for r in csv.DictReader((paths.interim_dataset_dir("kc1") / "partitions" / "primary_split.csv").open())
    }
    jm1_ids = {
        r["row_id"]
        for r in csv.DictReader((paths.interim_dataset_dir("jm1") / "partitions" / "primary_split.csv").open())
    }
    assert kc1_ids.isdisjoint(jm1_ids)


def test_feasibility_failure_blocks_rather_than_relaxing_groups() -> None:
    # Only 1 positive group cannot populate both dev and holdout with positives
    tiny_rows = [
        FingerprintedRow(i, f"kc1:v1:row:{i:06d}", 1 if i == 1 else 0, f"fp{i}", f"efp{i}", f"kc1:grp:{i}")
        for i in range(1, 11)
    ]
    with pytest.raises(ValueError, match="Infeasible primary group split"):
        _select_primary_split(tiny_rows, seed=42, n_splits=5, holdout_fold_index=0)

    too_few_groups = [
        FingerprintedRow(i, f"kc1:v1:row:{i:06d}", i % 2, "fp1", f"efp{i}", f"kc1:grp:{i % 2}")
        for i in range(1, 7)
    ]
    with pytest.raises(ValueError, match="No feasible group-aware CV fold count"):
        _build_dev_group_cv(too_few_groups, seed=42, candidate_splits=(10, 5, 3))


def test_real_manifests_exist_and_protocol_is_valid_json() -> None:
    proto = json.loads(PROTOCOL_SRC.read_text(encoding="utf-8"))
    assert proto["seed"] == 42
    assert proto["primary_split"]["holdout_status"] == "LOCKED_UNTIL_PHASE_11"
