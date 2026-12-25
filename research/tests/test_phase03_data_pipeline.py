"""Offline unit and integration tests for Phase 03 research data pipeline."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import urllib.error
from pathlib import Path
from typing import Self
from unittest.mock import patch

import pytest

from ml_engine.research.data.acquisition import (
    _validate_openml_metadata,
    fetch_dataset,
    import_local_dataset,
    verify_dataset,
)
from ml_engine.research.data.audit import audit_dataset, generate_comparative_outputs
from ml_engine.research.data.fingerprints import (
    analyze_duplicates_and_conflicts,
    build_predictor_fingerprint,
)
from ml_engine.research.data.loaders import parse_arff
from ml_engine.research.data.provenance import ResearchPaths
from ml_engine.research.data.registry import (
    NASA_MCCABE_HALSTEAD_FEATURES,
    get_dataset_spec,
)
from ml_engine.research.data.validation import (
    normalize_target_label,
    validate_dataset_rows,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCANNER_MODEL_PATH = REPO_ROOT / "ml_engine" / "serialized" / "defect_model_v1.joblib"
EXPECTED_SCANNER_MODEL_SHA256 = (
    "c666769811c6e4bcfe61ee877017ec3a35f7c604d22262d3ea5c850b02a93ee6"
)


def _build_fixture_arff(
    rows: list[str],
    features: tuple[str, ...] = NASA_MCCABE_HALSTEAD_FEATURES,
    target_name: str = "defects",
) -> bytes:
    lines = ["@relation kc1_fixture"]
    for feat in features:
        lines.append(f"@attribute {feat} numeric")
    lines.append(f"@attribute {target_name} {{false,true}}")
    lines.append("@data")
    lines.extend(rows)
    return ("\n".join(lines) + "\n").encode("utf-8")


def _sample_rows() -> list[str]:
    # 21 numeric features + target
    base_a = "10,2,1,1,20,60.0,0.1,10.0,6.0,600.0,0.02,33.3,8,1,1,0,4,5,10,10,3"
    base_a_equiv = "10.0,2.0,1,1,20,6e1,0.1,10.0,6.0,600.0,0.02,33.3,8,1,1,0,4,5,10,10,3"
    base_b = "25,5,3,2,50,200.0,0.05,20.0,10.0,4000.0,0.07,222.2,20,3,2,0,8,12,25,25,9"
    base_c = "15,3,1,2,30,100.0,0.08,12.5,8.0,1250.0,0.03,69.4,12,2,1,0,6,8,15,15,5"
    missing_feat = "12,2,1,1,22,65.0,0.1,10.0,6.5,650.0,0.02,36.1,10,1,1,0,?,?,?,?,?"
    return [
        f"{base_a},false",       # row 1: group A, label 0
        f"{base_a_equiv},false", # row 2: exact duplicate of row 1 (via numeric equiv)
        f"{base_a},true",        # row 3: conflicting label in group A
        f"{base_b},true",        # row 4: group B, label 1
        f"{base_b},true",        # row 5: exact duplicate of row 4
        f"{base_c},false",       # row 6: unique group C
        f"{missing_feat},false", # row 7: missing features, valid label
        f"{base_c},?",           # row 8: missing target -> quarantined
    ]


def test_registry_and_unknown_dataset() -> None:
    kc1 = get_dataset_spec("KC1")
    jm1 = get_dataset_spec("jm1")
    assert kc1.openml_id == 1067
    assert kc1.dataset_version == 1
    assert jm1.openml_id == 1053
    assert jm1.dataset_version == 1
    with pytest.raises(ValueError, match="Unknown dataset"):
        get_dataset_spec("unknown_proj")


def test_openml_metadata_validation_rejects_wrong_id_and_version() -> None:
    spec = get_dataset_spec("kc1")
    bad_id = {"data_set_description": {"id": 9999, "version": 1, "name": "kc1", "format": "ARFF", "default_target_attribute": "defects"}}
    with pytest.raises(ValueError, match="ID mismatch"):
        _validate_openml_metadata(bad_id, spec)

    bad_ver = {"data_set_description": {"id": 1067, "version": 2, "name": "kc1", "format": "ARFF", "default_target_attribute": "defects"}}
    with pytest.raises(ValueError, match="version mismatch"):
        _validate_openml_metadata(bad_ver, spec)


def test_boolean_string_normalization_avoids_truthiness() -> None:
    assert normalize_target_label("false") == 0
    assert normalize_target_label("FALSE") == 0
    assert normalize_target_label("0") == 0
    assert normalize_target_label("no") == 0
    assert normalize_target_label("true") == 1
    assert normalize_target_label("1") == 1
    assert normalize_target_label("yes") == 1
    assert normalize_target_label("?") is None
    assert normalize_target_label("") is None
    with pytest.raises(ValueError, match="Unsupported target label"):
        normalize_target_label("maybe")


def test_schema_validation_rejects_missing_target_and_renamed_features() -> None:
    spec = get_dataset_spec("kc1")
    no_target = _build_fixture_arff(["1," * 21 + "false"], target_name="label")
    arff_no_target = parse_arff(no_target)
    with pytest.raises(ValueError, match="Missing expected target column"):
        validate_dataset_rows(arff_no_target, spec)

    renamed = ("LOC_RENAMED",) + NASA_MCCABE_HALSTEAD_FEATURES[1:]
    renamed_bytes = _build_fixture_arff(["1," * 21 + "false"], features=renamed)
    arff_renamed = parse_arff(renamed_bytes)
    with pytest.raises(ValueError, match="Feature schema mismatch"):
        validate_dataset_rows(arff_renamed, spec)


def test_offline_import_verify_determinism_and_corruption(tmp_path: Path) -> None:
    paths = ResearchPaths(root=tmp_path / "research")
    fixture_file = tmp_path / "kc1_fixture.arff"
    raw_bytes = _build_fixture_arff(_sample_rows())
    fixture_file.write_bytes(raw_bytes)

    m1 = import_local_dataset("kc1", fixture_file, paths=paths, verify_upstream_md5=False)
    m2 = import_local_dataset("kc1", fixture_file, paths=paths, verify_upstream_md5=False)
    assert m1.local_sha256 == m2.local_sha256
    assert m1.row_count == m2.row_count == 8

    # Refuses silent overwrite if bytes differ
    altered_file = tmp_path / "kc1_altered.arff"
    altered_file.write_bytes(_build_fixture_arff(_sample_rows()[:-1]))
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        import_local_dataset("kc1", altered_file, paths=paths, verify_upstream_md5=False)

    rep = verify_dataset("kc1", paths=paths, verify_upstream_md5=False)
    assert rep.verification_status == "verified"

    # Corrupt cached raw file and ensure verify_dataset rejects it
    raw_cached = paths.raw_file_path("kc1", m1.original_filename)
    raw_cached.write_bytes(raw_bytes + b"% corrupted\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_dataset("kc1", paths=paths, verify_upstream_md5=False)


def test_partial_download_cleans_up_temp_files(tmp_path: Path) -> None:
    paths = ResearchPaths(root=tmp_path / "research")
    spec = get_dataset_spec("kc1")

    class _FakeResp:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def read(self) -> bytes:
            return self._payload

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    meta_bytes = json.dumps(
        {
            "data_set_description": {
                "id": spec.openml_id,
                "version": spec.dataset_version,
                "name": spec.dataset_name,
                "format": spec.file_format,
                "default_target_attribute": spec.expected_target_column,
                "url": spec.download_url,
                "md5_checksum": spec.expected_md5,
            }
        }
    ).encode("utf-8")

    calls = 0

    def _mock_urlopen(url: str, timeout: int = 60) -> _FakeResp:
        nonlocal calls
        calls += 1
        if calls == 1:
            return _FakeResp(meta_bytes)
        raise urllib.error.URLError("simulated network drop mid-download")

    with (
        patch("urllib.request.urlopen", side_effect=_mock_urlopen),
        pytest.raises(ConnectionError, match="Failed to download"),
    ):
        fetch_dataset("kc1", paths=paths)

    assert not paths.manifest_path("kc1").exists()
    raw_dir = paths.raw_dataset_dir("kc1")
    if raw_dir.exists():
        assert list(raw_dir.iterdir()) == []


def test_fingerprints_duplicates_conflicts_and_audit_determinism(tmp_path: Path) -> None:
    paths = ResearchPaths(root=tmp_path / "research")
    fixture_file = tmp_path / "kc1_fixture.arff"
    fixture_file.write_bytes(_build_fixture_arff(_sample_rows()))
    import_local_dataset("kc1", fixture_file, paths=paths, verify_upstream_md5=False)

    audit1 = audit_dataset("kc1", paths=paths, write_outputs=True, verify_upstream_md5=False)
    audit2 = audit_dataset("kc1", paths=paths, write_outputs=True, verify_upstream_md5=False)
    assert audit1 == audit2

    acct = audit1["observation_accounting"]
    assert acct["total_original_observations"] == 8
    assert acct["valid_labeled_observations"] == 7
    assert acct["quarantined_missing_target"] == 1
    assert acct["reconciled"] is True

    cls = audit1["class_distribution"]
    assert cls["defective_observations"] == 3
    assert cls["non_defective_observations"] == 4

    dup = audit1["duplicate_and_conflict_analysis"]
    # Group A (3 rows: 2 false + 1 true -> conflict), Group B (2 rows: 2 true -> identical),
    # Group C (1 row -> unique), Missing-feat row (1 row -> unique)
    assert dup["distinct_predictor_vectors"] == 4
    assert dup["conflicting_label_groups"] == 1
    assert dup["conflicting_label_rows"] == 3
    assert dup["identical_predictor_identical_label_groups"] == 1
    assert dup["identical_predictor_identical_label_rows"] == 2
    assert dup["unique_predictor_groups"] == 2

    figs = generate_comparative_outputs([audit1], tmp_path / "figs")
    assert len(figs) == 8
    for p in figs:
        assert p.exists() and p.stat().st_size > 0


def test_invalid_numeric_and_infinite_values_handled(tmp_path: Path) -> None:
    spec = get_dataset_spec("kc1")
    bad_num_row = "abc,inf,1,1,20,60,0.1,10,6,600,0.02,33.3,8,1,1,0,4,5,10,10,3,false"
    arff = parse_arff(_build_fixture_arff([bad_num_row]))
    res = validate_dataset_rows(arff, spec)
    assert len(res.valid_rows) == 1
    assert res.invalid_numeric_counts["loc"] == 1
    assert res.infinite_counts["v(g)"] == 1
    assert res.valid_rows[0].features[0] is None
    assert res.valid_rows[0].features[1] is None


def test_fingerprint_ignores_target_and_canonicalizes_equivalent_numbers() -> None:
    fp1 = build_predictor_fingerprint(("a", "b"), (10.0, None))
    fp2 = build_predictor_fingerprint(("a", "b"), (10, None))
    assert fp1 == fp2

    spec = get_dataset_spec("kc1")
    arff = parse_arff(_build_fixture_arff(_sample_rows()[:3]))
    val = validate_dataset_rows(arff, spec)
    fp_rows, _ = analyze_duplicates_and_conflicts("kc1", val.feature_names, val.valid_rows)
    assert fp_rows[0].row_id == "kc1:v1:row:000001"
    assert fp_rows[0].predictor_fingerprint == fp_rows[1].predictor_fingerprint == fp_rows[2].predictor_fingerprint
    assert fp_rows[0].group_id == fp_rows[2].group_id


def test_research_import_is_isolated_and_preserves_scanner_model() -> None:
    before_sha = hashlib.sha256(SCANNER_MODEL_PATH.read_bytes()).hexdigest()
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import ml_engine.research; "
                "import ml_engine.research.data.acquisition; "
                "assert 'ml_engine.models.defect_predictor' not in sys.modules; "
                "assert 'app' not in sys.modules"
            ),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    after_sha = hashlib.sha256(SCANNER_MODEL_PATH.read_bytes()).hexdigest()
    assert before_sha == after_sha == EXPECTED_SCANNER_MODEL_SHA256
