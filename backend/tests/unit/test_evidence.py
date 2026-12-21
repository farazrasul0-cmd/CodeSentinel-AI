import hashlib
import subprocess
import sys
from pathlib import Path

import joblib
import pytest
from ml_engine.data.nasa_promise_dataset import FEATURE_NAMES, generate_benchmark_dataset
from ml_engine.models.defect_predictor import SERIALIZED_MODEL_PATH, DefectPredictor

from ml_engine import train


def test_demo_identity_and_unknown_history():
    assert generate_benchmark_dataset(20).evidence_type == "synthetic_demo"
    meta = DefectPredictor().provenance
    assert meta["sha256"] == hashlib.sha256(SERIALIZED_MODEL_PATH.read_bytes()).hexdigest()
    assert meta["feature_names"] == FEATURE_NAMES
    assert meta["evidence_type"] == "synthetic_demo"
    assert meta["estimator"]["n_estimators"] == 120
    assert meta["seed"] == 42
    assert meta["training_timestamp"] is meta["training_rows"] is None


def test_missing_model_never_trains(tmp_path):
    path = tmp_path / "missing.joblib"
    with pytest.raises(FileNotFoundError):
        DefectPredictor(path)
    assert not path.exists()


def test_unknown_legacy_and_incompatible_schema(tmp_path):
    data = joblib.load(SERIALIZED_MODEL_PATH)
    path = tmp_path / "legacy.joblib"
    del data["version"]
    joblib.dump(data, path)
    legacy = DefectPredictor(path)
    assert legacy.provenance["evidence_type"] == "unverified_legacy"
    assert legacy.model_version == "unknown"
    data["feature_names"] = list(reversed(FEATURE_NAMES))
    joblib.dump(data, path)
    with pytest.raises(ValueError, match="feature order"):
        DefectPredictor(path)


def test_research_import_is_inert():
    before = SERIALIZED_MODEL_PATH.read_bytes()
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, ml_engine.research; "
            "assert 'sklearn' not in sys.modules and 'ml_engine.train' not in sys.modules",
        ],
        cwd=Path(__file__).resolve().parents[3],
        check=True,
    )
    with pytest.raises(ValueError, match="unavailable"):
        DefectPredictor(mode="research")
    assert SERIALIZED_MODEL_PATH.read_bytes() == before


def test_trainer_refuses_overwrite(monkeypatch, tmp_path):
    assert train.OUTPUT_MODEL_FILE != SERIALIZED_MODEL_PATH
    target = tmp_path / "demo.joblib"
    target.write_bytes(b"existing")
    monkeypatch.setattr(train, "OUTPUT_MODEL_FILE", target)
    with pytest.raises(FileExistsError):
        train.train_defect_model()
    assert target.read_bytes() == b"existing"
