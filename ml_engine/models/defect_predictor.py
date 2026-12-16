"""Read-only scanner inference using a trusted local demo artifact."""

from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from ml_engine.data.nasa_promise_dataset import FEATURE_NAMES

# Default serialized model path
SERIALIZED_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "serialized" / "defect_model_v1.joblib"
)


class DefectPredictor:
    """Random Forest software defect prediction engine."""

    def __init__(
        self, model_path: Path | str | None = None, *, mode: str = "demo"
    ) -> None:
        if mode != "demo":
            raise ValueError(
                "Empirical research model unavailable. Scanner supports demo mode only."
            )
        path = Path(model_path) if model_path is not None else SERIALIZED_MODEL_PATH
        if not path.is_file():
            raise FileNotFoundError(f"Missing scanner demo artifact: {path}")
        digest = sha256(path.read_bytes()).hexdigest()
        shipped = (
            digest == "c666769811c6e4bcfe61ee877017ec3a35f7c604d22262d3ea5c850b02a93ee6"
        )
        saved = joblib.load(path)
        self.model = saved["model"]
        if (
            saved.get("feature_names") != FEATURE_NAMES
            or self.model.n_features_in_ != len(FEATURE_NAMES)
            or list(self.model.classes_) != [0, 1]
        ):
            raise ValueError("Incompatible scanner feature order, width or classes")
        self.feature_names = list(FEATURE_NAMES)
        self.model_version = saved.get("version") or "unknown"
        generated = (
            self.model_version == "rf-demo-2500-v1"
            and saved.get("evidence_type") == "synthetic_demo"
            and saved.get("source") == "class-conditional generator"
        )
        self.provenance = {
            "model_id": "scanner-random-forest",
            "version": self.model_version,
            "sha256": digest,
            "scope": "file-level demo risk score",
            "evidence_type": "synthetic_demo"
            if shipped or generated
            else "unverified_legacy",
            "source": "synthetic generator (inferred from repository)"
            if shipped
            else saved["source"]
            if generated
            else "unknown",
            "feature_names": self.feature_names,
            "estimator": self.model.get_params(deep=False),
            "seed": self.model.random_state,
            "training_rows": saved.get("training_rows") if generated else None,
            "training_timestamp": saved.get("training_timestamp")
            if generated
            else None,
            "serialization_sklearn": "1.9.1" if shipped else None,
            "training_libraries": saved.get("training_libraries")
            if generated
            else None,
            "runtime": {
                k: version(k) for k in ("numpy", "scikit-learn", "joblib", "shap")
            },
        }

    def extract_features(self, metric: Any) -> np.ndarray:
        """Extracts numerical feature vector from a FileMetric object or dict."""
        if hasattr(metric, "sloc"):
            sloc = float(getattr(metric, "sloc", 0))
            cc = float(getattr(metric, "cyclomatic_complexity", 1))
            cog = float(getattr(metric, "cognitive_complexity", 0))
            fn = float(getattr(metric, "function_count", 0))
            cls_count = float(getattr(metric, "class_count", 0))
            mi = float(getattr(metric, "maintainability_index", 100.0))
            halstead = getattr(metric, "halstead_metrics", {}) or {}
            vol = float(halstead.get("volume", 0.0))
            diff = float(halstead.get("difficulty", 1.0))
            effort = float(halstead.get("effort", 0.0))
        elif isinstance(metric, dict):
            sloc = float(metric.get("sloc", 0))
            cc = float(metric.get("cyclomatic_complexity", 1))
            cog = float(metric.get("cognitive_complexity", 0))
            fn = float(metric.get("function_count", 0))
            cls_count = float(metric.get("class_count", 0))
            mi = float(metric.get("maintainability_index", 100.0))
            halstead = metric.get("halstead_metrics", {}) or {}
            vol = float(halstead.get("volume", 0.0))
            diff = float(halstead.get("difficulty", 1.0))
            effort = float(halstead.get("effort", 0.0))
        else:
            raise TypeError(f"Unsupported metric type: {type(metric)}")

        return np.array(
            [sloc, cc, cog, vol, diff, effort, fn, cls_count, mi],
            dtype=np.float64,
        )

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Computes demo risk score for input feature matrix."""
        if self.model is None:
            raise RuntimeError("Model has not been trained or loaded.")

        if X.ndim == 1:
            X = X.reshape(1, -1)

        probabilities = self.model.predict_proba(X)
        # Class 1 is defective
        return probabilities[:, 1]

    def predict_single(self, metric: Any) -> tuple[float, str]:
        """Computes a demo score and assigns a heuristic risk tier for a single module."""
        feat = self.extract_features(metric)
        return self.score_and_tier(float(self.predict_proba(feat)[0]))

    @staticmethod
    def score_and_tier(prob: float) -> tuple[float, str]:
        """Apply legacy clipping and tier thresholds to the raw model output."""
        prob = max(0.01, min(0.99, prob))

        if prob >= 0.75:
            tier = "CRITICAL"
        elif prob >= 0.50:
            tier = "HIGH"
        elif prob >= 0.25:
            tier = "MODERATE"
        else:
            tier = "LOW"

        return round(prob, 4), tier
