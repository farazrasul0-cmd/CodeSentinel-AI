"""Frozen model configurations for Phase 05 comparative supervised learning."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

RANDOM_SEED = 42


@dataclass(frozen=True)
class ModelSpec:
    """Immutable specification of a frozen classifier configuration."""

    model_id: str
    display_name: str
    requires_scaling: bool
    score_type: str
    factory: Callable[[], Any]
    notes: str


def _make_m0() -> DummyClassifier:
    return DummyClassifier(strategy="prior")


def _make_m1() -> DecisionTreeClassifier:
    return DecisionTreeClassifier(
        criterion="entropy",
        min_samples_leaf=5,
        random_state=RANDOM_SEED,
    )


def _make_m2() -> GaussianNB:
    return GaussianNB(var_smoothing=1e-9)


def _make_m3() -> KNeighborsClassifier:
    return KNeighborsClassifier(
        n_neighbors=5,
        weights="uniform",
        metric="minkowski",
        p=2,
    )


def _make_m4() -> SVC:
    return SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        probability=False,
        random_state=RANDOM_SEED,
    )


def _make_m5() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_SEED,
        n_jobs=1,
    )


def _make_m6() -> AdaBoostClassifier:
    return AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1, random_state=RANDOM_SEED),
        n_estimators=100,
        learning_rate=1.0,
        random_state=RANDOM_SEED,
    )


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        model_id="M0_DummyPrior",
        display_name="Dummy (Prior)",
        requires_scaling=False,
        score_type="probability",
        factory=_make_m0,
        notes="Prevalence-only baseline (strategy='prior').",
    ),
    ModelSpec(
        model_id="M1_DecisionTree",
        display_name="Decision Tree (Entropy)",
        requires_scaling=False,
        score_type="probability",
        factory=_make_m1,
        notes="scikit-learn CART entropy tree (min_samples_leaf=5, not ID3/C4.5).",
    ),
    ModelSpec(
        model_id="M2_GaussianNB",
        display_name="Gaussian Naive Bayes",
        requires_scaling=False,
        score_type="probability",
        factory=_make_m2,
        notes="GaussianNB with var_smoothing=1e-9.",
    ),
    ModelSpec(
        model_id="M3_KNN5",
        display_name="k-NN (k=5, Scaled)",
        requires_scaling=True,
        score_type="probability",
        factory=_make_m3,
        notes="Euclidean 5-NN with training-fold StandardScaler.",
    ),
    ModelSpec(
        model_id="M4_RBF_SVC",
        display_name="RBF SVC (C=1, Scaled)",
        requires_scaling=True,
        score_type="decision_function",
        factory=_make_m4,
        notes="RBF SVC with probability=False; ranked by signed decision_function margin.",
    ),
    ModelSpec(
        model_id="M5_RandomForest",
        display_name="Random Forest (200)",
        requires_scaling=False,
        score_type="probability",
        factory=_make_m5,
        notes="200 trees, n_jobs=1 for deterministic execution; also fixed for Phase 07.",
    ),
    ModelSpec(
        model_id="M6_AdaBoost",
        display_name="AdaBoost (100 Stumps)",
        requires_scaling=False,
        score_type="probability",
        factory=_make_m6,
        notes="100-round AdaBoost with max_depth=1 decision stumps.",
    ),
)

MODEL_TIE_ORDER: dict[str, int] = {
    spec.model_id: idx for idx, spec in enumerate(MODEL_SPECS)
}


def get_model_config_snapshot(spec: ModelSpec) -> dict[str, Any]:
    """Return resolved parameters and SHA-256 config hash for a ModelSpec."""
    est = spec.factory()
    raw_params = est.get_params(deep=True)
    serializable_params = {
        k: (repr(v) if not isinstance(v, str | int | float | bool | None) else v)
        for k, v in sorted(raw_params.items())
    }
    payload = {
        "model_id": spec.model_id,
        "display_name": spec.display_name,
        "requires_scaling": spec.requires_scaling,
        "score_type": spec.score_type,
        "sklearn_version": sklearn.__version__,
        "params": serializable_params,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    payload["config_sha256"] = hashlib.sha256(encoded).hexdigest()
    return payload


def extract_positive_score(
    estimator: Any,
    x_transformed: np.ndarray,
    expected_score_type: str,
) -> np.ndarray:
    """Extract positive-class ranking scores without treating SVM margins as probabilities."""
    if expected_score_type == "decision_function":
        scores = np.asarray(estimator.decision_function(x_transformed), dtype=np.float64)
        if scores.ndim != 1:
            raise ValueError(f"Expected 1D decision_function output, got shape {scores.shape}")
        return scores

    proba = np.asarray(estimator.predict_proba(x_transformed), dtype=np.float64)
    classes = list(estimator.classes_)
    if 1 not in classes:
        return np.zeros(proba.shape[0], dtype=np.float64)
    pos_idx = classes.index(1)
    return proba[:, pos_idx]
