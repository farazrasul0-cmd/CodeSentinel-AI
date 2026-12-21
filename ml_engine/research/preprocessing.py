"""Leakage-safe fold-local preprocessing pipelines for Phase 05+."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml_engine.research.data.validation import ValidatedRow


def extract_feature_matrix(
    rows: Sequence[ValidatedRow],
    expected_feature_count: int,
) -> np.ndarray:
    """Convert validated rows into a float64 feature matrix with np.nan for missing values.

    Strictly excludes target labels, row IDs, group IDs, and metadata.
    """
    matrix = np.full((len(rows), expected_feature_count), np.nan, dtype=np.float64)
    for row_idx, row in enumerate(rows):
        if len(row.features) != expected_feature_count:
            raise ValueError(
                f"Feature width mismatch for '{row.row_id}': "
                f"expected {expected_feature_count}, got {len(row.features)}"
            )
        for col_idx, val in enumerate(row.features):
            if val is not None:
                matrix[row_idx, col_idx] = float(val)
    return matrix


def build_fold_preprocessor(requires_scaling: bool) -> Pipeline:
    """Build an unfitted fold-local preprocessing pipeline.

    Steps:
      1. Median imputation fitted on training fold only.
      2. Constant-feature removal (zero variance in training fold).
      3. Optional StandardScaler for distance/margin models (KNN, RBF-SVC).
    """
    steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
        ("variance_filter", VarianceThreshold(threshold=0.0)),
    ]
    if requires_scaling:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps=steps)
