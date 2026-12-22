"""Offline tests for Phase 07 20% LOC review effort and TreeSHAP explanations."""

from __future__ import annotations

import numpy as np
import pytest
import shap
from sklearn.ensemble import RandomForestClassifier

from ml_engine.research.effort import (
    _extract_positive_shap,
    evaluate_prefix_budget,
    rank_policy_rows,
)


def test_prefix_budget_ties_exact_oversized_and_zero_positives() -> None:
    # Ties broken by ascending row_id
    rows = [
        {"row_id": "r2", "loc": 10.0, "rf_score": 0.5, "target": 1},
        {"row_id": "r1", "loc": 10.0, "rf_score": 0.5, "target": 0},
        {"row_id": "r3", "loc": 25.0, "rf_score": 0.9, "target": 1},
    ]
    ordered = rank_policy_rows(rows, "rf_score_per_loc")
    # r1: 0.05, r2: 0.05, r3: 0.036 -> r1, r2, r3
    assert [r["row_id"] for r in ordered] == ["r1", "r2", "r3"]

    # Budget = 20.0: r1 (10) + r2 (10) = 20.0 exact fit; r3 (25) stops
    res_exact = evaluate_prefix_budget(ordered, budget_loc=20.0, total_positives=2)
    assert res_exact["modules_reviewed"] == 2
    assert res_exact["spent_loc"] == 20.0
    assert res_exact["found_defective_modules"] == 1
    assert res_exact["recall_at_budget"] == pytest.approx(0.5)

    # Oversized first module (budget = 5.0 < 10.0) -> 0 reviewed
    res_over = evaluate_prefix_budget(ordered, budget_loc=5.0, total_positives=2)
    assert res_over["modules_reviewed"] == 0
    assert res_over["spent_loc"] == 0.0
    assert res_over["recall_at_budget"] == 0.0

    # Zero positives -> recall_at_budget is None
    res_nopos = evaluate_prefix_budget(ordered, budget_loc=20.0, total_positives=0)
    assert res_nopos["recall_at_budget"] is None


def test_changed_labels_leave_ranking_unchanged() -> None:
    rows_a = [
        {"row_id": "r1", "loc": 20.0, "rf_score": 0.8, "target": 1},
        {"row_id": "r2", "loc": 10.0, "rf_score": 0.6, "target": 0},
    ]
    rows_b = [
        {"row_id": "r1", "loc": 20.0, "rf_score": 0.8, "target": 0},
        {"row_id": "r2", "loc": 10.0, "rf_score": 0.6, "target": 1},
    ]
    ord_a = rank_policy_rows(rows_a, "rf_score_per_loc")
    ord_b = rank_policy_rows(rows_b, "rf_score_per_loc")
    assert [r["row_id"] for r in ord_a] == [r["row_id"] for r in ord_b] == ["r2", "r1"]
    # Budget 10.0 inspects r2: recall 0/1=0.0 in A vs 1/1=1.0 in B
    assert evaluate_prefix_budget(ord_a, 10.0, 1)["recall_at_budget"] == 0.0
    assert evaluate_prefix_budget(ord_b, 10.0, 1)["recall_at_budget"] == 1.0


def test_treeshap_dimensions_and_additivity() -> None:
    rng = np.random.default_rng(42)
    x_tr = rng.normal(size=(40, 5))
    y_tr = (x_tr[:, 0] + x_tr[:, 1] > 0).astype(int)
    x_va = rng.normal(size=(10, 5))

    rf = RandomForestClassifier(n_estimators=20, random_state=42, n_jobs=1)
    rf.fit(x_tr, y_tr)
    probs = rf.predict_proba(x_va)[:, 1]

    explainer = shap.TreeExplainer(rf)
    base_val, sv = _extract_positive_shap(explainer, x_va, list(rf.classes_))
    assert sv.shape == (10, 5)
    reconstructed = base_val + np.sum(sv, axis=1)
    assert np.max(np.abs(reconstructed - probs)) <= 1e-5
