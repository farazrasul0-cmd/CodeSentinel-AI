"""Offline tests for Phase 07 20% LOC review effort and TreeSHAP explanations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import shap
from sklearn.ensemble import RandomForestClassifier

from ml_engine.research.effort import (
    _extract_positive_shap,
    evaluate_prefix_budget,
    evaluate_prefix_curve_on_grid,
    evaluate_random_permutations_on_grid,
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


def test_hand_worked_unaffordable_defective_next_and_101_point_walk() -> None:
    # Ordered by rf_score_per_loc: r1 (10 LOC, def=0), r2 (25 LOC, def=1), r3 (5 LOC, def=1)
    # Total LOC = 40.0, Total positives = 2
    # At 50% budget = 20.0: r1 fits (10), r2 (25 -> 35 > 20) does NOT fit,
    # and r3 (5) must NOT be skipped to! So found=0 at 50% (recall=0.0).
    # At 87.5% (88%): r1+r2 = 35 <= 35.2 -> found=1 (recall=0.5).
    rows = [
        {"row_id": "r1", "loc": 10.0, "rf_score": 0.9, "target": 0},
        {"row_id": "r2", "loc": 25.0, "rf_score": 1.0, "target": 1},
        {"row_id": "r3", "loc": 5.0, "rf_score": 0.1, "target": 1},
    ]
    ordered = rank_policy_rows(rows, "rf_score_per_loc")
    assert [r["row_id"] for r in ordered] == ["r1", "r2", "r3"]

    grid = np.linspace(0.0, 1.0, 101)
    curve = evaluate_prefix_curve_on_grid(ordered, total_loc=40.0, total_positives=2, budget_fractions=grid)
    assert len(curve) == 101
    assert curve[0] == 0.0
    assert curve[50] == 0.0  # r2 unaffordable, no skipping to r3, no interpolation
    assert curve[88] == pytest.approx(0.5)
    assert curve[100] == pytest.approx(1.0)

    # Independently recompute all 101 points via evaluate_prefix_budget
    for idx, frac in enumerate(grid):
        ref = evaluate_prefix_budget(ordered, budget_loc=float(frac) * 40.0, total_positives=2)
        assert curve[idx] == pytest.approx(ref["recall_at_budget"])
        if idx > 0:
            assert curve[idx] >= curve[idx - 1]  # type: ignore[operator]

    # Zero positives -> None across all 101 points
    null_curve = evaluate_prefix_curve_on_grid(ordered, total_loc=40.0, total_positives=0, budget_fractions=grid)
    assert all(v is None for v in null_curve)


def test_random_permutations_seeded_repeatability_and_monotonicity() -> None:
    locs = np.array([10.0, 20.0, 15.0, 5.0], dtype=np.float64)
    tgts = np.array([0, 1, 0, 1], dtype=np.int64)
    grid = np.linspace(0.0, 1.0, 101)

    res_a = evaluate_random_permutations_on_grid(locs, tgts, 50.0, 2, grid, n_perms=25, seed=42)
    res_b = evaluate_random_permutations_on_grid(locs, tgts, 50.0, 2, grid, n_perms=25, seed=42)
    assert np.array_equal(res_a["perm_found_sum"], res_b["perm_found_sum"])
    assert res_a["mean_curve"][0] == 0.0
    assert res_a["mean_curve"][-1] == pytest.approx(1.0)
    assert np.all(np.diff(res_a["mean_curve"]) >= -1e-12)


def test_phase07_v2_curves_match_summary_and_accepted_counts() -> None:
    run_dir = Path("research/runs/phase07-dev-v2")
    if not (run_dir / "effort_summary.csv").exists():
        run_dir = Path("../research/runs/phase07-dev-v2")
    if not (run_dir / "effort_summary.csv").exists():
        pytest.skip("phase07-dev-v2 run not present in clean offline checkout")

    curve_df = pd.read_csv(run_dir / "recall_vs_loc_curve.csv")
    summ_df = pd.read_csv(run_dir / "effort_summary.csv")
    c20 = curve_df[(curve_df["loc_fraction"] - 0.20).abs() < 1e-9]
    merged = pd.merge(c20, summ_df, on=["dataset_id", "policy"])
    assert len(merged) == 10
    assert ((merged["mean_recall"] - merged["fold_recall_mean"]).abs() <= 1e-6).all()
    assert ((merged["std_recall"] - merged["fold_recall_std"]).abs() <= 1e-6).all()

    def _found(ds: str, pol: str) -> int:
        row = summ_df[(summ_df["dataset_id"] == ds) & (summ_df["policy"] == pol)].iloc[0]
        return round(float(row["pooled_found_defective"]))

    assert _found("kc1", "rf_score_per_loc") == 97
    assert _found("kc1", "smallest_first") == 88
    assert _found("jm1", "rf_score_per_loc") == 592
    assert _found("jm1", "smallest_first") == 600
