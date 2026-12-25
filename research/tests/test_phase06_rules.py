"""Offline tests for Phase 06 quantile binning, Apriori, FP-Growth, and rule validation."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from ml_engine.research.data.acquisition import import_local_dataset
from ml_engine.research.data.partitioning import prepare_dataset_partitions
from ml_engine.research.data.provenance import ResearchPaths
from ml_engine.research.data.registry import NASA_MCCABE_HALSTEAD_FEATURES
from ml_engine.research.data.validation import ValidatedRow
from ml_engine.research.rules import (
    _eval_rule_on_cohort,
    compare_deterministic_rule_runs,
    encode_transactions,
    exhaustive_count_frequent_itemsets,
    fit_fold_tertiles,
    mine_apriori,
    mine_fpgrowth,
    run_rules_experiment,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_SRC = REPO_ROOT / "research" / "configs" / "protocol_v1.json"
RULES_CFG_SRC = REPO_ROOT / "research" / "configs" / "rules_v1.json"


def test_tertile_binning_edge_cases_and_no_validation_leakage() -> None:
    # Duplicated cut points -> 2_bin
    spec_2 = fit_fold_tertiles([1.0, 1.0, 1.0, 1.0, 1.0, 10.0], "ev(g)")
    assert spec_2.mode == "2_bin"
    assert spec_2.assign_label(1.0) == "LOW"
    assert spec_2.assign_label(5.0) == "HIGH"
    assert spec_2.assign_label(None) == "MISSING"
    assert spec_2.assign_label(1e9) == "HIGH"
    assert spec_2.assign_label(-1e9) == "LOW"

    # Constant feature -> constant
    spec_c = fit_fold_tertiles([3.0, 3.0, 3.0], "loc")
    assert spec_c.mode == "constant"
    assert spec_c.assign_label(3.0) == "CONST"

    # 3_bin
    spec_3 = fit_fold_tertiles([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "loc")
    assert spec_3.mode == "3_bin"
    # Unseen validation extremes do not alter spec_3 cut points
    assert spec_3.assign_label(1e12) == "HIGH"
    assert spec_3.assign_label(-1e12) == "LOW"


def test_apriori_fpgrowth_exhaustive_parity_and_hand_calculation() -> None:
    # Worked 6-transaction teaching fixture
    txs = [
        frozenset({"loc=HIGH", "v(g)=HIGH", "defects=1"}),
        frozenset({"loc=HIGH", "v(g)=HIGH", "defects=1"}),
        frozenset({"loc=HIGH", "v(g)=LOW", "defects=1"}),
        frozenset({"loc=HIGH", "v(g)=LOW", "defects=0"}),
        frozenset({"loc=LOW", "v(g)=LOW", "defects=0"}),
        frozenset({"loc=LOW", "v(g)=LOW", "defects=0"}),
    ]
    # Support boundary: min_count=2 retains {loc=HIGH, v(g)=HIGH, defects=1} (count=2), excludes count=1
    ap = mine_apriori(txs, min_count=2, max_size=4)
    fp = mine_fpgrowth(txs, min_count=2, max_size=4)
    ex = exhaustive_count_frequent_itemsets(txs, min_count=2, max_size=4)
    assert ap == fp == ex
    assert ap[frozenset({"loc=HIGH", "v(g)=HIGH", "defects=1"})] == 2

    # Hand calculation for loc=HIGH => defects=1:
    # N=6, pos=3 (prev=0.5), count(loc=HIGH)=4, count(loc=HIGH & defects=1)=3
    # support = 3/6 = 0.5, confidence = 3/4 = 0.75, lift = 0.75 / 0.5 = 1.5
    pred_txs = [tx - {"defects=1", "defects=0"} for tx in txs]
    targets = [1 if "defects=1" in tx else 0 for tx in txs]
    groups = [f"g{i}" for i in range(6)]
    ev = _eval_rule_on_cohort(frozenset({"loc=HIGH"}), pred_txs, targets, groups)
    assert ev["joint_support"] == pytest.approx(0.5)
    assert ev["confidence"] == pytest.approx(0.75)
    assert ev["lift"] == pytest.approx(1.5)
    assert ev["coverage"] == pytest.approx(4 / 6)


def test_validation_zero_matches_zero_positives_and_contradictory_prevention() -> None:
    specs = {"loc": fit_fold_tertiles([1.0, 5.0, 10.0], "loc")}
    rows = [
        ValidatedRow(1, "r1", "false", 0, (2.0,), (), (), ()),
        ValidatedRow(2, "r2", "false", 0, (8.0,), (), (), ()),
    ]
    txs = encode_transactions(rows, [("loc", 0)], specs, include_target=False)
    assert all(len(tx) == 1 for tx in txs)  # at most one item per feature, no target leaked

    # Zero antecedent matches -> coverage=0, confidence=None, lift=None
    ev_zero = _eval_rule_on_cohort(frozenset({"loc=MISSING"}), txs, [0, 0], ["g1", "g2"])
    assert ev_zero["coverage"] == 0.0
    assert ev_zero["confidence"] is None
    assert ev_zero["lift"] is None
    assert ev_zero["undefined_reason"] == "zero_antecedent_matches"

    # Zero positives in cohort -> lift=None
    ev_nopos = _eval_rule_on_cohort(frozenset({"loc=LOW"}), txs, [0, 0], ["g1", "g2"])
    assert ev_nopos["confidence"] == 0.0
    assert ev_nopos["lift"] is None
    assert ev_nopos["undefined_reason"] == "zero_cohort_positives"


def test_label_permutation_changes_target_only() -> None:
    specs = {"loc": fit_fold_tertiles([1.0, 2.0, 5.0, 6.0, 9.0, 10.0], "loc")}
    rows_orig = [
        ValidatedRow(1, "r1", "false", 0, (1.0,), (), (), ()),
        ValidatedRow(2, "r2", "false", 0, (2.0,), (), (), ()),
        ValidatedRow(3, "r3", "true", 1, (9.0,), (), (), ()),
        ValidatedRow(4, "r4", "true", 1, (10.0,), (), (), ()),
    ]
    txs_pred = encode_transactions(rows_orig, [("loc", 0)], specs, include_target=False)
    ev1 = _eval_rule_on_cohort(frozenset({"loc=HIGH"}), txs_pred, [0, 0, 1, 1], ["g1", "g2", "g3", "g4"])
    ev2 = _eval_rule_on_cohort(frozenset({"loc=HIGH"}), txs_pred, [1, 1, 0, 0], ["g1", "g2", "g3", "g4"])
    assert ev1["count_x"] == ev2["count_x"] == 2
    assert ev1["count_x_and_defective"] == 2
    assert ev2["count_x_and_defective"] == 0
    assert ev1["lift"] == pytest.approx(2.0)
    assert ev2["lift"] == 0.0


def test_end_to_end_rules_experiment_empty_rules_and_determinism(tmp_path: Path) -> None:
    paths = ResearchPaths(root=tmp_path / "research")
    paths.configs_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PROTOCOL_SRC, paths.configs_dir / "protocol_v1.json")
    shutil.copy2(RULES_CFG_SRC, paths.configs_dir / "rules_v1.json")

    # 30 groups (< 20 positive per fold -> empty rule sets handled cleanly!)
    arff_lines = ["@relation kc1_rules_fixture"]
    for feat in NASA_MCCABE_HALSTEAD_FEATURES:
        arff_lines.append(f"@attribute {feat} numeric")
    arff_lines.append("@attribute defects {false,true}")
    arff_lines.append("@data")
    for g in range(1, 31):
        lbl = "true" if g <= 12 else "false"
        vec = ",".join(str(g * (i + 1)) for i in range(21))
        arff_lines.append(f"{vec},{lbl}")
    arff_path = tmp_path / "kc1_rules.arff"
    arff_path.write_bytes(("\n".join(arff_lines) + "\n").encode("utf-8"))

    import_local_dataset("kc1", arff_path, paths=paths, verify_upstream_md5=False)
    prepare_dataset_partitions("kc1", seed=42, paths=paths, verify_upstream_md5=False)

    m1 = run_rules_experiment(
        ["kc1"],
        "rules-a",
        paths=paths,
        verify_upstream_md5=False,
        timed_repetitions=2,
    )
    run_rules_experiment(
        ["kc1"],
        "rules-b",
        paths=paths,
        verify_upstream_md5=False,
        timed_repetitions=2,
    )
    assert m1["status"] == "completed"
    assert m1["counts"]["all_pairs_exact_parity"] is True
    assert m1["shortlist"]["kc1"] == []  # valid empty shortlist
    repro = compare_deterministic_rule_runs(paths.runs_dir / "rules-a", paths.runs_dir / "rules-b")
    assert repro["deterministic_match"] is True
