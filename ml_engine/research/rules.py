"""Phase 06 association rule mining (Apriori & FP-Growth) and fold-local validation."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import platform
import subprocess
import time
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ml_engine.research.data.provenance import ResearchPaths, compute_sha256
from ml_engine.research.experiments import _load_development_inputs, _write_csv

RULES_FEATURES: tuple[str, ...] = ("loc", "v(g)", "ev(g)", "v", "d", "e")
TARGET_ITEM = "defects=1"
NON_TARGET_ITEM = "defects=0"


@dataclass(frozen=True)
class FeatureBinSpec:
    """Fold-local quantile bin specification for a single numeric predictor."""

    feature_name: str
    mode: str  # "3_bin", "2_bin", or "constant"
    cut_points: tuple[float, ...]
    intervals: dict[str, str]
    train_min: float
    train_max: float

    def assign_label(self, value: float | None) -> str:
        if value is None or math.isnan(value):
            return "MISSING"
        if self.mode == "constant":
            return "CONST"
        if self.mode == "2_bin":
            return "LOW" if value <= self.cut_points[0] else "HIGH"
        if value <= self.cut_points[0]:
            return "LOW"
        if value <= self.cut_points[1]:
            return "MED"
        return "HIGH"


def default_rules_config_path(paths: ResearchPaths) -> Path:
    return paths.configs_dir / "rules_v1.json"


def load_rules_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Rules config not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Invalid rules config JSON in {path}")
    return data


def fit_fold_tertiles(train_values: list[float | None], feature_name: str) -> FeatureBinSpec:
    """Fit training-only tertile bins with deduplicated cut points and explicit labels."""
    finite = sorted(float(v) for v in train_values if v is not None and math.isfinite(v))
    if not finite:
        return FeatureBinSpec(
            feature_name=feature_name,
            mode="constant",
            cut_points=(),
            intervals={"CONST": "empty"},
            train_min=float("nan"),
            train_max=float("nan"),
        )

    t_min, t_max = finite[0], finite[-1]
    if t_min == t_max:
        return FeatureBinSpec(
            feature_name=feature_name,
            mode="constant",
            cut_points=(),
            intervals={"CONST": f"[{t_min!r}, {t_max!r}]"},
            train_min=t_min,
            train_max=t_max,
        )

    arr = np.asarray(finite, dtype=np.float64)
    q1 = float(np.quantile(arr, 1.0 / 3.0, method="linear"))
    q2 = float(np.quantile(arr, 2.0 / 3.0, method="linear"))

    if q1 == q2:
        cut = q1
        return FeatureBinSpec(
            feature_name=feature_name,
            mode="2_bin",
            cut_points=(cut,),
            intervals={
                "LOW": f"(-inf, {cut!r}]",
                "HIGH": f"({cut!r}, +inf)",
            },
            train_min=t_min,
            train_max=t_max,
        )

    return FeatureBinSpec(
        feature_name=feature_name,
        mode="3_bin",
        cut_points=(q1, q2),
        intervals={
            "LOW": f"(-inf, {q1!r}]",
            "MED": f"({q1!r}, {q2!r}]",
            "HIGH": f"({q2!r}, +inf)",
        },
        train_min=t_min,
        train_max=t_max,
    )


def encode_transactions(
    rows: list[Any],
    feature_indices: list[tuple[str, int]],
    bin_specs: dict[str, FeatureBinSpec],
    include_target: bool = True,
) -> list[frozenset[str]]:
    """Encode observations as itemsets with at most one item per feature."""
    transactions: list[frozenset[str]] = []
    for row in rows:
        items = [
            f"{feat}={bin_specs[feat].assign_label(row.features[idx])}"
            for feat, idx in feature_indices
        ]
        if include_target:
            items.append(TARGET_ITEM if int(row.target) == 1 else NON_TARGET_ITEM)
        transactions.append(frozenset(items))
    return transactions


def mine_apriori(
    transactions: list[frozenset[str]],
    min_count: int,
    max_size: int = 4,
) -> dict[frozenset[str], int]:
    """Exact level-wise Apriori frequent itemset miner with downward-closure pruning."""
    if min_count < 1 or max_size < 1 or not transactions:
        return {}

    item_counts: Counter[str] = Counter()
    for tx in transactions:
        item_counts.update(tx)

    frequent: dict[frozenset[str], int] = {}
    current_level: list[tuple[str, ...]] = sorted(
        (item,) for item, cnt in item_counts.items() if cnt >= min_count
    )
    for tup in current_level:
        frequent[frozenset(tup)] = item_counts[tup[0]]

    k = 2
    while current_level and k <= max_size:
        prev_set = set(current_level)
        candidates: list[tuple[str, ...]] = []
        n_prev = len(current_level)
        for i in range(n_prev):
            for j in range(i + 1, n_prev):
                a, b = current_level[i], current_level[j]
                if a[:-1] != b[:-1]:
                    break
                cand = (*a, b[-1])
                # Downward-closure pruning: all (k-1)-subsets must be frequent
                if all(
                    cand[:m] + cand[m + 1 :] in prev_set
                    for m in range(k)
                ):
                    candidates.append(cand)

        if not candidates:
            break

        cand_fsets = [frozenset(c) for c in candidates]
        cand_counts = [0] * len(candidates)
        for tx in transactions:
            if len(tx) < k:
                continue
            for idx, cf in enumerate(cand_fsets):
                if cf.issubset(tx):
                    cand_counts[idx] += 1

        next_level: list[tuple[str, ...]] = []
        for cand, cf, cnt in zip(candidates, cand_fsets, cand_counts, strict=True):
            if cnt >= min_count:
                frequent[cf] = cnt
                next_level.append(cand)

        current_level = next_level
        k += 1

    return frequent


class _FPNode:
    __slots__ = ("children", "count", "item", "link", "parent")

    def __init__(self, item: str | None, count: int, parent: _FPNode | None) -> None:
        self.item = item
        self.count = count
        self.parent = parent
        self.children: dict[str, _FPNode] = {}
        self.link: _FPNode | None = None


def _build_fptree(
    weighted_txs: list[tuple[list[str], int]],
    min_count: int,
) -> tuple[_FPNode, dict[str, tuple[int, _FPNode | None]]]:
    counts: Counter[str] = Counter()
    for items, weight in weighted_txs:
        for it in items:
            counts[it] += weight

    freq_items = {it: cnt for it, cnt in counts.items() if cnt >= min_count}
    if not freq_items:
        return _FPNode(None, 0, None), {}

    header_head: dict[str, _FPNode | None] = dict.fromkeys(freq_items, None)
    header_tail: dict[str, _FPNode | None] = dict.fromkeys(freq_items, None)
    root = _FPNode(None, 0, None)

    for items, weight in weighted_txs:
        ordered = sorted(
            (it for it in items if it in freq_items),
            key=lambda x: (-freq_items[x], x),
        )
        curr = root
        for it in ordered:
            child = curr.children.get(it)
            if child is not None:
                child.count += weight
            else:
                child = _FPNode(it, weight, curr)
                curr.children[it] = child
                tail = header_tail[it]
                if tail is None:
                    header_head[it] = child
                else:
                    tail.link = child
                header_tail[it] = child
            curr = child

    header_table = {it: (freq_items[it], header_head[it]) for it in freq_items}
    return root, header_table


def _mine_fptree(
    header_table: dict[str, tuple[int, _FPNode | None]],
    prefix: tuple[str, ...],
    min_count: int,
    max_size: int,
    out: dict[frozenset[str], int],
) -> None:
    sorted_items = sorted(header_table.items(), key=lambda kv: (kv[1][0], kv[0]))
    for item, (support, node) in sorted_items:
        new_pattern = (*prefix, item)
        out[frozenset(new_pattern)] = support
        if len(new_pattern) >= max_size:
            continue

        cond_txs: list[tuple[list[str], int]] = []
        curr = node
        while curr is not None:
            path: list[str] = []
            parent = curr.parent
            while parent is not None and parent.item is not None:
                path.append(parent.item)
                parent = parent.parent
            if path:
                cond_txs.append((path, curr.count))
            curr = curr.link

        if cond_txs:
            _, cond_header = _build_fptree(cond_txs, min_count)
            if cond_header:
                _mine_fptree(cond_header, new_pattern, min_count, max_size, out)


def mine_fpgrowth(
    transactions: list[frozenset[str]],
    min_count: int,
    max_size: int = 4,
) -> dict[frozenset[str], int]:
    """Exact FP-Growth frequent itemset miner."""
    if min_count < 1 or max_size < 1 or not transactions:
        return {}
    weighted = [(list(tx), 1) for tx in transactions]
    _, header_table = _build_fptree(weighted, min_count)
    if not header_table:
        return {}
    out: dict[frozenset[str], int] = {}
    _mine_fptree(header_table, (), min_count, max_size, out)
    return out


def exhaustive_count_frequent_itemsets(
    transactions: list[frozenset[str]],
    min_count: int,
    max_size: int = 4,
) -> dict[frozenset[str], int]:
    """Independent exhaustive frequent-itemset counter for parity verification."""
    counts: Counter[frozenset[str]] = Counter()
    for tx in transactions:
        sorted_tx = sorted(tx)
        upper = min(max_size, len(sorted_tx))
        for k in range(1, upper + 1):
            for comb in itertools.combinations(sorted_tx, k):
                counts[frozenset(comb)] += 1
    return {iset: cnt for iset, cnt in counts.items() if cnt >= min_count}


def _pattern_id(antecedent: frozenset[str]) -> str:
    return " & ".join(sorted(antecedent)) + f" => {TARGET_ITEM}"


def _exact_rule_id(antecedent: frozenset[str], bin_specs: dict[str, FeatureBinSpec]) -> str:
    parts: list[str] = []
    for item in sorted(antecedent):
        feat, label = item.split("=", 1)
        interval = bin_specs[feat].intervals.get(label, label)
        parts.append(f"{feat}:{label}{interval}")
    return " & ".join(parts) + f" => {TARGET_ITEM}"


def _eval_rule_on_cohort(
    antecedent: frozenset[str],
    pred_txs: list[frozenset[str]],
    targets: list[int],
    group_ids: list[str],
) -> dict[str, Any]:
    n = len(pred_txs)
    pos_total = sum(targets)
    prevalence = (pos_total / n) if n > 0 else None

    match_count = 0
    joint_pos = 0
    group_match_counts: Counter[str] = Counter()
    for tx, tgt, gid in zip(pred_txs, targets, group_ids, strict=True):
        if antecedent.issubset(tx):
            match_count += 1
            if tgt == 1:
                joint_pos += 1
            group_match_counts[gid] += 1

    coverage = (match_count / n) if n > 0 else None
    joint_support = (joint_pos / n) if n > 0 else None
    confidence = (joint_pos / match_count) if match_count > 0 else None
    if confidence is not None and prevalence is not None and prevalence > 0:
        lift: float | None = confidence / prevalence
    else:
        lift = None
    conf_gain = (
        (confidence - prevalence)
        if confidence is not None and prevalence is not None
        else None
    )
    covered_groups = len(group_match_counts)
    largest_group_frac = (
        (max(group_match_counts.values()) / match_count) if match_count > 0 else None
    )

    if match_count == 0:
        undef_reason = "zero_antecedent_matches"
    elif pos_total == 0:
        undef_reason = "zero_cohort_positives"
    else:
        undef_reason = "none"

    return {
        "cohort_n": n,
        "cohort_positives": pos_total,
        "cohort_prevalence": prevalence,
        "count_x": match_count,
        "count_x_and_defective": joint_pos,
        "coverage": coverage,
        "joint_support": joint_support,
        "confidence": confidence,
        "lift": lift,
        "confidence_gain": conf_gain,
        "covered_groups": covered_groups,
        "largest_group_fraction": largest_group_frac,
        "undefined_reason": undef_reason,
    }


def _git_revision(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def run_rules_experiment(
    datasets: list[str],
    run_id: str,
    paths: ResearchPaths | None = None,
    config_path: Path | None = None,
    verify_upstream_md5: bool = True,
    timed_repetitions: int | None = None,
) -> dict[str, Any]:
    """Run Phase 06 association rule mining, parity checks, timing, and validation."""
    resolved_paths = paths or ResearchPaths.default()
    resolved_cfg_path = config_path or default_rules_config_path(resolved_paths)
    cfg = load_rules_config(resolved_cfg_path)
    cfg_sha = compute_sha256(resolved_cfg_path.read_bytes())

    run_dir = resolved_paths.runs_dir / run_id
    if run_dir.exists():
        raise FileExistsError(f"Run directory '{run_dir}' already exists.")
    run_dir.mkdir(parents=True, exist_ok=False)

    features = tuple(cfg["features"])
    min_support = float(cfg["mining"]["min_support"])
    min_joint_count = int(cfg["mining"]["min_joint_count"])
    min_conf = float(cfg["mining"]["min_confidence"])
    min_lift_excl = float(cfg["mining"]["min_lift_exclusive"])
    max_ant_items = int(cfg["mining"]["max_antecedent_items"])
    max_itemset_size = int(cfg["mining"]["max_itemset_size"])
    warmup_runs = int(cfg["timing"]["warmup_runs"])
    n_reps = timed_repetitions if timed_repetitions is not None else int(cfg["timing"]["timed_repetitions"])

    bin_def_rows: list[dict[str, Any]] = []
    parity_rows: list[dict[str, Any]] = []
    timing_rows: list[dict[str, Any]] = []
    rule_eval_rows: list[dict[str, Any]] = []
    dataset_manifests: dict[str, Any] = {}

    for dataset_id in datasets:
        part_manifest, dev_rows, group_by_row, folds_by_protocol = _load_development_inputs(
            dataset_id,
            resolved_paths,
            verify_upstream_md5=verify_upstream_md5,
        )
        dataset_manifests[dataset_id] = {
            "dataset_sha256": part_manifest["dataset_sha256"],
            "dev_observations": len(dev_rows),
        }
        all_feat_names = list(part_manifest["feature_allowlist"])
        feat_indices = [(f, all_feat_names.index(f)) for f in features]
        gcv_map = folds_by_protocol["group_cv"]
        unique_folds = sorted(set(gcv_map.values()))

        for fold_idx in unique_folds:
            train_rows = [r for r in dev_rows if gcv_map[r.row_id] != fold_idx]
            val_rows = [r for r in dev_rows if gcv_map[r.row_id] == fold_idx]

            # Assert group disjointness
            tr_groups = {group_by_row[r.row_id] for r in train_rows}
            va_groups = {group_by_row[r.row_id] for r in val_rows}
            if tr_groups & va_groups:
                raise AssertionError(f"Group overlap in {dataset_id} fold {fold_idx}")

            # 1. Fit tertiles strictly on training fold
            bin_specs: dict[str, FeatureBinSpec] = {}
            for feat, col_idx in feat_indices:
                vals = [r.features[col_idx] for r in train_rows]
                spec = fit_fold_tertiles(vals, feat)
                bin_specs[feat] = spec
                bin_def_rows.append(
                    {
                        "dataset_id": dataset_id,
                        "fold": fold_idx,
                        "feature_name": feat,
                        "mode": spec.mode,
                        "cut_points": json.dumps(list(spec.cut_points)),
                        "intervals": json.dumps(spec.intervals),
                        "train_min": spec.train_min,
                        "train_max": spec.train_max,
                    }
                )

            # 2. Encode transactions identically
            t_enc0 = time.perf_counter()
            train_txs = encode_transactions(train_rows, feat_indices, bin_specs, include_target=True)
            train_pred_txs = [tx - {TARGET_ITEM, NON_TARGET_ITEM} for tx in train_txs]
            train_targets = [int(r.target) for r in train_rows]
            train_groups = [group_by_row[r.row_id] for r in train_rows]

            val_pred_txs = encode_transactions(val_rows, feat_indices, bin_specs, include_target=False)
            val_targets = [int(r.target) for r in val_rows]
            val_groups = [group_by_row[r.row_id] for r in val_rows]
            encoding_time_s = time.perf_counter() - t_enc0

            eff_min_count = max(min_joint_count, math.ceil(min_support * len(train_txs)))

            # 3. Run Apriori, FP-Growth, and exhaustive verification
            ap_sets = mine_apriori(train_txs, eff_min_count, max_size=max_itemset_size)
            fp_sets = mine_fpgrowth(train_txs, eff_min_count, max_size=max_itemset_size)
            ex_sets = exhaustive_count_frequent_itemsets(train_txs, eff_min_count, max_size=max_itemset_size)

            parity_ok = (ap_sets == fp_sets) and (ap_sets == ex_sets)
            if not parity_ok:
                raise AssertionError(f"Itemset parity mismatch in {dataset_id} fold {fold_idx}")

            parity_rows.append(
                {
                    "dataset_id": dataset_id,
                    "fold": fold_idx,
                    "n_train": len(train_txs),
                    "effective_min_count": eff_min_count,
                    "apriori_itemsets": len(ap_sets),
                    "fpgrowth_itemsets": len(fp_sets),
                    "exhaustive_itemsets": len(ex_sets),
                    "exact_parity": parity_ok,
                }
            )

            # 4. Timed repetitions (1 warmup + N reps, alternating order)
            for _ in range(warmup_runs):
                mine_apriori(train_txs, eff_min_count, max_size=max_itemset_size)
                mine_fpgrowth(train_txs, eff_min_count, max_size=max_itemset_size)

            ap_times: list[float] = []
            fp_times: list[float] = []
            for rep in range(n_reps):
                if (fold_idx + rep) % 2 == 0:
                    t0 = time.perf_counter()
                    mine_apriori(train_txs, eff_min_count, max_size=max_itemset_size)
                    ap_times.append(time.perf_counter() - t0)
                    t1 = time.perf_counter()
                    mine_fpgrowth(train_txs, eff_min_count, max_size=max_itemset_size)
                    fp_times.append(time.perf_counter() - t1)
                else:
                    t1 = time.perf_counter()
                    mine_fpgrowth(train_txs, eff_min_count, max_size=max_itemset_size)
                    fp_times.append(time.perf_counter() - t1)
                    t0 = time.perf_counter()
                    mine_apriori(train_txs, eff_min_count, max_size=max_itemset_size)
                    ap_times.append(time.perf_counter() - t0)

            ap_arr = np.asarray(ap_times, dtype=np.float64)
            fp_arr = np.asarray(fp_times, dtype=np.float64)
            timing_rows.append(
                {
                    "dataset_id": dataset_id,
                    "fold": fold_idx,
                    "n_train": len(train_txs),
                    "encoding_time_s": round(encoding_time_s, 6),
                    "apriori_median_s": round(float(np.median(ap_arr)), 6),
                    "apriori_iqr_s": round(float(np.percentile(ap_arr, 75) - np.percentile(ap_arr, 25)), 6),
                    "fpgrowth_median_s": round(float(np.median(fp_arr)), 6),
                    "fpgrowth_iqr_s": round(float(np.percentile(fp_arr, 75) - np.percentile(fp_arr, 25)), 6),
                }
            )

            # 5. Extract candidate rules X => defects=1
            # Map predictor itemset -> exact count from frequent itemsets (or compute directly)
            cand_rules: list[tuple[frozenset[str], dict[str, Any]]] = []
            for iset, joint_cnt in sorted(ap_sets.items(), key=lambda kv: (len(kv[0]), sorted(kv[0]))):
                if TARGET_ITEM not in iset:
                    continue
                ant = iset - {TARGET_ITEM}
                if not (1 <= len(ant) <= max_ant_items):
                    continue
                tr_eval = _eval_rule_on_cohort(ant, train_pred_txs, train_targets, train_groups)
                if tr_eval["count_x_and_defective"] != joint_cnt:
                    raise AssertionError("Joint count mismatch during rule evaluation")
                if (
                    tr_eval["count_x_and_defective"] >= eff_min_count
                    and tr_eval["confidence"] is not None
                    and tr_eval["confidence"] >= min_conf
                    and tr_eval["lift"] is not None
                    and tr_eval["lift"] > min_lift_excl
                ):
                    cand_rules.append((ant, tr_eval))

            # 6. Flag redundant supersets and evaluate on validation fold
            selected_map = {ant: tr_eval for ant, tr_eval in cand_rules}
            for ant, tr_eval in cand_rules:
                is_redundant = False
                if len(ant) > 1:
                    for sub_k in range(1, len(ant)):
                        for sub in itertools.combinations(sorted(ant), sub_k):
                            sub_fs = frozenset(sub)
                            if sub_fs in selected_map and selected_map[sub_fs]["confidence"] >= tr_eval["confidence"]:
                                is_redundant = True
                                break
                        if is_redundant:
                            break

                va_eval = _eval_rule_on_cohort(ant, val_pred_txs, val_targets, val_groups)
                rule_eval_rows.append(
                    {
                        "dataset_id": dataset_id,
                        "fold": fold_idx,
                        "pattern_id": _pattern_id(ant),
                        "exact_rule_id": _exact_rule_id(ant, bin_specs),
                        "antecedent_size": len(ant),
                        "is_redundant": is_redundant,
                        "train_n": tr_eval["cohort_n"],
                        "train_positives": tr_eval["cohort_positives"],
                        "train_count_x": tr_eval["count_x"],
                        "train_count_x_pos": tr_eval["count_x_and_defective"],
                        "train_coverage": tr_eval["coverage"],
                        "train_support": tr_eval["joint_support"],
                        "train_confidence": tr_eval["confidence"],
                        "train_lift": tr_eval["lift"],
                        "train_conf_gain": tr_eval["confidence_gain"],
                        "train_covered_groups": tr_eval["covered_groups"],
                        "train_largest_group_frac": tr_eval["largest_group_fraction"],
                        "val_n": va_eval["cohort_n"],
                        "val_positives": va_eval["cohort_positives"],
                        "val_count_x": va_eval["count_x"],
                        "val_count_x_pos": va_eval["count_x_and_defective"],
                        "val_coverage": va_eval["coverage"],
                        "val_support": va_eval["joint_support"],
                        "val_confidence": va_eval["confidence"],
                        "val_lift": va_eval["lift"],
                        "val_conf_gain": va_eval["confidence_gain"],
                        "val_covered_groups": va_eval["covered_groups"],
                        "val_largest_group_frac": va_eval["largest_group_fraction"],
                        "val_undefined_reason": va_eval["undefined_reason"],
                    }
                )

    # 7. Cross-fold stability & exploratory shortlist
    stability_rows: list[dict[str, Any]] = []
    shortlist_by_dataset: dict[str, list[dict[str, Any]]] = {}
    rule_df = pd.DataFrame(rule_eval_rows)

    for dataset_id in datasets:
        sub_df = rule_df[rule_df["dataset_id"] == dataset_id] if not rule_df.empty else pd.DataFrame()
        ds_stab: list[dict[str, Any]] = []
        if not sub_df.empty:
            for pat_id, grp in sub_df.groupby("pattern_id"):
                eval_grp = grp[grp["val_lift"].notna()]
                val_lifts = eval_grp["val_lift"].to_numpy(dtype=np.float64)
                val_confs = eval_grp["val_confidence"].to_numpy(dtype=np.float64)
                val_covs = grp["val_coverage"].to_numpy(dtype=np.float64)
                tr_lifts = grp["train_lift"].to_numpy(dtype=np.float64)
                med_lift = float(np.median(val_lifts)) if len(val_lifts) else None
                iqr_lift = float(np.percentile(val_lifts, 75) - np.percentile(val_lifts, 25)) if len(val_lifts) else None
                med_conf = float(np.median(val_confs)) if len(val_confs) else None
                med_cov = float(np.median(val_covs)) if len(val_covs) else None
                frac_lift_gt1 = float(np.mean(val_lifts > 1.0)) if len(val_lifts) else None

                rec = {
                    "dataset_id": dataset_id,
                    "pattern_id": pat_id,
                    "antecedent_size": int(grp["antecedent_size"].iloc[0]),
                    "training_fold_count": int(grp["fold"].nunique()),
                    "evaluable_val_folds": len(eval_grp),
                    "non_redundant_folds": int((~grp["is_redundant"]).sum()),
                    "distinct_exact_rules": int(grp["exact_rule_id"].nunique()),
                    "median_train_lift": round(float(np.median(tr_lifts)), 6),
                    "median_val_confidence": round(med_conf, 6) if med_conf is not None else None,
                    "median_val_lift": round(med_lift, 6) if med_lift is not None else None,
                    "iqr_val_lift": round(iqr_lift, 6) if iqr_lift is not None else None,
                    "median_val_coverage": round(med_cov, 6) if med_cov is not None else None,
                    "frac_evaluable_lift_gt1": round(frac_lift_gt1, 6) if frac_lift_gt1 is not None else None,
                    "total_val_matches": int(grp["val_count_x"].sum()),
                    "total_val_pos_matches": int(grp["val_count_x_pos"].sum()),
                }
                ds_stab.append(rec)
                stability_rows.append(rec)

        min_tr_f = int(cfg["shortlist_policy"]["min_training_folds"])
        min_ev_f = int(cfg["shortlist_policy"]["min_evaluable_val_folds"])
        min_sl_lift = float(cfg["shortlist_policy"]["min_median_val_lift_exclusive"])
        max_sl = int(cfg["shortlist_policy"]["max_shortlist"])
        eligible = [
            r
            for r in ds_stab
            if r["training_fold_count"] >= min_tr_f
            and r["evaluable_val_folds"] >= min_ev_f
            and r["median_val_lift"] is not None
            and r["median_val_lift"] > min_sl_lift
        ]
        eligible.sort(
            key=lambda r: (
                -int(r["training_fold_count"]),
                -float(r["median_val_lift"]),
                -float(r["median_val_coverage"] or 0.0),
                str(r["pattern_id"]),
            )
        )
        shortlist_by_dataset[dataset_id] = eligible[:max_sl]

    artifacts: dict[str, str] = {}
    artifacts["bin_definitions.csv"] = _write_csv(
        run_dir / "bin_definitions.csv",
        bin_def_rows,
        list(bin_def_rows[0].keys()),
    )
    artifacts["itemset_parity.csv"] = _write_csv(
        run_dir / "itemset_parity.csv",
        parity_rows,
        list(parity_rows[0].keys()),
    )
    artifacts["runtime_summary.csv"] = _write_csv(
        run_dir / "runtime_summary.csv",
        timing_rows,
        list(timing_rows[0].keys()),
    )
    rule_fields = (
        list(rule_eval_rows[0].keys())
        if rule_eval_rows
        else [
            "dataset_id", "fold", "pattern_id", "exact_rule_id", "antecedent_size",
            "is_redundant", "train_n", "train_positives", "train_count_x", "train_count_x_pos",
            "train_coverage", "train_support", "train_confidence", "train_lift", "train_conf_gain",
            "train_covered_groups", "train_largest_group_frac", "val_n", "val_positives",
            "val_count_x", "val_count_x_pos", "val_coverage", "val_support", "val_confidence",
            "val_lift", "val_conf_gain", "val_covered_groups", "val_largest_group_frac",
            "val_undefined_reason",
        ]
    )
    artifacts["rules_fold_evaluation.csv"] = _write_csv(
        run_dir / "rules_fold_evaluation.csv",
        rule_eval_rows,
        rule_fields,
    )
    stab_fields = (
        list(stability_rows[0].keys())
        if stability_rows
        else [
            "dataset_id", "pattern_id", "antecedent_size", "training_fold_count",
            "evaluable_val_folds", "non_redundant_folds", "distinct_exact_rules",
            "median_train_lift", "median_val_confidence", "median_val_lift",
            "iqr_val_lift", "median_val_coverage", "frac_evaluable_lift_gt1",
            "total_val_matches", "total_val_pos_matches",
        ]
    )
    artifacts["rule_stability.csv"] = _write_csv(
        run_dir / "rule_stability.csv",
        stability_rows,
        stab_fields,
    )

    sl_path = run_dir / "shortlist.json"
    sl_path.write_text(json.dumps(shortlist_by_dataset, indent=2) + "\n", encoding="utf-8")
    artifacts["shortlist.json"] = compute_sha256(sl_path.read_bytes())

    manifest = {
        "schema_version": "research-rules-run-v1.0",
        "run_id": run_id,
        "status": "completed",
        "partition_scope": "development_group_cv_only",
        "holdout_status": "LOCKED_UNTIL_PHASE_11",
        "created_at": datetime.now(UTC).isoformat(),
        "code_revision": _git_revision(resolved_paths.root.parent),
        "rules_config_version": cfg["rules_config_version"],
        "rules_config_sha256": cfg_sha,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "datasets": dataset_manifests,
        "counts": {
            "dataset_fold_pairs": len(parity_rows),
            "all_pairs_exact_parity": all(r["exact_parity"] for r in parity_rows),
            "total_fold_rules": len(rule_eval_rows),
            "distinct_patterns": len(stability_rows),
        },
        "shortlist": shortlist_by_dataset,
        "artifacts": artifacts,
    }
    (run_dir / "rules_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def compare_deterministic_rule_runs(run_dir_a: Path, run_dir_b: Path) -> dict[str, Any]:
    """Verify two rule-mining runs match identically on all deterministic outputs."""
    for fname in ("bin_definitions.csv", "itemset_parity.csv", "rules_fold_evaluation.csv", "rule_stability.csv"):
        if (run_dir_a / fname).read_bytes() != (run_dir_b / fname).read_bytes():
            raise AssertionError(f"Deterministic rule output mismatch in {fname}")
    sl_a = hashlib.sha256((run_dir_a / "shortlist.json").read_bytes()).hexdigest()
    sl_b = hashlib.sha256((run_dir_b / "shortlist.json").read_bytes()).hexdigest()
    if sl_a != sl_b:
        raise AssertionError("Shortlist JSON mismatch between runs")
    return {"deterministic_match": True, "shortlist_sha256": sl_a}
