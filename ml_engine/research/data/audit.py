"""Comprehensive descriptive data quality audit and figure generation."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ml_engine.research.data.acquisition import verify_dataset
from ml_engine.research.data.fingerprints import analyze_duplicates_and_conflicts
from ml_engine.research.data.loaders import parse_arff
from ml_engine.research.data.provenance import ResearchPaths
from ml_engine.research.data.registry import get_dataset_spec
from ml_engine.research.data.validation import validate_dataset_rows

FEATURE_DESCRIPTIONS: dict[str, tuple[str, str, str]] = {
    "loc": ("McCabe line count of code", "lines", "McCabe"),
    "v(g)": ("McCabe cyclomatic complexity", "count", "McCabe"),
    "ev(g)": ("McCabe essential complexity", "count", "McCabe"),
    "iv(g)": ("McCabe design complexity", "count", "McCabe"),
    "n": ("Halstead total operators + operands (N = N1 + N2)", "count", "Halstead base"),
    "v": ("Halstead volume (V = N * log2(mu))", "bits (approx.)", "Halstead derived"),
    "l": ("Halstead program length (L = V*/N)", "ratio", "Halstead derived"),
    "d": ("Halstead difficulty (D = 1/L)", "ratio", "Halstead derived"),
    "i": ("Halstead intelligence (I = L' * V')", "bits (approx.)", "Halstead derived"),
    "e": ("Halstead effort (E = V / L)", "mental discriminations", "Halstead derived"),
    "b": ("Halstead delivered bugs estimate", "estimated count", "Halstead derived"),
    "t": ("Halstead time estimator (T = E / 18)", "seconds", "Halstead derived"),
    "lOCode": ("Halstead executable lines of code", "lines", "Line count"),
    "lOComment": ("Halstead lines of comments", "lines", "Line count"),
    "lOBlank": ("Halstead blank lines", "lines", "Line count"),
    "locCodeAndComment": ("Lines containing both code and comment", "lines", "Line count"),
    "uniq_Op": ("Unique operators (mu1)", "count", "Halstead base"),
    "uniq_Opnd": ("Unique operands (mu2)", "count", "Halstead base"),
    "total_Op": ("Total operators (N1)", "count", "Halstead base"),
    "total_Opnd": ("Total operands (N2)", "count", "Halstead base"),
    "branchCount": ("Control-flow graph branch count", "count", "McCabe / flowgraph"),
}


def _compute_feature_stats(
    feature_names: tuple[str, ...],
    valid_rows: tuple[Any, ...],
    invalid_numeric_counts: dict[str, int],
    infinite_counts: dict[str, int],
    negative_value_counts: dict[str, int],
) -> list[dict[str, Any]]:
    total_valid = len(valid_rows)
    stats: list[dict[str, Any]] = []

    for idx, name in enumerate(feature_names):
        values = [r.features[idx] for r in valid_rows if r.features[idx] is not None]
        missing_count = total_valid - len(values)
        missing_pct = round((missing_count / total_valid) * 100.0, 4) if total_valid else 0.0

        if values:
            arr = np.asarray(values, dtype=np.float64)
            mean_val = float(np.mean(arr))
            std_val = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            min_val = float(np.min(arr))
            q1_val = float(np.percentile(arr, 25))
            median_val = float(np.percentile(arr, 50))
            q3_val = float(np.percentile(arr, 75))
            max_val = float(np.max(arr))
            distinct_count = len(set(values))
            zero_count = int(np.sum(arr == 0.0))
            is_constant = distinct_count <= 1
        else:
            mean_val = std_val = min_val = q1_val = median_val = q3_val = max_val = 0.0
            distinct_count = 0
            zero_count = 0
            is_constant = True

        desc, unit, family = FEATURE_DESCRIPTIONS.get(
            name, ("Software metric", "unknown", "other")
        )
        stats.append(
            {
                "feature_name": name,
                "family": family,
                "unit": unit,
                "description": desc,
                "valid_count": len(values),
                "missing_count": missing_count,
                "missing_pct": missing_pct,
                "mean": round(mean_val, 6),
                "std": round(std_val, 6),
                "min": round(min_val, 6),
                "q1": round(q1_val, 6),
                "median": round(median_val, 6),
                "q3": round(q3_val, 6),
                "max": round(max_val, 6),
                "distinct_count": distinct_count,
                "zero_count": zero_count,
                "negative_count": negative_value_counts.get(name, 0),
                "infinite_count": infinite_counts.get(name, 0),
                "invalid_numeric_count": invalid_numeric_counts.get(name, 0),
                "is_constant": is_constant,
            }
        )
    return stats


def _compute_implausibility_checks(
    feature_names: tuple[str, ...],
    valid_rows: tuple[Any, ...],
) -> dict[str, int]:
    idx_map = {name: i for i, name in enumerate(feature_names)}
    nonpositive_loc = 0
    vg_lt_one = 0
    ev_gt_vg = 0
    iv_gt_vg = 0
    rows_with_any_missing = 0

    for row in valid_rows:
        if any(v is None for v in row.features):
            rows_with_any_missing += 1
        loc_v = row.features[idx_map["loc"]] if "loc" in idx_map else None
        vg_v = row.features[idx_map["v(g)"]] if "v(g)" in idx_map else None
        ev_v = row.features[idx_map["ev(g)"]] if "ev(g)" in idx_map else None
        iv_v = row.features[idx_map["iv(g)"]] if "iv(g)" in idx_map else None

        if loc_v is not None and loc_v <= 0:
            nonpositive_loc += 1
        if vg_v is not None and vg_v < 1:
            vg_lt_one += 1
        if ev_v is not None and vg_v is not None and ev_v > vg_v:
            ev_gt_vg += 1
        if iv_v is not None and vg_v is not None and iv_v > vg_v:
            iv_gt_vg += 1

    return {
        "rows_with_any_missing_feature": rows_with_any_missing,
        "nonpositive_loc_rows": nonpositive_loc,
        "cyclomatic_complexity_lt_1_rows": vg_lt_one,
        "essential_gt_cyclomatic_rows": ev_gt_vg,
        "design_gt_cyclomatic_rows": iv_gt_vg,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def audit_dataset(
    dataset_id: str,
    paths: ResearchPaths | None = None,
    write_outputs: bool = True,
    verify_upstream_md5: bool = True,
) -> dict[str, Any]:
    """Run a deterministic descriptive data quality audit on a verified dataset."""
    resolved_paths = paths or ResearchPaths.default()
    spec = get_dataset_spec(dataset_id)
    verification = verify_dataset(
        spec.dataset_id,
        paths=resolved_paths,
        verify_upstream_md5=verify_upstream_md5,
    )

    raw_bytes = verification.raw_file_path.read_bytes()
    arff = parse_arff(raw_bytes, source_name=str(verification.raw_file_path))
    validation = validate_dataset_rows(arff, spec)
    fp_rows, dup_summary = analyze_duplicates_and_conflicts(
        spec.dataset_id,
        validation.feature_names,
        validation.valid_rows,
    )

    feature_stats = _compute_feature_stats(
        validation.feature_names,
        validation.valid_rows,
        validation.invalid_numeric_counts,
        validation.infinite_counts,
        validation.negative_value_counts,
    )
    implausibility = _compute_implausibility_checks(
        validation.feature_names,
        validation.valid_rows,
    )

    total_valid = len(validation.valid_rows)
    pos = validation.normalized_positive_count
    neg = validation.normalized_negative_count
    prevalence = round(pos / total_valid, 6) if total_valid else 0.0
    imbalance_ratio = round(neg / pos, 4) if pos > 0 else None

    total_missing_cells = sum(s["missing_count"] for s in feature_stats)
    constant_features = [s["feature_name"] for s in feature_stats if s["is_constant"]]

    report: dict[str, Any] = {
        "dataset_id": spec.dataset_id,
        "dataset_name": spec.dataset_name,
        "openml_id": spec.openml_id,
        "dataset_version": spec.dataset_version,
        "local_sha256": verification.local_sha256,
        "local_md5": verification.local_md5,
        "upstream_checksum": verification.upstream_checksum,
        "target_column": validation.target_column,
        "target_semantics": "binary_defect_presence (0=non-defective, 1=defective)",
        "observation_accounting": {
            "total_original_observations": validation.total_rows,
            "valid_labeled_observations": total_valid,
            "quarantined_missing_target": len(validation.quarantined_rows),
            "reconciled": (total_valid + len(validation.quarantined_rows) == validation.total_rows),
        },
        "class_distribution": {
            "defective_observations": pos,
            "non_defective_observations": neg,
            "defect_prevalence": prevalence,
            "class_imbalance_ratio_neg_per_pos": imbalance_ratio,
            "raw_true_count": validation.raw_true_count,
            "raw_false_count": validation.raw_false_count,
            "counts_consistent_after_normalization": (
                pos == validation.raw_true_count and neg == validation.raw_false_count
            ),
        },
        "schema_and_quality": {
            "feature_count": len(validation.feature_names),
            "feature_names": list(validation.feature_names),
            "total_missing_feature_cells": total_missing_cells,
            "features_with_missing_values": [
                {"feature_name": s["feature_name"], "missing_count": s["missing_count"], "missing_pct": s["missing_pct"]}
                for s in feature_stats
                if s["missing_count"] > 0
            ],
            "total_invalid_numeric_cells": sum(validation.invalid_numeric_counts.values()),
            "total_infinite_cells": sum(validation.infinite_counts.values()),
            "total_negative_value_cells": sum(validation.negative_value_counts.values()),
            "constant_features": constant_features,
            "implausibility_checks": implausibility,
        },
        "duplicate_and_conflict_analysis": asdict(dup_summary),
        "feature_statistics": feature_stats,
        "prose_discrepancies": list(spec.prose_discrepancies),
    }

    if write_outputs:
        out_dir = resolved_paths.interim_dataset_dir(spec.dataset_id)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "audit_report.json").write_text(
            json.dumps(report, indent=2) + "\n",
            encoding="utf-8",
        )
        _write_csv(
            out_dir / "feature_statistics.csv",
            feature_stats,
            list(feature_stats[0].keys()),
        )
        _write_csv(
            out_dir / "quarantined_rows.csv",
            [asdict(q) for q in validation.quarantined_rows],
            ["source_row_index", "row_id", "raw_target", "reason"],
        )
        _write_csv(
            out_dir / "conflicts.csv",
            [
                {
                    "group_id": c["group_id"],
                    "predictor_fingerprint": c["predictor_fingerprint"],
                    "total_rows": c["total_rows"],
                    "positive_count": c["positive_count"],
                    "negative_count": c["negative_count"],
                    "row_ids": ";".join(c["row_ids"]),  # type: ignore[arg-type]
                }
                for c in dup_summary.conflict_details
            ],
            ["group_id", "predictor_fingerprint", "total_rows", "positive_count", "negative_count", "row_ids"],
        )
        _write_csv(
            out_dir / "row_index.csv",
            [
                {
                    "row_id": r.row_id,
                    "source_row_index": r.source_row_index,
                    "group_id": r.group_id,
                    "predictor_fingerprint": r.predictor_fingerprint,
                    "exact_row_fingerprint": r.exact_row_fingerprint,
                    "target": r.target,
                }
                for r in fp_rows
            ],
            ["row_id", "source_row_index", "group_id", "predictor_fingerprint", "exact_row_fingerprint", "target"],
        )

    return report


def generate_comparative_outputs(
    reports: list[dict[str, Any]],
    output_dir: Path,
) -> list[Path]:
    """Generate descriptive comparative CSV tables and PNG figures from audit reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    # 1. Class distribution table & figure
    class_rows = [
        {
            "dataset_id": r["dataset_id"].upper(),
            "non_defective": r["class_distribution"]["non_defective_observations"],
            "defective": r["class_distribution"]["defective_observations"],
            "total_valid": r["observation_accounting"]["valid_labeled_observations"],
            "defect_prevalence_pct": round(r["class_distribution"]["defect_prevalence"] * 100.0, 2),
            "imbalance_ratio": r["class_distribution"]["class_imbalance_ratio_neg_per_pos"],
        }
        for r in reports
    ]
    class_csv = output_dir / "class_distribution.csv"
    _write_csv(class_csv, class_rows, list(class_rows[0].keys()))
    generated.append(class_csv)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(class_rows))
    width = 0.35
    ax.bar(x - width / 2, [r["non_defective"] for r in class_rows], width, label="Non-defective (0)", color="#3b82f6")
    ax.bar(x + width / 2, [r["defective"] for r in class_rows], width, label="Defective (1)", color="#ef4444")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['dataset_id']} ({r['defect_prevalence_pct']}% pos)" for r in class_rows])
    ax.set_ylabel("Module Observations")
    ax.set_title("Class Distribution by Dataset")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    class_png = output_dir / "class_distribution.png"
    fig.savefig(class_png, dpi=150)
    plt.close(fig)
    generated.append(class_png)

    # 2. Missing-value distribution table & figure
    missing_rows = [
        {
            "dataset_id": r["dataset_id"].upper(),
            "total_missing_cells": r["schema_and_quality"]["total_missing_feature_cells"],
            "rows_with_any_missing": r["schema_and_quality"]["implausibility_checks"]["rows_with_any_missing_feature"],
            "features_affected": len(r["schema_and_quality"]["features_with_missing_values"]),
        }
        for r in reports
    ]
    missing_csv = output_dir / "missing_values.csv"
    _write_csv(missing_csv, missing_rows, list(missing_rows[0].keys()))
    generated.append(missing_csv)

    fig, ax = plt.subplots(figsize=(7, 4.0))
    ax.bar(
        [r["dataset_id"] for r in missing_rows],
        [r["total_missing_cells"] for r in missing_rows],
        color=["#64748b", "#f59e0b"][: len(missing_rows)],
        width=0.45,
    )
    ax.set_ylabel("Missing Feature Cells")
    ax.set_title("Missing-Value Cell Count by Dataset")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for i, r in enumerate(missing_rows):
        ax.text(i, r["total_missing_cells"] + 0.3, str(r["total_missing_cells"]), ha="center")
    fig.tight_layout()
    missing_png = output_dir / "missing_values.png"
    fig.savefig(missing_png, dpi=150)
    plt.close(fig)
    generated.append(missing_png)

    # 3. Duplicate and conflicting-label distribution
    dup_rows = [
        {
            "dataset_id": r["dataset_id"].upper(),
            "unique_predictor_rows": r["duplicate_and_conflict_analysis"]["unique_predictor_rows"],
            "identical_same_label_rows": r["duplicate_and_conflict_analysis"]["identical_predictor_identical_label_rows"],
            "conflicting_label_rows": r["duplicate_and_conflict_analysis"]["conflicting_label_rows"],
            "distinct_predictor_vectors": r["duplicate_and_conflict_analysis"]["distinct_predictor_vectors"],
            "conflicting_label_groups": r["duplicate_and_conflict_analysis"]["conflicting_label_groups"],
        }
        for r in reports
    ]
    dup_csv = output_dir / "duplicates_and_conflicts.csv"
    _write_csv(dup_csv, dup_rows, list(dup_rows[0].keys()))
    generated.append(dup_csv)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(dup_rows))
    w = 0.25
    ax.bar(x - w, [r["unique_predictor_rows"] for r in dup_rows], w, label="Unique predictor rows", color="#10b981")
    ax.bar(x, [r["identical_same_label_rows"] for r in dup_rows], w, label="Identical predictors, same label", color="#3b82f6")
    ax.bar(x + w, [r["conflicting_label_rows"] for r in dup_rows], w, label="Conflicting-label rows", color="#f97316")
    ax.set_xticks(x)
    ax.set_xticklabels([r["dataset_id"] for r in dup_rows])
    ax.set_ylabel("Module Observations")
    ax.set_title("Duplicate & Conflicting-Label Distribution")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    dup_png = output_dir / "duplicates_and_conflicts.png"
    fig.savefig(dup_png, dpi=150)
    plt.close(fig)
    generated.append(dup_png)

    # 4. Dataset size comparison
    size_rows = [
        {
            "dataset_id": r["dataset_id"].upper(),
            "total_observations": r["observation_accounting"]["total_original_observations"],
            "distinct_predictor_groups": r["duplicate_and_conflict_analysis"]["distinct_predictor_vectors"],
            "feature_count": r["schema_and_quality"]["feature_count"],
        }
        for r in reports
    ]
    size_csv = output_dir / "dataset_size_comparison.csv"
    _write_csv(size_csv, size_rows, list(size_rows[0].keys()))
    generated.append(size_csv)

    fig, ax = plt.subplots(figsize=(7, 4.0))
    x = np.arange(len(size_rows))
    w = 0.35
    ax.bar(x - w / 2, [r["total_observations"] for r in size_rows], w, label="Total observations", color="#6366f1")
    ax.bar(x + w / 2, [r["distinct_predictor_groups"] for r in size_rows], w, label="Distinct predictor groups", color="#14b8a6")
    ax.set_xticks(x)
    ax.set_xticklabels([r["dataset_id"] for r in size_rows])
    ax.set_ylabel("Count")
    ax.set_title("Dataset Size vs. Distinct Predictor Groups")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    size_png = output_dir / "dataset_size_comparison.png"
    fig.savefig(size_png, dpi=150)
    plt.close(fig)
    generated.append(size_png)

    return generated
