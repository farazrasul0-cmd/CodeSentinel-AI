"""Report-ready Phase 07 figures for 20% LOC review effort and TreeSHAP."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    return [png_path, svg_path]


def generate_phase07_figures(run_dir: Path, out_dir: Path) -> list[Path]:
    """Generate Phase 07 effort & SHAP figures (PNG + SVG) and copy underlying CSVs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    curve_df = pd.read_csv(run_dir / "recall_vs_loc_curve.csv")
    sum_df = pd.read_csv(run_dir / "effort_summary.csv")
    shap_df = pd.read_csv(run_dir / "shap_global_importance.csv")

    labels = {
        "rf_score_per_loc": ("RF Score / LOC", "#2563eb", "-"),
        "rf_raw_score": ("RF Raw Score", "#7c3aed", "-."),
        "smallest_first": ("Smallest LOC First", "#059669", "-"),
        "largest_first": ("Largest LOC First", "#dc2626", ":"),
        "random_baseline": ("Random (1,000 perms)", "#64748b", "--"),
    }

    # 1. Recall vs LOC Curve (with 20% budget vertical line)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, ds in zip(axes, ["kc1", "jm1"], strict=True):
        sub = curve_df[curve_df["dataset_id"] == ds]
        for pol, (lbl, col, ls) in labels.items():
            p_sub = sub[sub["policy"] == pol].sort_values("loc_fraction")
            ax.step(p_sub["loc_fraction"] * 100.0, p_sub["mean_recall"] * 100.0, where="post", label=lbl, color=col, linestyle=ls, linewidth=1.8)
        ax.axvline(20.0, color="#111827", linestyle="--", linewidth=1.1, label="20% LOC budget")
        ax.set_xlabel("Inspected LOC (%)")
        ax.set_title(f"{ds.upper()} · Defective-Module Recall vs. LOC")
        ax.grid(linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Defective Modules Found (%)")
    generated.extend(_save_fig(fig, out_dir, "fig01_recall_vs_loc_curve"))

    # 2. Policy Recall at 20% LOC Budget
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, ds in zip(axes, ["kc1", "jm1"], strict=True):
        sub = sum_df[sum_df["dataset_id"] == ds]
        order = ["rf_score_per_loc", "rf_raw_score", "smallest_first", "largest_first", "random_baseline"]
        sub = sub.set_index("policy").loc[order].reset_index()
        x = np.arange(len(sub))
        ax.bar(x, sub["fold_recall_mean"] * 100.0, yerr=sub["fold_recall_std"] * 100.0, color=[labels[p][1] for p in order], capsize=3)
        ax.set_xticks(x)
        ax.set_xticklabels([labels[p][0] for p in order], rotation=22, ha="right", fontsize=8)
        ax.set_title(f"{ds.upper()} · Recall at 20% LOC Budget (± SD)")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Recall at 20% LOC (%)")
    generated.extend(_save_fig(fig, out_dir, "fig02_recall_at_20pct_loc"))

    # 3. Global TreeSHAP Importance (Top 10 features)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, ds in zip(axes, ["kc1", "jm1"], strict=True):
        sub = shap_df[shap_df["dataset_id"] == ds].sort_values("mean_abs_shap", ascending=True).tail(10)
        ax.barh(sub["feature_name"], sub["mean_abs_shap"], xerr=sub["std_abs_shap"], color="#0ea5e9", capsize=3)
        ax.set_xlabel("Mean |TreeSHAP| (class 1, ± SD)")
        ax.set_title(f"{ds.upper()} · Top 10 Global TreeSHAP Features")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
    generated.extend(_save_fig(fig, out_dir, "fig03_global_treeshap"))

    for csv_name in ("effort_summary.csv", "effort_fold_results.csv", "recall_vs_loc_curve.csv", "shap_global_importance.csv"):
        dst = out_dir / csv_name
        with (run_dir / csv_name).open(encoding="utf-8") as src_h:
            rows = list(csv.reader(src_h))
        with dst.open("w", encoding="utf-8", newline="") as dst_h:
            csv.writer(dst_h).writerows(rows)
        generated.append(dst)

    return generated
