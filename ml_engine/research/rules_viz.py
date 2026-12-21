"""Report-ready Phase 06 figures generated from verified association rule outputs."""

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


def generate_phase06_figures(run_dir: Path, out_dir: Path) -> list[Path]:
    """Generate Phase 06 figures (PNG + SVG) and copy underlying CSVs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    rules_df = pd.read_csv(run_dir / "rules_fold_evaluation.csv")
    stab_df = pd.read_csv(run_dir / "rule_stability.csv")
    rt_df = pd.read_csv(run_dir / "runtime_summary.csv")

    # 1. Training vs Validation Lift
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, ds in zip(axes, ["kc1", "jm1"], strict=True):
        sub = rules_df[(rules_df["dataset_id"] == ds) & (rules_df["val_lift"].notna())]
        if sub.empty:
            ax.text(0.5, 0.5, "No evaluable rules", ha="center", va="center", transform=ax.transAxes)
        else:
            ax.scatter(sub["train_lift"], sub["val_lift"], alpha=0.55, s=22, color="#2563eb")
            lim = max(float(sub["train_lift"].max()), float(sub["val_lift"].max())) * 1.05
            ax.plot([1.0, lim], [1.0, lim], linestyle="--", color="#64748b", label="y = x")
            ax.axhline(1.0, linestyle=":", color="#dc2626", label="Lift = 1.0")
            ax.legend(fontsize=8)
        ax.set_xlabel("Training Fold Lift")
        ax.set_ylabel("Validation Fold Lift")
        ax.set_title(f"{ds.upper()} · Training vs. Validation Lift")
        ax.grid(linestyle="--", alpha=0.35)
    generated.extend(_save_fig(fig, out_dir, "fig01_train_vs_val_lift"))

    # 2. Discovery Frequency Distribution
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, ds in zip(axes, ["kc1", "jm1"], strict=True):
        sub = stab_df[stab_df["dataset_id"] == ds]
        if sub.empty:
            ax.text(0.5, 0.5, "No rules discovered", ha="center", va="center", transform=ax.transAxes)
        else:
            counts = sub["training_fold_count"].value_counts().sort_index()
            ax.bar(counts.index, counts.values, color="#0ea5e9", width=0.6)
            ax.axvline(5.5, linestyle="--", color="#dc2626", label="Shortlist cutoff (>=6 folds)")
            ax.legend(fontsize=8)
        ax.set_xlabel("Training Folds Discovered (out of 10)")
        ax.set_ylabel("Distinct Pattern Count")
        ax.set_title(f"{ds.upper()} · Rule Discovery Frequency")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    generated.extend(_save_fig(fig, out_dir, "fig02_discovery_frequency"))

    # 3. Validation Coverage vs Confidence
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, ds in zip(axes, ["kc1", "jm1"], strict=True):
        sub = rules_df[(rules_df["dataset_id"] == ds) & (rules_df["val_confidence"].notna())]
        if sub.empty:
            ax.text(0.5, 0.5, "No evaluable rules", ha="center", va="center", transform=ax.transAxes)
        else:
            ax.scatter(sub["val_coverage"], sub["val_confidence"], alpha=0.55, s=22, color="#10b981")
        ax.set_xlabel("Validation Coverage")
        ax.set_ylabel("Validation Confidence")
        ax.set_title(f"{ds.upper()} · Validation Coverage vs. Confidence")
        ax.grid(linestyle="--", alpha=0.35)
    generated.extend(_save_fig(fig, out_dir, "fig03_coverage_vs_confidence"))

    # 4. Apriori vs FP-Growth Runtime Comparison
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, ds in zip(axes, ["kc1", "jm1"], strict=True):
        sub = rt_df[rt_df["dataset_id"] == ds].sort_values("fold")
        x = np.arange(len(sub))
        w = 0.36
        ax.bar(x - w / 2, sub["apriori_median_s"] * 1000.0, w, label="Apriori (median ms)", color="#6366f1")
        ax.bar(x + w / 2, sub["fpgrowth_median_s"] * 1000.0, w, label="FP-Growth (median ms)", color="#f59e0b")
        ax.set_xticks(x)
        ax.set_xticklabels([str(f) for f in sub["fold"]])
        ax.set_xlabel("Fold")
        ax.set_ylabel("Median Runtime (ms)")
        ax.set_title(f"{ds.upper()} · Apriori vs. FP-Growth Runtime")
        ax.legend(fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    generated.extend(_save_fig(fig, out_dir, "fig04_runtime_comparison"))

    for csv_name in ("itemset_parity.csv", "runtime_summary.csv", "rule_stability.csv", "rules_fold_evaluation.csv"):
        dst = out_dir / csv_name
        with (run_dir / csv_name).open(encoding="utf-8") as src_h:
            rows = list(csv.reader(src_h))
        with dst.open("w", encoding="utf-8", newline="") as dst_h:
            csv.writer(dst_h).writerows(rows)
        generated.append(dst)

    return generated
