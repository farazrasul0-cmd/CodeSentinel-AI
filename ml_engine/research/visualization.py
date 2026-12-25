"""Report-ready Phase 05 figures generated programmatically from verified artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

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


def _save_df(df: pd.DataFrame, out_dir: Path, stem: str) -> Path:
    csv_path = out_dir / f"{stem}.csv"
    df.to_csv(csv_path, index=False)
    return csv_path


def generate_phase05_figures(run_dir: Path, out_dir: Path) -> list[Path]:
    """Generate all 11 required Phase 05 figures (PNG + SVG) and underlying CSVs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    summary = pd.read_csv(run_dir / "model_summary.csv")
    folds = pd.read_csv(run_dir / "fold_metrics.csv")
    proto_comp = pd.read_csv(run_dir / "protocol_comparison.csv")
    cm_df = pd.read_csv(run_dir / "confusion_matrices.csv")
    timing = pd.read_csv(run_dir / "timing_summary.csv")
    curves = json.loads((run_dir / "curves.json").read_text(encoding="utf-8"))
    candidates = json.loads((run_dir / "candidate_selection.json").read_text(encoding="utf-8"))

    # 1 & 2: KC1 and JM1 group-aware AP comparison
    for idx, ds in enumerate(["kc1", "jm1"], start=1):
        sub = summary[(summary["dataset_id"] == ds) & (summary["protocol_id"] == "group_cv")].sort_values(
            "average_precision_mean", ascending=True
        )
        prev = float(sub["positive_prevalence"].iloc[0])
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.barh(
            sub["display_name"],
            sub["average_precision_mean"],
            xerr=sub["average_precision_std"],
            color="#2563eb",
            alpha=0.9,
            capsize=3,
        )
        ax.axvline(prev, color="#dc2626", linestyle="--", linewidth=1.3, label=f"Prevalence baseline ({prev:.3f})")
        ax.set_xlabel("Mean Fold Average Precision (AP ± SD)")
        ax.set_title(f"{ds.upper()} · Group-Aware 10-Fold CV · Average Precision")
        ax.legend(loc="lower right")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        generated.extend(_save_fig(fig, out_dir, f"fig0{idx}_{ds}_group_ap"))
        generated.append(_save_df(sub[["model_id", "display_name", "average_precision_mean", "average_precision_std", "positive_prevalence"]], out_dir, f"fig0{idx}_{ds}_group_ap"))

    # 3: Model F1 comparison (KC1 vs JM1 group_cv)
    gcv = summary[summary["protocol_id"] == "group_cv"]
    models_order = list(dict.fromkeys(gcv["display_name"]))
    x = np.arange(len(models_order))
    w = 0.36
    kc1_f1 = [float(gcv[(gcv["dataset_id"] == "kc1") & (gcv["display_name"] == m)]["f1_mean"].iloc[0]) for m in models_order]
    jm1_f1 = [float(gcv[(gcv["dataset_id"] == "jm1") & (gcv["display_name"] == m)]["f1_mean"].iloc[0]) for m in models_order]
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.bar(x - w / 2, kc1_f1, w, label="KC1 (group_cv)", color="#0ea5e9")
    ax.bar(x + w / 2, jm1_f1, w, label="JM1 (group_cv)", color="#6366f1")
    ax.set_xticks(x)
    ax.set_xticklabels(models_order, rotation=22, ha="right")
    ax.set_ylabel("Mean Fold F1-Score")
    ax.set_title("Group-Aware 10-Fold CV · F1-Score Comparison")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    generated.extend(_save_fig(fig, out_dir, "fig03_model_f1_comparison"))
    generated.append(_save_df(gcv[["dataset_id", "model_id", "display_name", "f1_mean", "f1_std"]], out_dir, "fig03_model_f1_comparison"))

    # 4: Group-aware vs Conventional AP comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, ds in zip(axes, ["kc1", "jm1"], strict=True):
        sub = proto_comp[proto_comp["dataset_id"] == ds]
        xi = np.arange(len(sub))
        ax.bar(xi - 0.18, sub["group_average_precision_mean"], 0.36, label="Group-Aware CV", color="#059669")
        ax.bar(xi + 0.18, sub["conv_average_precision_mean"], 0.36, label="Conventional CV", color="#f59e0b")
        ax.set_xticks(xi)
        ax.set_xticklabels(sub["display_name"], rotation=28, ha="right", fontsize=8)
        ax.set_title(f"{ds.upper()} · Group-Aware vs. Conventional AP")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Mean Fold Average Precision")
    generated.extend(_save_fig(fig, out_dir, "fig04_group_vs_conventional_ap"))
    generated.append(_save_df(proto_comp, out_dir, "fig04_group_vs_conventional_ap"))

    # 5: Performance difference heatmap (Delta AP, ROC-AUC, F1, Precision, Recall in pp)
    heat_cols = ["delta_average_precision_pp", "delta_roc_auc_pp", "delta_f1_pp", "delta_precision_pp", "delta_recall_pp"]
    heat_labels = ["ΔAP (pp)", "ΔROC-AUC (pp)", "ΔF1 (pp)", "ΔPrec (pp)", "ΔRec (pp)"]
    row_labels = [f"{r['dataset_id'].upper()} · {r['display_name']}" for _, r in proto_comp.iterrows()]
    mat = proto_comp[heat_cols].to_numpy(dtype=np.float64)
    fig, ax = plt.subplots(figsize=(8.5, 6.8))
    vmax = float(np.nanmax(np.abs(mat))) if mat.size else 1.0
    im = ax.imshow(mat, cmap="coolwarm", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(heat_labels)))
    ax.set_xticklabels(heat_labels)
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:+.2f}", ha="center", va="center", fontsize=7, color="black")
    fig.colorbar(im, ax=ax, label="Conventional − Group-Aware (percentage points)")
    ax.set_title("RQ5 · Conventional vs. Group-Aware Difference Heatmap")
    generated.extend(_save_fig(fig, out_dir, "fig05_rq5_difference_heatmap"))

    # 6 & 7: Pooled OOF PR and ROC curves (group_cv)
    for stem, curve_key, xlabel, ylabel, title in (
        ("fig06_pr_curves", "pr", "Recall", "Precision", "Group-Aware OOF Precision-Recall Curves"),
        ("fig07_roc_curves", "roc", "False Positive Rate", "True Positive Rate", "Group-Aware OOF ROC Curves"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        for ax, ds in zip(axes, ["kc1", "jm1"], strict=True):
            for spec_id in ["M0_DummyPrior", "M1_DecisionTree", "M2_GaussianNB", "M3_KNN5", "M4_RBF_SVC", "M5_RandomForest", "M6_AdaBoost"]:
                pts = curves[f"{ds}:{spec_id}"][curve_key]
                xs = [p["recall" if curve_key == "pr" else "fpr"] for p in pts]
                ys = [p["precision" if curve_key == "pr" else "tpr"] for p in pts]
                ax.plot(xs, ys, label=spec_id.split("_", 1)[1], linewidth=1.4)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{ds.upper()} · {title}")
            ax.grid(linestyle="--", alpha=0.4)
            ax.legend(fontsize=7.5)
        generated.extend(_save_fig(fig, out_dir, stem))

    # 8: Confusion matrices for provisional candidates
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.0))
    cand_rows = []
    for ax, ds in zip(axes, ["kc1", "jm1"], strict=True):
        cid = candidates[ds]["provisional_candidate_model_id"]
        row = cm_df[(cm_df["dataset_id"] == ds) & (cm_df["protocol_id"] == "group_cv") & (cm_df["model_id"] == cid)].iloc[0]
        cand_rows.append(row.to_dict())
        cmat = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
        ax.imshow(cmat, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(int(cmat[i, j])), ha="center", va="center", fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"])
        ax.set_yticklabels(["True 0", "True 1"])
        ax.set_title(f"{ds.upper()} · {row['display_name']}")
    generated.extend(_save_fig(fig, out_dir, "fig08_candidate_confusion_matrices"))
    generated.append(_save_df(pd.DataFrame(cand_rows), out_dir, "fig08_candidate_confusion_matrices"))

    # 9: Fold-level AP variability (boxplot under group_cv)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, ds in zip(axes, ["kc1", "jm1"], strict=True):
        sub = folds[(folds["dataset_id"] == ds) & (folds["protocol_id"] == "group_cv")]
        mids = list(dict.fromkeys(sub["model_id"]))
        data = [sub[sub["model_id"] == m]["average_precision"].to_numpy() for m in mids]
        ax.boxplot(data, tick_labels=[m.split("_", 1)[0] for m in mids])
        ax.set_title(f"{ds.upper()} · 10-Fold AP Variability (group_cv)")
        ax.set_ylabel("Fold Average Precision")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    generated.extend(_save_fig(fig, out_dir, "fig09_fold_ap_variability"))

    # 10: Training & prediction time comparison
    t_gcv = timing[timing["protocol_id"] == "group_cv"]
    fig, ax = plt.subplots(figsize=(9, 4.3))
    mids = list(dict.fromkeys(t_gcv["model_id"]))
    xi = np.arange(len(mids))
    kc1_t = [float(t_gcv[(t_gcv["dataset_id"] == "kc1") & (t_gcv["model_id"] == m)]["total_fit_time_s"].iloc[0]) for m in mids]
    jm1_t = [float(t_gcv[(t_gcv["dataset_id"] == "jm1") & (t_gcv["model_id"] == m)]["total_fit_time_s"].iloc[0]) for m in mids]
    ax.bar(xi - 0.18, kc1_t, 0.36, label="KC1 Total Fit Time (s)", color="#14b8a6")
    ax.bar(xi + 0.18, jm1_t, 0.36, label="JM1 Total Fit Time (s)", color="#f97316")
    ax.set_xticks(xi)
    ax.set_xticklabels([m.split("_", 1)[0] for m in mids])
    ax.set_ylabel("10-Fold Total Fit Time (seconds)")
    ax.set_title("Computational Cost · 10-Fold Total Fit Time (group_cv)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    generated.extend(_save_fig(fig, out_dir, "fig10_timing_comparison"))

    # 11: Conventional validation group-overlap comparison
    ov_rows: list[dict[str, Any]] = []
    for ds in ["kc1", "jm1"]:
        sub = folds[(folds["dataset_id"] == ds) & (folds["protocol_id"] == "conventional_cv") & (folds["model_id"] == "M0_DummyPrior")]
        for _, r in sub.iterrows():
            ov_rows.append({"dataset_id": ds.upper(), "fold": int(r["fold"]), "shared_groups": int(r["shared_groups"])})
    ov_df = pd.DataFrame(ov_rows)
    fig, ax = plt.subplots(figsize=(8, 4.0))
    for ds, color in (("KC1", "#0ea5e9"), ("JM1", "#8b5cf6")):
        s = ov_df[ov_df["dataset_id"] == ds].sort_values("fold")
        ax.plot(s["fold"], s["shared_groups"], marker="o", label=f"{ds} (conventional_cv)", color=color)
    ax.axhline(0, color="#059669", linestyle="--", label="Group-aware CV (0 shared groups)")
    ax.set_xlabel("Fold Index")
    ax.set_ylabel("Predictor Groups Shared Between Train & Val")
    ax.set_title("Conventional CV Train/Validation Predictor Group Overlap")
    ax.legend()
    ax.grid(linestyle="--", alpha=0.4)
    generated.extend(_save_fig(fig, out_dir, "fig11_conventional_group_overlap"))
    generated.append(_save_df(ov_df, out_dir, "fig11_conventional_group_overlap"))

    # Also copy compact summary CSVs for report reference
    for csv_name in ("model_summary.csv", "protocol_comparison.csv", "leakage_subgroups.csv", "timing_summary.csv"):
        dst = out_dir / csv_name
        with (run_dir / csv_name).open(encoding="utf-8") as src_h:
            rows = list(csv.reader(src_h))
        with dst.open("w", encoding="utf-8", newline="") as dst_h:
            csv.writer(dst_h).writerows(rows)
        generated.append(dst)

    return generated
