"""Phase 08 figures and underlying CSV exports for exploratory clustering."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _save_fig_and_csv(
    fig: plt.Figure,
    df: pd.DataFrame,
    figures_dir: Path,
    stem: str,
) -> list[Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    png_path = figures_dir / f"{stem}.png"
    csv_path = figures_dir / f"{stem}.csv"
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    df.to_csv(csv_path, index=False)
    return [png_path, csv_path]


def generate_phase08_figures(run_dir: Path, figures_dir: Path) -> list[Path]:
    """Generate all Phase 08 exploratory clustering figures and source CSVs."""
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    tables_dir = run_dir / "tables"
    generated: list[Path] = []

    # 1. K-means silhouette & ARI stability
    km_k = pd.read_csv(tables_dir / "kmeans_by_k.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharex=True)
    for ax, ds_id in zip(axes, ["kc1", "jm1"], strict=True):
        sub = km_k[km_k["dataset_id"] == ds_id].sort_values("k")
        ax.errorbar(
            sub["k"],
            sub["mean_silhouette"],
            yerr=sub["std_silhouette"],
            marker="o",
            capsize=3,
            label="Mean Silhouette (±SD)",
            color="#1f77b4",
        )
        ax2 = ax.twinx()
        ax2.plot(
            sub["k"],
            sub["mean_pairwise_ari"],
            marker="s",
            linestyle="--",
            color="#d62728",
            label="Mean Pairwise ARI",
        )
        sel_k = manifest["datasets"][ds_id]["kmeans"]["selected_k"]
        if sel_k is not None:
            ax.axvline(sel_k, color="#2ca02c", linestyle=":", linewidth=1.5, label=f"Selected k={sel_k}")
        ax.set_title(f"{ds_id.upper()} K-means Quality & Stability")
        ax.set_xlabel("k (clusters)")
        ax.set_ylabel("Euclidean Silhouette", color="#1f77b4")
        ax2.set_ylabel("Pairwise ARI (5 seeds)", color="#d62728")
        ax2.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.3)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8)
    fig.tight_layout()
    generated.extend(_save_fig_and_csv(fig, km_k, figures_dir, "fig1_kmeans_quality_stability"))

    # 2. Sorted k-NN distance curves
    kdist_frames: list[pd.DataFrame] = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for ax, ds_id in zip(axes, ["kc1", "jm1"], strict=True):
        df_kd = pd.read_csv(tables_dir / f"{ds_id}_k_distances.csv")
        df_kd.insert(0, "dataset_id", ds_id)
        kdist_frames.append(df_kd)
        for ms in sorted(df_kd["min_samples"].unique()):
            sub = df_kd[df_kd["min_samples"] == ms]
            ax.plot(sub["sorted_index"], sub["k_distance"], label=f"min_samples={ms}")
        ax.set_title(f"{ds_id.upper()} Sorted k-NN Distances")
        ax.set_xlabel("Sorted development observation index")
        ax.set_ylabel("Euclidean distance in scaled space")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    generated.extend(
        _save_fig_and_csv(fig, pd.concat(kdist_frames, ignore_index=True), figures_dir, "fig2_dbscan_k_distances")
    )

    # 3. DBSCAN coverage & non-noise silhouette
    db_grid = pd.read_csv(tables_dir / "dbscan_grid.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True)
    for ax, ds_id in zip(axes, ["kc1", "jm1"], strict=True):
        sub = db_grid[db_grid["dataset_id"] == ds_id].copy()
        sub["label"] = sub.apply(
            lambda r: f"ms={int(r['min_samples'])}, p{int(r['eps_percentile'])}", axis=1
        )
        y_pos = range(len(sub))
        ax.barh(y_pos, sub["non_noise_coverage"], color="#4c78a8", alpha=0.85, label="Non-noise coverage")
        ax.axvline(0.80, color="#d62728", linestyle="--", linewidth=1.3, label="80% threshold")
        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(sub["label"], fontsize=8)
        ax.set_xlim(0.0, 1.08)
        ax.set_xlabel("Non-noise coverage fraction")
        ax.set_title(f"{ds_id.upper()} DBSCAN Coverage & Clusters")
        for idx, (_, row) in enumerate(sub.iterrows()):
            sil_txt = (
                f"sil={row['non_noise_silhouette']:.3f}"
                if pd.notna(row["non_noise_silhouette"])
                else "sil=null"
            )
            ax.text(
                min(float(row["non_noise_coverage"]) + 0.015, 0.99),
                idx,
                f"c={int(row['n_clusters_excl_noise'])}, {sil_txt}",
                va="center",
                fontsize=7,
            )
        ax.grid(axis="x", alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    generated.extend(_save_fig_and_csv(fig, db_grid, figures_dir, "fig3_dbscan_coverage_noise"))

    # 4. 2D PCA projections (K-means & DBSCAN)
    pca_frames: list[pd.DataFrame] = []
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.0))
    for row_idx, ds_id in enumerate(["kc1", "jm1"]):
        df_pca = pd.read_csv(tables_dir / f"{ds_id}_pca_coords.csv")
        pca_frames.append(df_pca)
        ev = manifest["datasets"][ds_id]["pca_visualization"]["explained_variance_ratio"]
        xlabel = f"PC1 ({ev[0]*100:.1f}% var)"
        ylabel = f"PC2 ({ev[1]*100:.1f}% var)"

        ax_km = axes[row_idx, 0]
        for cid in sorted(df_pca["kmeans_cluster"].unique()):
            sub = df_pca[df_pca["kmeans_cluster"] == cid]
            ax_km.scatter(sub["pc1"], sub["pc2"], s=10, alpha=0.65, label=f"Cluster {cid} (n={len(sub)})")
        km_k_sel = manifest["datasets"][ds_id]["kmeans"]["selected_k"]
        ax_km.set_title(f"{ds_id.upper()} K-means (k={km_k_sel}) — 2D PCA")
        ax_km.set_xlabel(xlabel)
        ax_km.set_ylabel(ylabel)
        ax_km.legend(fontsize=7, loc="upper right")
        ax_km.grid(alpha=0.25)

        ax_db = axes[row_idx, 1]
        noise = df_pca[df_pca["dbscan_cluster"] == -1]
        if len(noise) > 0:
            ax_db.scatter(
                noise["pc1"],
                noise["pc2"],
                s=10,
                alpha=0.35,
                color="#7f7f7f",
                marker="x",
                label=f"Noise -1 (n={len(noise)})",
            )
        for cid in sorted(c for c in df_pca["dbscan_cluster"].unique() if c != -1):
            sub = df_pca[df_pca["dbscan_cluster"] == cid]
            ax_db.scatter(sub["pc1"], sub["pc2"], s=12, alpha=0.7, label=f"Cluster {cid} (n={len(sub)})")
        db_sel = manifest["datasets"][ds_id]["dbscan"]["selected_record"]
        db_ill = manifest["datasets"][ds_id]["dbscan"]["illustrative_record"]
        tag = (
            f"ms={db_sel['min_samples']}, p{db_sel['eps_percentile']}"
            if db_sel is not None
            else (
                f"illustrative ms={db_ill['min_samples']}, p{db_ill['eps_percentile']}"
                if db_ill is not None
                else "none"
            )
        )
        ax_db.set_title(f"{ds_id.upper()} DBSCAN ({tag}) — 2D PCA")
        ax_db.set_xlabel(xlabel)
        ax_db.set_ylabel(ylabel)
        ax_db.legend(fontsize=7, loc="upper right")
        ax_db.grid(alpha=0.25)

    fig.tight_layout()
    generated.extend(
        _save_fig_and_csv(fig, pd.concat(pca_frames, ignore_index=True), figures_dir, "fig4_pca_projections")
    )

    # 5. Cluster defect prevalence profiles
    prof_frames: list[pd.DataFrame] = []
    if (tables_dir / "kmeans_cluster_profiles.csv").exists():
        prof_frames.append(pd.read_csv(tables_dir / "kmeans_cluster_profiles.csv"))
    if (tables_dir / "dbscan_cluster_profiles.csv").exists():
        prof_frames.append(pd.read_csv(tables_dir / "dbscan_cluster_profiles.csv"))
    if prof_frames:
        combined_prof = pd.concat(prof_frames, ignore_index=True)
    else:
        combined_prof = pd.DataFrame(columns=["dataset_id", "method", "cluster_id", "is_noise", "row_count", "defect_prevalence", "project_baseline_prevalence"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, ds_id in zip(axes, ["kc1", "jm1"], strict=True):
        sub = combined_prof[combined_prof["dataset_id"] == ds_id].copy()
        baseline = float(sub["project_baseline_prevalence"].iloc[0])
        sub["bar_label"] = [
            (
                f"{'KM' if str(r['method']).startswith('kmeans') else 'DB'} "
                f"{'Noise' if int(r['cluster_id']) == -1 else 'C' + str(int(r['cluster_id']))} "
                f"(n={int(r['row_count'])})"
            )
            for _, r in sub.iterrows()
        ]
        x_pos = range(len(sub))
        colors = [
            "#7f7f7f" if bool(r["is_noise"]) else ("#1f77b4" if str(r["method"]).startswith("kmeans") else "#ff7f0e")
            for _, r in sub.iterrows()
        ]
        ax.bar(x_pos, sub["defect_prevalence"], color=colors, alpha=0.85)
        ax.axhline(baseline, color="#d62728", linestyle="--", linewidth=1.3, label=f"Baseline ({baseline:.3f})")
        ax.set_xticks(list(x_pos))
        ax.set_xticklabels(sub["bar_label"], rotation=35, ha="right", fontsize=7.5)
        ax.set_ylabel("Observed defect prevalence")
        ax.set_title(f"{ds_id.upper()} Cluster Defect Prevalence (Post-Freeze)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    generated.extend(_save_fig_and_csv(fig, combined_prof, figures_dir, "fig5_cluster_profiles"))

    return generated
