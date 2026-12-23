import React, { useEffect, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { AlertTriangle, RefreshCw } from "lucide-react";
import {
  CartesianGrid,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { researchApi } from "../../../shared/api/researchClient";
import { ClustersResponse } from "../../../shared/types/research";
import { formatCount, formatDecimal, formatPercent, formatRatio } from "../utils/exportUtils";
import { ExportBar } from "./ExportBar";

interface ClusteringViewProps {
  collectionId: string;
  datasetId: string;
  data: ClustersResponse;
  isFetching?: boolean;
}

const CLUSTER_COLORS = ["#f43f5e", "#38bdf8", "#10b981", "#fbbf24", "#a78bfa", "#fb7185"];

export const ClusteringView: React.FC<ClusteringViewProps> = ({
  collectionId,
  datasetId,
  data,
  isFetching = false,
}) => {
  const [showPcaAndMemberships, setShowPcaAndMemberships] = useState(false);
  const [pageOffset, setPageOffset] = useState(0);
  const [colorBy, setColorBy] = useState<"kmeans" | "dbscan">("kmeans");
  const pageLimit = 200;

  useEffect(() => {
    setPageOffset(0);
  }, [collectionId, datasetId]);

  const pagedQuery = useQuery({
    queryKey: [
      "research",
      "clusters-paged",
      collectionId,
      datasetId,
      pageOffset,
      pageLimit,
    ],
    queryFn: ({ signal }) =>
      researchApi.getClusters(
        collectionId,
        datasetId,
        {
          includePca: true,
          includeMemberships: true,
          limit: pageLimit,
          offset: pageOffset,
        },
        signal
      ),
    enabled: Boolean(data.available && showPcaAndMemberships),
    retry: false,
  });

  const pcaByCluster = useMemo(() => {
    const coords = pagedQuery.data?.pca_coords ?? [];
    const groups = new Map<number, typeof coords>();
    for (const pt of coords) {
      const cid = colorBy === "kmeans" ? pt.kmeans_cluster : pt.dbscan_cluster;
      if (!groups.has(cid)) groups.set(cid, []);
      groups.get(cid)!.push(pt);
    }
    return Array.from(groups.entries()).sort((a, b) => a[0] - b[0]);
  }, [pagedQuery.data, colorBy]);

  if (!data.available) {
    return (
      <div className="rounded-2xl border border-amber-500/30 bg-amber-500/10 p-6 text-sm text-amber-200">
        <strong>Exploratory Clustering Unavailable:</strong>{" "}
        {data.reason ?? "This collection intentionally omits Phase 08 clustering."}
      </div>
    );
  }

  return (
    <div className="space-y-5">
      {/* Scope & Silhouette Warning */}
      <div className="rounded-xl border border-gray-800 bg-gray-900/70 p-4 text-xs text-gray-300 flex items-start gap-2.5">
        <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
        <div>
          <strong className="text-white">Exploratory Unsupervised Analysis:</strong> K-means silhouettes are computed over all development rows, whereas DBSCAN silhouettes exclude noise points (<code className="text-amber-300">cluster_id = -1</code>). Do not rank K-means vs. DBSCAN using silhouettes computed on different populations. Notice also large repeated-group shares in several clusters.
        </div>
      </div>

      {/* K-means by k + DBSCAN grid */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <section className="xl:col-span-6 rounded-2xl border border-gray-800 bg-gray-900/70 p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-bold text-white">K-means Sweep (k = 2..8, 5 seeds)</h2>
            <ExportBar
              filenameBase={`${collectionId}_${datasetId}_kmeans_by_k`}
              rows={data.kmeans_by_k as unknown as Record<string, unknown>[]}
              metadata={{
                collection_id: collectionId,
                dataset_id: datasetId,
                stage: "phase08",
                protocol_id: "dev_unsupervised",
                units: "silhouette, ari, inertia",
                aggregation: "across_5_seeds",
                evidence_scope: data.evidence_scope,
                holdout_excluded: true,
                page_only: false,
                filters: {},
              }}
              disabled={isFetching}
            />
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse font-mono">
              <thead>
                <tr className="border-b border-gray-800 text-gray-400 font-sans">
                  <th className="py-1.5 pr-2">k</th>
                  <th className="py-1.5 px-2 text-right">Valid Seeds</th>
                  <th className="py-1.5 px-2 text-right">Mean Silh. (Full Dev)</th>
                  <th className="py-1.5 px-2 text-right">Mean ARI</th>
                  <th className="py-1.5 pl-2 text-right">Min Clust. Frac.</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-800/60">
                {data.kmeans_by_k.map((r) => (
                  <tr key={r.k}>
                    <td className="py-1.5 pr-2 font-bold text-white">k={r.k}</td>
                    <td className="py-1.5 px-2 text-right">{r.valid_silhouette_count} / 5</td>
                    <td className="py-1.5 px-2 text-right text-emerald-300">
                      {formatRatio(r.mean_silhouette, 4)}
                    </td>
                    <td className="py-1.5 px-2 text-right">{formatRatio(r.mean_pairwise_ari, 4)}</td>
                    <td className="py-1.5 pl-2 text-right">
                      {formatPercent(r.min_smallest_cluster_fraction, 2)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="xl:col-span-6 rounded-2xl border border-gray-800 bg-gray-900/70 p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-bold text-white">DBSCAN Parameter Grid</h2>
            <ExportBar
              filenameBase={`${collectionId}_${datasetId}_dbscan_grid`}
              rows={data.dbscan_grid as unknown as Record<string, unknown>[]}
              metadata={{
                collection_id: collectionId,
                dataset_id: datasetId,
                stage: "phase08",
                protocol_id: "dev_unsupervised",
                units: "rows, fraction, non_noise_silhouette",
                aggregation: "per_grid_point",
                evidence_scope: data.evidence_scope,
                holdout_excluded: true,
                page_only: false,
                filters: {},
              }}
              disabled={isFetching}
            />
          </div>
          <div className="overflow-x-auto max-h-64">
            <table className="w-full text-left text-xs border-collapse font-mono">
              <thead>
                <tr className="border-b border-gray-800 text-gray-400 font-sans">
                  <th className="py-1.5 pr-2">minPts / p</th>
                  <th className="py-1.5 px-2 text-right">Clusters</th>
                  <th className="py-1.5 px-2 text-right">Coverage</th>
                  <th className="py-1.5 px-2 text-right">Noise</th>
                  <th className="py-1.5 pl-2 text-right">Non-Noise Silh.</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-800/60">
                {data.dbscan_grid.map((r) => (
                  <tr key={`${r.min_samples}-${r.eps_percentile}`}>
                    <td className="py-1.5 pr-2">
                      {r.min_samples} / p{r.eps_percentile}
                    </td>
                    <td className="py-1.5 px-2 text-right">{r.n_clusters_excl_noise}</td>
                    <td className="py-1.5 px-2 text-right text-emerald-300">
                      {formatPercent(r.non_noise_coverage, 2)}
                    </td>
                    <td className="py-1.5 px-2 text-right text-amber-300">
                      {formatCount(r.noise_count)} ({formatPercent(r.noise_fraction, 1)})
                    </td>
                    <td className="py-1.5 pl-2 text-right">
                      {r.non_noise_silhouette !== null
                        ? formatRatio(r.non_noise_silhouette, 4)
                        : r.silhouette_null_reason ?? "Unavailable"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      {/* Cluster & Noise Profiles */}
      <section className="rounded-2xl border border-gray-800 bg-gray-900/70 p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-bold text-white">
              Cluster &amp; Noise Profiles (Post-Hoc Defect Prevalence)
            </h3>
            <p className="text-xs text-gray-400">
              Includes largest repeated-predictor group share to flag duplicate-vector concentration
            </p>
          </div>
          <ExportBar
            filenameBase={`${collectionId}_${datasetId}_cluster_profiles`}
            rows={data.profiles as unknown as Record<string, unknown>[]}
            metadata={{
              collection_id: collectionId,
              dataset_id: datasetId,
              stage: "phase08",
              protocol_id: "dev_unsupervised",
              units: "rows, fraction, prevalence",
              aggregation: "cluster_summary",
              evidence_scope: data.evidence_scope,
              holdout_excluded: true,
              page_only: false,
              filters: {},
            }}
            disabled={isFetching}
          />
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs border-collapse font-mono">
            <thead>
              <tr className="border-b border-gray-800 text-gray-400 font-sans">
                <th className="py-2 pr-2">Algorithm / Cluster</th>
                <th className="py-2 px-2 text-right">Rows (% Dev)</th>
                <th className="py-2 px-2 text-right">Distinct Groups</th>
                <th className="py-2 px-2 text-right">Largest Group Share</th>
                <th className="py-2 px-2 text-right">Defective / Total</th>
                <th className="py-2 pl-2 text-right">Defect Prev. (Ratio vs Base)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-800/60">
              {data.profiles.map((p) => (
                <tr key={`${p.algorithm}-${p.cluster_id}`}>
                  <td className="py-2 pr-2 font-sans font-semibold text-white">
                    {p.algorithm.toUpperCase()} · {Boolean(p.is_noise) ? "Noise (-1)" : `Cluster ${p.cluster_id}`}
                  </td>
                  <td className="py-2 px-2 text-right">
                    {formatCount(p.row_count)} ({formatPercent(p.fraction_of_dev, 1)})
                  </td>
                  <td className="py-2 px-2 text-right">{formatCount(p.distinct_predictor_groups)}</td>
                  <td className="py-2 px-2 text-right text-amber-300">
                    {formatPercent(p.largest_group_share, 2)} ({formatCount(p.largest_group_rows)})
                  </td>
                  <td className="py-2 px-2 text-right">
                    {formatCount(p.defective_count)} / {formatCount(p.row_count)}
                  </td>
                  <td className="py-2 pl-2 text-right text-emerald-300">
                    {formatPercent(p.defect_prevalence, 2)} ({formatDecimal(p.prevalence_ratio_vs_baseline, 2)}×)
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* On-Demand Paginated PCA & Memberships */}
      <section className="rounded-2xl border border-gray-800 bg-gray-900/70 p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-bold text-white">
              Labeled 2D PCA Projection &amp; Paginated Cluster Memberships (On-Demand)
            </h3>
            <p className="text-xs text-gray-400">
              Visualization only (200 rows/page) · Total available: {formatCount(data.membership_total)} rows
            </p>
          </div>
          <button
            type="button"
            onClick={() => setShowPcaAndMemberships((v) => !v)}
            className="px-3 py-1.5 rounded-lg bg-pink-500/20 hover:bg-pink-500/30 text-pink-200 border border-pink-500/40 text-xs font-semibold"
          >
            {showPcaAndMemberships ? "Hide PCA & Memberships" : "Load PCA & Memberships Page"}
          </button>
        </div>

        {showPcaAndMemberships && (
          <div className="space-y-4 border-t border-gray-800 pt-4">
            <div className="flex flex-wrap items-center justify-between gap-3 text-xs">
              <div className="flex items-center gap-2">
                <span className="text-gray-400">Color PCA by:</span>
                <button
                  type="button"
                  onClick={() => setColorBy("kmeans")}
                  className={`px-2.5 py-1 rounded border ${
                    colorBy === "kmeans"
                      ? "bg-white/10 text-white border-gray-500"
                      : "bg-gray-950 text-gray-400 border-gray-800"
                  }`}
                >
                  K-means
                </button>
                <button
                  type="button"
                  onClick={() => setColorBy("dbscan")}
                  className={`px-2.5 py-1 rounded border ${
                    colorBy === "dbscan"
                      ? "bg-white/10 text-white border-gray-500"
                      : "bg-gray-950 text-gray-400 border-gray-800"
                  }`}
                >
                  DBSCAN
                </button>
                <span className="text-gray-400 font-mono ml-2">
                  Loaded: {pagedQuery.data?.memberships.length ?? 0} of{" "}
                  {formatCount(pagedQuery.data?.membership_total ?? data.membership_total)}
                </span>
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={pageOffset === 0}
                  onClick={() => setPageOffset((o) => Math.max(0, o - pageLimit))}
                  className="px-2.5 py-1 rounded bg-gray-800 disabled:opacity-40 text-gray-200 border border-gray-700"
                >
                  Previous 200
                </button>
                <button
                  type="button"
                  disabled={!pagedQuery.data || pageOffset + pageLimit >= pagedQuery.data.membership_total}
                  onClick={() => setPageOffset((o) => o + pageLimit)}
                  className="px-2.5 py-1 rounded bg-gray-800 disabled:opacity-40 text-gray-200 border border-gray-700"
                >
                  Next 200
                </button>
                <ExportBar
                  filenameBase={`${collectionId}_${datasetId}_cluster_memberships_p${pageOffset}`}
                  rows={(pagedQuery.data?.memberships ?? []) as unknown as Record<string, unknown>[]}
                  metadata={{
                    collection_id: collectionId,
                    dataset_id: datasetId,
                    stage: "phase08",
                    protocol_id: "dev_unsupervised",
                    units: "cluster_ids",
                    aggregation: "per_row_membership",
                    evidence_scope: data.evidence_scope,
                    holdout_excluded: true,
                    page_only: true,
                    filters: { offset: pageOffset, limit: pageLimit },
                  }}
                  disabled={pagedQuery.isFetching || pagedQuery.isError}
                />
              </div>
            </div>

            {pagedQuery.isLoading ? (
              <div className="text-xs text-gray-400 py-8 text-center">Loading PCA coordinates…</div>
            ) : pagedQuery.isError ? (
              <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200 flex items-center justify-between" role="alert">
                <span>Failed to load paged PCA coordinates and cluster memberships.</span>
                <button
                  type="button"
                  onClick={() => void pagedQuery.refetch()}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-rose-500/20 border border-rose-400/40 text-white"
                >
                  <RefreshCw className="w-3 h-3" /> Retry
                </button>
              </div>
            ) : (
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 8, right: 16, bottom: 8, left: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                    <XAxis type="number" dataKey="pc1" name="PC1" tick={{ fill: "#9ca3af", fontSize: 10 }} />
                    <YAxis type="number" dataKey="pc2" name="PC2" tick={{ fill: "#9ca3af", fontSize: 10 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: "11px" }}
                    />
                    {pcaByCluster.map(([cid, pts], idx) => (
                      <Scatter
                        key={cid}
                        name={cid === -1 ? "Noise (-1)" : `Cluster ${cid}`}
                        data={pts}
                        fill={cid === -1 ? "#9ca3af" : CLUSTER_COLORS[idx % CLUSTER_COLORS.length]}
                        isAnimationActive={false}
                      />
                    ))}
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  );
};
