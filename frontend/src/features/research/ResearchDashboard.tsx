import React, { useEffect, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { AlertCircle, Database, Lock, RefreshCw } from "lucide-react";
import { ResearchApiError, researchApi } from "../../shared/api/researchClient";
import { formatCount } from "./utils/exportUtils";
import { EffortView } from "./components/EffortView";
import { DataQualityView } from "./components/DataQualityView";
import { ModelComparisonView } from "./components/ModelComparisonView";
import { AssociationRulesView } from "./components/AssociationRulesView";
import { ExplanationsView } from "./components/ExplanationsView";
import { ClusteringView } from "./components/ClusteringView";
import { FinalTestView } from "./components/FinalTestView";

export type ResearchSection =
  | "effort"
  | "data-quality"
  | "models"
  | "rules"
  | "explanations"
  | "clustering"
  | "final-test";

const SECTION_TABS: { id: ResearchSection; label: string }[] = [
  { id: "effort", label: "Review Effort (20% LOC)" },
  { id: "data-quality", label: "Data Quality & Provenance" },
  { id: "models", label: "Model Comparison" },
  { id: "rules", label: "Association Rules" },
  { id: "explanations", label: "TreeSHAP Explanations" },
  { id: "clustering", label: "Exploratory Clustering" },
  { id: "final-test", label: "Final Test (Phase 11)" },
];

export const ResearchDashboard: React.FC = () => {
  const [selectedCollectionId, setSelectedCollectionId] = useState<string>("");
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>("kc1");
  const [protocolId, setProtocolId] = useState<"group_cv" | "conventional_cv">("group_cv");
  const [activeSection, setActiveSection] = useState<ResearchSection>("effort");

  const collectionsQuery = useQuery({
    queryKey: ["research", "collections"],
    queryFn: ({ signal }) => researchApi.listCollections(signal),
    retry: false,
  });

  const collections = collectionsQuery.data?.collections ?? [];

  useEffect(() => {
    if (collections.length === 0) return;
    const stillValid = collections.some((c) => c.collection_id === selectedCollectionId);
    if (!stillValid) {
      setSelectedCollectionId(collections[0].collection_id);
    }
  }, [collections, selectedCollectionId]);

  const effectiveCollectionId =
    collections.find((c) => c.collection_id === selectedCollectionId)?.collection_id ??
    collections[0]?.collection_id ??
    "";

  const provenanceQuery = useQuery({
    queryKey: ["research", "provenance", effectiveCollectionId],
    queryFn: ({ signal }) => researchApi.getProvenance(effectiveCollectionId, signal),
    enabled: Boolean(effectiveCollectionId),
    retry: false,
  });

  const datasets = provenanceQuery.data?.datasets ?? [];

  useEffect(() => {
    if (datasets.length === 0) return;
    if (!datasets.some((d) => d.dataset_id === selectedDatasetId)) {
      setSelectedDatasetId(datasets[0].dataset_id);
    }
  }, [datasets, selectedDatasetId]);

  const effectiveDatasetId =
    datasets.find((d) => d.dataset_id === selectedDatasetId)?.dataset_id ??
    datasets[0]?.dataset_id ??
    selectedDatasetId;

  const activeDatasetMeta = useMemo(
    () => datasets.find((d) => d.dataset_id === effectiveDatasetId) ?? null,
    [datasets, effectiveDatasetId]
  );

  const effortQuery = useQuery({
    queryKey: ["research", "effort", effectiveCollectionId, effectiveDatasetId],
    queryFn: ({ signal }) => researchApi.getEffort(effectiveCollectionId, effectiveDatasetId, signal),
    enabled: Boolean(effectiveCollectionId && effectiveDatasetId && activeSection === "effort"),
    retry: false,
  });

  const modelsQuery = useQuery({
    queryKey: ["research", "models-comparison", effectiveCollectionId, effectiveDatasetId, protocolId],
    queryFn: ({ signal }) =>
      researchApi.getModelComparison(effectiveCollectionId, effectiveDatasetId, protocolId, signal),
    enabled: Boolean(effectiveCollectionId && effectiveDatasetId && activeSection === "models"),
    retry: false,
  });

  const rulesQuery = useQuery({
    queryKey: ["research", "rules-complete", effectiveCollectionId, effectiveDatasetId],
    queryFn: ({ signal }) =>
      researchApi.getAllRulesForDataset(effectiveCollectionId, effectiveDatasetId, signal),
    enabled: Boolean(
      effectiveCollectionId &&
        effectiveDatasetId &&
        !provenanceQuery.isError &&
        activeSection === "rules"
    ),
    retry: false,
  });

  const explanationsQuery = useQuery({
    queryKey: ["research", "explanations", effectiveCollectionId, effectiveDatasetId],
    queryFn: ({ signal }) =>
      researchApi.getExplanations(effectiveCollectionId, effectiveDatasetId, signal),
    enabled: Boolean(effectiveCollectionId && effectiveDatasetId && activeSection === "explanations"),
    retry: false,
  });

  const clustersQuery = useQuery({
    queryKey: ["research", "clusters", effectiveCollectionId, effectiveDatasetId],
    queryFn: ({ signal }) =>
      researchApi.getClusters(effectiveCollectionId, effectiveDatasetId, {}, signal),
    enabled: Boolean(effectiveCollectionId && effectiveDatasetId && activeSection === "clustering"),
    retry: false,
  });

  const finalTestQuery = useQuery({
    queryKey: ["research", "final-summary", effectiveDatasetId],
    queryFn: ({ signal }) => researchApi.getFinalSummary(effectiveDatasetId, signal),
    enabled: Boolean(effectiveDatasetId && activeSection === "final-test"),
    retry: false,
  });

  const renderErrorState = (err: unknown, onRetry: () => void) => {
    const isResearchErr = err instanceof ResearchApiError;
    const message = err instanceof Error ? err.message : "Failed to load research data";
    const title = isResearchErr
      ? err.code === "WAREHOUSE_UNAVAILABLE"
        ? "Research Warehouse Unavailable or Incompatible"
        : err.code === "NOT_FOUND"
        ? "Collection or Dataset Not Found"
        : err.code === "VALIDATION_ERROR"
        ? "Research Data Contract Validation Failed"
        : "Research API Request Failed"
      : "Research API Request Failed";

    return (
      <div
        role="alert"
        className="rounded-2xl border border-rose-500/40 bg-rose-500/10 p-6 text-sm text-rose-100 space-y-3"
      >
        <div className="flex items-center gap-2 font-bold text-rose-200">
          <AlertCircle className="w-5 h-5 text-rose-400 shrink-0" />
          <span>{title}</span>
        </div>
        <p className="text-xs text-rose-200/90 font-mono">{message}</p>
        <button
          type="button"
          onClick={onRetry}
          className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-rose-500/20 hover:bg-rose-500/30 border border-rose-400/40 text-xs font-semibold text-white"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          Retry
        </button>
      </div>
    );
  };

  if (collectionsQuery.isLoading) {
    return (
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10" role="status">
        <div className="rounded-2xl border border-gray-800 bg-gray-900/60 p-8 text-sm text-gray-300">
          Connecting to read-only analytical warehouse (<code className="text-pink-300">research-warehouse-v1.1</code>)…
        </div>
      </div>
    );
  }

  if (collectionsQuery.isError) {
    return (
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10">
        {renderErrorState(collectionsQuery.error, () => void collectionsQuery.refetch())}
      </div>
    );
  }

  if (collections.length === 0) {
    return (
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10">
        <div className="rounded-2xl border border-gray-800 bg-gray-900/60 p-8 text-sm text-gray-300">
          No completed research collections found in the warehouse.
        </div>
      </div>
    );
  }

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-5 space-y-4">
      {/* Compact Sticky Header Bar — keeps project & evidence status visible while scrolling on desktop */}
      <section className="sm:sticky sm:top-16 z-30 rounded-2xl border border-gray-800 bg-gray-900/95 backdrop-blur-md p-4 space-y-3 shadow-lg">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="space-y-1 max-w-3xl">
            <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono">
              {activeSection === "final-test" ? (
                finalTestQuery.isSuccess && finalTestQuery.data ? (
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-emerald-500/20 text-emerald-300 border border-emerald-500/40">
                    <Database className="w-3 h-3" />
                    final_holdout (Phase 11 Evaluated)
                  </span>
                ) : finalTestQuery.isError ? (
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-rose-500/15 text-rose-300 border border-rose-500/30">
                    <Lock className="w-3 h-3" />
                    final_holdout (unavailable)
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-gray-800 text-gray-300 border border-gray-700">
                    <Database className="w-3 h-3" />
                    final_holdout (loading…)
                  </span>
                )
              ) : (
                <>
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                    <Database className="w-3 h-3" />
                    development_only
                  </span>
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-300 border border-amber-500/30">
                    <Lock className="w-3 h-3" />
                    final_holdout_excluded (development views)
                  </span>
                  {activeDatasetMeta && (
                    <span className="text-gray-300">
                      v{activeDatasetMeta.dataset_version} · {formatCount(activeDatasetMeta.dev_row_count)} dev rows ·{" "}
                      {formatCount(activeDatasetMeta.dev_positive_count)} defective
                    </span>
                  )}
                </>
              )}
            </div>
            <h1 className="text-base sm:text-lg font-bold text-white leading-snug">
              How many defective modules can a reviewer find by inspecting at most 20% of a project&apos;s lines of code?
            </h1>
          </div>

          {/* Always-visible compact Collection / Final Run & Project selectors */}
          <div className="flex flex-wrap items-center gap-2 text-xs">
            {activeSection === "final-test" ? (
              <div className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-gray-950 border border-gray-700 text-gray-200 font-mono">
                <span className="text-gray-400 font-sans">Final Run:</span>
                <span className="text-emerald-300">
                  {finalTestQuery.isSuccess && finalTestQuery.data
                    ? finalTestQuery.data.run_meta.run_id
                    : "final-test-warehouse-v1.0"}
                </span>
              </div>
            ) : (
              <>
                <label htmlFor="research-collection-select" className="text-gray-400 font-medium">
                  Collection:
                </label>
                <select
                  id="research-collection-select"
                  value={effectiveCollectionId}
                  onChange={(e) => setSelectedCollectionId(e.target.value)}
                  className="px-2.5 py-1.5 rounded-lg bg-gray-950 border border-gray-700 text-gray-100 font-mono focus:outline-none focus:ring-2 focus:ring-pink-400"
                >
                  {collections.map((c) => (
                    <option key={c.collection_id} value={c.collection_id}>
                      {c.collection_id} ({c.collection_version})
                    </option>
                  ))}
                </select>
              </>
            )}

            <span className="text-gray-400 font-medium ml-1">Project:</span>
            <div className="inline-flex rounded-lg border border-gray-700 bg-gray-950 p-0.5">
              {(datasets.length > 0 ? datasets.map((d) => d.dataset_id) : ["kc1", "jm1"]).map((dsId) => (
                <button
                  key={dsId}
                  type="button"
                  onClick={() => setSelectedDatasetId(dsId)}
                  aria-pressed={effectiveDatasetId === dsId}
                  className={`px-3 py-1 rounded-md font-mono font-semibold uppercase transition focus:outline-none focus:ring-2 focus:ring-pink-400 ${
                    effectiveDatasetId === dsId
                      ? "bg-pink-500 text-white shadow-sm"
                      : "text-gray-300 hover:text-white"
                  }`}
                >
                  {dsId}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Section Tabs */}
        <nav aria-label="Research sections" className="flex flex-wrap gap-1.5 pt-1 border-t border-gray-800/80">
          {SECTION_TABS.map((tab) => {
            const active = activeSection === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveSection(tab.id)}
                aria-current={active ? "page" : undefined}
                className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition focus:outline-none focus:ring-2 focus:ring-pink-400 ${
                  active
                    ? "bg-white/15 text-white border border-gray-600"
                    : "text-gray-300 hover:text-white hover:bg-white/5 border border-transparent"
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </nav>
      </section>

      {/* Guard against unverified project when provenance fails */}
      {provenanceQuery.isError ? (
        renderErrorState(provenanceQuery.error, () => void provenanceQuery.refetch())
      ) : (
        <>
          {/* Active Section Content */}
      {activeSection === "effort" && (
        effortQuery.isLoading ? (
          <div className="rounded-2xl border border-gray-800 bg-gray-900/60 p-8 text-xs text-gray-300" role="status">
            Loading review effort curves for {effectiveDatasetId.toUpperCase()}…
          </div>
        ) : effortQuery.isError ? (
          renderErrorState(effortQuery.error, () => void effortQuery.refetch())
        ) : effortQuery.data ? (
          <EffortView
            collectionId={effectiveCollectionId}
            datasetId={effectiveDatasetId}
            data={effortQuery.data}
            isFetching={effortQuery.isFetching}
          />
        ) : null
      )}

      {activeSection === "data-quality" && (
        provenanceQuery.isLoading ? (
          <div className="rounded-2xl border border-gray-800 bg-gray-900/60 p-8 text-xs text-gray-300" role="status">
            Loading dataset provenance…
          </div>
        ) : provenanceQuery.data ? (
          <DataQualityView
            collectionId={effectiveCollectionId}
            datasetId={effectiveDatasetId}
            provenance={provenanceQuery.data}
            isFetching={provenanceQuery.isFetching}
          />
        ) : null
      )}

      {activeSection === "models" && (
        modelsQuery.isLoading ? (
          <div className="rounded-2xl border border-gray-800 bg-gray-900/60 p-8 text-xs text-gray-300" role="status">
            Loading model comparison ({protocolId})…
          </div>
        ) : modelsQuery.isError ? (
          renderErrorState(modelsQuery.error, () => void modelsQuery.refetch())
        ) : modelsQuery.data ? (
          <ModelComparisonView
            collectionId={effectiveCollectionId}
            datasetId={effectiveDatasetId}
            protocolId={protocolId}
            onProtocolChange={setProtocolId}
            data={modelsQuery.data}
            isFetching={modelsQuery.isFetching}
          />
        ) : null
      )}

      {activeSection === "rules" && (
        rulesQuery.isLoading ? (
          <div className="rounded-2xl border border-gray-800 bg-gray-900/60 p-8 text-xs text-gray-300" role="status">
            Loading association rules…
          </div>
        ) : rulesQuery.isError ? (
          renderErrorState(rulesQuery.error, () => void rulesQuery.refetch())
        ) : rulesQuery.data ? (
          <AssociationRulesView
            collectionId={effectiveCollectionId}
            datasetId={effectiveDatasetId}
            data={rulesQuery.data}
            isFetching={rulesQuery.isFetching}
          />
        ) : null
      )}

      {activeSection === "explanations" && (
        explanationsQuery.isLoading ? (
          <div className="rounded-2xl border border-gray-800 bg-gray-900/60 p-8 text-xs text-gray-300" role="status">
            Loading TreeSHAP explanations…
          </div>
        ) : explanationsQuery.isError ? (
          renderErrorState(explanationsQuery.error, () => void explanationsQuery.refetch())
        ) : explanationsQuery.data ? (
          <ExplanationsView
            collectionId={effectiveCollectionId}
            datasetId={effectiveDatasetId}
            data={explanationsQuery.data}
            isFetching={explanationsQuery.isFetching}
          />
        ) : null
      )}

      {activeSection === "clustering" && (
        clustersQuery.isLoading ? (
          <div className="rounded-2xl border border-gray-800 bg-gray-900/60 p-8 text-xs text-gray-300" role="status">
            Loading exploratory clustering…
          </div>
        ) : clustersQuery.isError ? (
          renderErrorState(clustersQuery.error, () => void clustersQuery.refetch())
        ) : clustersQuery.data ? (
          <ClusteringView
            collectionId={effectiveCollectionId}
            datasetId={effectiveDatasetId}
            data={clustersQuery.data}
            isFetching={clustersQuery.isFetching}
          />
        ) : null
      )}

      {activeSection === "final-test" && (
        finalTestQuery.isLoading ? (
          <div className="rounded-2xl border border-gray-800 bg-gray-900/60 p-8 text-xs text-gray-300" role="status">
            Loading Phase 11 final test results…
          </div>
        ) : finalTestQuery.isError ? (
          renderErrorState(finalTestQuery.error, () => void finalTestQuery.refetch())
        ) : finalTestQuery.data ? (
          <FinalTestView
            datasetId={effectiveDatasetId}
            data={finalTestQuery.data}
            isFetching={finalTestQuery.isFetching}
          />
        ) : null
      )}
        </>
      )}
    </div>
  );
};
