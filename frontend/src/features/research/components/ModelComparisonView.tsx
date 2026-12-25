import React, { useEffect, useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { AlertTriangle, RefreshCw } from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { researchApi } from "../../../shared/api/researchClient";
import { ModelComparisonResponse } from "../../../shared/types/research";
import { formatCount, formatRatio } from "../utils/exportUtils";
import { ExportBar } from "./ExportBar";

interface ModelComparisonViewProps {
  collectionId: string;
  datasetId: string;
  protocolId: "group_cv" | "conventional_cv";
  onProtocolChange: (protocol: "group_cv" | "conventional_cv") => void;
  data: ModelComparisonResponse;
  isFetching?: boolean;
}

export const ModelComparisonView: React.FC<ModelComparisonViewProps> = ({
  collectionId,
  datasetId,
  protocolId,
  onProtocolChange,
  data,
  isFetching = false,
}) => {
  const [selectedModelId, setSelectedModelId] = useState<string>("M5_RandomForest");
  const [selectedFold, setSelectedFold] = useState<number>(0);
  const [oofOffset, setOofOffset] = useState<number>(0);
  const [showOofSample, setShowOofSample] = useState<boolean>(false);

  const sortedSummaries = useMemo(
    () => [...data.summaries].sort((a, b) => a.rank_by_mean_ap - b.rank_by_mean_ap),
    [data.summaries]
  );

  const activeModel = useMemo(() => {
    return (
      sortedSummaries.find((m) => m.model_id === selectedModelId) ??
      sortedSummaries[0] ??
      null
    );
  }, [sortedSummaries, selectedModelId]);

  const effectiveModelId = activeModel?.model_id ?? selectedModelId;

  useEffect(() => {
    setOofOffset(0);
  }, [collectionId, datasetId, protocolId, effectiveModelId]);

  const foldsQuery = useQuery({
    queryKey: ["research", "model-folds", collectionId, datasetId, protocolId, effectiveModelId],
    queryFn: ({ signal }) =>
      researchApi.getModelFolds(collectionId, datasetId, protocolId, effectiveModelId, 20, 0, signal),
    enabled: Boolean(collectionId && datasetId && effectiveModelId),
    retry: false,
  });

  const prCurveQuery = useQuery({
    queryKey: ["research", "model-curves", collectionId, datasetId, protocolId, effectiveModelId, "pr"],
    queryFn: ({ signal }) =>
      researchApi.getModelCurves(collectionId, datasetId, protocolId, effectiveModelId, "pr", signal),
    enabled: Boolean(collectionId && datasetId && effectiveModelId && protocolId === "group_cv"),
    retry: false,
  });

  const rocCurveQuery = useQuery({
    queryKey: ["research", "model-curves", collectionId, datasetId, protocolId, effectiveModelId, "roc"],
    queryFn: ({ signal }) =>
      researchApi.getModelCurves(collectionId, datasetId, protocolId, effectiveModelId, "roc", signal),
    enabled: Boolean(collectionId && datasetId && effectiveModelId && protocolId === "group_cv"),
    retry: false,
  });

  const oofQuery = useQuery({
    queryKey: [
      "research",
      "model-oof",
      collectionId,
      datasetId,
      protocolId,
      effectiveModelId,
      selectedFold,
      oofOffset,
    ],
    queryFn: ({ signal }) =>
      researchApi.getOofPredictions(
        collectionId,
        datasetId,
        protocolId,
        effectiveModelId,
        selectedFold,
        25,
        oofOffset,
        signal
      ),
    enabled: Boolean(showOofSample && collectionId && datasetId && effectiveModelId),
    retry: false,
  });

  const baselinePrevalence = sortedSummaries[0]?.positive_prevalence ?? null;

  return (
    <div className="space-y-5">
      {/* Protocol Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-gray-800 bg-gray-900/70 px-5 py-3">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="font-semibold text-gray-300">Validation Protocol:</span>
          <button
            type="button"
            onClick={() => {
              onProtocolChange("group_cv");
              setOofOffset(0);
            }}
            className={`px-3 py-1.5 rounded-lg font-semibold transition focus:outline-none focus:ring-2 focus:ring-pink-400 ${
              protocolId === "group_cv"
                ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                : "bg-gray-800 text-gray-300 hover:bg-gray-700 border border-gray-700"
            }`}
          >
            Group-Aware 10-Fold CV (Primary)
          </button>
          <button
            type="button"
            onClick={() => {
              onProtocolChange("conventional_cv");
              setOofOffset(0);
            }}
            className={`px-3 py-1.5 rounded-lg font-semibold transition focus:outline-none focus:ring-2 focus:ring-amber-400 ${
              protocolId === "conventional_cv"
                ? "bg-amber-500/20 text-amber-300 border border-amber-500/40"
                : "bg-gray-800 text-gray-300 hover:bg-gray-700 border border-gray-700"
            }`}
          >
            Conventional Stratified CV (RQ5 Leakage Comparator)
          </button>
        </div>
        <div className="text-xs text-gray-400 font-mono">
          Prevalence baseline (Dummy AP): {formatRatio(baselinePrevalence, 4)}
        </div>
      </div>

      {protocolId === "conventional_cv" && (
        <div
          role="note"
          className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-3.5 text-xs text-amber-200 flex items-start gap-2.5"
        >
          <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
          <div>
            <strong>Leakage Comparator Active (RQ5):</strong> Conventional stratified CV allows identical predictor vectors to appear in both training and validation folds. Classification PR/ROC curves are stored only for <code className="text-amber-100">group_cv</code> and are hidden here.
          </div>
        </div>
      )}

      {/* 7-Model Comparison Table */}
      <section className="rounded-2xl border border-gray-800 bg-gray-900/70 p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-bold text-white">
              Supervised Model Comparison ({protocolId})
            </h2>
            <p className="text-xs text-gray-400">
              Fold-averaged metrics (10 folds) shown separately from pooled out-of-fold metrics and confusion sums
            </p>
          </div>
          <ExportBar
            filenameBase={`${collectionId}_${datasetId}_${protocolId}_models`}
            rows={sortedSummaries as unknown as Record<string, unknown>[]}
            metadata={{
              collection_id: collectionId,
              dataset_id: datasetId,
              stage: "phase05",
              protocol_id: protocolId,
              units: "ratio_0_to_1, counts",
              aggregation: "fold_mean_sd_and_pooled",
              evidence_scope: data.evidence_scope,
              holdout_excluded: true,
              page_only: false,
              filters: { protocol_id: protocolId },
            }}
            disabled={isFetching}
          />
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="border-b border-gray-800 text-gray-400">
                <th className="py-2 pr-2">Rank</th>
                <th className="py-2 px-2">Model (Score Type)</th>
                <th className="py-2 px-2 text-right">Fold Mean AP ± SD</th>
                <th className="py-2 px-2 text-right">Pooled AP</th>
                <th className="py-2 px-2 text-right">Fold Recall / Prec.</th>
                <th className="py-2 px-2 text-right">Pooled Recall / Prec.</th>
                <th className="py-2 px-2 text-right">Fold F1 / MCC</th>
                <th className="py-2 px-2 text-right">Fold ROC AUC</th>
                <th className="py-2 pl-2 text-right">TP / FP / TN / FN</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-800/70 font-mono">
              {sortedSummaries.map((m) => {
                const selected = m.model_id === effectiveModelId;
                return (
                  <tr
                    key={m.model_id}
                    onClick={() => {
                      setSelectedModelId(m.model_id);
                      setOofOffset(0);
                    }}
                    className={`cursor-pointer transition ${
                      selected ? "bg-pink-500/10" : "hover:bg-gray-800/40"
                    }`}
                  >
                    <td className="py-2.5 pr-2 text-gray-300">#{m.rank_by_mean_ap}</td>
                    <td className="py-2.5 px-2 font-sans">
                      <button
                        type="button"
                        onClick={() => {
                          setSelectedModelId(m.model_id);
                          setOofOffset(0);
                        }}
                        className="text-left font-semibold text-white hover:text-pink-300 focus:outline-none focus:underline"
                      >
                        {m.display_name}
                      </button>
                      <div className="text-[11px] font-mono text-gray-400">{m.score_type}</div>
                    </td>
                    <td className="py-2.5 px-2 text-right text-emerald-300 font-semibold">
                      {formatRatio(m.average_precision_mean, 4)} ± {formatRatio(m.average_precision_std, 4)}
                    </td>
                    <td className="py-2.5 px-2 text-right text-gray-200">
                      {formatRatio(m.pooled_average_precision, 4)}
                    </td>
                    <td className="py-2.5 px-2 text-right text-gray-300">
                      {formatRatio(m.recall_mean, 4)} / {formatRatio(m.precision_mean, 4)}
                    </td>
                    <td className="py-2.5 px-2 text-right text-gray-200">
                      {formatRatio(m.pooled_recall, 4)} / {formatRatio(m.pooled_precision, 4)}
                    </td>
                    <td className="py-2.5 px-2 text-right text-gray-300">
                      {formatRatio(m.f1_mean, 4)} / {formatRatio(m.mcc_mean, 4)}
                    </td>
                    <td className="py-2.5 px-2 text-right text-gray-300">
                      {formatRatio(m.roc_auc_mean, 4)}
                    </td>
                    <td className="py-2.5 pl-2 text-right text-gray-300">
                      {formatCount(m.total_tp)} / {formatCount(m.total_fp)} / {formatCount(m.total_tn)} /{" "}
                      {formatCount(m.total_fn)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Selected Model: Confusion Matrix + PR/ROC Curves */}
      {activeModel && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          {/* Accessible Confusion Matrix */}
          <section className="lg:col-span-4 rounded-2xl border border-gray-800 bg-gray-900/70 p-5 space-y-4">
            <div>
              <h3 className="text-sm font-bold text-white">
                Pooled Confusion Matrix — {activeModel.display_name}
              </h3>
              <p className="text-xs text-gray-400">
                Score type: <code className="text-pink-300">{activeModel.score_type}</code> ·{" "}
                {activeModel.score_type === "decision_function"
                  ? "Margin score (not calibrated probability)"
                  : "Predicted class-1 probability"}
              </p>
            </div>
            <table
              className="w-full text-center text-xs border-collapse"
              aria-label={`Confusion matrix for ${activeModel.display_name}`}
            >
              <thead>
                <tr className="text-gray-400">
                  <th className="p-2 text-left">Observed \ Predicted</th>
                  <th className="p-2">Pred +</th>
                  <th className="p-2">Pred −</th>
                </tr>
              </thead>
              <tbody className="font-mono">
                <tr>
                  <th className="p-2 text-left font-sans text-gray-300">Defective (+)</th>
                  <td className="p-3 rounded-lg bg-emerald-500/15 border border-emerald-500/30 text-emerald-200 font-bold">
                    TP: {formatCount(activeModel.total_tp)}
                  </td>
                  <td className="p-3 rounded-lg bg-rose-500/15 border border-rose-500/30 text-rose-200 font-bold">
                    FN: {formatCount(activeModel.total_fn)}
                  </td>
                </tr>
                <tr>
                  <th className="p-2 text-left font-sans text-gray-300">Clean (−)</th>
                  <td className="p-3 rounded-lg bg-amber-500/15 border border-amber-500/30 text-amber-200 font-bold">
                    FP: {formatCount(activeModel.total_fp)}
                  </td>
                  <td className="p-3 rounded-lg bg-gray-800/70 border border-gray-700 text-gray-200 font-bold">
                    TN: {formatCount(activeModel.total_tn)}
                  </td>
                </tr>
              </tbody>
            </table>
            <div className="text-xs text-gray-300 space-y-1 font-mono bg-gray-950/60 p-3 rounded-xl border border-gray-800">
              <div>Pooled Recall: {formatRatio(activeModel.pooled_recall, 6)}</div>
              <div>Fold Mean Recall: {formatRatio(activeModel.recall_mean, 6)}</div>
              <div>Balanced Acc (Fold Mean): {formatRatio(activeModel.balanced_accuracy_mean, 4)}</div>
            </div>
          </section>

          {/* PR & ROC Curves */}
          <section className="lg:col-span-8 rounded-2xl border border-gray-800 bg-gray-900/70 p-5 space-y-4">
            <h3 className="text-sm font-bold text-white">
              Pooled Precision-Recall &amp; ROC Curves ({activeModel.display_name})
            </h3>
            {protocolId !== "group_cv" ? (
              <div className="rounded-xl border border-gray-800 bg-gray-950/60 p-6 text-xs text-gray-300">
                Classification curves are persisted only for the primary <code className="text-emerald-300">group_cv</code> protocol and are intentionally hidden for <code className="text-amber-300">conventional_cv</code>.
              </div>
            ) : (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="h-56">
                  <div className="text-xs text-gray-400 mb-1">Precision–Recall Curve</div>
                  {prCurveQuery.isLoading ? (
                    <div className="text-xs text-gray-400 py-10 text-center">Loading PR curve…</div>
                  ) : prCurveQuery.isError ? (
                    <div className="text-xs text-rose-300 py-6 text-center space-y-2" role="alert">
                      <div>Failed to load PR curve.</div>
                      <button
                        type="button"
                        onClick={() => void prCurveQuery.refetch()}
                        className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-rose-500/20 border border-rose-400/40 text-white"
                      >
                        <RefreshCw className="w-3 h-3" /> Retry
                      </button>
                    </div>
                  ) : (
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart
                        data={prCurveQuery.data?.points ?? []}
                        margin={{ top: 6, right: 10, left: 0, bottom: 6 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                        <XAxis
                          dataKey="x_val"
                          type="number"
                          domain={[0, 1]}
                          tick={{ fill: "#9ca3af", fontSize: 10 }}
                        />
                        <YAxis
                          domain={[0, 1]}
                          tick={{ fill: "#9ca3af", fontSize: 10 }}
                        />
                        <Tooltip
                          contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: "11px" }}
                          formatter={(v: unknown) => (typeof v === "number" ? v.toFixed(4) : "—")}
                        />
                        {baselinePrevalence !== null && (
                          <ReferenceLine y={baselinePrevalence} stroke="#fbbf24" strokeDasharray="4 4" />
                        )}
                        <Line type="linear" dataKey="y_val" stroke="#f43f5e" dot={false} isAnimationActive={false} />
                      </LineChart>
                    </ResponsiveContainer>
                  )}
                </div>
                <div className="h-56">
                  <div className="text-xs text-gray-400 mb-1">ROC Curve</div>
                  {rocCurveQuery.isLoading ? (
                    <div className="text-xs text-gray-400 py-10 text-center">Loading ROC curve…</div>
                  ) : rocCurveQuery.isError ? (
                    <div className="text-xs text-rose-300 py-6 text-center space-y-2" role="alert">
                      <div>Failed to load ROC curve.</div>
                      <button
                        type="button"
                        onClick={() => void rocCurveQuery.refetch()}
                        className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-rose-500/20 border border-rose-400/40 text-white"
                      >
                        <RefreshCw className="w-3 h-3" /> Retry
                      </button>
                    </div>
                  ) : (
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart
                        data={rocCurveQuery.data?.points ?? []}
                        margin={{ top: 6, right: 10, left: 0, bottom: 6 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                        <XAxis
                          dataKey="x_val"
                          type="number"
                          domain={[0, 1]}
                          tick={{ fill: "#9ca3af", fontSize: 10 }}
                        />
                        <YAxis
                          domain={[0, 1]}
                          tick={{ fill: "#9ca3af", fontSize: 10 }}
                        />
                        <Tooltip
                          contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: "11px" }}
                          formatter={(v: unknown) => (typeof v === "number" ? v.toFixed(4) : "—")}
                        />
                        <Line type="linear" dataKey="y_val" stroke="#38bdf8" dot={false} isAnimationActive={false} />
                      </LineChart>
                    </ResponsiveContainer>
                  )}
                </div>
              </div>
            )}
          </section>
        </div>
      )}

      {/* RQ5 Leakage Comparison Summary */}
      <section className="rounded-2xl border border-gray-800 bg-gray-900/70 p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-bold text-white">
              RQ5 Leakage Comparison (Conventional − Group-Aware, Percentage Points)
            </h3>
            <p className="text-xs text-gray-400">
              Positive delta indicates higher apparent metric under conventional CV where identical predictor vectors cross fold boundaries
            </p>
          </div>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs border-collapse font-mono">
            <thead>
              <tr className="border-b border-gray-800 text-gray-400 font-sans">
                <th className="py-2 pr-2">Model</th>
                <th className="py-2 px-2 text-right">Group AP</th>
                <th className="py-2 px-2 text-right">Conv. AP</th>
                <th className="py-2 px-2 text-right">Δ AP (pp)</th>
                <th className="py-2 px-2 text-right">Δ F1 (pp)</th>
                <th className="py-2 pl-2 text-right">Δ MCC (pp)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-800/60">
              {data.protocol_comparison_rq5.map((r) => (
                <tr key={r.model_id} className="hover:bg-gray-800/30">
                  <td className="py-1.5 pr-2 font-sans text-gray-200">{r.display_name}</td>
                  <td className="py-1.5 px-2 text-right">{formatRatio(r.group_average_precision_mean, 4)}</td>
                  <td className="py-1.5 px-2 text-right">{formatRatio(r.conv_average_precision_mean, 4)}</td>
                  <td className="py-1.5 px-2 text-right text-amber-300">
                    {r.delta_average_precision_pp >= 0 ? "+" : ""}
                    {r.delta_average_precision_pp.toFixed(2)} pp
                  </td>
                  <td className="py-1.5 px-2 text-right text-gray-300">
                    {r.delta_f1_pp >= 0 ? "+" : ""}
                    {r.delta_f1_pp.toFixed(2)} pp
                  </td>
                  <td className="py-1.5 pl-2 text-right text-gray-300">
                    {r.delta_mcc_pp >= 0 ? "+" : ""}
                    {r.delta_mcc_pp.toFixed(2)} pp
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Fold Drill-down & Paginated OOF Inspector */}
      <section className="rounded-2xl border border-gray-800 bg-gray-900/70 p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-bold text-white">
            Per-Fold Metrics — {activeModel?.display_name} ({protocolId})
          </h3>
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setShowOofSample((v) => !v)}
              className="px-3 py-1 rounded-lg bg-gray-800 hover:bg-gray-700 text-xs font-semibold text-gray-200 border border-gray-700"
            >
              {showOofSample ? "Hide OOF Predictions" : "Inspect Fold OOF Predictions"}
            </button>
          </div>
        </div>

        {foldsQuery.isLoading ? (
          <div className="text-xs text-gray-400">Loading fold metrics…</div>
        ) : foldsQuery.isError ? (
          <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200 flex items-center justify-between" role="alert">
            <span>Failed to load per-fold metrics.</span>
            <button
              type="button"
              onClick={() => void foldsQuery.refetch()}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-rose-500/20 border border-rose-400/40 text-white"
            >
              <RefreshCw className="w-3 h-3" /> Retry
            </button>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse font-mono">
              <thead>
                <tr className="border-b border-gray-800 text-gray-400 font-sans">
                  <th className="py-1.5 px-2">Fold</th>
                  <th className="py-1.5 px-2 text-right">Val Obs (Pos)</th>
                  <th className="py-1.5 px-2 text-right">Shared Groups</th>
                  <th className="py-1.5 px-2 text-right">AP</th>
                  <th className="py-1.5 px-2 text-right">Recall</th>
                  <th className="py-1.5 px-2 text-right">Precision</th>
                  <th className="py-1.5 px-2 text-right">TP / FP / TN / FN</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-800/60">
                {(foldsQuery.data?.folds ?? []).map((f) => (
                  <tr
                    key={f.fold}
                    onClick={() => {
                      setSelectedFold(f.fold);
                      setOofOffset(0);
                    }}
                    className={`cursor-pointer ${
                      selectedFold === f.fold ? "bg-pink-500/10" : "hover:bg-gray-800/30"
                    }`}
                  >
                    <td className="py-1.5 px-2">
                      <button
                        type="button"
                        onClick={() => {
                          setSelectedFold(f.fold);
                          setOofOffset(0);
                        }}
                        aria-pressed={selectedFold === f.fold}
                        className="px-2 py-0.5 rounded bg-gray-800/80 hover:bg-gray-700 text-white focus:outline-none focus:ring-2 focus:ring-pink-400"
                      >
                        Fold {f.fold}
                      </button>
                    </td>
                    <td className="py-1.5 px-2 text-right">
                      {f.val_obs} ({f.val_positives})
                    </td>
                    <td className="py-1.5 px-2 text-right">{f.shared_groups}</td>
                    <td className="py-1.5 px-2 text-right text-emerald-300">
                      {formatRatio(f.average_precision, 4)}
                    </td>
                    <td className="py-1.5 px-2 text-right">{formatRatio(f.recall, 4)}</td>
                    <td className="py-1.5 px-2 text-right">{formatRatio(f.precision, 4)}</td>
                    <td className="py-1.5 px-2 text-right">
                      {f.tp} / {f.fp} / {f.tn} / {f.fn}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {showOofSample && (
          <div className="border-t border-gray-800 pt-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="text-gray-300">
                Fold {selectedFold} OOF Predictions (Paginated 25/page · Total:{" "}
                {oofQuery.data ? formatCount(oofQuery.data.total) : "…"})
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={oofOffset === 0}
                  onClick={() => setOofOffset((o) => Math.max(0, o - 25))}
                  className="px-2.5 py-1 rounded bg-gray-800 disabled:opacity-40 text-gray-200 border border-gray-700"
                >
                  Previous
                </button>
                <button
                  type="button"
                  disabled={!oofQuery.data || oofOffset + 25 >= oofQuery.data.total}
                  onClick={() => setOofOffset((o) => o + 25)}
                  className="px-2.5 py-1 rounded bg-gray-800 disabled:opacity-40 text-gray-200 border border-gray-700"
                >
                  Next
                </button>
                <ExportBar
                  filenameBase={`${collectionId}_${datasetId}_${protocolId}_${effectiveModelId}_fold${selectedFold}_oof`}
                  rows={(oofQuery.data?.predictions ?? []) as unknown as Record<string, unknown>[]}
                  metadata={{
                    collection_id: collectionId,
                    dataset_id: datasetId,
                    stage: "phase05",
                    protocol_id: protocolId,
                    units: "score, binary_label",
                    aggregation: "per_row_oof",
                    evidence_scope: data.evidence_scope,
                    holdout_excluded: true,
                    page_only: true,
                    filters: { model_id: effectiveModelId, fold: selectedFold, offset: oofOffset, limit: 25 },
                  }}
                  disabled={oofQuery.isFetching || oofQuery.isError}
                />
              </div>
            </div>
            {oofQuery.isLoading ? (
              <div className="text-xs text-gray-400">Loading OOF rows…</div>
            ) : oofQuery.isError ? (
              <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-3 text-xs text-rose-200 flex items-center justify-between" role="alert">
                <span>Failed to load OOF predictions for fold {selectedFold}.</span>
                <button
                  type="button"
                  onClick={() => void oofQuery.refetch()}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-rose-500/20 border border-rose-400/40 text-white"
                >
                  <RefreshCw className="w-3 h-3" /> Retry
                </button>
              </div>
            ) : (
              <div className="overflow-x-auto max-h-64">
                <table className="w-full text-left text-xs border-collapse font-mono">
                  <thead className="text-gray-400 border-b border-gray-800">
                    <tr>
                      <th className="py-1 px-2">Row ID</th>
                      <th className="py-1 px-2">Group ID</th>
                      <th className="py-1 px-2 text-right">True</th>
                      <th className="py-1 px-2 text-right">Pred</th>
                      <th className="py-1 px-2 text-right">Score</th>
                      <th className="py-1 px-2 text-right">Train Overlap</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-gray-800/60">
                    {(oofQuery.data?.predictions ?? []).map((p) => (
                      <tr key={p.row_id}>
                        <td className="py-1 px-2">{p.row_id}</td>
                        <td className="py-1 px-2 text-gray-400">{p.group_id}</td>
                        <td className="py-1 px-2 text-right">{p.true_target}</td>
                        <td className="py-1 px-2 text-right">{p.pred_target}</td>
                        <td className="py-1 px-2 text-right text-emerald-300">
                          {p.positive_score.toFixed(6)}
                        </td>
                        <td className="py-1 px-2 text-right">{p.train_group_overlap}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  );
};
