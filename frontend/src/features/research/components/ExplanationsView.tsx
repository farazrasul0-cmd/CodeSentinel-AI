import React, { useMemo } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ExplanationsResponse } from "../../../shared/types/research";
import { formatCount, formatRatio } from "../utils/exportUtils";
import { ExportBar } from "./ExportBar";

interface ExplanationsViewProps {
  collectionId: string;
  datasetId: string;
  data: ExplanationsResponse;
  isFetching?: boolean;
}

const EXAMPLE_ROLES: { role: string; title: string; badgeClass: string }[] = [
  {
    role: "true_positive",
    title: "True Positive (TP)",
    badgeClass: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  },
  {
    role: "false_positive",
    title: "False Positive (FP)",
    badgeClass: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  },
  {
    role: "false_negative",
    title: "False Negative (FN)",
    badgeClass: "bg-rose-500/15 text-rose-300 border-rose-500/30",
  },
];

export const ExplanationsView: React.FC<ExplanationsViewProps> = ({
  collectionId,
  datasetId,
  data,
  isFetching = false,
}) => {
  const topFeatures = useMemo(
    () => [...data.global_importance].sort((a, b) => a.rank - b.rank).slice(0, 12),
    [data.global_importance]
  );

  return (
    <div className="space-y-5">
      {/* Non-causality & collinearity note */}
      <div className="rounded-xl border border-gray-800 bg-gray-900/70 p-4 text-xs text-gray-300 space-y-1">
        <p>
          <strong className="text-white">TreeSHAP Interpretability Note:</strong>{" "}
          {data.non_causal_note || "TreeSHAP attributions reflect Random Forest model credit under correlated software metrics and are not causal."}
        </p>
        <p className="text-gray-400">
          Correlated Halstead and McCabe complexity metrics share credit across folds; importance reflects model sensitivity on validation folds, not root-cause defect mechanisms.
        </p>
      </div>

      {/* Global Mean |SHAP| Chart & Table */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <section className="xl:col-span-7 rounded-2xl border border-gray-800 bg-gray-900/70 p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-bold text-white">
                Global Mean |TreeSHAP| Feature Importance (Top 12)
              </h2>
              <p className="text-xs text-gray-400">
                Computed on validation rows across 10 group-aware folds for fixed Random Forest
              </p>
            </div>
            <ExportBar
              filenameBase={`${collectionId}_${datasetId}_shap_global`}
              rows={data.global_importance as unknown as Record<string, unknown>[]}
              metadata={{
                collection_id: collectionId,
                dataset_id: datasetId,
                stage: "phase07",
                protocol_id: "group_cv",
                units: "log_odds_or_prob_shap",
                aggregation: "mean_abs_and_std_across_folds",
                evidence_scope: data.evidence_scope,
                holdout_excluded: true,
                page_only: false,
                filters: {},
              }}
              disabled={isFetching}
            />
          </div>

          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={topFeatures}
                layout="vertical"
                margin={{ top: 4, right: 20, left: 40, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                <XAxis type="number" tick={{ fill: "#9ca3af", fontSize: 11 }} />
                <YAxis
                  type="category"
                  dataKey="feature_name"
                  width={90}
                  tick={{ fill: "#e5e7eb", fontSize: 11 }}
                />
                <Tooltip
                  contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: "11px" }}
                  formatter={(v: unknown) => (typeof v === "number" ? v.toFixed(5) : "—")}
                />
                <Bar dataKey="mean_abs_shap" fill="#f43f5e" radius={[0, 4, 4, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="xl:col-span-5 rounded-2xl border border-gray-800 bg-gray-900/70 p-5 space-y-3">
          <h3 className="text-sm font-bold text-white">Fold Stability (Mean ± SD)</h3>
          <div className="overflow-x-auto max-h-72">
            <table className="w-full text-left text-xs border-collapse font-mono">
              <thead className="sticky top-0 bg-gray-900 text-gray-400 border-b border-gray-800 font-sans">
                <tr>
                  <th className="py-1.5 pr-2">Rank</th>
                  <th className="py-1.5 px-2">Feature</th>
                  <th className="py-1.5 px-2 text-right">Folds</th>
                  <th className="py-1.5 pl-2 text-right">Mean |SHAP| ± SD</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-800/60">
                {data.global_importance.map((f) => (
                  <tr key={f.feature_name}>
                    <td className="py-1.5 pr-2 text-gray-400">#{f.rank}</td>
                    <td className="py-1.5 px-2 text-gray-100">{f.feature_name}</td>
                    <td className="py-1.5 px-2 text-right">{f.folds_present}</td>
                    <td className="py-1.5 pl-2 text-right text-emerald-300">
                      {formatRatio(f.mean_abs_shap, 5)} ± {formatRatio(f.std_abs_shap, 5)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      {/* Saved Local Examples (TP, FP, FN) */}
      <section className="rounded-2xl border border-gray-800 bg-gray-900/70 p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-bold text-white">
              Saved Local Validation Examples (TP, FP, FN)
            </h3>
            <p className="text-xs text-gray-400">
              Top signed feature contributions relative to base value; unavailable categories are marked explicitly
            </p>
          </div>
          <ExportBar
            filenameBase={`${collectionId}_${datasetId}_shap_examples`}
            rows={data.local_examples as unknown as Record<string, unknown>[]}
            metadata={{
              collection_id: collectionId,
              dataset_id: datasetId,
              stage: "phase07",
              protocol_id: "group_cv",
              units: "probability_and_shap_contributions",
              aggregation: "individual_validation_rows",
              evidence_scope: data.evidence_scope,
              holdout_excluded: true,
              page_only: false,
              filters: {},
            }}
            disabled={isFetching}
          />
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          {EXAMPLE_ROLES.map(({ role, title, badgeClass }) => {
            const ex = data.local_examples.find((e) => e.example_role === role);
            if (!ex) {
              return (
                <div
                  key={role}
                  className="rounded-xl border border-gray-800 bg-gray-950/60 p-4 text-xs space-y-2"
                >
                  <span className={`inline-block px-2 py-0.5 rounded border font-semibold ${badgeClass}`}>
                    {title}
                  </span>
                  <p className="text-amber-300">Unavailable for {datasetId.toUpperCase()} in this collection.</p>
                </div>
              );
            }

            const topContribs = Object.entries(ex.shap_vector ?? {})
              .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
              .slice(0, 6);

            return (
              <div
                key={role}
                className="rounded-xl border border-gray-800 bg-gray-950/60 p-4 text-xs space-y-3"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className={`px-2 py-0.5 rounded border font-semibold ${badgeClass}`}>
                    {title}
                  </span>
                  <span className="font-mono text-gray-400">Fold {ex.fold}</span>
                </div>

                <div className="grid grid-cols-2 gap-1.5 font-mono text-[11px] bg-gray-900/70 p-2.5 rounded-lg border border-gray-800">
                  <div>Row: {ex.row_id}</div>
                  <div>LOC: {formatCount(ex.loc)}</div>
                  <div>Obs: {ex.true_target} · Pred: {ex.pred_target}</div>
                  <div>RF Score: {ex.rf_score.toFixed(4)}</div>
                  <div>Base: {ex.base_value.toFixed(4)}</div>
                  <div>SHAP Sum: {ex.shap_sum.toFixed(4)}</div>
                </div>

                <div className="space-y-1">
                  <div className="text-[11px] text-gray-400 font-semibold">
                    Top Signed Contributions
                  </div>
                  {topContribs.map(([feat, val]) => (
                    <div key={feat} className="flex items-center justify-between font-mono text-[11px]">
                      <span className="text-gray-200">{feat}</span>
                      <span className={val >= 0 ? "text-rose-300" : "text-sky-300"}>
                        {val >= 0 ? "+" : ""}
                        {val.toFixed(5)}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
};
