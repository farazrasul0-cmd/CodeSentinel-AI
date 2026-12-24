import React, { useMemo } from "react";
import { CheckCircle2 } from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { FinalTestSummaryResponse } from "../../../shared/types/research";
import { formatCount, formatDecimal, formatPercent, formatRatio } from "../utils/exportUtils";
import { ExportBar } from "./ExportBar";

interface FinalTestViewProps {
  datasetId: string;
  data: FinalTestSummaryResponse;
  isFetching?: boolean;
}

const POLICY_LABELS: Record<string, { label: string; color: string; dash?: string }> = {
  rf_score_per_loc: { label: "RF Score / LOC", color: "#f43f5e" },
  smallest_first: { label: "Smallest First", color: "#38bdf8" },
  rf_raw_score: { label: "RF Raw Score", color: "#a78bfa" },
  random_baseline: { label: "Random (1,000 perms)", color: "#fbbf24", dash: "6 4" },
  largest_first: { label: "Largest First", color: "#9ca3af", dash: "3 3" },
};

const POLICY_ORDER = [
  "rf_score_per_loc",
  "smallest_first",
  "rf_raw_score",
  "random_baseline",
  "largest_first",
];

export const FinalTestView: React.FC<FinalTestViewProps> = ({
  datasetId,
  data,
  isFetching = false,
}) => {
  const selectedModels = data.models.filter((m) => m.is_selected_model);
  const selectedModel = selectedModels.length === 1 ? selectedModels[0] : null;
  const selectedModelStatus =
    selectedModels.length === 1
      ? selectedModels[0].display_name
      : selectedModels.length === 0
      ? "Unavailable (no selected model flagged)"
      : `Ambiguous (${selectedModels.length} models flagged)`;
  const refModel = selectedModel ?? data.models[0];
  const nTest = refModel?.n_samples ?? 0;
  const nPos = refModel?.positive_count ?? 0;

  const sortedEffort = useMemo(
    () =>
      [...data.effort_summaries].sort(
        (a, b) => POLICY_ORDER.indexOf(a.policy) - POLICY_ORDER.indexOf(b.policy)
      ),
    [data.effort_summaries]
  );

  const curveData = useMemo(() => {
    const byPct = new Map<number, Record<string, number | null>>();
    for (const pt of data.effort_curves) {
      const pct = Math.round(pt.loc_fraction * 100);
      if (!byPct.has(pct)) byPct.set(pct, { locPct: pct });
      byPct.get(pct)![pt.policy] = pt.recall;
    }
    return Array.from(byPct.values()).sort((a, b) => (a.locPct ?? 0) - (b.locPct ?? 0));
  }, [data.effort_curves]);

  return (
    <div className="space-y-5">
      {/* Final Test Provenance & Scope Banner */}
      <section className="rounded-2xl border border-emerald-500/30 bg-emerald-500/10 p-4 text-xs text-emerald-100 space-y-1.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 font-bold text-emerald-200">
            <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
            <span>
              Phase 11 Final Hold-Out Evaluation — {datasetId.toUpperCase()} ({formatCount(nTest)} test rows ·{" "}
              {formatCount(nPos)} defective · {formatPercent(nTest > 0 ? nPos / nTest : null, 2)} prevalence)
            </span>
          </div>
          <span className="font-mono text-[11px] text-emerald-300">
            run_id: {data.run_meta.run_id} · freeze_commit: {data.run_meta.freeze_git_commit.slice(0, 12)}
          </span>
        </div>
        <p className="text-emerald-200/90">
          Designated final-holdout evaluation (no 10-fold SD). Selected model from development:{" "}
          <strong>{selectedModelStatus}</strong>. Bootstrap 95% CIs are conditional on the fitted pipelines and this project&apos;s predictor groups.
        </p>
      </section>

      {/* RQ1: 7 Final Model Results */}
      <section className="rounded-2xl border border-gray-800 bg-gray-900/70 p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-base font-bold text-white">
            RQ1 — Final Test Model Results ({datasetId.toUpperCase()})
          </h2>
          <ExportBar
            filenameBase={`${data.run_meta.run_id}_${datasetId}_final_models`}
            rows={data.models as unknown as Record<string, unknown>[]}
            metadata={{
              collection_id: data.run_meta.run_id,
              dataset_id: datasetId,
              stage: "phase11_final",
              protocol_id: "frozen_v1",
              units: "ratio_0_to_1, counts",
              aggregation: "single_held_out_test",
              evidence_scope: "final_holdout",
              holdout_excluded: false,
              page_only: false,
              filters: { dataset_id: datasetId },
            }}
            disabled={isFetching}
          />
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs border-collapse font-mono">
            <thead>
              <tr className="border-b border-gray-800 text-gray-400 font-sans">
                <th className="py-2 pr-2">Model (Score Type)</th>
                <th className="py-2 px-2 text-right">AP</th>
                <th className="py-2 px-2 text-right">ROC AUC</th>
                <th className="py-2 px-2 text-right">F1</th>
                <th className="py-2 px-2 text-right">Precision / Recall</th>
                <th className="py-2 px-2 text-right">MCC</th>
                <th className="py-2 pl-2 text-right">TP / FP / TN / FN</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-800/60">
              {data.models.map((m) => (
                <tr key={m.model_id} className={m.is_selected_model ? "bg-emerald-500/10" : ""}>
                  <td className="py-2 pr-2 font-sans text-white font-semibold">
                    {m.display_name}{" "}
                    {m.is_selected_model && (
                      <span className="ml-1 px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 text-[10px] font-mono">
                        Selected (Dev)
                      </span>
                    )}
                    <div className="text-[11px] font-mono font-normal text-gray-400">{m.score_type}</div>
                  </td>
                  <td className="py-2 px-2 text-right text-emerald-300 font-semibold">{formatRatio(m.average_precision, 4)}</td>
                  <td className="py-2 px-2 text-right">{formatRatio(m.roc_auc, 4)}</td>
                  <td className="py-2 px-2 text-right">{formatRatio(m.f1, 4)}</td>
                  <td className="py-2 px-2 text-right">
                    {formatRatio(m.precision, 4)} / {formatRatio(m.recall, 4)}
                  </td>
                  <td className="py-2 px-2 text-right">{formatRatio(m.mcc, 4)}</td>
                  <td className="py-2 pl-2 text-right">
                    {m.tp} / {m.fp} / {m.tn} / {m.fn}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* RQ3: Final Test Effort + Curves */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <section className="xl:col-span-6 rounded-2xl border border-gray-800 bg-gray-900/70 p-5 space-y-3">
          <h3 className="text-sm font-bold text-white">
            RQ3 — Final Test Cumulative Recall vs. LOC Budget (0–100%)
          </h3>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={curveData} margin={{ top: 16, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                <XAxis dataKey="locPct" tick={{ fill: "#9ca3af", fontSize: 11 }} tickFormatter={(v) => `${v}%`} />
                <YAxis domain={[0, 1]} tick={{ fill: "#9ca3af", fontSize: 11 }} tickFormatter={(v) => `${Math.round(Number(v) * 100)}%`} />
                <Tooltip
                  contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: "11px" }}
                  formatter={(v: unknown, name: string) => [
                    typeof v === "number" ? formatPercent(v, 2) : "Unavailable",
                    POLICY_LABELS[name]?.label ?? name,
                  ]}
                  labelFormatter={(l) => `LOC Budget: ${l}%`}
                />
                <Legend wrapperStyle={{ fontSize: "11px" }} formatter={(v) => POLICY_LABELS[v]?.label ?? v} />
                <ReferenceLine x={20} stroke="#f43f5e" strokeDasharray="4 4" />
                {POLICY_ORDER.map((pol) => (
                  <Line
                    key={pol}
                    type="stepAfter"
                    dataKey={pol}
                    stroke={POLICY_LABELS[pol].color}
                    strokeWidth={pol === "rf_score_per_loc" ? 2.5 : 1.75}
                    strokeDasharray={POLICY_LABELS[pol].dash}
                    dot={false}
                    isAnimationActive={false}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="xl:col-span-6 rounded-2xl border border-gray-800 bg-gray-900/70 p-5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-bold text-white">
              Final Test 20% LOC Policy Summary
            </h3>
            <ExportBar
              filenameBase={`${data.run_meta.run_id}_${datasetId}_final_effort`}
              rows={sortedEffort as unknown as Record<string, unknown>[]}
              metadata={{
                collection_id: data.run_meta.run_id,
                dataset_id: datasetId,
                stage: "phase11_final",
                protocol_id: "frozen_v1",
                units: "defective_modules, loc, ratio_0_to_1",
                aggregation: "single_held_out_test",
                evidence_scope: "final_holdout",
                holdout_excluded: false,
                page_only: false,
                filters: { loc_fraction: 0.2 },
              }}
              disabled={isFetching}
            />
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse font-mono">
              <thead>
                <tr className="border-b border-gray-800 text-gray-400 font-sans">
                  <th className="py-2 pr-2">Policy</th>
                  <th className="py-2 px-2 text-right">Found / Elig.</th>
                  <th className="py-2 px-2 text-right">Modules</th>
                  <th className="py-2 pl-2 text-right">Recall @ 20%</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-800/60">
                {sortedEffort.map((r) => (
                  <tr key={r.policy}>
                    <td className="py-2 pr-2 font-sans text-gray-100 font-medium">
                      {POLICY_LABELS[r.policy]?.label ?? r.policy}
                    </td>
                    <td className="py-2 px-2 text-right">
                      {r.policy === "random_baseline"
                        ? `${formatDecimal(r.found_defective_modules, 3)} / ${formatCount(r.eligible_defective_modules)}`
                        : `${formatCount(r.found_defective_modules)} / ${formatCount(r.eligible_defective_modules)}`}
                    </td>
                    <td className="py-2 px-2 text-right text-gray-300">
                      {r.policy === "random_baseline"
                        ? `~${formatCount(r.modules_reviewed)} / ${formatCount(r.eligible_modules)}`
                        : `${formatCount(r.modules_reviewed)} / ${formatCount(r.eligible_modules)}`}
                    </td>
                    <td className="py-2 pl-2 text-right text-emerald-300 font-semibold">
                      {formatPercent(r.recall_at_20pct_loc, 2)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      {/* Uncertainty (Paired Group Bootstrap) + RQ2 Frozen Shortlist Rules */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <section className="xl:col-span-6 rounded-2xl border border-gray-800 bg-gray-900/70 p-5 space-y-3">
          <h3 className="text-sm font-bold text-white">
            Paired Group Bootstrap Uncertainty (1,000 draws, 95% CI)
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse font-mono">
              <thead>
                <tr className="border-b border-gray-800 text-gray-400 font-sans">
                  <th className="py-1.5 pr-2">Metric / Contrast</th>
                  <th className="py-1.5 px-2 text-right">Point</th>
                  <th className="py-1.5 px-2 text-right">95% CI</th>
                  <th className="py-1.5 pl-2 text-right">Valid</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-800/60">
                {data.bootstrap.map((b) => (
                  <tr key={b.metric_name}>
                    <td className="py-1.5 pr-2 text-gray-200">{b.metric_name}</td>
                    <td className="py-1.5 px-2 text-right text-emerald-300">{formatRatio(b.point_estimate, 4)}</td>
                    <td className="py-1.5 px-2 text-right">
                      [{formatRatio(b.ci_low_95, 4)}, {formatRatio(b.ci_high_95, 4)}]
                    </td>
                    <td className="py-1.5 pl-2 text-right">
                      {b.valid_draws}/{b.attempted_draws}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="xl:col-span-6 rounded-2xl border border-gray-800 bg-gray-900/70 p-5 space-y-3">
          <h3 className="text-sm font-bold text-white">
            RQ2 — Frozen Shortlist Rule Outcomes on Final Test
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse font-mono">
              <thead>
                <tr className="border-b border-gray-800 text-gray-400 font-sans">
                  <th className="py-1.5 pr-2">#</th>
                  <th className="py-1.5 px-2">Pattern</th>
                  <th className="py-1.5 px-2 text-right">Test Matches</th>
                  <th className="py-1.5 px-2 text-right">Test Conf.</th>
                  <th className="py-1.5 pl-2 text-right">Test Lift</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-800/60">
                {data.rules.map((r) => (
                  <tr key={r.shortlist_rank}>
                    <td className="py-1.5 pr-2">#{r.shortlist_rank}</td>
                    <td className="py-1.5 px-2 font-sans text-gray-100">{r.pattern_id}</td>
                    <td className="py-1.5 px-2 text-right">
                      {r.test_count_x_pos !== null && r.test_count_x !== null
                        ? `${r.test_count_x_pos} / ${r.test_count_x}`
                        : r.status}
                    </td>
                    <td className="py-1.5 px-2 text-right text-emerald-300">
                      {formatPercent(r.test_confidence, 2)}
                    </td>
                    <td className="py-1.5 pl-2 text-right text-pink-300">
                      {r.test_lift !== null ? formatDecimal(r.test_lift, 3) : "Unavailable"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  );
};
