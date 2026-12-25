import React, { useMemo, useState } from "react";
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
import { EffortResponse } from "../../../shared/types/research";
import {
  buildEffortConclusion,
  computeExactRandom20Pct,
  formatCount,
  formatDecimal,
  formatPercent,
  formatRatio,
} from "../utils/exportUtils";
import { ExportBar } from "./ExportBar";

interface EffortViewProps {
  collectionId: string;
  datasetId: string;
  data: EffortResponse;
  isFetching?: boolean;
}

const POLICY_ORDER = [
  "rf_score_per_loc",
  "smallest_first",
  "rf_raw_score",
  "random_baseline",
  "largest_first",
];

export const EffortView: React.FC<EffortViewProps> = ({
  collectionId,
  datasetId,
  data,
  isFetching = false,
}) => {
  const [budgetPct, setBudgetPct] = useState<number>(20);
  const [showFoldTable, setShowFoldTable] = useState<boolean>(false);

  const randomExpectation = useMemo(
    () => computeExactRandom20Pct(data.random_fold_details, 10),
    [data.random_fold_details]
  );

  const policyMeta: Record<string, { label: string; color: string; strokeDash?: string }> = useMemo(
    () => ({
      rf_score_per_loc: { label: "RF Score / LOC", color: "#f43f5e" },
      smallest_first: { label: "Smallest First", color: "#38bdf8" },
      rf_raw_score: { label: "RF Raw Score", color: "#a78bfa" },
      random_baseline: {
        label:
          randomExpectation.permutationsPerFold !== null
            ? `Random (${formatCount(randomExpectation.permutationsPerFold)} perms/fold)`
            : "Random Baseline",
        color: "#fbbf24",
        strokeDash: "6 4",
      },
      largest_first: { label: "Largest First", color: "#9ca3af", strokeDash: "3 3" },
    }),
    [randomExpectation.permutationsPerFold]
  );

  const chartData = useMemo(() => {
    const byFraction = new Map<number, Record<string, number | null>>();
    for (const pt of data.curves) {
      const pct = Math.round(pt.loc_fraction * 100);
      if (!byFraction.has(pct)) {
        byFraction.set(pct, { locPct: pct });
      }
      byFraction.get(pct)![pt.policy] = pt.mean_recall;
    }
    return Array.from(byFraction.values()).sort(
      (a, b) => (a.locPct ?? 0) - (b.locPct ?? 0)
    );
  }, [data.curves]);

  const selectedBudgetCurves = useMemo(() => {
    const targetFrac = budgetPct / 100;
    return POLICY_ORDER.map((policy) => {
      const match = data.curves.find(
        (c) => c.policy === policy && Math.abs(c.loc_fraction - targetFrac) < 1e-6
      );
      return { policy, row: match ?? null };
    });
  }, [data.curves, budgetPct]);

  const sortedSummaries = useMemo(() => {
    return [...data.summaries].sort(
      (a, b) => POLICY_ORDER.indexOf(a.policy) - POLICY_ORDER.indexOf(b.policy)
    );
  }, [data.summaries]);

  const exportRows = useMemo(() => {
    return sortedSummaries.map((row) => ({
      ...row,
      exact_random_expected_defective:
        row.policy === "random_baseline" ? randomExpectation.expectedFound : null,
      random_permutations_per_fold:
        row.policy === "random_baseline" ? randomExpectation.permutationsPerFold : null,
    }));
  }, [sortedSummaries, randomExpectation]);

  const conclusionText = useMemo(
    () => buildEffortConclusion(datasetId, sortedSummaries, randomExpectation.expectedFound),
    [datasetId, sortedSummaries, randomExpectation.expectedFound]
  );

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        {/* Step Curve Panel */}
        <section
          aria-labelledby="effort-curve-heading"
          className="xl:col-span-7 rounded-2xl border border-gray-800 bg-gray-900/70 p-5 space-y-4"
        >
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h2 id="effort-curve-heading" className="text-base font-bold text-white">
                Cumulative Defect Recall vs. LOC Budget (0–100%)
              </h2>
              <p className="text-xs text-gray-400 mt-0.5">
                Whole-module step curves across 10 group-aware folds · Stop-before-overflow rule
              </p>
            </div>
            <div className="flex items-center gap-2 text-xs">
              <label htmlFor="budget-slider" className="text-gray-300 font-medium">
                Marker: <span className="font-mono text-pink-300">{budgetPct}% LOC</span>
              </label>
              <input
                id="budget-slider"
                type="range"
                min={0}
                max={100}
                step={1}
                value={budgetPct}
                onChange={(e) => setBudgetPct(Number(e.target.value))}
                className="w-28 accent-pink-500 cursor-pointer"
              />
              {budgetPct !== 20 && (
                <button
                  type="button"
                  onClick={() => setBudgetPct(20)}
                  className="px-2 py-0.5 rounded bg-gray-800 hover:bg-gray-700 text-gray-200 border border-gray-700 font-mono"
                >
                  20%
                </button>
              )}
            </div>
          </div>

          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData} margin={{ top: 18, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                <XAxis
                  dataKey="locPct"
                  stroke="#9ca3af"
                  tick={{ fill: "#d1d5db", fontSize: 11 }}
                  tickFormatter={(v) => `${v}%`}
                />
                <YAxis
                  domain={[0, 1]}
                  stroke="#9ca3af"
                  tick={{ fill: "#d1d5db", fontSize: 11 }}
                  tickFormatter={(v) => `${Math.round(Number(v) * 100)}%`}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#334155",
                    borderRadius: "0.75rem",
                    fontSize: "12px",
                  }}
                  formatter={(value: unknown, name: string) => [
                    typeof value === "number" ? formatPercent(value, 2) : "Unavailable",
                    policyMeta[name]?.label ?? name,
                  ]}
                  labelFormatter={(label) => `LOC Budget: ${label}%`}
                />
                <Legend
                  wrapperStyle={{ fontSize: "11px" }}
                  formatter={(value) => policyMeta[value]?.label ?? value}
                />
                <ReferenceLine
                  x={20}
                  stroke="#f43f5e"
                  strokeDasharray="4 4"
                  label={{ value: "20% Fixed", fill: "#fda4af", fontSize: 10, position: "top" }}
                />
                {budgetPct !== 20 && (
                  <ReferenceLine x={budgetPct} stroke="#38bdf8" strokeDasharray="2 2" />
                )}
                {POLICY_ORDER.map((policy) => (
                  <Line
                    key={policy}
                    type="stepAfter"
                    dataKey={policy}
                    stroke={policyMeta[policy].color}
                    strokeWidth={policy === "rf_score_per_loc" ? 2.5 : 1.75}
                    strokeDasharray={policyMeta[policy].strokeDash}
                    dot={false}
                    isAnimationActive={false}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>

          {/* Interactive marker readout — shows ONLY curve values available at that budget */}
          <div className="rounded-xl border border-gray-800 bg-gray-950/60 p-3">
            <div className="flex items-center justify-between text-xs mb-2">
              <span className="font-semibold text-gray-200">
                Measured Curve Values at {budgetPct}% LOC Budget (Fold Mean ± Sample SD)
              </span>
              <span className="text-gray-400 font-mono">
                {budgetPct === 20 ? "Primary 20% budget" : "Interactive curve slice only"}
              </span>
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
              {selectedBudgetCurves.map(({ policy, row }) => (
                <div
                  key={policy}
                  className="rounded-lg border border-gray-800 bg-gray-900/70 px-2.5 py-2"
                >
                  <div className="text-[11px] text-gray-400 truncate">
                    {policyMeta[policy]?.label ?? policy}
                  </div>
                  <div className="text-sm font-mono font-semibold text-white mt-0.5">
                    {row && row.mean_recall !== null ? formatPercent(row.mean_recall, 2) : "Unavailable"}
                  </div>
                  <div className="text-[11px] font-mono text-gray-400">
                    SD: {row && row.std_recall !== null ? formatPercent(row.std_recall, 2) : "Unavailable"}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* Fixed 20% LOC Table */}
        <section
          aria-labelledby="fixed-20-heading"
          className="xl:col-span-5 rounded-2xl border border-gray-800 bg-gray-900/70 p-5 space-y-4 flex flex-col justify-between"
        >
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 id="fixed-20-heading" className="text-base font-bold text-white">
                  Fixed 20% LOC Budget Comparison
                </h2>
                <p className="text-xs text-gray-400">
                  Pooled totals vs. 10-fold arithmetic mean ± sample SD
                </p>
              </div>
              <ExportBar
                filenameBase={`${collectionId}_${datasetId}_effort_20pct`}
                rows={exportRows as unknown as Record<string, unknown>[]}
                metadata={{
                  collection_id: collectionId,
                  dataset_id: datasetId,
                  stage: "phase07",
                  protocol_id: "group_cv",
                  units: "defective_modules, loc, ratio_0_to_1",
                  aggregation: "pooled_sum_with_exact_random_expectation_and_fold_mean_sd",
                  evidence_scope: data.evidence_scope,
                  holdout_excluded: true,
                  page_only: false,
                  filters: { loc_fraction: 0.2 },
                }}
                disabled={isFetching}
              />
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs border-collapse">
                <thead>
                  <tr className="border-b border-gray-800 text-gray-400">
                    <th className="py-2 pr-2 font-semibold">Policy</th>
                    <th className="py-2 px-2 text-right font-semibold">Found / Def.</th>
                    <th className="py-2 px-2 text-right font-semibold">Modules</th>
                    <th className="py-2 px-2 text-right font-semibold">Pooled Recall</th>
                    <th className="py-2 pl-2 text-right font-semibold">Fold Mean ± SD</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-gray-800/70">
                  {sortedSummaries.map((row) => {
                    const isRandom = row.policy === "random_baseline";
                    const foundDisplay = isRandom
                      ? randomExpectation.expectedFound !== null
                        ? `${formatDecimal(randomExpectation.expectedFound, 3)} / ${formatCount(row.pooled_eligible_defective)}`
                        : `Unavailable / ${formatCount(row.pooled_eligible_defective)}`
                      : `${formatCount(row.pooled_found_defective)} / ${formatCount(row.pooled_eligible_defective)}`;
                    const modulesDisplay = isRandom
                      ? row.pooled_modules_reviewed > 0
                        ? `${formatDecimal(row.pooled_modules_reviewed, 1)} (exp.) / ${formatCount(row.pooled_eligible_modules)}`
                        : "Permuted (N/A)"
                      : `${formatCount(row.pooled_modules_reviewed)} / ${formatCount(row.pooled_eligible_modules)}`;

                    return (
                      <tr key={row.policy} className="hover:bg-gray-800/40">
                        <td className="py-2.5 pr-2 font-medium text-gray-100">
                          <div className="flex items-center gap-2">
                            <span
                              className="w-2.5 h-2.5 rounded-full shrink-0"
                              style={{ backgroundColor: policyMeta[row.policy]?.color ?? "#9ca3af" }}
                            />
                            <span>{policyMeta[row.policy]?.label ?? row.policy}</span>
                          </div>
                          <div className="text-[11px] font-mono text-gray-400 pl-4">
                            {formatDecimal(row.pooled_spent_loc, 1)} / {formatDecimal(row.pooled_eligible_loc, 1)} LOC
                          </div>
                        </td>
                        <td className="py-2.5 px-2 text-right font-mono text-gray-100">
                          {foundDisplay}
                        </td>
                        <td className="py-2.5 px-2 text-right font-mono text-gray-300">
                          {modulesDisplay}
                        </td>
                        <td className="py-2.5 px-2 text-right font-mono font-semibold text-emerald-300">
                          {formatPercent(row.pooled_recall_at_20pct_loc, 2)}
                        </td>
                        <td className="py-2.5 pl-2 text-right font-mono text-gray-300">
                          {formatPercent(row.fold_recall_mean, 2)} ± {formatPercent(row.fold_recall_std, 2)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Dynamic Methodological & Trade-off Notes */}
          <div className="rounded-xl border border-gray-800 bg-gray-950/70 p-3.5 text-xs text-gray-300 space-y-1.5">
            <p>
              <strong className="text-white">Stop-before-overflow rule:</strong> Modules are inspected whole; if the next
              module exceeds the 20% fold LOC budget, inspection stops without partial credit.
            </p>
            <p className="text-emerald-200/95">{conclusionText}</p>
            {randomExpectation.errorReason && (
              <p className="text-amber-300">Random expectation unavailable: {randomExpectation.errorReason}</p>
            )}
          </div>
        </section>
      </div>

      {/* Collapsible Fold Drill-Down */}
      <section className="rounded-2xl border border-gray-800 bg-gray-900/60 p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <button
            type="button"
            onClick={() => setShowFoldTable((v) => !v)}
            className="text-xs font-semibold text-gray-200 hover:text-white focus:outline-none focus:ring-2 focus:ring-pink-400 rounded px-2 py-1"
            aria-expanded={showFoldTable}
          >
            {showFoldTable ? "▼ Hide" : "▶ Show"} Per-Fold 20% LOC Breakdown ({data.fold_results.length} rows)
          </button>
          {showFoldTable && (
            <ExportBar
              filenameBase={`${collectionId}_${datasetId}_effort_folds`}
              rows={data.fold_results as unknown as Record<string, unknown>[]}
              metadata={{
                collection_id: collectionId,
                dataset_id: datasetId,
                stage: "phase07",
                protocol_id: "group_cv",
                units: "defective_modules, loc, ratio_0_to_1",
                aggregation: "per_fold",
                evidence_scope: data.evidence_scope,
                holdout_excluded: true,
                page_only: false,
                filters: { loc_fraction: 0.2 },
              }}
              disabled={isFetching}
            />
          )}
        </div>
        {showFoldTable && (
          <div className="mt-3 overflow-x-auto max-h-80">
            <table className="w-full text-left text-xs border-collapse">
              <thead className="sticky top-0 bg-gray-900 text-gray-400 border-b border-gray-800">
                <tr>
                  <th className="py-2 px-2">Fold</th>
                  <th className="py-2 px-2">Policy</th>
                  <th className="py-2 px-2 text-right">Modules</th>
                  <th className="py-2 px-2 text-right">Spent / Budget LOC</th>
                  <th className="py-2 px-2 text-right">Found / Elig. Def.</th>
                  <th className="py-2 px-2 text-right">Recall</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-800/60 font-mono">
                {data.fold_results.map((r) => (
                  <tr key={`${r.fold}-${r.policy}`} className="hover:bg-gray-800/30">
                    <td className="py-1.5 px-2">{r.fold}</td>
                    <td className="py-1.5 px-2 font-sans text-gray-200">
                      {policyMeta[r.policy]?.label ?? r.policy}
                    </td>
                    <td className="py-1.5 px-2 text-right">
                      {r.modules_reviewed} / {r.eligible_modules}
                    </td>
                    <td className="py-1.5 px-2 text-right">
                      {formatDecimal(r.spent_loc, 1)} / {formatDecimal(r.budget_loc, 1)}
                    </td>
                    <td className="py-1.5 px-2 text-right">
                      {r.found_defective_modules} / {r.eligible_defective_modules}
                    </td>
                    <td className="py-1.5 px-2 text-right text-emerald-300">
                      {formatRatio(r.recall_at_20pct_loc, 4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
};
