import React, { useEffect, useMemo, useState } from "react";
import { RulesResponse } from "../../../shared/types/research";
import { formatCount, formatDecimal, formatPercent, formatRatio } from "../utils/exportUtils";
import { ExportBar } from "./ExportBar";

interface AssociationRulesViewProps {
  collectionId: string;
  datasetId: string;
  data: RulesResponse;
  isFetching?: boolean;
}

type RuleSortKey =
  | "median_val_lift"
  | "pooled_val_confidence"
  | "median_val_confidence"
  | "evaluable_val_folds";

export const AssociationRulesView: React.FC<AssociationRulesViewProps> = ({
  collectionId,
  datasetId,
  data,
  isFetching = false,
}) => {
  const [search, setSearch] = useState("");
  const [shortlistOnly, setShortlistOnly] = useState(false);
  const [sortBy, setSortBy] = useState<RuleSortKey>("median_val_lift");
  const [selectedPattern, setSelectedPattern] = useState<string | null>(null);
  const [showExactCutPoints, setShowExactCutPoints] = useState<boolean>(false);

  const shortlistRanks = useMemo(() => {
    const map = new Map<string, number>();
    for (const s of data.shortlist) {
      map.set(s.pattern_id, s.shortlist_rank);
    }
    return map;
  }, [data.shortlist]);

  const filteredRules = useMemo(() => {
    const q = search.trim().toLowerCase();
    const list = data.stability.filter((r) => {
      if (shortlistOnly && !shortlistRanks.has(r.pattern_id)) return false;
      if (q && !r.pattern_id.toLowerCase().includes(q)) return false;
      return true;
    });
    return [...list].sort((a, b) => {
      const av = a[sortBy] ?? -Infinity;
      const bv = b[sortBy] ?? -Infinity;
      return Number(bv) - Number(av);
    });
  }, [data.stability, search, shortlistOnly, shortlistRanks, sortBy]);

  useEffect(() => {
    if (filteredRules.length === 0) {
      setSelectedPattern(null);
      return;
    }
    if (!selectedPattern || !filteredRules.some((r) => r.pattern_id === selectedPattern)) {
      setSelectedPattern(filteredRules[0].pattern_id);
    }
  }, [filteredRules, selectedPattern, datasetId, collectionId]);

  const activePatternId =
    selectedPattern && filteredRules.some((r) => r.pattern_id === selectedPattern)
      ? selectedPattern
      : filteredRules[0]?.pattern_id ?? null;

  const activeStabilityRow = useMemo(
    () => filteredRules.find((r) => r.pattern_id === activePatternId) ?? null,
    [filteredRules, activePatternId]
  );

  const foldRowsForSelected = useMemo(() => {
    if (!activePatternId) return [];
    return data.fold_evaluations
      .filter((r) => r.pattern_id === activePatternId)
      .sort((a, b) => a.fold - b.fold);
  }, [data.fold_evaluations, activePatternId]);

  const discoveredFoldIds = useMemo(
    () => foldRowsForSelected.map((r) => r.fold),
    [foldRowsForSelected]
  );

  return (
    <div className="space-y-5">
      {/* Explanation Banner */}
      <div className="rounded-xl border border-gray-800 bg-gray-900/70 p-4 text-xs text-gray-300 space-y-1">
        <p>
          <strong className="text-white">How to read these rules:</strong> Antecedents are fold-local tertile bins (
          <code className="text-pink-300">LOW</code>, <code className="text-pink-300">MID</code>,{" "}
          <code className="text-pink-300">HIGH</code>) learned from training folds only. <strong>Confidence</strong> is
          the fraction of matching modules that are defective; <strong>Lift</strong> compares that confidence to the
          fold&apos;s baseline defect rate (Lift &gt; 1 indicates positive co-occurrence, not causation).
        </p>
        <p className="text-gray-400">
          Patterns are development-selected and some legitimately appear in fewer than 10 folds. Undefined validation
          metrics (<code className="text-amber-300">Unavailable</code>) occur when zero validation rows match a pattern
          in a fold.
        </p>
      </div>

      {/* Controls & Stability Table */}
      <section className="rounded-2xl border border-gray-800 bg-gray-900/70 p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <label htmlFor="rule-search" className="sr-only">
              Search rule antecedents
            </label>
            <input
              id="rule-search"
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter antecedents (e.g. ev(g)=HIGH)…"
              className="px-3 py-1.5 rounded-lg bg-gray-950 border border-gray-700 text-gray-100 placeholder-gray-500 focus:outline-none focus:ring-2 focus:ring-pink-400"
            />
            <button
              type="button"
              onClick={() => setShortlistOnly((v) => !v)}
              aria-pressed={shortlistOnly}
              className={`px-3 py-1.5 rounded-lg font-semibold border transition ${
                shortlistOnly
                  ? "bg-pink-500/20 text-pink-200 border-pink-500/40"
                  : "bg-gray-800 text-gray-300 border-gray-700 hover:bg-gray-700"
              }`}
            >
              Shortlist Only ({data.shortlist.length})
            </button>
            <label htmlFor="rule-sort" className="text-gray-400 ml-1">
              Sort:
            </label>
            <select
              id="rule-sort"
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as RuleSortKey)}
              className="px-2.5 py-1.5 rounded-lg bg-gray-950 border border-gray-700 text-gray-200"
            >
              <option value="median_val_lift">Median Val Lift</option>
              <option value="pooled_val_confidence">Pooled Val Confidence</option>
              <option value="median_val_confidence">Median Val Confidence</option>
              <option value="evaluable_val_folds">Evaluable Folds</option>
            </select>
          </div>
          <ExportBar
            filenameBase={`${collectionId}_${datasetId}_rules_stability`}
            rows={filteredRules as unknown as Record<string, unknown>[]}
            metadata={{
              collection_id: collectionId,
              dataset_id: datasetId,
              stage: "phase06",
              protocol_id: "group_cv",
              units: "ratio_0_to_1, fold_counts, row_counts",
              aggregation: "cross_fold_stability_and_pooled_validation",
              evidence_scope: data.evidence_scope,
              holdout_excluded: true,
              page_only: false,
              filters: { search, shortlistOnly, sortBy },
            }}
            disabled={isFetching}
          />
        </div>

        {filteredRules.length === 0 ? (
          <div className="rounded-xl border border-gray-800 bg-gray-950/60 p-6 text-center text-xs text-gray-400">
            No association rules match the active filters.
          </div>
        ) : (
          <div className="overflow-x-auto max-h-96">
            <table className="w-full text-left text-xs border-collapse">
              <thead className="sticky top-0 bg-gray-900 text-gray-400 border-b border-gray-800">
                <tr>
                  <th className="py-2 pr-2">Rank</th>
                  <th className="py-2 px-2">Antecedent Pattern</th>
                  <th className="py-2 px-2 text-right">Train / Non-Red. / Eval. Folds</th>
                  <th className="py-2 px-2 text-right">Val Matches (Pos / Total)</th>
                  <th className="py-2 px-2 text-right">Pooled Val Conf.</th>
                  <th className="py-2 px-2 text-right">Median Val Conf.</th>
                  <th className="py-2 pl-2 text-right">Median Val Lift</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-800/60 font-mono">
                {filteredRules.map((r) => {
                  const rank = shortlistRanks.get(r.pattern_id);
                  const isSelected = r.pattern_id === activePatternId;
                  return (
                    <tr
                      key={r.pattern_id}
                      onClick={() => setSelectedPattern(r.pattern_id)}
                      className={`cursor-pointer ${
                        isSelected ? "bg-pink-500/10" : "hover:bg-gray-800/40"
                      }`}
                    >
                      <td className="py-2 pr-2">
                        {rank !== undefined ? (
                          <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300">
                            #{rank}
                          </span>
                        ) : (
                          <span className="text-gray-500">—</span>
                        )}
                      </td>
                      <td className="py-2 px-2 font-sans font-medium text-gray-100">
                        <button
                          type="button"
                          onClick={() => setSelectedPattern(r.pattern_id)}
                          aria-pressed={isSelected}
                          className="text-left hover:text-pink-300 focus:outline-none focus:underline"
                        >
                          {r.pattern_id}
                        </button>
                      </td>
                      <td className="py-2 px-2 text-right text-gray-300">
                        {r.training_fold_count} / {r.non_redundant_folds} / {r.evaluable_val_folds}
                      </td>
                      <td className="py-2 px-2 text-right text-gray-200">
                        {formatCount(r.sum_val_pos_matches)} / {formatCount(r.sum_val_matches)}
                      </td>
                      <td className="py-2 px-2 text-right text-emerald-300 font-semibold">
                        {formatPercent(r.pooled_val_confidence, 2)}
                      </td>
                      <td className="py-2 px-2 text-right text-gray-200">
                        {formatPercent(r.median_val_confidence, 2)}
                      </td>
                      <td className="py-2 pl-2 text-right text-pink-300">
                        {r.median_val_lift !== null ? formatDecimal(r.median_val_lift, 3) : "Unavailable"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Selected Rule Complete Fold Evidence + Algorithm Parity & Runtime */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <section className="lg:col-span-7 rounded-2xl border border-gray-800 bg-gray-900/70 p-5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-bold text-white">
                Fold-Level Train vs. Validation Evidence
                {activePatternId ? `: ${activePatternId}` : ""}
              </h3>
              {activeStabilityRow && (
                <p className="text-xs text-gray-400 mt-0.5 font-mono">
                  Observed {foldRowsForSelected.length} / 10 folds (IDs:{" "}
                  {discoveredFoldIds.length > 0 ? discoveredFoldIds.join(", ") : "none"}) ·{" "}
                  {activeStabilityRow.non_redundant_folds} non-redundant ·{" "}
                  {activeStabilityRow.evaluable_val_folds} evaluable
                </p>
              )}
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => setShowExactCutPoints((v) => !v)}
                aria-pressed={showExactCutPoints}
                className="px-2.5 py-1 rounded-lg bg-gray-800 hover:bg-gray-700 text-xs font-medium text-gray-200 border border-gray-700"
              >
                {showExactCutPoints ? "Hide Cut Points" : "Show Cut Points (exact_rule_id)"}
              </button>
              {activePatternId && foldRowsForSelected.length > 0 && (
                <ExportBar
                  filenameBase={`${collectionId}_${datasetId}_rule_folds`}
                  rows={foldRowsForSelected as unknown as Record<string, unknown>[]}
                  metadata={{
                    collection_id: collectionId,
                    dataset_id: datasetId,
                    stage: "phase06",
                    protocol_id: "group_cv",
                    units: "ratio_0_to_1, row_counts",
                    aggregation: "per_fold",
                    evidence_scope: data.evidence_scope,
                    holdout_excluded: true,
                    page_only: false,
                    filters: { pattern_id: activePatternId },
                  }}
                  disabled={isFetching}
                  label="Folds"
                />
              )}
            </div>
          </div>

          {!activePatternId || foldRowsForSelected.length === 0 ? (
            <p className="text-xs text-gray-400">
              {filteredRules.length === 0
                ? "Clear or adjust filters to inspect fold-level rule evidence."
                : "No fold evaluations available for this pattern."}
            </p>
          ) : (
            <div className="overflow-x-auto max-h-72">
              <table className="w-full text-left text-xs border-collapse font-mono" aria-label="Rule fold evidence">
                <thead className="text-gray-400 border-b border-gray-800 font-sans">
                  <tr>
                    <th className="py-1.5 px-2">Fold</th>
                    <th className="py-1.5 px-2 text-right">Train Supp.</th>
                    <th className="py-1.5 px-2 text-right">Train Conf.</th>
                    <th className="py-1.5 px-2 text-right">Val Cov.</th>
                    <th className="py-1.5 px-2 text-right">Val Matches</th>
                    <th className="py-1.5 px-2 text-right">Val Conf.</th>
                    <th className="py-1.5 px-2 text-right">Val Lift</th>
                    <th className="py-1.5 px-2 text-right">Max Grp Share</th>
                    {showExactCutPoints && <th className="py-1.5 px-2">Exact Cut Points</th>}
                  </tr>
                </thead>
                <tbody className="divide-y divide-gray-800/60">
                  {foldRowsForSelected.map((f) => (
                    <tr key={`${f.fold}-${f.exact_rule_id}`}>
                      <td className="py-1.5 px-2">{f.fold}</td>
                      <td className="py-1.5 px-2 text-right">{formatRatio(f.train_support, 4)}</td>
                      <td className="py-1.5 px-2 text-right">{formatPercent(f.train_confidence, 2)}</td>
                      <td className="py-1.5 px-2 text-right">
                        {f.val_coverage !== null ? formatPercent(f.val_coverage, 2) : "Unavailable"}
                      </td>
                      <td className="py-1.5 px-2 text-right">
                        {f.val_count_x_pos} / {f.val_count_x}
                      </td>
                      <td className="py-1.5 px-2 text-right text-emerald-300">
                        {f.val_confidence !== null
                          ? formatPercent(f.val_confidence, 2)
                          : f.val_undefined_reason ?? "Unavailable"}
                      </td>
                      <td className="py-1.5 px-2 text-right">
                        {f.val_lift !== null ? formatDecimal(f.val_lift, 3) : "Unavailable"}
                      </td>
                      <td className="py-1.5 px-2 text-right">
                        {formatPercent(f.val_largest_group_frac, 1)}
                      </td>
                      {showExactCutPoints && (
                        <td className="py-1.5 px-2 text-[11px] text-gray-300">{f.exact_rule_id}</td>
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        <section className="lg:col-span-5 rounded-2xl border border-gray-800 bg-gray-900/70 p-5 space-y-3">
          <h3 className="text-sm font-bold text-white">
            Apriori vs. FP-Growth Itemset Parity &amp; Runtime
          </h3>
          <div className="overflow-x-auto max-h-72">
            <table className="w-full text-left text-xs border-collapse font-mono">
              <thead className="text-gray-400 border-b border-gray-800 font-sans">
                <tr>
                  <th className="py-1.5 px-2">Fold</th>
                  <th className="py-1.5 px-2 text-right">Itemsets</th>
                  <th className="py-1.5 px-2 text-right">Parity</th>
                  <th className="py-1.5 px-2 text-right">Apriori (s)</th>
                  <th className="py-1.5 px-2 text-right">FP-Growth (s)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-800/60">
                {data.itemset_parity.map((p) => {
                  const rt = data.runtime_summary.find((r) => r.fold === p.fold);
                  return (
                    <tr key={p.fold}>
                      <td className="py-1.5 px-2">{p.fold}</td>
                      <td className="py-1.5 px-2 text-right">{p.exhaustive_itemsets}</td>
                      <td className="py-1.5 px-2 text-right text-emerald-300">
                        {Boolean(p.exact_parity) ? "Exact" : "Mismatch"}
                      </td>
                      <td className="py-1.5 px-2 text-right">
                        {rt ? rt.apriori_median_s.toFixed(4) : "Unavailable"}
                      </td>
                      <td className="py-1.5 px-2 text-right">
                        {rt ? rt.fpgrowth_median_s.toFixed(4) : "Unavailable"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  );
};
