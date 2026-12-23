import { EffortSummaryRow, RandomFoldDetailRow } from "../../../shared/types/research";

export interface ResearchExportMetadata {
  collection_id: string;
  dataset_id: string;
  stage: string;
  protocol_id: string;
  units: string;
  aggregation: string;
  evidence_scope: string;
  holdout_excluded: boolean;
  page_only: boolean;
  filters: Record<string, string | number | boolean | null>;
  exported_at: string;
  row_count: number;
}

export function formatRatio(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "Unavailable";
  }
  return value.toFixed(digits);
}

export function formatPercent(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "Unavailable";
  }
  return `${(value * 100).toFixed(digits)}%`;
}

export function formatCount(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "Unavailable";
  }
  return Math.round(value).toLocaleString("en-US");
}

export function formatDecimal(value: number | null | undefined, digits = 3): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "Unavailable";
  }
  return value.toLocaleString("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

export interface RandomExpectationResult {
  expectedFound: number | null;
  nFolds: number;
  permutationsPerFold: number | null;
  errorReason: string | null;
}

export function computeExactRandom20Pct(
  randomFoldDetails: RandomFoldDetailRow[],
  expectedFoldCount = 10
): RandomExpectationResult {
  const at20 = randomFoldDetails.filter((r) => Math.abs(r.loc_fraction - 0.2) < 1e-6);
  if (at20.length === 0) {
    return {
      expectedFound: null,
      nFolds: 0,
      permutationsPerFold: null,
      errorReason: "No 20% LOC random fold details available.",
    };
  }
  const byFold = new Map<number, RandomFoldDetailRow>();
  for (const row of at20) {
    if (
      !Number.isFinite(row.perm_found_sum) ||
      !Number.isFinite(row.n_permutations) ||
      row.n_permutations <= 0
    ) {
      return {
        expectedFound: null,
        nFolds: byFold.size,
        permutationsPerFold: null,
        errorReason: `Invalid permutation denominator or sum at fold ${row.fold}.`,
      };
    }
    if (byFold.has(row.fold)) {
      return {
        expectedFound: null,
        nFolds: byFold.size,
        permutationsPerFold: null,
        errorReason: `Duplicate random fold detail at fold ${row.fold}.`,
      };
    }
    byFold.set(row.fold, row);
  }
  if (byFold.size !== expectedFoldCount) {
    return {
      expectedFound: null,
      nFolds: byFold.size,
      permutationsPerFold: null,
      errorReason: `Incomplete random folds (${byFold.size} of ${expectedFoldCount}).`,
    };
  }
  let sum = 0;
  const permCounts = new Set<number>();
  for (const row of byFold.values()) {
    sum += row.perm_found_sum / row.n_permutations;
    permCounts.add(row.n_permutations);
  }
  return {
    expectedFound: sum,
    nFolds: byFold.size,
    permutationsPerFold: permCounts.size === 1 ? Array.from(permCounts)[0] : null,
    errorReason: null,
  };
}

export function buildEffortConclusion(
  datasetId: string,
  summaries: EffortSummaryRow[],
  randomExpected20: number | null
): string {
  const dsLabel = datasetId.toUpperCase();
  const rfLoc = summaries.find((s) => s.policy === "rf_score_per_loc");
  const smallest = summaries.find((s) => s.policy === "smallest_first");
  if (!rfLoc || !smallest) {
    return `${dsLabel}: Effort summary is incomplete; both RF Score/LOC and Smallest-First policies are required for comparison.`;
  }

  const nonRandom = summaries.filter((s) => s.policy !== "random_baseline");
  const bestFound = Math.max(...nonRandom.map((s) => s.pooled_found_defective));
  const winners = nonRandom.filter((s) => s.pooled_found_defective === bestFound);
  const randText =
    randomExpected20 !== null
      ? ` vs. ${formatDecimal(randomExpected20, 3)} expected under random ordering`
      : "";

  if (winners.length > 1) {
    return `${dsLabel} tie at 20% LOC: ${winners.map((w) => w.policy).join(" and ")} each find ${formatCount(bestFound)}/${formatCount(rfLoc.pooled_eligible_defective)} defective modules${randText}. Fewer modules alone does not establish less elapsed review time.`;
  }

  const diff = rfLoc.pooled_found_defective - smallest.pooled_found_defective;
  if (diff > 0) {
    return `${dsLabel} result: RF Score/LOC finds ${formatCount(rfLoc.pooled_found_defective)}/${formatCount(rfLoc.pooled_eligible_defective)} defective modules (${formatPercent(rfLoc.pooled_recall_at_20pct_loc, 2)} pooled; ${formatPercent(rfLoc.fold_recall_mean, 2)} fold mean) across ${formatCount(rfLoc.pooled_modules_reviewed)} modules, outperforming Smallest-First (${formatCount(smallest.pooled_found_defective)}/${formatCount(smallest.pooled_eligible_defective)} across ${formatCount(smallest.pooled_modules_reviewed)} modules)${randText}. Fewer modules alone does not establish less elapsed review time.`;
  }
  if (diff < 0) {
    return `${dsLabel} trade-off: Smallest-First finds more defective modules (${formatCount(smallest.pooled_found_defective)}/${formatCount(smallest.pooled_eligible_defective)}, ${formatPercent(smallest.pooled_recall_at_20pct_loc, 2)} pooled) than RF Score/LOC (${formatCount(rfLoc.pooled_found_defective)}/${formatCount(rfLoc.pooled_eligible_defective)}, ${formatPercent(rfLoc.pooled_recall_at_20pct_loc, 2)} pooled)${randText}, but requires inspecting ${formatCount(smallest.pooled_modules_reviewed)} modules instead of ${formatCount(rfLoc.pooled_modules_reviewed)}. Fewer modules alone does not establish less elapsed review time.`;
  }
  return `${dsLabel} result: RF Score/LOC and Smallest-First both find ${formatCount(rfLoc.pooled_found_defective)}/${formatCount(rfLoc.pooled_eligible_defective)} defective modules (${formatCount(rfLoc.pooled_modules_reviewed)} vs. ${formatCount(smallest.pooled_modules_reviewed)} modules)${randText}.`;
}

function escapeCsvCell(value: unknown): string {
  if (value === null || value === undefined) {
    return "";
  }
  const str = typeof value === "object" ? JSON.stringify(value) : String(value);
  if (str.includes(",") || str.includes('"') || str.includes("\n") || str.includes("\r")) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function buildResearchCsv(
  rows: Record<string, unknown>[],
  metadata: ResearchExportMetadata
): string {
  const headerComments = [
    `# collection_id=${metadata.collection_id}`,
    `# dataset_id=${metadata.dataset_id}`,
    `# stage=${metadata.stage}`,
    `# protocol_id=${metadata.protocol_id}`,
    `# units=${metadata.units}`,
    `# aggregation=${metadata.aggregation}`,
    `# evidence_scope=${metadata.evidence_scope}`,
    `# holdout_excluded=${String(metadata.holdout_excluded)}`,
    `# page_only=${String(metadata.page_only)}`,
    `# filters=${JSON.stringify(metadata.filters)}`,
    `# exported_at=${metadata.exported_at}`,
    `# row_count=${metadata.row_count}`,
  ];
  if (rows.length === 0) {
    return `${headerComments.join("\n")}\n`;
  }
  const columns = Array.from(
    rows.reduce((set, row) => {
      Object.keys(row).forEach((k) => set.add(k));
      return set;
    }, new Set<string>())
  );
  const lines = [
    ...headerComments,
    columns.map(escapeCsvCell).join(","),
    ...rows.map((row) => columns.map((col) => escapeCsvCell(row[col])).join(",")),
  ];
  return `${lines.join("\n")}\n`;
}

export function buildResearchJson(
  rows: Record<string, unknown>[],
  metadata: ResearchExportMetadata
): string {
  return JSON.stringify({ metadata, rows }, null, 2);
}

export function triggerFileDownload(filename: string, content: string, mimeType: string): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}
