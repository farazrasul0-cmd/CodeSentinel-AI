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
