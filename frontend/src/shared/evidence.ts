import type { AnalysisReport } from "./types";

export const displayScore = (value: number) => value.toFixed(1);

export function evidenceLabel(report: Pick<AnalysisReport, "id" | "summary_metadata">) {
  if (report.id.startsWith("demo-report-")) return "Illustrative preset • Unverified legacy result";
  const model = report.summary_metadata?.model;
  if (model?.evidence_type !== "synthetic_demo") return "Unverified legacy result";
  return `Heuristic estimate • Synthetic demonstration • ${model.version} • File risk`;
}
