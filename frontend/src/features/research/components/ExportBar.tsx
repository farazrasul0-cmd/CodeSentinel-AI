import React from "react";
import { Download } from "lucide-react";
import {
  ResearchExportMetadata,
  buildResearchCsv,
  buildResearchJson,
  triggerFileDownload,
} from "../utils/exportUtils";

interface ExportBarProps {
  filenameBase: string;
  rows: Record<string, unknown>[];
  metadata: Omit<ResearchExportMetadata, "exported_at" | "row_count">;
  disabled?: boolean;
  label?: string;
}

export const ExportBar: React.FC<ExportBarProps> = ({
  filenameBase,
  rows,
  metadata,
  disabled = false,
  label = "Export",
}) => {
  const isDisabled = disabled || rows.length === 0;

  const buildMeta = (): ResearchExportMetadata => ({
    ...metadata,
    exported_at: new Date().toISOString(),
    row_count: rows.length,
  });

  const handleCsv = () => {
    if (isDisabled) return;
    const csv = buildResearchCsv(rows, buildMeta());
    triggerFileDownload(`${filenameBase}.csv`, csv, "text/csv;charset=utf-8");
  };

  const handleJson = () => {
    if (isDisabled) return;
    const json = buildResearchJson(rows, buildMeta());
    triggerFileDownload(`${filenameBase}.json`, json, "application/json;charset=utf-8");
  };

  return (
    <div className="flex flex-wrap items-center gap-2 text-xs">
      <span className="text-gray-400 font-medium">{label}:</span>
      {metadata.page_only && (
        <span className="px-2 py-0.5 rounded bg-amber-500/15 text-amber-300 border border-amber-500/30 font-mono text-[11px]">
          Current Page Only ({rows.length} rows)
        </span>
      )}
      <button
        type="button"
        onClick={handleCsv}
        disabled={isDisabled}
        className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-gray-800 hover:bg-gray-700 disabled:opacity-40 disabled:cursor-not-allowed text-gray-200 border border-gray-700 font-medium focus:outline-none focus:ring-2 focus:ring-pink-400"
      >
        <Download className="w-3.5 h-3.5" />
        CSV
      </button>
      <button
        type="button"
        onClick={handleJson}
        disabled={isDisabled}
        className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-gray-800 hover:bg-gray-700 disabled:opacity-40 disabled:cursor-not-allowed text-gray-200 border border-gray-700 font-medium focus:outline-none focus:ring-2 focus:ring-pink-400"
      >
        <Download className="w-3.5 h-3.5" />
        JSON
      </button>
    </div>
  );
};
