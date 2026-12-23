import React, { useState } from "react";
import { ChevronDown, ChevronRight, Lock, ShieldCheck } from "lucide-react";
import { ProvenanceResponse } from "../../../shared/types/research";
import { formatCount, formatPercent } from "../utils/exportUtils";
import { ExportBar } from "./ExportBar";

interface DataQualityViewProps {
  collectionId: string;
  datasetId: string;
  provenance: ProvenanceResponse;
  isFetching?: boolean;
}

export const DataQualityView: React.FC<DataQualityViewProps> = ({
  collectionId,
  datasetId,
  provenance,
  isFetching = false,
}) => {
  const [showDigests, setShowDigests] = useState(false);

  const selectedDataset =
    provenance.datasets.find((d) => d.dataset_id === datasetId) ?? provenance.datasets[0];

  return (
    <div className="space-y-5">
      {/* Raw Audit vs Development Cohort Table */}
      <section className="rounded-2xl border border-gray-800 bg-gray-900/70 p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-bold text-white">
              Data Quality, Duplicate Grouping &amp; Partition Accounting
            </h2>
            <p className="text-xs text-gray-400">
              Full-dataset audit denominators kept strictly distinct from development-cohort counts
            </p>
          </div>
          <ExportBar
            filenameBase={`${collectionId}_all_datasets_provenance`}
            rows={provenance.datasets as unknown as Record<string, unknown>[]}
            metadata={{
              collection_id: collectionId,
              dataset_id: provenance.datasets.map((d) => d.dataset_id).join(",") || datasetId,
              stage: "phase03_phase04",
              protocol_id: "group_cv",
              units: "rows, groups, cells",
              aggregation: "dataset_level",
              evidence_scope: provenance.evidence_scope,
              holdout_excluded: provenance.holdout_excluded,
              page_only: false,
              filters: { scope: "all_collection_datasets" },
            }}
            disabled={isFetching}
          />
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="border-b border-gray-800 text-gray-400">
                <th className="py-2 pr-3 font-semibold">Project (OpenML)</th>
                <th className="py-2 px-2 text-right font-semibold">Raw Rows (Valid)</th>
                <th className="py-2 px-2 text-right font-semibold">Audit Missing Cells</th>
                <th className="py-2 px-2 text-right font-semibold">Repeated-Group Rows</th>
                <th className="py-2 px-2 text-right font-semibold">Conflicting Groups</th>
                <th className="py-2 px-2 text-right font-semibold">Dev Rows (Groups)</th>
                <th className="py-2 px-2 text-right font-semibold">Dev Defective (Prev.)</th>
                <th className="py-2 pl-2 text-right font-semibold">Locked Holdout</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-800/70 font-mono">
              {provenance.datasets.map((ds) => {
                const devPrev = ds.dev_row_count > 0 ? ds.dev_positive_count / ds.dev_row_count : null;
                const isSelected = ds.dataset_id === selectedDataset?.dataset_id;
                return (
                  <tr
                    key={ds.dataset_id}
                    className={isSelected ? "bg-pink-500/5" : "hover:bg-gray-800/30"}
                  >
                    <td className="py-2.5 pr-3 font-sans">
                      <span className="font-semibold text-white uppercase">{ds.dataset_id}</span>{" "}
                      <span className="text-gray-400">
                        (id={ds.openml_id}, v{ds.dataset_version})
                      </span>
                    </td>
                    <td className="py-2.5 px-2 text-right text-gray-200">
                      {formatCount(ds.raw_row_count)} ({formatCount(ds.valid_row_count)})
                    </td>
                    <td className="py-2.5 px-2 text-right text-gray-200">
                      {ds.audit_missing_cells !== null ? (
                        formatCount(ds.audit_missing_cells)
                      ) : (
                        <span className="text-amber-300 font-sans" title={ds.audit_availability_reason ?? undefined}>
                          Unavailable
                        </span>
                      )}
                    </td>
                    <td className="py-2.5 px-2 text-right text-gray-200">
                      {ds.audit_repeated_group_rows !== null ? (
                        formatCount(ds.audit_repeated_group_rows)
                      ) : (
                        <span className="text-amber-300 font-sans">Unavailable</span>
                      )}
                    </td>
                    <td className="py-2.5 px-2 text-right text-gray-200">
                      {ds.audit_conflicting_groups !== null ? (
                        formatCount(ds.audit_conflicting_groups)
                      ) : (
                        <span className="text-amber-300 font-sans">Unavailable</span>
                      )}
                    </td>
                    <td className="py-2.5 px-2 text-right text-white font-semibold">
                      {formatCount(ds.dev_row_count)} ({formatCount(ds.dev_group_count)})
                    </td>
                    <td className="py-2.5 px-2 text-right text-emerald-300">
                      {formatCount(ds.dev_positive_count)} ({formatPercent(devPrev, 2)})
                    </td>
                    <td className="py-2.5 pl-2 text-right text-amber-300">
                      <span className="inline-flex items-center gap-1">
                        <Lock className="w-3 h-3" />
                        {formatCount(ds.holdout_locked_row_count)}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {provenance.datasets.some((d) => d.audit_availability_reason) && (
          <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-200">
            {provenance.datasets
              .filter((d) => d.audit_availability_reason)
              .map((d) => (
                <div key={d.dataset_id}>
                  <strong className="uppercase">{d.dataset_id}:</strong> {d.audit_availability_reason}
                </div>
              ))}
          </div>
        )}

        <div className="rounded-xl border border-gray-800 bg-gray-950/60 p-4 text-xs text-gray-300 space-y-2">
          <p>
            <strong className="text-white">Why identical predictor vectors are grouped:</strong> Both NASA PROMISE datasets contain many observations with identical 21-feature metric vectors (and even conflicting defect labels for identical vectors). Grouping by predictor vector (<code className="text-pink-300">group_id</code>) ensures no identical metric vector crosses between training and validation folds or leaks into the locked holdout.
          </p>
          <p>
            <strong className="text-white">Holdout isolation:</strong> All displayed metrics come strictly from <code className="text-emerald-300">development_only</code> data. The 20% final holdout remains locked until Phase 11.
          </p>
        </div>
      </section>

      {/* Provenance Details Panel */}
      <section className="rounded-2xl border border-gray-800 bg-gray-900/70 p-5 space-y-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-emerald-400" />
            <h3 className="text-sm font-bold text-white">
              Collection Provenance &amp; Component Runs ({collectionId})
            </h3>
          </div>
          <button
            type="button"
            onClick={() => setShowDigests((v) => !v)}
            className="inline-flex items-center gap-1 text-xs font-semibold text-gray-300 hover:text-white focus:outline-none focus:ring-2 focus:ring-pink-400 rounded px-2 py-1"
            aria-expanded={showDigests}
          >
            {showDigests ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
            {showDigests ? "Hide" : "Show"} Artifact Digests ({provenance.artifact_digests.length})
          </button>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="space-y-2">
            <h4 className="text-xs font-semibold uppercase tracking-wider text-gray-400">
              Component Runs
            </h4>
            <div className="space-y-2">
              {provenance.component_runs.map((run) => (
                <div
                  key={`${run.stage}-${run.run_id}`}
                  className="rounded-xl border border-gray-800 bg-gray-950/60 p-3 text-xs space-y-1"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-mono font-semibold text-white">
                      {run.stage}: {run.run_id}
                    </span>
                    <span className="px-2 py-0.5 rounded bg-emerald-500/15 text-emerald-300 font-mono text-[11px]">
                      {run.status}
                    </span>
                  </div>
                  <div className="font-mono text-[11px] text-gray-400 truncate">
                    rev: {run.code_revision.slice(0, 12)} · manifest: {run.manifest_sha256.slice(0, 16)}…
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="space-y-2">
            <h4 className="text-xs font-semibold uppercase tracking-wider text-gray-400">
              Split Protocols
            </h4>
            <div className="space-y-2">
              {provenance.protocols.map((p) => (
                <div
                  key={p.protocol_id}
                  className="rounded-xl border border-gray-800 bg-gray-950/60 p-3 text-xs space-y-1"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-mono font-semibold text-white">{p.protocol_id}</span>
                    <span
                      className={`px-2 py-0.5 rounded font-mono text-[11px] ${
                        p.is_primary
                          ? "bg-emerald-500/15 text-emerald-300"
                          : "bg-amber-500/15 text-amber-300"
                      }`}
                    >
                      {p.is_primary ? "Primary" : "Leakage Comparator (RQ5)"}
                    </span>
                  </div>
                  <p className="text-gray-300">{p.description}</p>
                  <div className="font-mono text-[11px] text-gray-500 truncate">
                    protocol_sha256: {p.protocol_sha256}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>

        {showDigests && (
          <div className="overflow-x-auto max-h-64 border-t border-gray-800 pt-3">
            <table className="w-full text-left text-xs border-collapse font-mono">
              <thead className="text-gray-400 border-b border-gray-800">
                <tr>
                  <th className="py-1.5 pr-2">Stage</th>
                  <th className="py-1.5 px-2">Path</th>
                  <th className="py-1.5 px-2 text-right">Bytes</th>
                  <th className="py-1.5 pl-2">SHA-256</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-800/60">
                {provenance.artifact_digests.map((a) => (
                  <tr key={`${a.stage}-${a.relative_path}`}>
                    <td className="py-1 pr-2 text-gray-300">{a.stage}</td>
                    <td className="py-1 px-2 text-gray-200">{a.relative_path}</td>
                    <td className="py-1 px-2 text-right text-gray-400">{formatCount(a.byte_size)}</td>
                    <td className="py-1 pl-2 text-gray-400">{a.sha256}</td>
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
