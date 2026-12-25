import React, { useState, useEffect } from "react";
import { BarChart3, FileText, RefreshCw } from "lucide-react";
import { api } from "../../shared/api/client";
import { BenchmarkSuiteResult } from "../../shared/types";

export const AcademicBenchmarksViewer: React.FC<{ onBack: () => void }> = ({ onBack }) => {
  const [data, setData] = useState<BenchmarkSuiteResult | null>(null);
  const [corpus, setCorpus] = useState<any[]>([]);
  const [loading, setLoading] = useState(true);

  const loadData = async () => {
    setLoading(true);
    setData(null);
    try {
      const [suite, samples] = await Promise.all([api.runBenchmarkExperiments(), api.getBenchmarkCorpus()]);
      if (suite.evidence_type === "fixture_benchmark" && suite.rq2.evidence_type === "oracle_illustration"
          && Array.isArray(samples) && samples.length === suite.total_samples) {
        setCorpus(samples);
        setData(suite);
      }
    } catch {
      setData(null);
    } finally {
      setLoading(false);
    }
  };
  useEffect(() => { void loadData(); }, []);
  const oracle = data?.rq2;
  const panel = "rounded-2xl border border-gray-800 bg-gray-900/60 p-6 space-y-4 text-sm text-gray-300";
  return (
    <div className="mx-auto max-w-7xl px-6 py-10 space-y-7">
      <div className="flex justify-between text-sm text-gray-300">
        <button onClick={onBack}>← Back to Scanner</button>
        <button disabled={loading} onClick={loadData} className="flex items-center gap-2">
          <RefreshCw size={15} /> Refresh
        </button>
      </div>
      <div>
        <p className="text-pink-400 font-semibold text-xs uppercase tracking-widest">Fixture benchmark</p>
        <h1 className="text-3xl font-bold my-3">How the example labels are distributed</h1>
        <p className="text-gray-400">Hand-authored examples • Empirical development and final held-out results unavailable</p>
      </div>
      {!data || !oracle ? <p role="status">{loading ? "Loading fixtures…" : "Fixture data unavailable. Retry with the current API."}</p> :
      <>
        <div className="grid md:grid-cols-3 gap-5">
          <section className={panel}>
            <h2 className="font-bold text-white">Detection comparison</h2>
            <p className="text-2xl font-semibold">{data.total_samples} examples · {data.total_sloc} SLOC</p>
            <p>{data.rq1.conclusion}</p>
          </section>
          <section className={panel}>
            <h2 className="font-bold text-pink-300">Oracle illustration</h2>
            <p className="text-2xl font-semibold">{oracle.recall_at_top_20_pct_loc === null ? "Undefined" : oracle.recall_at_top_20_pct_loc + "%"} label coverage</p>
            <p>Sorting by known defect density covers {oracle.covered_defects} of {data.total_ground_truth_defects} labeled defects. Whole files consume {oracle.inspected_sloc} of {oracle.budget_sloc} lines in the 20% budget.</p>
            <p className="text-amber-300">Uses answers in advance. Model performance is unknown.</p>
          </section>
          <section className={panel}>
            <h2 className="font-bold text-white">Alert review</h2>
            <p className="text-2xl font-semibold">Benign labels · {data.rq3.total_benign_alerts}</p>
            <p>{data.rq3.conclusion}</p>
          </section>
        </div>
        {/* Corpus Breakdown Section */}
        {corpus.length > 0 && (
          <div className="bg-gray-900/60 border border-gray-800 rounded-2xl p-6">
            <h3 className="text-base font-bold text-white mb-4 flex items-center gap-2">
              <BarChart3 className="w-4 h-4 text-pink-400" />
              Ground-Truth Labeled Corpus Modules ({corpus.length})
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs text-gray-300">
                <thead className="bg-gray-950/80 text-gray-400 uppercase font-mono text-[10px] border-b border-gray-800">
                  <tr>
                    <th className="py-2.5 px-3">Module Path</th>
                    <th className="py-2.5 px-3">SLOC</th>
                    <th className="py-2.5 px-3">Ground Truth</th>
                    <th className="py-2.5 px-3">True Defects</th>
                    <th className="py-2.5 px-3">Benign Alerts</th>
                    <th className="py-2.5 px-3">Vulnerability Category</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-gray-800 font-mono">
                  {corpus.map((sample: any) => (
                    <tr key={sample.sample_id} className="hover:bg-gray-800/40 transition-colors">
                      <td className="py-2.5 px-3 text-white font-medium flex items-center gap-1.5">
                        <FileText className="w-3.5 h-3.5 text-gray-500 shrink-0" />
                        {sample.file_path}
                      </td>
                      <td className="py-2.5 px-3 text-gray-400">{sample.sloc}</td>
                      <td className="py-2.5 px-3">
                        <span
                          className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                            sample.expected_defect
                              ? "bg-rose-900/40 text-rose-300 border border-rose-800"
                              : "bg-emerald-900/40 text-emerald-300 border border-emerald-800"
                          }`}
                        >
                          {sample.expected_defect ? "DEFECTIVE" : "BENIGN"}
                        </span>
                      </td>
                      <td className="py-2.5 px-3 text-gray-300">{sample.true_defects_count}</td>
                      <td className="py-2.5 px-3 text-gray-300">{sample.benign_alerts_count}</td>
                      <td className="py-2.5 px-3 text-gray-400 truncate max-w-xs">
                        {sample.ground_truth_findings?.map((f: any) => f.rule_id).join(", ") || "Clean"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </>}
    </div>
  );
};
