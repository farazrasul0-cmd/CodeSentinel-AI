import React, { useEffect, useState } from "react";
import {
  Award,
  CheckCircle2,
  Clock,
  Compass,
  FileCheck2,
  Layers,
  ShieldCheck,
  Sparkles,
  TrendingUp,
  Zap,
} from "lucide-react";
import {
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
} from "recharts";
import { AnalysisReport, RadarScorecardResponse } from "../../shared/types";

interface RadarScorecardViewerProps {
  report: AnalysisReport;
}

export const RadarScorecardViewer: React.FC<RadarScorecardViewerProps> = ({ report }) => {
  const [scorecard, setScorecard] = useState<RadarScorecardResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);

  useEffect(() => {
    let isMounted = true;
    const fetchScorecard = async () => {
      try {
        const res = await fetch(`/api/v1/reports/${report.id}/scorecard`);
        if (res.ok) {
          const data: RadarScorecardResponse = await res.json();
          if (isMounted) setScorecard(data);
        } else {
          // Fallback to client-side derivation from report
          if (isMounted) setScorecard(null);
        }
      } catch (err) {
        if (isMounted) setScorecard(null);
      } finally {
        if (isMounted) setLoading(false);
      }
    };

    setLoading(true);
    setScorecard(null);
    if (report.id.startsWith("demo-report-")) setLoading(false);
    else void fetchScorecard();
    return () => {
      isMounted = false;
    };
  }, [report.id, report.overall_score]);

  if (loading && !scorecard) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-6 flex items-center justify-center min-h-[300px]">
        <div className="flex items-center gap-3 text-slate-400">
          <Sparkles className="w-5 h-5 text-indigo-400 animate-spin" />
          <span>Computing multi-dimensional quality scorecard...</span>
        </div>
      </div>
    );
  }

  if (!scorecard) return <p role="status">Recalculated scorecard unavailable. Stored summary shown above.</p>;

  const getGradeColor = (g: string) => {
    switch (g) {
      case "A":
        return "text-emerald-400 border-emerald-500/30 bg-emerald-500/10";
      case "B":
        return "text-sky-400 border-sky-500/30 bg-sky-500/10";
      case "C":
        return "text-amber-400 border-amber-500/30 bg-amber-500/10";
      case "D":
        return "text-orange-400 border-orange-500/30 bg-orange-500/10";
      default:
        return "text-rose-400 border-rose-500/30 bg-rose-500/10";
    }
  };

  return (
    <div className="space-y-6">
      {/* Top Banner: Overall Score, Grade, and False Positive Badge */}
      <div className="rounded-xl border border-slate-800 bg-gradient-to-r from-slate-900/90 via-slate-900/60 to-slate-950 p-6 shadow-xl">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-6">
          <div className="flex items-center gap-5">
            <div
              className={`w-18 h-18 rounded-2xl border flex flex-col items-center justify-center p-3 shadow-inner ${getGradeColor(
                scorecard.grade
              )}`}
            >
              <span className="text-3xl font-extrabold">{scorecard.grade}</span>
              <span className="text-[10px] font-mono uppercase tracking-wider text-slate-400">
                Grade
              </span>
            </div>
            <div>
              <div className="flex items-center gap-3">
                <h3 className="text-xl font-bold text-white">Repository Quality Index (RQI)</h3>
                <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-semibold bg-indigo-500/10 text-indigo-400 border border-indigo-500/20">
                  <Compass className="w-3.5 h-3.5" />
                  Recomputed · {scorecard.scoring_version ?? "Unverified legacy"}
                </span>
              </div>
              <p className="text-sm text-slate-400 mt-1 max-w-xl">
                Synthesizes static AST metrics, TreeSHAP defect risks, architecture cycles, and
                review decisions into a heuristic score. Calculated {scorecard.calculated_at}.
              </p>
            </div>
          </div>

          <div className="flex items-center gap-4 border-t md:border-t-0 md:border-l border-slate-800 pt-4 md:pt-0 md:pl-6">
            <div className="text-right">
              <div className="text-3xl font-extrabold text-white">
                {scorecard.overall_score.toFixed(1)}
                <span className="text-sm font-normal text-slate-500"> / 100</span>
              </div>
              <div className="text-xs text-slate-400 flex items-center gap-1 mt-1 justify-end">
                <TrendingUp className="w-3.5 h-3.5 text-emerald-400" />
                <span>Weighted Composite</span>
              </div>
            </div>

            {scorecard.false_positives_suppressed > 0 && (
              <div className="hidden lg:flex flex-col items-end pl-4 border-l border-slate-800">
                <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-xs font-medium bg-emerald-500/10 text-emerald-300 border border-emerald-500/20">
                  <FileCheck2 className="w-3.5 h-3.5" />
                  {scorecard.false_positives_suppressed} review overrides
                </span>
                <span className="text-[11px] text-slate-500 mt-0.5">
                  Protects Security Pillar score
                </span>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Main Grid: Radar Chart + 4 Pillar Breakdown */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Radar Chart (5 columns) */}
        <div className="lg:col-span-5 rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-lg flex flex-col">
          <div className="flex items-center justify-between mb-2">
            <div className="flex items-center gap-2">
              <Award className="w-4 h-4 text-emerald-400" />
              <h4 className="text-sm font-semibold text-slate-200">5-Axis Quality Radar</h4>
            </div>
            <div className="flex items-center gap-3 text-[11px]">
              <span className="flex items-center gap-1 text-emerald-400">
                <span className="w-2.5 h-2.5 rounded-full bg-emerald-500" /> Repository
              </span>
              <span className="flex items-center gap-1 text-slate-400">
                <span className="w-2.5 h-2.5 rounded-full bg-slate-500" /> Reference
              </span>
            </div>
          </div>

          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <RadarChart data={scorecard.radar_data} outerRadius="75%">
                <PolarGrid stroke="#334155" />
                <PolarAngleAxis
                  dataKey="axis"
                  tick={{ fill: "#94a3b8", fontSize: 12, fontWeight: 500 }}
                />
                <PolarRadiusAxis
                  angle={30}
                  domain={[0, 100]}
                  stroke="#475569"
                  tick={{ fill: "#64748b", fontSize: 10 }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#334155",
                    borderRadius: "0.5rem",
                    color: "#f8fafc",
                    fontSize: "12px",
                  }}
                />
                {/* Illustrative reference series */}
                <Radar
                  name="Illustrative reference"
                  dataKey="benchmark_value"
                  stroke="#64748b"
                  fill="#334155"
                  fillOpacity={0.25}
                  strokeDasharray="4 4"
                />
                {/* Repository actual series */}
                <Radar
                  name="Repository Quality"
                  dataKey="value"
                  stroke="#10b981"
                  fill="#10b981"
                  fillOpacity={0.45}
                />
              </RadarChart>
            </ResponsiveContainer>
          </div>
          <div className="text-center text-xs text-slate-500 mt-1">
            Dashed boundary shows fixed illustrative reference values.
          </div>
        </div>

        {/* 4 Pillar Breakdown Cards (7 columns) */}
        <div className="lg:col-span-7 grid grid-cols-1 sm:grid-cols-2 gap-4">
          {scorecard.pillars.map((pillar) => (
            <div
              key={pillar.name}
              className="rounded-xl border border-slate-800/90 bg-slate-900/50 p-4 hover:border-slate-700 transition-colors flex flex-col justify-between"
            >
              <div>
                <div className="flex items-center justify-between">
                  <span className="text-sm font-semibold text-white flex items-center gap-1.5">
                    {pillar.name === "Security" && (
                      <ShieldCheck className="w-4 h-4 text-emerald-400" />
                    )}
                    {pillar.name === "Maintainability" && (
                      <Sparkles className="w-4 h-4 text-sky-400" />
                    )}
                    {pillar.name === "Architecture" && (
                      <Layers className="w-4 h-4 text-purple-400" />
                    )}
                    {pillar.name === "Testing" && <CheckCircle2 className="w-4 h-4 text-amber-400" />}
                    {pillar.name}
                  </span>
                  <span
                    className={`text-xs font-bold px-2 py-0.5 rounded border ${getGradeColor(
                      pillar.grade
                    )}`}
                  >
                    {pillar.grade}
                  </span>
                </div>

                <div className="mt-3 flex items-baseline gap-2">
                  <span className="text-2xl font-bold text-white">{pillar.score.toFixed(1)}</span>
                  <span className="text-xs text-slate-400">
                    weight: {Math.round(pillar.weight * 100)}% ({pillar.weighted_contribution.toFixed(1)} pts)
                  </span>
                </div>

                <p className="text-xs text-slate-400 mt-2 leading-relaxed">{pillar.summary}</p>
              </div>

              <div className="mt-4 pt-3 border-t border-slate-800/80 flex items-center justify-between text-xs text-slate-500">
                <span>Heuristic index</span>
                <span className="font-semibold text-slate-300">
                  {pillar.benchmark_percentile.toFixed(1)} / 100
                </span>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Prioritized Actionable Remediation Roadmap */}
      {scorecard.recommendations && scorecard.recommendations.length > 0 && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5 shadow-lg">
          <div className="flex items-center justify-between mb-4">
            <div className="flex items-center gap-2">
              <Zap className="w-4 h-4 text-amber-400" />
              <h4 className="text-sm font-bold text-white">
                Prioritized Actionable Roadmap (Highest Leverage Fixes)
              </h4>
            </div>
            <span className="text-xs text-slate-400">
              Estimated Total Tech Debt: {scorecard.technical_debt_minutes} mins
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {scorecard.recommendations.map((rec) => (
              <div
                key={rec.rank}
                className="rounded-lg border border-slate-800 bg-slate-950/60 p-4 flex flex-col justify-between hover:border-slate-700 transition"
              >
                <div>
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-[11px] font-bold px-2 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700">
                      Rank #{rec.rank}
                    </span>
                    <span className="text-[11px] font-medium text-emerald-400 bg-emerald-500/10 px-2 py-0.5 rounded border border-emerald-500/20">
                      +{rec.potential_score_impact} pts
                    </span>
                  </div>
                  <h5 className="text-sm font-semibold text-slate-100">{rec.title}</h5>
                  <p className="text-xs text-slate-400 mt-1 leading-relaxed">{rec.description}</p>
                </div>

                <div className="mt-4 pt-3 border-t border-slate-800/80 flex items-center justify-between text-xs text-slate-500">
                  <span className="flex items-center gap-1">
                    <Clock className="w-3.5 h-3.5" />
                    ~{rec.effort_minutes} mins effort
                  </span>
                  <span className="font-medium text-slate-400">{rec.pillar}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
