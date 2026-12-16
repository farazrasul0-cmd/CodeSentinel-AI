"""Descriptive fixture statistics. No model or external reviewer runs here."""

from pydantic import BaseModel, Field

from app.benchmarks.corpus import BENCHMARK_CORPUS, BenchmarkSample


class RQ1DetectionResult(BaseModel):
    evidence_type: str = "unavailable"
    research_question: str = "Fixture detection comparison"
    hypothesis: str = "Requires independent method predictions."
    methods: list[dict] = Field(default_factory=list)
    f1_improvement_over_static: float | None = None
    f1_improvement_over_llm: float | None = None
    conclusion: str = "No method predictions recorded. Precision, recall and F1 unavailable."


class ParetoPoint(BaseModel):
    cumulative_loc_pct: float
    ranked_defects_pct: float | None
    random_defects_pct: float | None = None


class RQ2RankingResult(BaseModel):
    evidence_type: str = "oracle_illustration"
    research_question: str = "Fixture defect concentration"
    hypothesis: str = "Illustration using known defect counts."
    recall_at_top_20_pct_loc: float | None
    random_baseline_recall_at_20_pct: float | None = None
    efficiency_multiplier: float | None = None
    budget_sloc: int
    inspected_sloc: int
    covered_defects: int
    pareto_curve: list[ParetoPoint]
    conclusion: str = (
        "Oracle illustration only. Known labels determine order. No predictive evaluation."
    )


class RQ3SuppressionResult(BaseModel):
    evidence_type: str = "unavailable"
    research_question: str = "Fixture alert suppression"
    hypothesis: str = "Requires observed review decisions."
    total_benign_alerts: int
    suppressed_benign_alerts: int | None = None
    false_positive_suppression_rate: float | None = None
    genuine_vulnerabilities_total: int
    genuine_vulnerabilities_retained: int | None = None
    genuine_retention_rate: float | None = None
    conclusion: str = "Only fixture labels exist. Suppression and retention rates unavailable."


class BenchmarkSuiteResult(BaseModel):
    evidence_type: str = "fixture_benchmark"
    source: str = "app.benchmarks.corpus"
    scope: str = "Hand-authored examples with declared SLOC and defect labels"
    empirical_status: str = "unavailable"
    total_samples: int
    total_sloc: int
    total_ground_truth_defects: int
    rq1: RQ1DetectionResult
    rq2: RQ2RankingResult
    rq3: RQ3SuppressionResult


class AcademicBenchmarkEvaluator:
    def __init__(self, corpus: list[BenchmarkSample] | None = None) -> None:
        self.corpus = BENCHMARK_CORPUS if corpus is None else corpus
        if any(
            s.sloc <= 0 or min(s.true_defects_count, s.benign_alerts_count) < 0 for s in self.corpus
        ):
            raise ValueError("Expected positive fixture SLOC and nonnegative counts")

    def evaluate_all(self) -> BenchmarkSuiteResult:
        return BenchmarkSuiteResult(
            total_samples=len(self.corpus),
            total_sloc=sum(s.sloc for s in self.corpus),
            total_ground_truth_defects=sum(s.true_defects_count for s in self.corpus),
            rq1=self.evaluate_rq1(),
            rq2=self.evaluate_rq2(),
            rq3=self.evaluate_rq3(),
        )

    def evaluate_rq1(self) -> RQ1DetectionResult:
        return RQ1DetectionResult()

    def evaluate_rq2(self) -> RQ2RankingResult:
        """Oracle density order. Only whole files in the initial prefix count."""
        total = sum(s.sloc for s in self.corpus)
        defects = sum(s.true_defects_count for s in self.corpus)
        budget = total // 5

        def percent(n: int) -> float | None:
            return round(100 * n / defects, 1) if defects else None

        curve = [ParetoPoint(cumulative_loc_pct=0, ranked_defects_pct=percent(0))]
        loc = found = spent = covered = 0
        for sample in sorted(
            self.corpus, key=lambda s: (-s.true_defects_count / s.sloc, s.sample_id)
        ):
            loc += sample.sloc
            found += sample.true_defects_count
            if loc <= budget:
                spent, covered = loc, found
            curve.append(
                ParetoPoint(
                    cumulative_loc_pct=round(100 * loc / total, 1),
                    ranked_defects_pct=percent(found),
                )
            )
        return RQ2RankingResult(
            recall_at_top_20_pct_loc=percent(covered),
            budget_sloc=budget,
            inspected_sloc=spent,
            covered_defects=covered,
            pareto_curve=curve,
        )

    def evaluate_rq3(self) -> RQ3SuppressionResult:
        return RQ3SuppressionResult(
            total_benign_alerts=sum(s.benign_alerts_count for s in self.corpus),
            genuine_vulnerabilities_total=sum(
                s.true_defects_count for s in self.corpus if s.sample_id.startswith("SEC_")
            ),
        )
