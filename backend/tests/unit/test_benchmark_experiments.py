"""Unit tests for Academic Benchmark Evaluation Engine (RQ1, RQ2, RQ3)."""

from app.benchmarks.corpus import BENCHMARK_CORPUS
from app.benchmarks.evaluator import AcademicBenchmarkEvaluator


def test_academic_benchmark_evaluation_suite():
    evaluator = AcademicBenchmarkEvaluator(BENCHMARK_CORPUS)
    result = evaluator.evaluate_all()

    # 1. General Corpus Integrity
    assert result.total_samples >= 5
    assert result.total_sloc > 100
    assert result.total_ground_truth_defects >= 5

    assert result.evidence_type == "fixture_benchmark"
    assert result.empirical_status == "unavailable"
    assert result.rq1.methods == []
    assert result.rq1.f1_improvement_over_static is None
    assert result.rq1.f1_improvement_over_llm is None
    assert result.total_sloc == 300
    assert result.rq2.evidence_type == "oracle_illustration"
    assert result.rq2.budget_sloc == 60
    assert result.rq2.inspected_sloc == 45
    assert result.rq2.covered_defects == 2
    assert result.rq2.recall_at_top_20_pct_loc == 40
    assert result.rq2.efficiency_multiplier is None
    assert result.rq2.random_baseline_recall_at_20_pct is None
    assert len(result.rq2.pareto_curve) == 6
    assert result.rq3.total_benign_alerts == 1
    assert result.rq3.false_positive_suppression_rate is None
    assert result.rq3.genuine_vulnerabilities_total == 2
    assert result.rq3.genuine_retention_rate is None


def test_changed_labels_only_affect_oracle_and_descriptive_counts():
    from dataclasses import replace

    changed = [replace(BENCHMARK_CORPUS[0], true_defects_count=3), *BENCHMARK_CORPUS[1:]]
    result = AcademicBenchmarkEvaluator(changed).evaluate_all()
    assert result.rq2.recall_at_top_20_pct_loc == 50
    assert result.rq1.methods == []
    assert result.rq3.suppressed_benign_alerts is None
    assert result.rq2.evidence_type == "oracle_illustration"


def test_empty_and_oversized_prefix():
    assert AcademicBenchmarkEvaluator([]).evaluate_rq2().recall_at_top_20_pct_loc is None
    single = AcademicBenchmarkEvaluator(BENCHMARK_CORPUS[:1]).evaluate_rq2()
    assert single.inspected_sloc == single.recall_at_top_20_pct_loc == 0
