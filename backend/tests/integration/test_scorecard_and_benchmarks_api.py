"""Integration tests for Scorecard and Benchmark REST Endpoints."""

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.domain.enums import FindingCategory, FindingSeverity, JobStatus
from app.infrastructure.db.models.analysis_job import AnalysisJob
from app.infrastructure.db.models.analysis_report import AnalysisReport
from app.infrastructure.db.models.file_metric import FileMetric
from app.infrastructure.db.models.issue import Issue
from app.infrastructure.db.models.repository import Repository


@pytest.mark.asyncio
async def test_benchmark_experiments_endpoint(async_client: AsyncClient):
    res = await async_client.get("/api/v1/benchmarks/experiments")
    assert res.status_code == 200
    data = res.json()
    assert data["total_samples"] >= 5
    assert data["rq1"]["f1_improvement_over_static"] is None
    assert data["empirical_status"] == "unavailable"
    assert data["rq2"]["evidence_type"] == "oracle_illustration"
    assert data["rq2"]["recall_at_top_20_pct_loc"] == 40.0
    assert data["rq3"]["false_positive_suppression_rate"] is None


@pytest.mark.asyncio
async def test_benchmark_corpus_endpoint(async_client: AsyncClient):
    res = await async_client.get("/api/v1/benchmarks/corpus")
    assert res.status_code == 200
    data = res.json()
    assert len(data) >= 5
    assert any(s["sample_id"] == "SEC_01_SQLI_CMD" for s in data)


@pytest.mark.asyncio
async def test_report_scorecard_endpoint(
    async_client: AsyncClient, db_session: AsyncSession
):
    # 1. Seed dummy repo, job, report, file metrics, issues
    repo = Repository(
        name="Scorecard Test Repo",
        url="https://github.com/example/scorecard-test.git",
        default_branch="main",
    )
    db_session.add(repo)
    await db_session.flush()

    job = AnalysisJob(
        repository_id=repo.id,
        status=JobStatus.COMPLETED,
        current_stage="COMPLETED",
        progress_percent=100.0,
    )
    db_session.add(job)
    await db_session.flush()

    report = AnalysisReport(
        job_id=job.id,
        overall_score=85.0,
        maintainability_score=80.0,
        security_score=90.0,
        testing_score=75.0,
        architecture_score=85.0,
        total_files=2,
        total_lines_of_code=150,
        technical_debt_minutes=30,
        summary_metadata={"circular_dependencies": []},
    )
    db_session.add(report)
    await db_session.flush()

    metric = FileMetric(
        report_id=report.id,
        file_path="src/main.py",
        sloc=100,
        cyclomatic_complexity=4,
        cognitive_complexity=3,
        maintainability_index=88.0,
        function_count=4,
        class_count=1,
    )
    issue = Issue(
        report_id=report.id,
        rule_id="SEC-01",
        category=FindingCategory.SECURITY,
        severity=FindingSeverity.LOW,
        file_path="src/main.py",
        line_start=10,
        line_end=11,
        title="Minor Sec Finding",
        description="Minor detail",
    )
    db_session.add(metric)
    db_session.add(issue)
    await db_session.commit()

    # 2. Query Scorecard endpoint
    res = await async_client.get(f"/api/v1/reports/{report.id}/scorecard")
    assert res.status_code == 200
    scorecard = res.json()
    assert scorecard["report_id"] == report.id
    assert scorecard["stored_version"] == "unverified_legacy"
    assert scorecard["overall_score"] > 0
    assert scorecard["grade"] in ("A", "B", "C", "D", "F")
    assert len(scorecard["radar_data"]) == 5
    assert len(scorecard["pillars"]) == 4

    # 3. Query Repository Trends endpoint
    trend_res = await async_client.get(f"/api/v1/repositories/{repo.id}/trends")
    assert trend_res.status_code == 200
    trend_data = trend_res.json()
    assert trend_data["repository_id"] == repo.id
    assert len(trend_data["points"]) == 1
    assert trend_data["points"][0]["report_id"] == report.id


async def test_local_scan_matches_scorecard_and_labeled_exports(async_client, db_session):
    from pathlib import Path

    from app.services.ingestion_service import IngestionService
    from app.services.scoring_service import ScoringService

    root = Path(__file__).resolve().parents[3] / "fixtures" / "static_samples"
    repo = Repository(name="local", url=str(root), default_branch="main")
    db_session.add(repo)
    await db_session.flush()
    job = AnalysisJob(repository_id=repo.id, branch="main", status=JobStatus.QUEUED)
    db_session.add(job)
    await db_session.commit()
    report = await IngestionService(db_session).run_pipeline(job.id)
    url = f"/api/v1/reports/{report.id}"
    stored = (await async_client.get(url)).json()
    card = (await async_client.get(url + "/scorecard")).json()
    assert stored["evidence_type"] == "heuristic_estimate"
    for prediction in stored["defect_predictions"]:
        shap = prediction["shap_factors"]
        reconstructed = shap["base_value"] + sum(f["shap_value"] for f in shap["factors"])
        assert reconstructed == pytest.approx(shap["raw_model_score"], abs=0.00051)
    assert stored["total_files"] == len(stored["defect_predictions"]) == 7
    assert card["model_provenance"]["evidence_type"] == "synthetic_demo"
    assert card["stored_version"] == card["scoring_version"] == ScoringService.VERSION
    assert stored["overall_score"] == card["overall_score"] == 51.7
    for pillar in card["pillars"]:
        assert stored[pillar["name"].lower() + "_score"] == pillar["score"]
    for fmt in ("markdown", "html", "sarif"):
        response = await async_client.get(url + "/export/" + fmt)
        assert response.status_code == 200
        assert "synthetic_demo" in response.text and "Heuristic estimate" in response.text
        if fmt == "sarif":
            assert len(response.json()["runs"][0]["results"]) == 9
        else:
            assert "51.7" in response.text
