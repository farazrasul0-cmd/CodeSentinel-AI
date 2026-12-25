"""Typed Pydantic response models for the Phase 09 read-only research API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class ComponentRunOut(BaseModel):
    stage: str
    run_id: str
    manifest_filename: str
    manifest_sha256: str
    status: str
    code_revision: str
    source_digest: str | None = None
    supersedes_run_id: str | None = None
    source_oof_run_id: str | None = None
    reused_shap_from_run_id: str | None = None
    config_sha256: str
    created_at: str


class CollectionSummaryOut(BaseModel):
    collection_id: str
    collection_version: str
    status: str
    evidence_scope: str
    holdout_excluded: bool
    has_clustering: bool
    manifest_sha256: str
    created_at: str
    description: str
    component_runs: list[ComponentRunOut]


class CollectionsListResponse(BaseModel):
    schema_version: str
    collections: list[CollectionSummaryOut]


class DatasetProvenanceOut(BaseModel):
    dataset_id: str
    dataset_name: str
    openml_id: int
    dataset_version: int
    raw_sha256: str
    raw_row_count: int
    valid_row_count: int
    dev_row_count: int
    dev_positive_count: int
    dev_group_count: int
    holdout_locked_row_count: int
    partition_manifest_git_sha256: str | None = None
    partition_manifest_disk_sha256: str
    protocol_sha256: str
    audit_missing_cells: int | None = None
    audit_repeated_group_rows: int | None = None
    audit_conflicting_groups: int | None = None
    audit_availability_reason: str | None = None


class ProtocolOut(BaseModel):
    protocol_id: str
    protocol_sha256: str
    is_primary: bool
    description: str


class ArtifactDigestOut(BaseModel):
    stage: str
    run_id: str
    relative_path: str
    sha256: str
    byte_size: int


class ProvenanceResponse(BaseModel):
    collection_id: str
    evidence_scope: str
    holdout_excluded: bool
    has_clustering: bool
    component_runs: list[ComponentRunOut]
    datasets: list[DatasetProvenanceOut]
    protocols: list[ProtocolOut]
    artifact_digests: list[ArtifactDigestOut]


class ModelComparisonResponse(BaseModel):
    collection_id: str
    evidence_scope: str
    units: dict[str, str]
    summaries: list[dict[str, Any]]
    protocol_comparison_rq5: list[dict[str, Any]]


class ModelFoldsResponse(BaseModel):
    collection_id: str
    evidence_scope: str
    total: int
    limit: int
    offset: int
    folds: list[dict[str, Any]]


class ClassificationCurvesResponse(BaseModel):
    collection_id: str
    evidence_scope: str
    points: list[dict[str, Any]]


class OofPredictionsResponse(BaseModel):
    collection_id: str
    evidence_scope: str
    total: int
    limit: int
    offset: int
    predictions: list[dict[str, Any]]


class RulesResponse(BaseModel):
    collection_id: str
    evidence_scope: str
    shortlist: list[dict[str, Any]]
    stability: list[dict[str, Any]]
    itemset_parity: list[dict[str, Any]]
    runtime_summary: list[dict[str, Any]]
    fold_evaluations_total: int
    fold_evaluations_limit: int
    fold_evaluations_offset: int
    fold_evaluations: list[dict[str, Any]]


class EffortResponse(BaseModel):
    collection_id: str
    evidence_scope: str
    units: dict[str, Any]
    summaries: list[dict[str, Any]]
    fold_results: list[dict[str, Any]]
    curves: list[dict[str, Any]]
    random_fold_details: list[dict[str, Any]]


class ExplanationsResponse(BaseModel):
    collection_id: str
    evidence_scope: str
    non_causal_note: str
    global_importance: list[dict[str, Any]]
    fold_importance: list[dict[str, Any]]
    local_examples: list[dict[str, Any]]


class ClustersResponse(BaseModel):
    collection_id: str
    evidence_scope: str
    available: bool
    reason: str | None = None
    kmeans_by_k: list[dict[str, Any]]
    kmeans_per_fit: list[dict[str, Any]]
    dbscan_grid: list[dict[str, Any]]
    profiles: list[dict[str, Any]]
    pca_total: int = 0
    pca_coords: list[dict[str, Any]]
    membership_total: int = 0
    memberships: list[dict[str, Any]] = []
