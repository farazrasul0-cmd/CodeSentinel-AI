"""Explicit dataset acquisition, offline local import, and integrity verification."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ml_engine.research.data.loaders import parse_arff
from ml_engine.research.data.provenance import (
    SCHEMA_VERSION,
    ProvenanceManifest,
    ResearchPaths,
    compute_md5,
    compute_sha256,
    load_manifest,
    write_manifest,
)
from ml_engine.research.data.registry import DatasetSpec, get_dataset_spec
from ml_engine.research.data.validation import validate_arff_schema


@dataclass(frozen=True)
class VerificationReport:
    """Result of offline integrity and schema verification."""

    dataset_id: str
    openml_id: int
    dataset_version: int
    raw_file_path: Path
    manifest_path: Path
    local_sha256: str
    local_md5: str
    upstream_checksum: str
    row_count: int
    feature_count: int
    verification_status: str


def _validate_openml_metadata(meta: dict[str, Any], spec: DatasetSpec) -> dict[str, Any]:
    desc = meta.get("data_set_description")
    if not isinstance(desc, dict):
        raise TypeError(f"Invalid OpenML metadata payload for '{spec.dataset_id}'")

    actual_id = int(desc.get("id", -1))
    if actual_id != spec.openml_id:
        raise ValueError(
            f"OpenML dataset ID mismatch: expected {spec.openml_id}, got {actual_id}"
        )

    actual_version = int(desc.get("version", -1))
    if actual_version != spec.dataset_version:
        raise ValueError(
            f"OpenML dataset version mismatch for '{spec.dataset_id}': "
            f"expected {spec.dataset_version}, got {actual_version}"
        )

    actual_name = str(desc.get("name", "")).strip().lower()
    if actual_name != spec.dataset_name.lower():
        raise ValueError(
            f"OpenML dataset name mismatch: expected '{spec.dataset_name}', got '{actual_name}'"
        )

    actual_format = str(desc.get("format", "")).strip().upper()
    if actual_format != spec.file_format.upper():
        raise ValueError(
            f"OpenML dataset format mismatch: expected '{spec.file_format}', got '{actual_format}'"
        )

    actual_target = str(desc.get("default_target_attribute", "")).strip()
    if actual_target != spec.expected_target_column:
        raise ValueError(
            f"OpenML default target mismatch for '{spec.dataset_id}': "
            f"expected '{spec.expected_target_column}', got '{actual_target}'"
        )

    return desc


def _commit_bytes_atomically(
    raw_bytes: bytes,
    dest_path: Path,
    force: bool = False,
) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    new_sha = compute_sha256(raw_bytes)

    if dest_path.exists():
        existing_sha = compute_sha256(dest_path.read_bytes())
        if existing_sha == new_sha:
            return
        if not force:
            raise FileExistsError(
                f"Refusing to overwrite existing raw file '{dest_path}' "
                f"(existing sha256={existing_sha}, new sha256={new_sha})."
            )

    tmp_path = dest_path.parent / f".tmp_{dest_path.name}_{uuid.uuid4().hex}.part"
    try:
        tmp_path.write_bytes(raw_bytes)
        tmp_path.replace(dest_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def fetch_dataset(
    dataset_id: str,
    paths: ResearchPaths | None = None,
    force: bool = False,
    timeout: int = 60,
) -> ProvenanceManifest:
    """Download an authentic dataset from OpenML, verify integrity, and save manifest."""
    resolved_paths = paths or ResearchPaths.default()
    spec = get_dataset_spec(dataset_id)

    try:
        with urllib.request.urlopen(spec.metadata_url, timeout=timeout) as resp:
            meta_json = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ConnectionError(
            f"Failed to fetch OpenML metadata for '{spec.dataset_id}' from {spec.metadata_url}: {exc}"
        ) from exc

    desc = _validate_openml_metadata(meta_json, spec)
    download_url = str(desc.get("url") or spec.download_url)
    upstream_md5 = str(desc.get("md5_checksum") or "unknown").strip().lower()
    if spec.expected_md5 and upstream_md5 != spec.expected_md5:
        raise ValueError(
            f"Upstream MD5 mismatch for '{spec.dataset_id}': "
            f"expected {spec.expected_md5}, got {upstream_md5}"
        )

    dest_dir = resolved_paths.raw_dataset_dir(spec.dataset_id)
    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp_download = dest_dir / f".tmp_fetch_{spec.dataset_id}_{uuid.uuid4().hex}.part"

    try:
        with urllib.request.urlopen(download_url, timeout=timeout) as resp:
            raw_bytes = resp.read()
        if not raw_bytes:
            raise ValueError(f"Downloaded empty payload from {download_url}")
        tmp_download.write_bytes(raw_bytes)
        # Validate checksum and schema before committing
        actual_md5 = compute_md5(raw_bytes)
        if upstream_md5 != "unknown" and actual_md5 != upstream_md5:
            raise ValueError(
                f"Downloaded MD5 checksum mismatch for '{spec.dataset_id}': "
                f"expected {upstream_md5}, got {actual_md5}"
            )
        arff = parse_arff(raw_bytes, source_name=download_url)
        validate_arff_schema(arff, spec)

        dest_path = resolved_paths.raw_file_path(spec.dataset_id, spec.original_filename)
        if dest_path.exists():
            existing_sha = compute_sha256(dest_path.read_bytes())
            new_sha = compute_sha256(raw_bytes)
            if existing_sha != new_sha and not force:
                raise FileExistsError(
                    f"Refusing to overwrite existing raw file '{dest_path}' "
                    f"(existing sha256={existing_sha}, new sha256={new_sha})."
                )
            if existing_sha == new_sha:
                tmp_download.unlink(missing_ok=True)
            else:
                tmp_download.replace(dest_path)
        else:
            tmp_download.replace(dest_path)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        tmp_download.unlink(missing_ok=True)
        raise ConnectionError(
            f"Failed to download '{spec.dataset_id}' from {download_url}: {exc}"
        ) from exc
    except Exception:
        tmp_download.unlink(missing_ok=True)
        raise

    manifest = ProvenanceManifest(
        dataset_id=spec.dataset_id,
        openml_id=spec.openml_id,
        dataset_name=spec.dataset_name,
        dataset_version=spec.dataset_version,
        source_provider=spec.source_provider,
        source_url=spec.source_url,
        download_url=download_url,
        original_filename=spec.original_filename,
        file_format=spec.file_format,
        retrieval_timestamp=datetime.now(UTC).isoformat(),
        upstream_checksum=f"md5:{upstream_md5}" if upstream_md5 != "unknown" else "unknown",
        local_md5=compute_md5(raw_bytes),
        local_sha256=compute_sha256(raw_bytes),
        raw_file_size=len(raw_bytes),
        parser_version=arff.parser_version,
        schema_version=SCHEMA_VERSION,
        target_column=spec.expected_target_column,
        positive_class=spec.positive_class,
        feature_names=spec.expected_feature_names,
        feature_count=len(spec.expected_feature_names),
        row_count=len(arff.rows),
        citation=spec.citation,
        license_or_usage_status=str(desc.get("licence") or spec.license_or_usage_status),
        verification_status="verified",
    )
    write_manifest(manifest, resolved_paths.manifest_path(spec.dataset_id))
    return manifest


def import_local_dataset(
    dataset_id: str,
    source_path: Path,
    paths: ResearchPaths | None = None,
    expected_sha256: str | None = None,
    verify_upstream_md5: bool = True,
    force: bool = False,
) -> ProvenanceManifest:
    """Import an offline local ARFF file into immutable raw storage and verify it."""
    resolved_paths = paths or ResearchPaths.default()
    spec = get_dataset_spec(dataset_id)

    if not source_path.exists() or not source_path.is_file():
        raise FileNotFoundError(f"Local dataset file not found: {source_path}")

    raw_bytes = source_path.read_bytes()
    actual_sha256 = compute_sha256(raw_bytes)
    actual_md5 = compute_md5(raw_bytes)

    if expected_sha256 and actual_sha256 != expected_sha256.strip().lower():
        raise ValueError(
            f"SHA-256 mismatch for local import '{source_path}': "
            f"expected {expected_sha256}, got {actual_sha256}"
        )

    if verify_upstream_md5 and spec.expected_md5 and actual_md5 != spec.expected_md5:
        raise ValueError(
            f"Upstream MD5 mismatch for local import '{source_path}' ({spec.dataset_id}): "
            f"expected {spec.expected_md5}, got {actual_md5}"
        )

    arff = parse_arff(raw_bytes, source_name=str(source_path))
    validate_arff_schema(arff, spec)

    dest_path = resolved_paths.raw_file_path(spec.dataset_id, spec.original_filename)
    _commit_bytes_atomically(raw_bytes, dest_path, force=force)

    manifest = ProvenanceManifest(
        dataset_id=spec.dataset_id,
        openml_id=spec.openml_id,
        dataset_name=spec.dataset_name,
        dataset_version=spec.dataset_version,
        source_provider=f"{spec.source_provider} (local_import)",
        source_url=spec.source_url,
        download_url=spec.download_url,
        original_filename=spec.original_filename,
        file_format=spec.file_format,
        retrieval_timestamp=datetime.now(UTC).isoformat(),
        upstream_checksum=f"md5:{spec.expected_md5}" if spec.expected_md5 else "unknown",
        local_md5=actual_md5,
        local_sha256=actual_sha256,
        raw_file_size=len(raw_bytes),
        parser_version=arff.parser_version,
        schema_version=SCHEMA_VERSION,
        target_column=spec.expected_target_column,
        positive_class=spec.positive_class,
        feature_names=spec.expected_feature_names,
        feature_count=len(spec.expected_feature_names),
        row_count=len(arff.rows),
        citation=spec.citation,
        license_or_usage_status=spec.license_or_usage_status,
        verification_status="verified",
    )
    write_manifest(manifest, resolved_paths.manifest_path(spec.dataset_id))
    return manifest


def verify_dataset(
    dataset_id: str,
    paths: ResearchPaths | None = None,
    verify_upstream_md5: bool = True,
) -> VerificationReport:
    """Verify cached raw file integrity, manifest consistency, and schema offline."""
    resolved_paths = paths or ResearchPaths.default()
    spec = get_dataset_spec(dataset_id)
    manifest_path = resolved_paths.manifest_path(spec.dataset_id)
    manifest = load_manifest(manifest_path)

    if manifest.dataset_id != spec.dataset_id:
        raise ValueError(
            f"Manifest dataset_id mismatch: expected '{spec.dataset_id}', got '{manifest.dataset_id}'"
        )
    if manifest.dataset_version != spec.dataset_version:
        raise ValueError(
            f"Manifest version mismatch for '{spec.dataset_id}': "
            f"expected {spec.dataset_version}, got {manifest.dataset_version}"
        )
    if manifest.openml_id != spec.openml_id:
        raise ValueError(
            f"Manifest OpenML ID mismatch for '{spec.dataset_id}': "
            f"expected {spec.openml_id}, got {manifest.openml_id}"
        )

    raw_path = resolved_paths.raw_file_path(spec.dataset_id, manifest.original_filename)
    if not raw_path.exists():
        raise FileNotFoundError(f"Cached raw dataset file missing: {raw_path}")

    raw_bytes = raw_path.read_bytes()
    actual_sha256 = compute_sha256(raw_bytes)
    actual_md5 = compute_md5(raw_bytes)

    if actual_sha256 != manifest.local_sha256:
        raise ValueError(
            f"Corrupted raw file '{raw_path}': SHA-256 mismatch "
            f"(manifest={manifest.local_sha256}, actual={actual_sha256})"
        )
    if len(raw_bytes) != manifest.raw_file_size:
        raise ValueError(
            f"Corrupted raw file '{raw_path}': size mismatch "
            f"(manifest={manifest.raw_file_size}, actual={len(raw_bytes)})"
        )
    if verify_upstream_md5 and spec.expected_md5 and actual_md5 != spec.expected_md5:
        raise ValueError(
            f"Upstream MD5 mismatch for '{raw_path}': "
            f"expected {spec.expected_md5}, got {actual_md5}"
        )

    arff = parse_arff(raw_bytes, source_name=str(raw_path))
    validate_arff_schema(arff, spec)

    if len(arff.rows) != manifest.row_count:
        raise ValueError(
            f"Row count mismatch for '{raw_path}': "
            f"manifest={manifest.row_count}, parsed={len(arff.rows)}"
        )

    return VerificationReport(
        dataset_id=spec.dataset_id,
        openml_id=spec.openml_id,
        dataset_version=spec.dataset_version,
        raw_file_path=raw_path,
        manifest_path=manifest_path,
        local_sha256=actual_sha256,
        local_md5=actual_md5,
        upstream_checksum=manifest.upstream_checksum,
        row_count=len(arff.rows),
        feature_count=len(spec.expected_feature_names),
        verification_status="verified",
    )
