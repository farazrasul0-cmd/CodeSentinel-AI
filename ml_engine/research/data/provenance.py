"""Provenance manifest handling and immutable path layout for research datasets."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "research-manifest-v1.0"
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class ResearchPaths:
    """Filesystem layout for research data, manifests, configs, and runs."""

    root: Path

    @classmethod
    def default(cls) -> ResearchPaths:
        return cls(root=DEFAULT_REPO_ROOT / "research")

    @property
    def raw_dir(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def interim_dir(self) -> Path:
        return self.root / "data" / "interim"

    @property
    def manifests_dir(self) -> Path:
        return self.root / "manifests"

    @property
    def configs_dir(self) -> Path:
        return self.root / "configs"

    @property
    def runs_dir(self) -> Path:
        return self.root / "runs"

    def raw_dataset_dir(self, dataset_id: str) -> Path:
        return self.raw_dir / dataset_id.lower()

    def raw_file_path(self, dataset_id: str, filename: str) -> Path:
        return self.raw_dataset_dir(dataset_id) / filename

    def manifest_path(self, dataset_id: str) -> Path:
        return self.manifests_dir / f"{dataset_id.lower()}.manifest.json"

    def interim_dataset_dir(self, dataset_id: str) -> Path:
        return self.interim_dir / dataset_id.lower()


@dataclass(frozen=True)
class ProvenanceManifest:
    """Machine-readable provenance record for an acquired research dataset."""

    dataset_id: str
    openml_id: int
    dataset_name: str
    dataset_version: int
    source_provider: str
    source_url: str
    download_url: str
    original_filename: str
    file_format: str
    retrieval_timestamp: str
    upstream_checksum: str
    local_md5: str
    local_sha256: str
    raw_file_size: int
    parser_version: str
    schema_version: str
    target_column: str
    positive_class: str
    feature_names: tuple[str, ...]
    feature_count: int
    row_count: int
    citation: str
    license_or_usage_status: str
    verification_status: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["feature_names"] = list(self.feature_names)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProvenanceManifest:
        required_keys = {
            "dataset_id",
            "openml_id",
            "dataset_name",
            "dataset_version",
            "source_provider",
            "source_url",
            "download_url",
            "original_filename",
            "file_format",
            "retrieval_timestamp",
            "upstream_checksum",
            "local_md5",
            "local_sha256",
            "raw_file_size",
            "parser_version",
            "schema_version",
            "target_column",
            "positive_class",
            "feature_names",
            "feature_count",
            "row_count",
            "citation",
            "license_or_usage_status",
            "verification_status",
        }
        missing = sorted(required_keys - set(data.keys()))
        if missing:
            raise ValueError(f"Manifest missing required fields: {', '.join(missing)}")
        return cls(
            dataset_id=str(data["dataset_id"]),
            openml_id=int(data["openml_id"]),
            dataset_name=str(data["dataset_name"]),
            dataset_version=int(data["dataset_version"]),
            source_provider=str(data["source_provider"]),
            source_url=str(data["source_url"]),
            download_url=str(data["download_url"]),
            original_filename=str(data["original_filename"]),
            file_format=str(data["file_format"]),
            retrieval_timestamp=str(data["retrieval_timestamp"]),
            upstream_checksum=str(data["upstream_checksum"]),
            local_md5=str(data["local_md5"]),
            local_sha256=str(data["local_sha256"]),
            raw_file_size=int(data["raw_file_size"]),
            parser_version=str(data["parser_version"]),
            schema_version=str(data["schema_version"]),
            target_column=str(data["target_column"]),
            positive_class=str(data["positive_class"]),
            feature_names=tuple(str(x) for x in data["feature_names"]),
            feature_count=int(data["feature_count"]),
            row_count=int(data["row_count"]),
            citation=str(data["citation"]),
            license_or_usage_status=str(data["license_or_usage_status"]),
            verification_status=str(data["verification_status"]),
        )


def compute_sha256(data: bytes) -> str:
    """Compute lowercase hexadecimal SHA-256 digest."""
    return hashlib.sha256(data).hexdigest()


def compute_md5(data: bytes) -> str:
    """Compute lowercase hexadecimal MD5 digest (for OpenML upstream parity)."""
    return hashlib.md5(data).hexdigest()


def write_manifest(manifest: ProvenanceManifest, path: Path) -> None:
    """Write a provenance manifest deterministically as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest.to_dict(), indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )


def load_manifest(path: Path) -> ProvenanceManifest:
    """Load and validate a provenance manifest from JSON."""
    if not path.exists():
        raise FileNotFoundError(f"Provenance manifest not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Invalid manifest JSON structure in {path}")
    return ProvenanceManifest.from_dict(raw)
