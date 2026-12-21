"""Schema, target label, and numeric feature validation for research datasets."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ml_engine.research.data.loaders import ArffDataset
from ml_engine.research.data.registry import DatasetSpec

TRUE_LABELS = frozenset({"true", "1", "yes"})
FALSE_LABELS = frozenset({"false", "0", "no"})
MISSING_TOKENS = frozenset({"", "?", "na", "nan", "null", "none"})


@dataclass(frozen=True)
class ValidatedRow:
    """A single observation with normalized target and parsed numeric features."""

    source_row_index: int
    row_id: str
    raw_target: str
    target: int
    features: tuple[float | None, ...]
    invalid_numeric_fields: tuple[str, ...]
    infinite_fields: tuple[str, ...]
    negative_fields: tuple[str, ...]


@dataclass(frozen=True)
class QuarantinedRow:
    """An excluded observation with documented quarantine reason."""

    source_row_index: int
    row_id: str
    raw_target: str
    reason: str


@dataclass(frozen=True)
class ValidationResult:
    """Complete validation outcome accounting for every input row."""

    dataset_id: str
    feature_names: tuple[str, ...]
    target_column: str
    total_rows: int
    valid_rows: tuple[ValidatedRow, ...]
    quarantined_rows: tuple[QuarantinedRow, ...]
    raw_true_count: int
    raw_false_count: int
    normalized_positive_count: int
    normalized_negative_count: int
    invalid_numeric_counts: dict[str, int]
    infinite_counts: dict[str, int]
    negative_value_counts: dict[str, int]


def validate_arff_schema(arff: ArffDataset, spec: DatasetSpec) -> None:
    """Validate that ARFF attributes match the registered DatasetSpec exactly."""
    attr_names = arff.attribute_names
    if spec.expected_target_column not in attr_names:
        raise ValueError(
            f"Missing expected target column '{spec.expected_target_column}' "
            f"in dataset '{spec.dataset_id}'. Found: {list(attr_names)}"
        )

    predictor_names = tuple(name for name in attr_names if name != spec.expected_target_column)
    if predictor_names != spec.expected_feature_names:
        missing = [f for f in spec.expected_feature_names if f not in predictor_names]
        unexpected = [f for f in predictor_names if f not in spec.expected_feature_names]
        raise ValueError(
            f"Feature schema mismatch for '{spec.dataset_id}': "
            f"missing={missing}, unexpected={unexpected}"
        )


def normalize_target_label(raw_value: str) -> int | None:
    """Explicitly map boolean defect labels to 0/1 without Python truthiness.

    Returns:
        1 for true/1/yes, 0 for false/0/no, None for missing tokens.
    Raises:
        ValueError for any unsupported non-missing target token.
    """
    token = raw_value.strip().lower()
    if token in MISSING_TOKENS:
        return None
    if token in TRUE_LABELS:
        return 1
    if token in FALSE_LABELS:
        return 0
    raise ValueError(f"Unsupported target label value: {raw_value!r}")


def make_row_id(dataset_id: str, dataset_version: int, source_row_index: int) -> str:
    """Construct a deterministic source-preserving row identifier (1-based index)."""
    return f"{dataset_id.lower()}:v{dataset_version}:row:{source_row_index:06d}"


def validate_dataset_rows(arff: ArffDataset, spec: DatasetSpec) -> ValidationResult:
    """Validate schema, target labels, and numeric predictors across all rows."""
    validate_arff_schema(arff, spec)

    attr_names = arff.attribute_names
    target_idx = attr_names.index(spec.expected_target_column)
    feature_indices = [attr_names.index(name) for name in spec.expected_feature_names]
    feature_names = spec.expected_feature_names

    valid_rows: list[ValidatedRow] = []
    quarantined_rows: list[QuarantinedRow] = []

    raw_true_count = 0
    raw_false_count = 0
    invalid_numeric_counts = {name: 0 for name in feature_names}
    infinite_counts = {name: 0 for name in feature_names}
    negative_value_counts = {name: 0 for name in feature_names}

    for row_idx, raw_row in enumerate(arff.rows, start=1):
        row_id = make_row_id(spec.dataset_id, spec.dataset_version, row_idx)
        raw_target = raw_row[target_idx]
        normalized_target = normalize_target_label(raw_target)
        if normalized_target is None:
            quarantined_rows.append(
                QuarantinedRow(
                    source_row_index=row_idx,
                    row_id=row_id,
                    raw_target=raw_target,
                    reason="missing_target",
                )
            )
            continue

        if normalized_target == 1:
            raw_true_count += 1
        else:
            raw_false_count += 1

        parsed_features: list[float | None] = []
        row_invalid_fields: list[str] = []
        row_infinite_fields: list[str] = []
        row_negative_fields: list[str] = []

        for feat_name, col_idx in zip(feature_names, feature_indices, strict=True):
            raw_cell = raw_row[col_idx]
            token = raw_cell.strip()
            if token.lower() in MISSING_TOKENS:
                parsed_features.append(None)
                continue
            try:
                val = float(token)
            except ValueError:
                invalid_numeric_counts[feat_name] += 1
                row_invalid_fields.append(feat_name)
                parsed_features.append(None)
                continue

            if math.isnan(val) or math.isinf(val):
                infinite_counts[feat_name] += 1
                row_infinite_fields.append(feat_name)
                parsed_features.append(None)
                continue

            if val < 0.0:
                negative_value_counts[feat_name] += 1
                row_negative_fields.append(feat_name)

            parsed_features.append(0.0 if val == 0.0 else val)

        valid_rows.append(
            ValidatedRow(
                source_row_index=row_idx,
                row_id=row_id,
                raw_target=raw_target,
                target=normalized_target,
                features=tuple(parsed_features),
                invalid_numeric_fields=tuple(row_invalid_fields),
                infinite_fields=tuple(row_infinite_fields),
                negative_fields=tuple(row_negative_fields),
            )
        )

    normalized_positive_count = sum(1 for r in valid_rows if r.target == 1)
    normalized_negative_count = sum(1 for r in valid_rows if r.target == 0)

    if len(valid_rows) + len(quarantined_rows) != len(arff.rows):
        raise AssertionError("Row accounting mismatch during validation")
    if normalized_positive_count != raw_true_count or normalized_negative_count != raw_false_count:
        raise AssertionError("Class count consistency check failed after normalization")

    return ValidationResult(
        dataset_id=spec.dataset_id,
        feature_names=feature_names,
        target_column=spec.expected_target_column,
        total_rows=len(arff.rows),
        valid_rows=tuple(valid_rows),
        quarantined_rows=tuple(quarantined_rows),
        raw_true_count=raw_true_count,
        raw_false_count=raw_false_count,
        normalized_positive_count=normalized_positive_count,
        normalized_negative_count=normalized_negative_count,
        invalid_numeric_counts=invalid_numeric_counts,
        infinite_counts=infinite_counts,
        negative_value_counts=negative_value_counts,
    )
