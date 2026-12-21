"""Registry of authentic software defect datasets for empirical research."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetSpec:
    """Immutable specification for a registered research dataset."""

    dataset_id: str
    dataset_name: str
    openml_id: int
    dataset_version: int
    source_provider: str
    source_url: str
    metadata_url: str
    features_url: str
    download_url: str
    original_filename: str
    file_format: str
    expected_md5: str
    expected_target_column: str
    expected_feature_names: tuple[str, ...]
    positive_class: str
    citation: str
    license_or_usage_status: str
    prose_discrepancies: tuple[str, ...]


NASA_MCCABE_HALSTEAD_FEATURES: tuple[str, ...] = (
    "loc",
    "v(g)",
    "ev(g)",
    "iv(g)",
    "n",
    "v",
    "l",
    "d",
    "i",
    "e",
    "b",
    "t",
    "lOCode",
    "lOComment",
    "lOBlank",
    "locCodeAndComment",
    "uniq_Op",
    "uniq_Opnd",
    "total_Op",
    "total_Opnd",
    "branchCount",
)

PROMISE_CITATION = (
    "Sayyad Shirabad, J. and Menzies, T.J. (2005) The PROMISE Repository of "
    "Software Engineering Databases. School of Information Technology and "
    "Engineering, University of Ottawa, Canada."
)

DATASET_REGISTRY: dict[str, DatasetSpec] = {
    "kc1": DatasetSpec(
        dataset_id="kc1",
        dataset_name="kc1",
        openml_id=1067,
        dataset_version=1,
        source_provider="OpenML / NASA MDP (PROMISE)",
        source_url="https://www.openml.org/d/1067",
        metadata_url="https://www.openml.org/api/v1/json/data/1067",
        features_url="https://www.openml.org/api/v1/json/data/features/1067",
        download_url="https://openml.org/data/v1/download/53950/kc1.arff",
        original_filename="kc1.arff",
        file_format="ARFF",
        expected_md5="bcc004464934075ecaf54d84e45c427a",
        expected_target_column="defects",
        expected_feature_names=NASA_MCCABE_HALSTEAD_FEATURES,
        positive_class="true",
        citation=PROMISE_CITATION,
        license_or_usage_status="Public (OpenML / NASA MDP PROMISE)",
        prose_discrepancies=(
            (
                "OpenML prose Attribute 22 lists 'problems : {false,true}', whereas "
                "default_target_attribute and the ARFF header use 'defects'."
            ),
            (
                "OpenML prose Attribute 16 lists 'lOCodeAndComment', whereas "
                "the ARFF header and feature metadata use 'locCodeAndComment'."
            ),
        ),
    ),
    "jm1": DatasetSpec(
        dataset_id="jm1",
        dataset_name="jm1",
        openml_id=1053,
        dataset_version=1,
        source_provider="OpenML / NASA MDP (PROMISE)",
        source_url="https://www.openml.org/d/1053",
        metadata_url="https://www.openml.org/api/v1/json/data/1053",
        features_url="https://www.openml.org/api/v1/json/data/features/1053",
        download_url="https://openml.org/data/v1/download/53936/jm1.arff",
        original_filename="jm1.arff",
        file_format="ARFF",
        expected_md5="0c19aefce52ccb955d0de57e4c0fe8bf",
        expected_target_column="defects",
        expected_feature_names=NASA_MCCABE_HALSTEAD_FEATURES,
        positive_class="true",
        citation=PROMISE_CITATION,
        license_or_usage_status="Public (OpenML / NASA MDP PROMISE)",
        prose_discrepancies=(
            (
                "OpenML prose states 'Missing attributes: None', whereas actual "
                "feature metadata and ARFF data contain 5 missing values each in "
                "uniq_Op, uniq_Opnd, total_Op, total_Opnd, and branchCount."
            ),
            (
                "OpenML prose states 'false: 2106 = 19.35%, true: 8779 = 80.65%', "
                "which swaps the actual class counts (8,779 false vs. 2,106 true)."
            ),
            (
                "OpenML prose Attribute 16 lists 'lOCodeAndComment', whereas "
                "the ARFF header and feature metadata use 'locCodeAndComment'."
            ),
        ),
    ),
}


def get_dataset_spec(dataset_id: str) -> DatasetSpec:
    """Return the immutable specification for a dataset ID."""
    key = dataset_id.strip().lower()
    if key not in DATASET_REGISTRY:
        supported = ", ".join(sorted(DATASET_REGISTRY.keys()))
        raise ValueError(f"Unknown dataset '{dataset_id}'. Supported datasets: {supported}")
    return DATASET_REGISTRY[key]
