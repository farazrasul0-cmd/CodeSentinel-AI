"""Explicit synthetic demo training only. Never replaces the shipped model."""

from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from ml_engine.data.nasa_promise_dataset import (
    FEATURE_NAMES,
    generate_benchmark_dataset,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "serialized" / "demo"
OUTPUT_MODEL_FILE = OUTPUT_DIR / "rf-demo-2500-v1.joblib"


def train_defect_model() -> dict[str, float]:
    """Trains and serializes the defect prediction model, returning test metrics."""
    if OUTPUT_MODEL_FILE.exists():
        raise FileExistsError(OUTPUT_MODEL_FILE)
    print("Generating synthetic demo data...")
    data = generate_benchmark_dataset(
        n_samples=2500, defect_ratio=0.18, random_state=42
    )

    X_train, X_test, y_train, y_test = train_test_split(
        data.X, data.y, test_size=0.25, random_state=42, stratify=data.y
    )

    print(f"Dataset split: {len(X_train)} train samples, {len(X_test)} test samples.")
    print("Training Random Forest defect classifier...")

    clf = RandomForestClassifier(
        n_estimators=120,
        max_depth=8,
        min_samples_split=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    # Evaluation
    y_pred_proba = clf.predict_proba(X_test)[:, 1]
    y_pred = clf.predict(X_test)

    roc_auc = float(roc_auc_score(y_test, y_pred_proba))
    ap = float(average_precision_score(y_test, y_pred_proba))
    f1 = float(f1_score(y_test, y_pred))

    print("\n--- Synthetic demo evaluation ---")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"Average precision:  {ap:.4f}")
    print(f"F1:      {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Clean", "Defective"]))

    # Serialize
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_MODEL_FILE.open("xb") as stream:
        joblib.dump(
            {
                "model": clf,
                "version": "rf-demo-2500-v1",
                "feature_names": FEATURE_NAMES,
                "metrics": {"roc_auc": roc_auc, "ap": ap, "f1": f1},
                "evidence_type": data.evidence_type,
                "source": data.source,
                "training_timestamp": datetime.now(UTC).isoformat(),
                "training_libraries": {
                    k: version(k) for k in ("numpy", "scikit-learn", "joblib")
                },
                "seed": 42,
                "generated_rows": len(data.y),
                "training_rows": len(y_train),
            },
            stream,
        )
    print(f"Model saved successfully to {OUTPUT_MODEL_FILE}")

    return {"roc_auc": roc_auc, "ap": ap, "f1": f1}


if __name__ == "__main__":
    train_defect_model()
