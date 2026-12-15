"""Train and evaluate Random Forest fraud classifier and Isolation Forest anomaly detector."""

import json
import logging
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.anomaly_detection import train_isolation_forest
from src.data_loader import load_dataset
from src.preprocessing import build_preprocessor, engineer_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

MODELS_DIR = Path("models")


def tune_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Select the probability threshold that maximizes F1-score on validation data."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    if len(thresholds) == 0:
        return 0.50
    f1_scores = (2 * precisions[:-1] * recalls[:-1]) / np.maximum(
        precisions[:-1] + recalls[:-1], 1e-9
    )
    best_idx = int(np.argmax(f1_scores))
    return float(np.round(thresholds[best_idx], 4))


def train_and_save(data_path: str | None = None, models_dir: Path = MODELS_DIR) -> dict:
    """Run stratified split, train models, evaluate, and save artifacts."""
    df = load_dataset(data_path)
    X = engineer_features(df)
    y = df["is_fraud"].astype(int).to_numpy()

    # Stratified split: 70% train, 15% validation, 15% test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.1765, stratify=y_train_val, random_state=42
    )

    preprocessor = build_preprocessor()
    rf_classifier = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", rf_classifier),
        ]
    )
    pipeline.fit(X_train, y_train)

    # Threshold tuning on validation set
    val_proba = pipeline.predict_proba(X_val)[:, 1]
    best_threshold = tune_threshold(y_val, val_proba)

    # Evaluate on held-out test set
    test_proba = pipeline.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= best_threshold).astype(int)

    cm = confusion_matrix(y_test, test_pred)
    metrics = {
        "model_name": "RandomForestClassifier (balanced)",
        "dataset_rows": int(len(df)),
        "fraud_rate": round(float(y.mean()), 4),
        "split_method": "Stratified 70/15/15 (train/val/test)",
        "threshold": best_threshold,
        "precision": round(float(precision_score(y_test, test_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, test_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, test_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_test, test_proba)), 4),
        "confusion_matrix": cm.tolist(),
    }

    # Feature importances
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = pipeline.named_steps["classifier"].feature_importances_
    top_features = sorted(
        zip(feature_names, importances), key=lambda x: x[1], reverse=True
    )[:12]
    metrics["top_features"] = [
        {"feature": str(name), "importance": round(float(imp), 4)}
        for name, imp in top_features
    ]

    # Train Isolation Forest on preprocessed training features
    X_train_transformed = pipeline.named_steps["preprocessor"].transform(X_train)
    iso_forest = train_isolation_forest(X_train_transformed, contamination=max(0.01, float(y.mean())))

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, models_dir / "fraud_rf_pipeline.joblib")
    joblib.dump(iso_forest, models_dir / "isolation_forest.joblib")
    with open(models_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    logger.info("Training complete. Test PR-AUC: %.4f, F1: %.4f", metrics["pr_auc"], metrics["f1_score"])
    return metrics


if __name__ == "__main__":
    results = train_and_save()
    print(json.dumps(results, indent=2))
