"""Inference helper for supervised fraud prediction and unsupervised anomaly detection."""

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.anomaly_detection import predict_anomaly
from src.preprocessing import engineer_features
from src.risk_scoring import (
    RiskThresholds,
    assign_risk_band,
    build_reason_summary,
    probability_to_risk_score,
)

MODELS_DIR = Path("models")


def load_artifacts(models_dir: Path = MODELS_DIR) -> tuple[Any, Any, dict]:
    """Load saved Random Forest pipeline, Isolation Forest, and evaluation metrics."""
    rf_path = models_dir / "fraud_rf_pipeline.joblib"
    iso_path = models_dir / "isolation_forest.joblib"
    metrics_path = models_dir / "metrics.json"

    if not rf_path.exists() or not iso_path.exists():
        raise FileNotFoundError(
            "Model artifacts not found. Run `python -m src.train_model` first."
        )

    pipeline = joblib.load(rf_path)
    iso_forest = joblib.load(iso_path)
    metrics = {}
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)

    return pipeline, iso_forest, metrics


def predict_single_transaction(
    transaction: dict,
    pipeline: Any,
    iso_forest: Any,
    thresholds: RiskThresholds = RiskThresholds(),
) -> dict:
    """Predict fraud probability, risk score/band, anomaly status, and reasons."""
    df_input = pd.DataFrame([transaction])
    X_features = engineer_features(df_input)

    fraud_prob = float(pipeline.predict_proba(X_features)[0, 1])
    risk_score = probability_to_risk_score(fraud_prob)
    risk_level = assign_risk_band(risk_score, thresholds)

    X_transformed = pipeline.named_steps["preprocessor"].transform(X_features)
    is_anomaly, anomaly_score = predict_anomaly(iso_forest, X_transformed)

    enriched_row = X_features.iloc[0].to_dict()
    reasons = build_reason_summary(enriched_row, risk_level, is_anomaly)

    return {
        "fraud_probability": round(fraud_prob, 5),
        "risk_score": risk_score,
        "risk_level": risk_level,
        "is_anomaly": is_anomaly,
        "anomaly_score": anomaly_score,
        "reasons": reasons,
        "recommendation": (
            "Recommend manual analyst review (decision-support only; do not auto-block)."
            if risk_level == "High"
            else "No immediate escalation required."
        ),
    }
