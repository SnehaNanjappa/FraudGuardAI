"""Unit tests for risk scoring and prediction logic."""

from src.data_loader import generate_synthetic_dataset
from src.predict import predict_single_transaction
from src.preprocessing import build_preprocessor, engineer_features
from src.risk_scoring import RiskThresholds, assign_risk_band, probability_to_risk_score
from src.anomaly_detection import train_isolation_forest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline


def test_risk_score_and_band():
    assert probability_to_risk_score(0.85) == 85.0
    thresholds = RiskThresholds(low_max=30.0, high_min=70.0)
    assert assign_risk_band(15.0, thresholds) == "Low"
    assert assign_risk_band(45.0, thresholds) == "Medium"
    assert assign_risk_band(80.0, thresholds) == "High"


def test_predict_single_transaction_end_to_end():
    df = generate_synthetic_dataset(n_samples=120, fraud_ratio=0.1, random_state=7)
    X = engineer_features(df)
    y = df["is_fraud"].astype(int)

    pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor()),
            ("classifier", RandomForestClassifier(n_estimators=20, random_state=7)),
        ]
    )
    pipeline.fit(X, y)
    X_trans = pipeline.named_steps["preprocessor"].transform(X)
    iso = train_isolation_forest(X_trans, contamination=0.1, random_state=7)

    sample = df.iloc[0].to_dict()
    result = predict_single_transaction(sample, pipeline, iso)
    assert 0.0 <= result["fraud_probability"] <= 1.0
    assert 0.0 <= result["risk_score"] <= 100.0
    assert result["risk_level"] in {"Low", "Medium", "High"}
    assert isinstance(result["is_anomaly"], bool)
    assert len(result["reasons"]) >= 1
