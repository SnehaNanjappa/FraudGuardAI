"""Unsupervised anomaly detection using Isolation Forest."""

import numpy as np
from sklearn.ensemble import IsolationForest


def train_isolation_forest(
    X_transformed: np.ndarray, contamination: float = 0.03, random_state: int = 42
) -> IsolationForest:
    """Fit an Isolation Forest model on preprocessed features."""
    model = IsolationForest(
        n_estimators=150,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_transformed)
    return model


def predict_anomaly(model: IsolationForest, X_transformed: np.ndarray) -> tuple[bool, float]:
    """Return (is_anomaly, anomaly_score) where lower decision_function = more anomalous."""
    pred = int(model.predict(X_transformed)[0])
    score = float(model.decision_function(X_transformed)[0])
    return pred == -1, round(score, 4)
