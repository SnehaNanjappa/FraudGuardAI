"""Feature engineering and preprocessing pipeline without data leakage."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "transaction_amount",
    "amount_log",
    "hour_of_day",
    "day_of_week",
    "is_night",
    "account_age_days",
]

CATEGORICAL_FEATURES = [
    "merchant_category",
    "location",
    "payment_method",
    "account_type",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create prediction-time features from raw transaction and account fields."""
    data = df.copy()

    txn_time = pd.to_datetime(data["transaction_time"], errors="coerce")
    acc_created = pd.to_datetime(data.get("account_created_at"), errors="coerce")

    data["transaction_amount"] = pd.to_numeric(data["transaction_amount"], errors="coerce").fillna(0.0)
    data["amount_log"] = np.log1p(np.maximum(data["transaction_amount"], 0.0))
    data["hour_of_day"] = txn_time.dt.hour.fillna(12).astype(int)
    data["day_of_week"] = txn_time.dt.dayofweek.fillna(0).astype(int)
    data["is_night"] = data["hour_of_day"].isin([0, 1, 2, 3, 4, 22, 23]).astype(int)

    if acc_created.notna().any():
        age_days = (txn_time - acc_created).dt.days.fillna(365)
        data["account_age_days"] = np.maximum(age_days, 0).astype(int)
    else:
        data["account_age_days"] = 365

    for col in CATEGORICAL_FEATURES:
        if col not in data.columns:
            data[col] = "Unknown"
        data[col] = data[col].fillna("Unknown").astype(str)

    return data[FEATURE_COLUMNS]


def build_preprocessor() -> ColumnTransformer:
    """Build a scikit-learn ColumnTransformer for numeric and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
