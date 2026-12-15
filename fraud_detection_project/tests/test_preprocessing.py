"""Unit tests for preprocessing and feature engineering."""

import pandas as pd

from src.preprocessing import FEATURE_COLUMNS, engineer_features


def test_engineer_features_output_columns_and_no_nans():
    df = pd.DataFrame(
        [
            {
                "transaction_id": 1,
                "account_id": 1001,
                "transaction_amount": 2500.0,
                "transaction_time": "2025-03-10 02:15:00",
                "account_created_at": "2024-01-01 00:00:00",
                "merchant_category": "Wire Transfer",
                "location": "London",
                "payment_method": "Credit Card",
                "account_type": "Checking",
                "is_fraud": 1,
            }
        ]
    )
    features = engineer_features(df)
    assert list(features.columns) == FEATURE_COLUMNS
    assert features["is_night"].iloc[0] == 1
    assert features["hour_of_day"].iloc[0] == 2
    assert features.isna().sum().sum() == 0
