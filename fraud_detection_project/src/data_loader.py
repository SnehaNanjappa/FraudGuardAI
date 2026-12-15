"""Dataset loading and synthetic demo dataset generation."""

import logging
import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_SYNTHETIC_PATH = Path("data/synthetic_transactions.csv")


def generate_synthetic_dataset(
    n_samples: int = 2500, fraud_ratio: float = 0.03, random_state: int = 42
) -> pd.DataFrame:
    """Generate a clearly labelled synthetic financial transaction dataset for demo use."""
    rng = np.random.default_rng(random_state)

    n_accounts = max(80, n_samples // 20)
    account_ids = np.arange(1001, 1001 + n_accounts)
    first_names = ["Aarav", "Priya", "Rohan", "Sneha", "Vikram", "Ananya", "Karan", "Meera", "Arjun", "Divya"]
    last_names = ["Sharma", "Patel", "Verma", "Nair", "Reddy", "Iyer", "Gupta", "Mehta", "Joshi", "Rao"]
    account_types = ["Savings", "Checking", "Credit", "Business"]

    base_time = datetime(2025, 1, 1, 0, 0, 0)
    account_meta = {}
    for acc_id in account_ids:
        name = f"{rng.choice(first_names)} {rng.choice(last_names)}"
        acc_type = str(rng.choice(account_types, p=[0.35, 0.35, 0.20, 0.10]))
        created_at = base_time - timedelta(days=int(rng.integers(30, 1200)))
        account_meta[int(acc_id)] = (name, acc_type, created_at)

    merchants = {
        "Retail": ["Amazon", "Flipkart", "Walmart", "Target", "Reliance Digital"],
        "Travel": ["MakeMyTrip", "IndiGo", "AirIndia", "Uber", "Booking.com"],
        "Food": ["Swiggy", "Zomato", "Starbucks", "McDonald's", "Domino's"],
        "Electronics": ["Apple Store", "Croma", "BestBuy", "Samsung Store"],
        "Wire Transfer": ["GlobalWire", "QuickRemit", "SwiftPay"],
        "Crypto": ["CoinExchange", "BitVault", "CryptoDesk"],
    }
    categories = list(merchants.keys())
    locations = ["Mumbai", "Bengaluru", "Delhi", "Hyderabad", "Pune", "Chennai", "London", "Singapore", "Unknown"]
    payment_methods = ["Credit Card", "Debit Card", "UPI", "Net Banking", "Wire Transfer"]

    n_fraud = int(n_samples * fraud_ratio)
    labels = np.array([1] * n_fraud + [0] * (n_samples - n_fraud))
    rng.shuffle(labels)

    rows = []
    for idx in range(n_samples):
        txn_id = 100001 + idx
        acc_id = int(rng.choice(account_ids))
        cust_name, acc_type, acc_created = account_meta[acc_id]
        is_fraud = int(labels[idx])

        if is_fraud == 1:
            cat = str(rng.choice(["Wire Transfer", "Crypto", "Electronics", "Travel"], p=[0.35, 0.30, 0.20, 0.15]))
            amount = float(np.round(rng.uniform(15000, 95000), 2))
            hour = int(rng.choice([0, 1, 2, 3, 4, 22, 23]))
            loc = str(rng.choice(["Unknown", "London", "Singapore", "Mumbai"], p=[0.40, 0.25, 0.20, 0.15]))
            pm = str(rng.choice(["Wire Transfer", "Credit Card", "Net Banking"], p=[0.45, 0.35, 0.20]))
        else:
            cat = str(rng.choice(categories, p=[0.30, 0.15, 0.30, 0.15, 0.05, 0.05]))
            amount = float(np.round(rng.lognormal(mean=7.2, sigma=0.9), 2))
            amount = min(amount, 45000.0)
            hour = int(rng.integers(7, 23))
            loc = str(rng.choice(locations[:6]))
            pm = str(rng.choice(payment_methods, p=[0.30, 0.25, 0.30, 0.10, 0.05]))

        day_offset = int(rng.integers(0, 180))
        minute = int(rng.integers(0, 60))
        txn_time = base_time + timedelta(days=day_offset, hours=hour, minutes=minute)
        merchant = str(rng.choice(merchants[cat]))

        rows.append(
            {
                "transaction_id": txn_id,
                "account_id": acc_id,
                "customer_name": cust_name,
                "account_type": acc_type,
                "account_created_at": acc_created,
                "transaction_amount": amount,
                "transaction_time": txn_time,
                "merchant": merchant,
                "merchant_category": cat,
                "location": loc,
                "payment_method": pm,
                "is_fraud": is_fraud,
            }
        )

    df = pd.DataFrame(rows)
    return df.sort_values("transaction_time").reset_index(drop=True)


def load_dataset(path: str | Path | None = None) -> pd.DataFrame:
    """Load synthetic demo dataset from disk, or generate and save it if missing."""
    target_path = Path(path) if path else Path(os.getenv("SYNTHETIC_DATA_PATH", DEFAULT_SYNTHETIC_PATH))
    if target_path.exists():
        logger.info("Loading dataset from %s", target_path)
        df = pd.read_csv(target_path, parse_dates=["transaction_time", "account_created_at"])
        return df

    logger.info("Generating synthetic demo dataset at %s", target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_dataset()
    df.to_csv(target_path, index=False)
    return df
