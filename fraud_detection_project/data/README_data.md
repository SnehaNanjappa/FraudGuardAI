# Dataset Information

## 1. Synthetic Demo Dataset (Default)
By default, if no external dataset is provided, `src/data_loader.py` generates a clearly labelled **synthetic demo dataset** (`data/synthetic_transactions.csv`) with realistic financial transaction attributes:
- `transaction_id`, `account_id`, `customer_name`, `account_type`, `account_created_at`
- `transaction_amount`, `transaction_time`, `merchant`, `merchant_category`, `location`, `payment_method`
- `is_fraud` (binary label: `0` = Legitimate, `1` = Fraudulent, ~2.5% fraud rate for demonstration)

> **Important:** This synthetic dataset is for educational and interview demonstration purposes only. It does not represent real customer or banking data.

## 2. Optional: ULB / Worldline Credit Card Fraud Dataset
You may also download the public **ULB / Worldline Credit Card Fraud Detection** dataset from Kaggle:
- URL: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- Place `creditcard.csv` in `data/creditcard.csv`.

Note: The ULB dataset contains anonymized PCA features (`V1`–`V28`), `Time`, `Amount`, and `Class`, and does **not** include customer names, merchants, locations, or payment methods.
