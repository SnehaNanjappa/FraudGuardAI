# AI-Powered Fraud Detection & Financial Risk Analysis

An end-to-end **Python + Machine Learning + MySQL + Streamlit** portfolio project for analyzing financial transactions, scoring fraud risk, detecting anomalies, and managing investigation alerts.

> **Disclaimer:** This is an educational prototype using a clearly labelled synthetic demo dataset. It must **not** be presented as a production banking fraud system or used to block real payments.

---

## Features
- **Overview Dashboard (`app.py`)**: Real-time KPIs (total transactions, flagged transactions, estimated fraud value, database alerts), transaction volume trends, fraud distribution, and top flagged accounts.
- **Transactions (`pages/1_Transactions.py`)**: Search and filter transactions, inspect details, and analyze existing or custom transactions using the **Random Forest** classifier and **Isolation Forest**. High-risk existing transactions can create an `Open` alert in MySQL.
- **Risk Analysis & Model Evaluation (`pages/3_Risk_Analysis.py`)**: Precision, Recall, F1-score, PR-AUC, confusion matrix, feature importances, and class imbalance explanation.
- **Fraud Alerts Queue (`pages/4_Fraud_Alerts.py`)**: View and update alert statuses (`Open`, `Under Review`, `Resolved`) with analyst notes.
- **Settings (`pages/5_Settings.py`)**: Check MySQL and model status and configure session risk score bands.
- **SQL Demonstration (`sql/schema.sql`, `sql/analysis_queries.sql`)**: Normalized MySQL schema (`accounts`, `transactions`, `predictions`, `fraud_alerts`) and analytical queries.

---

## Setup & Installation

### 1. Install Dependencies
```bash
cd E:\fraud_detection_project
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure MySQL (Optional â€” App falls back to local synthetic CSV if MySQL is not running)
1. Set `DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD`, and `DB_NAME` in `.env`.
2. Start MySQL and launch the app. On connection, the app creates the configured database and initializes tables from `sql/schema.sql`; the MySQL user needs permission to create databases. To initialize manually instead, run `mysql -u root -p < sql/schema.sql`.

### 3. Train the Models
```bash
python -m src.train_model
```
This generates `data/synthetic_transactions.csv` (if not present), trains the Random Forest and Isolation Forest models, and saves artifacts to `models/`.

### 4. Run Unit Tests
```bash
pytest -v
```

### 5. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```

---

## Interview Talking Points
- **Why Recall & PR-AUC?** Fraud datasets are heavily imbalanced; accuracy is misleading. Recall measures caught fraud, while PR-AUC summarizes precision/recall trade-offs.
- **Preventing Data Leakage:** `transaction_id`, `account_id`, and `is_fraud` are excluded from model features; `ColumnTransformer` is fit only on training data.
- **Classification vs. Anomaly Detection:** Random Forest learns from historical fraud labels; Isolation Forest flags statistically unusual transactions without labels (anomaly â‰  proof of fraud).
- **Human-in-the-Loop:** Predictions are decision-support signals that recommend manual analyst review rather than auto-blocking payments.


