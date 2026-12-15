"""MySQL database connection and parameterized query helpers."""

import logging
import os
from pathlib import Path
from typing import Optional

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import URL, create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

load_dotenv()

logger = logging.getLogger(__name__)


def get_db_url() -> str:
    """Build SQLAlchemy MySQL connection URL from environment variables."""
    user = os.getenv("DB_USER", "root")
    password = os.getenv("DB_PASSWORD", "")
    host = os.getenv("DB_HOST", "localhost")
    port = os.getenv("DB_PORT", "3306")
    database = os.getenv("DB_NAME", "fraud_detection")
    return URL.create(
        "mysql+pymysql", username=user, password=password,
        host=host, port=int(port), database=database,
    ).render_as_string(hide_password=False)


def initialize_schema() -> None:
    """Create the configured database and idempotent tables from sql/schema.sql."""
    host = os.getenv("DB_HOST", "localhost")
    port = int(os.getenv("DB_PORT", "3306"))
    user = os.getenv("DB_USER", "root")
    password = os.getenv("DB_PASSWORD", "")
    database = os.getenv("DB_NAME", "fraud_detection")
    server = create_engine(URL.create(
        "mysql+pymysql", username=user, password=password,
        host=host, port=port,
    ), pool_pre_ping=True)
    try:
        with server.begin() as conn:
            safe_database = database.replace("`", "``")
            conn.execute(text(f"CREATE DATABASE IF NOT EXISTS `{safe_database}`"))
        schema_engine = create_engine(get_db_url(), pool_pre_ping=True)
        try:
            schema_path = Path(__file__).resolve().parent.parent / "sql" / "schema.sql"
            statements = schema_path.read_text(encoding="utf-8").split(";")
            with schema_engine.begin() as conn:
                for statement in statements:
                    statement = statement.strip()
                    if statement and not statement.upper().startswith(("CREATE DATABASE", "USE ")):
                        conn.execute(text(statement))
        finally:
            schema_engine.dispose()
    finally:
        server.dispose()


def get_engine() -> Optional[Engine]:
    """Create and verify a SQLAlchemy engine. Returns None if connection fails."""
    try:
        initialize_schema()
        engine = create_engine(get_db_url(), pool_pre_ping=True)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return engine
    except Exception as exc:
        logger.warning("MySQL connection unavailable: %s", exc)
        return None


def fetch_transactions(engine: Engine, limit: int = 5000) -> pd.DataFrame:
    """Fetch transactions joined with account metadata using a parameterized query."""
    query = text(
        """
        SELECT t.transaction_id, t.account_id, a.customer_name, a.account_type,
               a.account_created_at, t.transaction_amount, t.transaction_time,
               t.merchant, t.merchant_category, t.location, t.payment_method, t.is_fraud
        FROM transactions t
        JOIN accounts a ON t.account_id = a.account_id
        ORDER BY t.transaction_time DESC
        LIMIT :limit
        """
    )
    with engine.connect() as conn:
        return pd.read_sql(query, conn, params={"limit": int(limit)})


def seed_database(engine: Engine, df: pd.DataFrame) -> tuple[int, int]:
    """Insert accounts and transactions into MySQL if tables are empty."""
    with engine.begin() as conn:
        existing_count = conn.execute(text("SELECT COUNT(*) FROM transactions")).scalar() or 0
        if existing_count > 0:
            return 0, 0

        accounts_df = (
            df[["account_id", "customer_name", "account_type", "account_created_at"]]
            .drop_duplicates(subset=["account_id"])
            .copy()
        )
        accounts_df.to_sql("accounts", conn, if_exists="append", index=False)

        txns_df = df[
            [
                "transaction_id",
                "account_id",
                "transaction_amount",
                "transaction_time",
                "merchant",
                "merchant_category",
                "location",
                "payment_method",
                "is_fraud",
            ]
        ].copy()
        txns_df.to_sql("transactions", conn, if_exists="append", index=False)

        return len(accounts_df), len(txns_df)


def save_prediction_and_alert(
    engine: Engine,
    transaction_id: int,
    fraud_probability: float,
    risk_score: float,
    risk_level: str,
    model_name: str,
    create_alert: bool = False,
) -> tuple[int, Optional[int]]:
    """Save a prediction record and optionally create a fraud alert for High-risk cases."""
    with engine.begin() as conn:
        result = conn.execute(
            text(
                """
                INSERT INTO predictions (
                    transaction_id, fraud_probability, risk_score, risk_level, model_name
                ) VALUES (
                    :transaction_id, :fraud_probability, :risk_score, :risk_level, :model_name
                )
                """
            ),
            {
                "transaction_id": int(transaction_id),
                "fraud_probability": round(float(fraud_probability), 5),
                "risk_score": round(float(risk_score), 2),
                "risk_level": str(risk_level),
                "model_name": str(model_name),
            },
        )
        prediction_id = int(result.lastrowid)

        alert_id = None
        if create_alert:
            alert_res = conn.execute(
                text(
                    """
                    INSERT INTO fraud_alerts (prediction_id, alert_status, analyst_note)
                    VALUES (:prediction_id, 'Open', :note)
                    """
                ),
                {
                    "prediction_id": prediction_id,
                    "note": "Auto-flagged for manual review due to High risk score.",
                },
            )
            alert_id = int(alert_res.lastrowid)

        return prediction_id, alert_id


def fetch_alerts(engine: Engine) -> pd.DataFrame:
    """Fetch fraud alerts joined with predictions and transactions."""
    query = text(
        """
        SELECT fa.alert_id, fa.alert_status, fa.analyst_note, fa.created_at, fa.updated_at,
               p.prediction_id, p.fraud_probability, p.risk_score, p.risk_level, p.model_name,
               t.transaction_id, t.account_id, t.transaction_amount, t.transaction_time,
               t.merchant, t.merchant_category, t.location, t.payment_method
        FROM fraud_alerts fa
        JOIN predictions p ON fa.prediction_id = p.prediction_id
        JOIN transactions t ON p.transaction_id = t.transaction_id
        ORDER BY fa.created_at DESC
        """
    )
    with engine.connect() as conn:
        return pd.read_sql(query, conn)


def update_alert_status(
    engine: Engine, alert_id: int, new_status: str, analyst_note: str
) -> None:
    """Update the status and analyst note for a fraud alert."""
    allowed_statuses = {"Open", "Under Review", "Resolved"}
    if new_status not in allowed_statuses:
        raise ValueError(f"Invalid status: {new_status}. Must be one of {allowed_statuses}")

    with engine.begin() as conn:
        conn.execute(
            text(
                """
                UPDATE fraud_alerts
                SET alert_status = :status, analyst_note = :note
                WHERE alert_id = :alert_id
                """
            ),
            {"status": new_status, "note": analyst_note, "alert_id": int(alert_id)},
        )
