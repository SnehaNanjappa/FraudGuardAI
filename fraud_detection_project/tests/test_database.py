"""Unit tests for database URL and status validation."""

import pytest

from src.database import get_db_url, update_alert_status


def test_get_db_url_format(monkeypatch):
    monkeypatch.setenv("DB_USER", "testuser")
    monkeypatch.setenv("DB_PASSWORD", "testpass")
    monkeypatch.setenv("DB_HOST", "localhost")
    monkeypatch.setenv("DB_PORT", "3306")
    monkeypatch.setenv("DB_NAME", "fraud_detection")
    url = get_db_url()
    assert url == "mysql+pymysql://testuser:testpass@localhost:3306/fraud_detection"


def test_update_alert_status_rejects_invalid_status():
    with pytest.raises(ValueError):
        update_alert_status(None, 1, "InvalidStatus", "note")
