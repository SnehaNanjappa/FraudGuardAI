"""Configurable risk scoring and reason generation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RiskThresholds:
    """Configurable demo thresholds for 0-100 risk bands."""

    low_max: float = 30.0
    high_min: float = 70.0


def probability_to_risk_score(probability: float) -> float:
    """Convert fraud probability [0, 1] to a 0-100 risk score."""
    clipped = max(0.0, min(1.0, float(probability)))
    return round(clipped * 100.0, 2)


def assign_risk_band(
    risk_score: float, thresholds: RiskThresholds = RiskThresholds()
) -> str:
    """Assign Low, Medium, or High risk band based on configurable thresholds."""
    if risk_score >= thresholds.high_min:
        return "High"
    if risk_score >= thresholds.low_max:
        return "Medium"
    return "Low"


def build_reason_summary(
    transaction_row: dict, risk_level: str, is_anomaly: bool
) -> list[str]:
    """Generate transparent, model-supported explanation points without inventing claims."""
    reasons: list[str] = []
    amount = float(transaction_row.get("transaction_amount", 0.0))
    hour = int(transaction_row.get("hour_of_day", 12))
    category = str(transaction_row.get("merchant_category", "Unknown"))
    location = str(transaction_row.get("location", "Unknown"))

    if amount >= 15000:
        reasons.append(f"High transaction amount (₹{amount:,.2f}).")
    if hour in {0, 1, 2, 3, 4, 22, 23}:
        reasons.append(f"Late-night transaction hour ({hour:02d}:00).")
    if category in {"Wire Transfer", "Crypto"}:
        reasons.append(f"Higher-risk merchant category ({category}).")
    if location in {"Unknown", "London", "Singapore"}:
        reasons.append(f"Unusual or cross-border location ({location}).")
    if is_anomaly:
        reasons.append("Flagged as statistically unusual by Isolation Forest (anomaly signal only).")

    if not reasons:
        reasons.append(
            f"Transaction attributes align with typical patterns ({risk_level} risk band)."
        )
    return reasons
