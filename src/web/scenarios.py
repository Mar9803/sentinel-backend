"""
One-click lab scenarios for the dashboard.

Each scenario seeds just enough history, then sends one transaction through
FraudWrapper.predict_all(). The lit wall is whoever actually decided.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from src.engine.wrapper import XGB_RISK_THRESHOLD
from src.engine.anomaly_scorer import AE_RISK_THRESHOLD, IF_RISK_THRESHOLD
from src.web.card_data import fraud_catalog, payload_from_row

SCENARIO_ENGINEER = "engineer"
SCENARIO_ZERO_DAY = "zero-day"
SCENARIO_COARSE = "coarse"

SCENARIO_ORDER = (SCENARIO_ENGINEER, SCENARIO_ZERO_DAY, SCENARIO_COARSE)

WALL_RULES = "rules"
WALL_XGB = "xgb"
WALL_AUTOENCODER = "autoencoder"

WALLS = (
    (WALL_RULES, "Rules", "Obvious fraud"),
    (WALL_XGB, "XGBoost", "Known patterns"),
    (WALL_AUTOENCODER, "Autoencoder", "No history"),
)

SENTENCES = {
    WALL_RULES: (
        "Static rules blocked this at once. The models stay off: "
        "an obvious fraud does not need them."
    ),
    WALL_XGB: (
        "XGBoost caught a pattern it has already been shown. "
        "The rules stayed quiet."
    ),
    WALL_AUTOENCODER: (
        "Rules and XGBoost treated this as a normal payment. "
        "The autoencoder stopped it: the shape does not reconstruct."
    ),
    "none": (
        "No wall crossed its line. On this transaction the lab still says legitimate."
    ),
}


def winning_wall(result: dict[str, Any]) -> str:
    """Name the wall that produced the decision. 'none' when nothing fired."""
    rules = result.get("rules") or {}
    models = result.get("models") or {}
    triggered = bool(rules.get("triggered"))
    bypassed = bool(rules.get("ml_bypassed"))

    if bypassed or (triggered and result.get("decision") == "BLOCK" and not models):
        return WALL_RULES

    xgb = models.get("xgb")
    autoencoder = models.get("autoencoder")
    isolation = models.get("isolation_forest")

    if xgb is not None and float(xgb) >= XGB_RISK_THRESHOLD and autoencoder is None:
        return WALL_XGB

    ae_hit = autoencoder is not None and float(autoencoder) >= AE_RISK_THRESHOLD
    if_hit = isolation is not None and float(isolation) >= IF_RISK_THRESHOLD
    xgb_hit = xgb is not None and float(xgb) >= XGB_RISK_THRESHOLD

    if xgb_hit and result.get("decision") == "BLOCK":
        return WALL_XGB
    if (ae_hit or if_hit) and result.get("decision") == "BLOCK":
        return WALL_AUTOENCODER
    if xgb_hit:
        return WALL_XGB
    return "none"


def lab_sentence(kind: str, result: dict[str, Any]) -> str:
    """Frase del muro che ha deciso. Lo zero-day dice la verità se non esiste un miss."""
    winner = winning_wall(result)
    models = result.get("models") or {}
    xgb = models.get("xgb")
    if kind == SCENARIO_ZERO_DAY and winner == WALL_XGB and xgb is not None:
        return (
            f"This is a real fraud from the card file. The lowest score this XGBoost "
            f"gives any fraud in that file is {float(xgb):.2f}, and it still clears the line. "
            "The model was fit on every row, so there is no unseen miss to show yet. "
            "The autoencoder does not get a turn."
        )
    if kind == SCENARIO_ZERO_DAY and winner == "none":
        return (
            "This fraud stayed under the XGBoost line, and the autoencoder did not stop it either."
        )
    return SENTENCES.get(winner, SENTENCES["none"])


def stream_sentence(result: dict[str, Any], *, is_fraud: bool) -> str:
    winner = winning_wall(result)
    if is_fraud and winner == WALL_XGB:
        return SENTENCES[WALL_XGB]
    if is_fraud and winner == WALL_AUTOENCODER:
        return SENTENCES[WALL_AUTOENCODER]
    if is_fraud and winner == WALL_RULES:
        return SENTENCES[WALL_RULES]
    if is_fraud and winner == "none":
        return "This row is fraud in the file, and every wall let it through."
    if not is_fraud and winner == "none":
        return "A legitimate row from the file. No wall crossed its line."
    if not is_fraud and winner == WALL_XGB:
        return "A legitimate row, and XGBoost blocked it. That block is friction, not a saved loss."
    if not is_fraud and winner == WALL_AUTOENCODER:
        return "A legitimate row, and the autoencoder blocked it. That block is friction."
    return SENTENCES.get(winner, SENTENCES["none"])


def build_scenario(kind: str, now: datetime | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return (history seeds, transaction payload) for one lab click."""
    if kind not in SCENARIO_ORDER:
        raise ValueError(f"Unknown scenario: {kind}")

    moment = now or datetime.now(timezone.utc).replace(microsecond=0)
    user_id = f"lab-{kind}-{uuid.uuid4().hex[:8]}"
    transaction_id = f"lab-{uuid.uuid4().hex[:10]}"
    seeds: list[dict[str, Any]] = []

    payload: dict[str, Any] = {
        "transaction_id": transaction_id,
        "user_id": user_id,
        "timestamp": moment,
        "scenario_name": kind,
        "source": "lab",
    }

    if kind == SCENARIO_COARSE:
        seeds.append(
            {
                "transaction_id": f"seed-{user_id}",
                "user_id": user_id,
                "amount": 45.0,
                "country": "IT",
                "timestamp": moment - timedelta(minutes=5),
            }
        )
        payload.update({"amount": 22.0, "country": "SG"})
        return seeds, payload

    catalog = fraud_catalog()
    row = catalog["engineer"] if kind == SCENARIO_ENGINEER else catalog["lowest"]
    payload = payload_from_row(
        row,
        transaction_id=transaction_id,
        user_id=user_id,
        source="card-file",
    )
    payload["scenario_name"] = kind
    payload["timestamp"] = moment.replace(hour=int(row["hour"]) % 24)
    return seeds, payload
