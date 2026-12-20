from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from src.engine.wrapper import FraudWrapper, XGB_RISK_THRESHOLD
from src.web.scenarios import (
    SCENARIO_COARSE,
    SCENARIO_ENGINEER,
    SCENARIO_ZERO_DAY,
    build_scenario,
    winning_wall,
)

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "lab_catalog.json"
NOW = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def lab_catalog(monkeypatch) -> dict:
    raw = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    catalog = {
        "engineer": pd.Series(raw["engineer"]),
        "lowest": pd.Series(raw["lowest"]),
        "lowest_score": raw["lowest_score"],
        "highest_score": raw["highest_score"],
    }
    monkeypatch.setattr("src.web.scenarios.fraud_catalog", lambda: catalog)
    return catalog


def _run(kind: str) -> dict:
    wrapper = FraudWrapper()
    seeds, payload = build_scenario(kind, now=NOW)
    for seed in seeds:
        wrapper._store.seed_transaction(**seed)
    clean = {key: value for key, value in payload.items() if not str(key).startswith("_")}
    result = wrapper.predict_all(clean)
    from src.web import card_data

    assert card_data._FRAME is None
    return result


def test_lab_coarse_scenario_is_blocked_by_rules() -> None:
    result = _run(SCENARIO_COARSE)

    assert result["decision"] == "BLOCK"
    assert result["rules"]["ml_bypassed"] is True
    assert "impossible_travel" in result["rules"]["triggered"]
    assert result["models"] is None
    assert winning_wall(result) == "rules"


def test_lab_engineer_scenario_is_blocked_by_xgboost(lab_catalog) -> None:
    result = _run(SCENARIO_ENGINEER)

    assert result["rules"]["triggered"] == []
    assert result["rules"]["ml_bypassed"] is False
    assert result["models"]["xgb"] >= XGB_RISK_THRESHOLD
    assert result["models"]["autoencoder"] is None
    assert result["decision"] == "BLOCK"
    assert winning_wall(result) == "xgb"
    assert lab_catalog["highest_score"] >= XGB_RISK_THRESHOLD


def test_lab_zero_day_scenario_is_missed_by_xgboost_and_stopped_later(lab_catalog) -> None:
    result = _run(SCENARIO_ZERO_DAY)

    assert result["rules"]["triggered"] == []
    assert result["rules"]["ml_bypassed"] is False
    assert result["models"]["xgb"] < XGB_RISK_THRESHOLD
    anomaly = max(
        float(result["models"]["isolation_forest"] or 0.0),
        float(result["models"]["autoencoder"] or 0.0),
    )
    assert anomaly >= 0.7
    assert result["decision"] == "BLOCK"
    assert winning_wall(result) == "autoencoder"
    assert lab_catalog["lowest_score"] < XGB_RISK_THRESHOLD
