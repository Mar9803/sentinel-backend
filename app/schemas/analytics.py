from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class DatabaseStatus(BaseModel):
    enabled: bool
    connected: bool
    backend: str = "postgresql"


class RiskLevels(BaseModel):
    Safe: int = 0
    Warning: int = 0
    Fraud: int = 0


class DecisionBreakdown(BaseModel):
    PASS: int = 0
    ALERT: int = 0
    BLOCK: int = 0


class ModelActivity(BaseModel):
    model_name: str
    latest_score: float | None = None
    average_score: float | None = None
    samples: int = 0


class SimulationRunSummary(BaseModel):
    run_id: str
    scenario_name: str | None = None
    source: str | None = None
    status: str
    total_events: int = 0
    started_at: datetime
    completed_at: datetime | None = None


class AnalyticsStatsResponse(BaseModel):
    status: str
    engine: str
    alerts_today: int = 0
    total_predictions: int = 0
    blocked_total: int = 0
    risk_levels: RiskLevels = Field(default_factory=RiskLevels)
    decision_breakdown: DecisionBreakdown = Field(default_factory=DecisionBreakdown)
    recent_runs: list[SimulationRunSummary] = Field(default_factory=list)
    model_activity: list[ModelActivity] = Field(default_factory=list)
    database: DatabaseStatus


class RecentPredictionItem(BaseModel):
    transaction_id: str
    user_id: str
    amount: float
    country: str
    decision: str
    final_score: float
    source: str
    scenario_name: str | None = None
    predicted_at: datetime
    triggered_rules: list[str] = Field(default_factory=list)
    models: dict[str, float | None] = Field(default_factory=dict)


class RecentPredictionsResponse(BaseModel):
    items: list[RecentPredictionItem] = Field(default_factory=list)
