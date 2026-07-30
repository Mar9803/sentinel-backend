from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class SimulationRunCreateRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    scenario_name: str = Field(..., min_length=1, examples=["zero-day-attack"])
    source: str = Field(default="simulator", min_length=1, examples=["python-simulator"])
    notes: str | None = None


class SimulationRunCompleteRequest(BaseModel):
    total_events: int | None = Field(default=None, ge=0)


class SimulationRunResponse(BaseModel):
    run_id: str
    scenario_name: str | None = None
    source: str | None = None
    status: str
    total_events: int = 0
    started_at: datetime
    completed_at: datetime | None = None
