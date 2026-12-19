from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class CurvePoint(BaseModel):
    x: float
    y: float
    threshold: float | None = None


class ThresholdPoint(BaseModel):
    threshold: float
    precision: float
    recall: float
    f1: float
    false_positive_rate: float
    false_negative_rate: float


class ConfusionMatrixBlock(BaseModel):
    tn: int = 0
    fp: int = 0
    fn: int = 0
    tp: int = 0


class ShapFeatureImpact(BaseModel):
    feature: str
    mean_abs_shap: float


class XGBoostEvaluationResponse(BaseModel):
    status: str
    model_name: str = "xgboost"
    generated_at: datetime | None = None
    note: str | None = None
    split_method: str = "temporal"
    train_rows: int = 0
    dataset_rows: int = 0
    positive_rate: float = 0.0
    time_cutoff: float | None = None
    train_time_max: float | None = None
    test_time_min: float | None = None
    threshold: float = 0.7
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    roc_auc: float = 0.0
    pr_auc: float = 0.0
    confusion_matrix: ConfusionMatrixBlock = Field(default_factory=ConfusionMatrixBlock)
    roc_curve: list[CurvePoint] = Field(default_factory=list)
    pr_curve: list[CurvePoint] = Field(default_factory=list)
    threshold_analysis: list[ThresholdPoint] = Field(default_factory=list)
    shap_summary: list[ShapFeatureImpact] = Field(default_factory=list)
