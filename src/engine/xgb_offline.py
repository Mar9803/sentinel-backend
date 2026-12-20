"""
Training e valutazione offline di XGBoost con split temporale.

Il modello e lo scaler vedono solo le transazioni con Time precedente al cutoff.
Le metriche usano la soglia live del Secondo Muro.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.engine.wrapper import XGB_RISK_THRESHOLD

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "creditcard.csv"
MODEL_PATH = ROOT / "models" / "xgb_sentinel_v1.pkl"
OUTPUT_PATH = ROOT / "models" / "xgb_evaluation_v1.json"

V_COLS = [f"V{i}" for i in range(1, 29)]
FEATURE_COLUMNS = V_COLS + ["Amount", "hour"]
TRAIN_FRACTION = 0.8
SHAP_SAMPLE_SIZE = 300
SPLIT_METHOD = "temporal"


def load_card_frame(path: Path = DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    frame = pd.read_csv(path)
    frame["hour"] = (frame["Time"] // 3600) % 24
    return frame


def temporal_split(
    frame: pd.DataFrame,
    train_fraction: float = TRAIN_FRACTION,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Train = Time strettamente precedente al cutoff. Test = Time dal cutoff in poi."""
    if "Time" not in frame.columns:
        raise ValueError("Temporal split requires a Time column")
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1")

    ordered = frame.sort_values("Time", kind="mergesort").reset_index(drop=True)
    raw_index = int(len(ordered) * train_fraction)
    raw_index = min(max(raw_index, 1), len(ordered) - 1)
    cutoff = float(ordered.loc[raw_index, "Time"])

    train = ordered.loc[ordered["Time"] < cutoff].copy()
    test = ordered.loc[ordered["Time"] >= cutoff].copy()
    if train.empty or test.empty:
        raise ValueError("Temporal split produced an empty train or test side")
    if float(train["Time"].max()) >= float(test["Time"].min()):
        raise ValueError("Temporal split leaked Time across train and test")
    if int((train["Class"] == 1).sum()) == 0 or int((test["Class"] == 1).sum()) == 0:
        raise ValueError("Temporal split must keep fraud rows on both sides")
    return train, test, cutoff


def build_pipeline(scale_pos_weight: float) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[("num", StandardScaler(), FEATURE_COLUMNS)],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                XGBClassifier(
                    scale_pos_weight=scale_pos_weight,
                    max_depth=6,
                    n_estimators=120,
                    learning_rate=0.1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    eval_metric="logloss",
                ),
            ),
        ]
    )


def fit_pipeline(train: pd.DataFrame) -> tuple[Pipeline, dict[str, Any]]:
    y_train = train["Class"]
    negatives = int((y_train == 0).sum())
    positives = int((y_train == 1).sum())
    if positives == 0:
        raise ValueError("Training split has no fraud rows")
    scale_pos_weight = negatives / positives
    pipeline = build_pipeline(scale_pos_weight)
    pipeline.fit(train[FEATURE_COLUMNS], y_train)

    scaler = pipeline.named_steps["preprocessor"].named_transformers_["num"]
    seen = int(getattr(scaler, "n_samples_seen_", 0))
    if seen != len(train):
        raise ValueError(
            f"Scaler saw {seen} rows; expected only the {len(train)} training rows"
        )

    split_meta = {
        "method": SPLIT_METHOD,
        "train_fraction": TRAIN_FRACTION,
        "train_rows": int(len(train)),
        "test_rows": None,
        "time_cutoff": None,
        "train_time_max": float(train["Time"].max()),
        "scale_pos_weight": round(float(scale_pos_weight), 6),
        "scaler_samples_seen": seen,
    }
    return pipeline, split_meta


def save_model(
    pipeline: Pipeline,
    split_meta: dict[str, Any],
    path: Path = MODEL_PATH,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "feature_columns": FEATURE_COLUMNS,
            "model_type": "xgboost",
            "live_threshold": XGB_RISK_THRESHOLD,
            "split": split_meta,
        },
        path,
    )


def load_pipeline(path: Path = MODEL_PATH) -> tuple[Pipeline, list[str], dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    artifact = joblib.load(path)
    if isinstance(artifact, dict):
        pipeline = artifact["pipeline"]
        feature_columns = artifact.get("feature_columns") or FEATURE_COLUMNS
        split_meta = artifact.get("split") or {}
        return pipeline, list(feature_columns), split_meta
    return artifact, FEATURE_COLUMNS, {}


def _fraud_class_index(classifier) -> int:
    classes = getattr(classifier, "classes_", None)
    if classes is None:
        return 1
    indexes = np.where(classes == 1)[0]
    return int(indexes[0]) if len(indexes) else 1


def _safe_ratio(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _downsample_points(points: list[dict], max_points: int = 400) -> list[dict]:
    if len(points) <= max_points:
        return points

    xs = np.array([float(point["x"]) for point in points], dtype=float)
    ys = np.array([float(point["y"]) for point in points], dtype=float)
    segment = np.hypot(np.diff(xs), np.diff(ys))
    distance = np.concatenate([[0.0], np.cumsum(segment)])
    if float(distance[-1]) <= 0.0:
        return [points[0], points[-1]]

    targets = np.linspace(0.0, float(distance[-1]), max_points)
    indexes = np.clip(np.searchsorted(distance, targets, side="left"), 0, len(points) - 1)
    kept: list[dict] = []
    seen: set[int] = set()
    for index in indexes:
        position = int(index)
        if position not in seen:
            kept.append(points[position])
            seen.add(position)
    if kept[-1] is not points[-1]:
        kept.append(points[-1])
    return kept


def _curve_to_points(x_values, y_values, thresholds=None) -> list[dict]:
    points = []
    threshold_values = thresholds if thresholds is not None else [None] * len(x_values)
    for x, y, threshold in zip(x_values, y_values, threshold_values):
        point = {"x": round(float(x), 6), "y": round(float(y), 6)}
        if threshold is not None and np.isfinite(threshold):
            point["threshold"] = round(float(threshold), 6)
        points.append(point)
    return points


def _threshold_analysis(y_true: pd.Series, y_score: np.ndarray) -> list[dict]:
    rows = []
    for threshold in np.linspace(0.05, 0.95, 19):
        y_pred = (y_score >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        rows.append(
            {
                "threshold": round(float(threshold), 2),
                "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
                "false_positive_rate": round(_safe_ratio(int(fp), int(fp + tn)), 4),
                "false_negative_rate": round(_safe_ratio(int(fn), int(fn + tp)), 4),
            }
        )
    return rows


def _top_shap_features(pipeline: Pipeline, X_eval: pd.DataFrame) -> list[dict]:
    import shap

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    sample_size = min(SHAP_SAMPLE_SIZE, len(X_eval))
    sample = X_eval.sample(n=sample_size, random_state=42)
    transformed = preprocessor.transform(sample)
    feature_names = preprocessor.get_feature_names_out()

    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(transformed)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    mean_abs = np.abs(np.asarray(shap_values)).mean(axis=0)
    ranking = sorted(zip(feature_names, mean_abs), key=lambda item: item[1], reverse=True)[:10]
    return [
        {"feature": str(name).replace("num__", ""), "mean_abs_shap": round(float(score), 6)}
        for name, score in ranking
    ]


def evaluate_pipeline(
    pipeline: Pipeline,
    test: pd.DataFrame,
    *,
    feature_columns: list[str],
    split_meta: dict[str, Any],
    threshold: float = XGB_RISK_THRESHOLD,
) -> dict[str, Any]:
    X_test = test[feature_columns]
    y_test = test["Class"]
    probabilities = pipeline.predict_proba(X_test)
    class_index = _fraud_class_index(pipeline.named_steps["classifier"])
    y_score = probabilities[:, class_index]

    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    roc_fpr, roc_tpr, roc_thresholds = roc_curve(y_test, y_score)
    pr_precision, pr_recall, pr_thresholds = precision_recall_curve(y_test, y_score)

    return {
        "status": "ready",
        "model_name": "xgboost",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split_method": split_meta.get("method", SPLIT_METHOD),
        "train_rows": int(split_meta.get("train_rows") or 0),
        "dataset_rows": int(len(X_test)),
        "positive_rate": round(float(y_test.mean()), 6),
        "time_cutoff": split_meta.get("time_cutoff"),
        "train_time_max": split_meta.get("train_time_max"),
        "test_time_min": split_meta.get("test_time_min"),
        "threshold": round(float(threshold), 2),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_score)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_score)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "roc_curve": _downsample_points(_curve_to_points(roc_fpr, roc_tpr, roc_thresholds)),
        "pr_curve": _downsample_points(_curve_to_points(pr_recall[:-1], pr_precision[:-1], pr_thresholds)),
        "threshold_analysis": _threshold_analysis(y_test, y_score),
        "shap_summary": _top_shap_features(pipeline, X_test),
        "note": (
            "Temporal holdout: XGBoost and the scaler were fit only on earlier Time. "
            f"Precision, recall, F1 and the confusion matrix use the live wall threshold {threshold:.2f} "
            "on later rows the model did not train on."
        ),
    }


def write_evaluation(payload: dict[str, Any], path: Path = OUTPUT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def train_and_evaluate() -> dict[str, Any]:
    print("Loading card file and applying temporal split...")
    frame = load_card_frame()
    train, test, cutoff = temporal_split(frame)
    print(
        f"Train rows: {len(train)} (Time max {train['Time'].max():.0f}) · "
        f"Holdout rows: {len(test)} (Time min {test['Time'].min():.0f}) · "
        f"cutoff {cutoff:.0f}"
    )
    print(
        f"Train frauds: {int((train['Class'] == 1).sum())} · "
        f"Holdout frauds: {int((test['Class'] == 1).sum())}"
    )

    pipeline, split_meta = fit_pipeline(train)
    split_meta.update(
        {
            "test_rows": int(len(test)),
            "time_cutoff": cutoff,
            "test_time_min": float(test["Time"].min()),
        }
    )
    save_model(pipeline, split_meta)
    print(f"Pipeline saved to: {MODEL_PATH}")

    payload = evaluate_pipeline(
        pipeline,
        test,
        feature_columns=FEATURE_COLUMNS,
        split_meta=split_meta,
    )
    write_evaluation(payload)
    print(f"Evaluation artifact saved to: {OUTPUT_PATH}")
    print(
        f"Holdout @ {payload['threshold']:.2f} — "
        f"precision {payload['precision']:.4f} · recall {payload['recall']:.4f} · "
        f"F1 {payload['f1']:.4f} · PR-AUC {payload['pr_auc']:.4f} · ROC-AUC {payload['roc_auc']:.4f}"
    )
    return payload


def evaluate_saved_model() -> dict[str, Any]:
    print("Evaluating saved XGBoost on the temporal holdout...")
    frame = load_card_frame()
    train, test, cutoff = temporal_split(frame)
    pipeline, feature_columns, saved_split = load_pipeline()

    split_meta = {
        "method": SPLIT_METHOD,
        "train_fraction": TRAIN_FRACTION,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "time_cutoff": cutoff,
        "train_time_max": float(train["Time"].max()),
        "test_time_min": float(test["Time"].min()),
    }
    if saved_split.get("method") != SPLIT_METHOD or saved_split.get("time_cutoff") is None:
        raise ValueError(
            "Saved model was not trained with the temporal split. "
            "Run scripts/train_and_evaluate_xgb.py."
        )
    if abs(float(saved_split["time_cutoff"]) - cutoff) > 1e-6:
        raise ValueError(
            "Saved model cutoff does not match the current temporal split. "
            "Retrain with scripts/train_and_evaluate_xgb.py."
        )

    payload = evaluate_pipeline(
        pipeline,
        test,
        feature_columns=feature_columns,
        split_meta=split_meta,
    )
    write_evaluation(payload)
    print(f"Evaluation artifact saved to: {OUTPUT_PATH}")
    return payload
