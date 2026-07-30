"""
Generate offline evaluation artifacts for the Sentinel XGBoost model.

Usage:
    python scripts/evaluate_xgb_model.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    auc,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA_PATH = ROOT / "data" / "creditcard.csv"
MODEL_PATH = ROOT / "models" / "xgb_sentinel_v1.pkl"
OUTPUT_PATH = ROOT / "models" / "xgb_evaluation_v1.json"
SHAP_SAMPLE_SIZE = 300


def _fraud_class_index(classifier) -> int:
    classes = getattr(classifier, "classes_", None)
    if classes is None:
        return 1
    indexes = np.where(classes == 1)[0]
    return int(indexes[0]) if len(indexes) else 1


def _safe_ratio(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _curve_to_points(x_values, y_values, thresholds=None) -> list[dict]:
    points = []
    threshold_values = thresholds if thresholds is not None else [None] * len(x_values)
    for x, y, threshold in zip(x_values, y_values, threshold_values):
        point = {"x": round(float(x), 6), "y": round(float(y), 6)}
        if threshold is not None:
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
                "false_positive_rate": round(_safe_ratio(fp, fp + tn), 4),
                "false_negative_rate": round(_safe_ratio(fn, fn + tp), 4),
            }
        )
    return rows


def _top_shap_features(pipeline, X_eval: pd.DataFrame) -> list[dict]:
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    sample = X_eval.head(SHAP_SAMPLE_SIZE)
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


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}")

    print("Evaluating Sentinel XGBoost on holdout split...")
    df = pd.read_csv(DATA_PATH)
    df["hour"] = (df["Time"] // 3600) % 24

    artifact = joblib.load(MODEL_PATH)
    pipeline = artifact["pipeline"] if isinstance(artifact, dict) else artifact
    feature_columns = artifact.get("feature_columns") if isinstance(artifact, dict) else None
    if not feature_columns:
        raise ValueError("Feature columns missing from XGBoost artifact")

    X = df[feature_columns]
    y = df["Class"]

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    probabilities = pipeline.predict_proba(X_test)
    class_index = _fraud_class_index(pipeline.named_steps["classifier"])
    y_score = probabilities[:, class_index]

    threshold_rows = _threshold_analysis(y_test, y_score)
    best_threshold_row = max(threshold_rows, key=lambda row: row["f1"])
    chosen_threshold = best_threshold_row["threshold"]
    y_pred = (y_score >= chosen_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    roc_fpr, roc_tpr, roc_thresholds = roc_curve(y_test, y_score)
    pr_precision, pr_recall, pr_thresholds = precision_recall_curve(y_test, y_score)

    payload = {
        "status": "ready",
        "model_name": "xgboost",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_rows": int(len(X_test)),
        "positive_rate": round(float(y_test.mean()), 6),
        "threshold": round(float(chosen_threshold), 2),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_score)), 4),
        "pr_auc": round(float(auc(pr_recall, pr_precision)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "roc_curve": _curve_to_points(roc_fpr, roc_tpr, roc_thresholds),
        "pr_curve": _curve_to_points(pr_recall[:-1], pr_precision[:-1], pr_thresholds),
        "threshold_analysis": threshold_rows,
        "shap_summary": _top_shap_features(pipeline, X_test),
        "note": "Offline holdout evaluation for XGBoost. Use alongside operational analytics from live simulations.",
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Evaluation artifact saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
