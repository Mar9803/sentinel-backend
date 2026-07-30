from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_EVAL_PATH = Path("models") / "xgb_evaluation_v1.json"


def _utc_iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def empty_xgb_evaluation(note: str) -> dict[str, Any]:
    return {
        "status": "unavailable",
        "model_name": "xgboost",
        "generated_at": None,
        "note": note,
        "dataset_rows": 0,
        "positive_rate": 0.0,
        "threshold": 0.5,
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "roc_auc": 0.0,
        "pr_auc": 0.0,
        "confusion_matrix": {"tn": 0, "fp": 0, "fn": 0, "tp": 0},
        "roc_curve": [],
        "pr_curve": [],
        "threshold_analysis": [],
        "shap_summary": [],
    }


def load_xgb_evaluation(path: str | Path = DEFAULT_EVAL_PATH) -> dict[str, Any]:
    artifact_path = Path(path)
    if not artifact_path.exists():
        return empty_xgb_evaluation(
            "Run scripts/evaluate_xgb_model.py to generate offline evaluation metrics."
        )

    with artifact_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    payload.setdefault("status", "ready")
    payload.setdefault("model_name", "xgboost")
    payload.setdefault("generated_at", _utc_iso_now())
    payload.setdefault("dataset_rows", 0)
    payload.setdefault("positive_rate", 0.0)
    payload.setdefault("threshold", 0.5)
    payload.setdefault("precision", 0.0)
    payload.setdefault("recall", 0.0)
    payload.setdefault("f1", 0.0)
    payload.setdefault("roc_auc", 0.0)
    payload.setdefault("pr_auc", 0.0)
    payload.setdefault("confusion_matrix", {"tn": 0, "fp": 0, "fn": 0, "tp": 0})
    payload.setdefault("roc_curve", [])
    payload.setdefault("pr_curve", [])
    payload.setdefault("threshold_analysis", [])
    payload.setdefault("shap_summary", [])
    return payload
