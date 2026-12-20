"""Validate temporal holdout metrics before opening a training PR.

Healthy means the live wall still sees a temporal split, F1 / recall /
PR-AUC stay in a usable band, and the 2013 card file was not replaced.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EVAL_PATH = ROOT / "models" / "xgb_evaluation_v1.json"
MODEL_PATH = ROOT / "models" / "xgb_sentinel_v1.pkl"

EXPECTED_TRAIN_ROWS = 227845
EXPECTED_HOLDOUT_ROWS = 56962
EXPECTED_CUTOFF = 145248.0
EXPECTED_THRESHOLD = 0.7

MIN_PRECISION = 0.80
MIN_RECALL = 0.70
MIN_F1 = 0.75
MIN_PR_AUC = 0.70


def load_evaluation(path: Path = EVAL_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Evaluation artifact not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("Evaluation artifact must be a JSON object")
    return payload


def health_errors(payload: dict[str, Any]) -> list[str]:
    errors: list[str] = []

    if payload.get("status") != "ready":
        errors.append("status must be ready")
    if payload.get("split_method") != "temporal":
        errors.append("split_method must be temporal")
    if payload.get("model_name") != "xgboost":
        errors.append("model_name must be xgboost")

    train_rows = payload.get("train_rows")
    holdout_rows = payload.get("dataset_rows")
    cutoff = payload.get("time_cutoff")
    train_time_max = payload.get("train_time_max")
    test_time_min = payload.get("test_time_min")
    threshold = payload.get("threshold")

    if train_rows != EXPECTED_TRAIN_ROWS:
        errors.append(f"train_rows must stay {EXPECTED_TRAIN_ROWS}")
    if holdout_rows != EXPECTED_HOLDOUT_ROWS:
        errors.append(f"holdout rows must stay {EXPECTED_HOLDOUT_ROWS}")
    if cutoff != EXPECTED_CUTOFF:
        errors.append(f"time_cutoff must stay {EXPECTED_CUTOFF}")
    if threshold != EXPECTED_THRESHOLD:
        errors.append(f"threshold must stay {EXPECTED_THRESHOLD}")
    if train_time_max is None or test_time_min is None:
        errors.append("train_time_max and test_time_min are required")
    elif float(train_time_max) >= float(test_time_min):
        errors.append("train_time_max must be strictly before test_time_min")

    precision = float(payload.get("precision") or 0.0)
    recall = float(payload.get("recall") or 0.0)
    f1 = float(payload.get("f1") or 0.0)
    pr_auc = float(payload.get("pr_auc") or 0.0)
    if precision < MIN_PRECISION:
        errors.append(f"precision {precision:.4f} is below {MIN_PRECISION:.2f}")
    if recall < MIN_RECALL:
        errors.append(f"recall {recall:.4f} is below {MIN_RECALL:.2f}")
    if f1 < MIN_F1:
        errors.append(f"F1 {f1:.4f} is below {MIN_F1:.2f}")
    if pr_auc < MIN_PR_AUC:
        errors.append(f"PR-AUC {pr_auc:.4f} is below {MIN_PR_AUC:.2f}")

    matrix = payload.get("confusion_matrix") or {}
    counted = sum(int(matrix.get(key) or 0) for key in ("tn", "fp", "fn", "tp"))
    if counted != EXPECTED_HOLDOUT_ROWS:
        errors.append("confusion matrix must cover every holdout row")
    if not payload.get("shap_summary"):
        errors.append("SHAP summary is required")
    return errors


def metrics_changed(previous: dict[str, Any], current: dict[str, Any]) -> bool:
    keys = (
        "split_method",
        "train_rows",
        "dataset_rows",
        "time_cutoff",
        "train_time_max",
        "test_time_min",
        "threshold",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "confusion_matrix",
        "shap_summary",
    )
    return any(previous.get(key) != current.get(key) for key in keys)


def summary_markdown(payload: dict[str, Any]) -> str:
    matrix = payload.get("confusion_matrix") or {}
    shap = payload.get("shap_summary") or []
    top = ", ".join(item.get("feature", "?") for item in shap[:3]) or "n/a"
    return "\n".join(
        [
            "## Temporal holdout",
            "",
            f"- Precision: {payload.get('precision')}",
            f"- Recall: {payload.get('recall')}",
            f"- F1: {payload.get('f1')}",
            f"- PR-AUC: {payload.get('pr_auc')}",
            f"- ROC-AUC: {payload.get('roc_auc')}",
            f"- Threshold: {payload.get('threshold')}",
            f"- FN: {matrix.get('fn')} · FP: {matrix.get('fp')}",
            f"- SHAP: {top}",
            f"- Train rows: {payload.get('train_rows')} · holdout rows: {payload.get('dataset_rows')}",
            f"- Time cutoff: {payload.get('time_cutoff')}",
            "",
        ]
    )


def _git_show(path: str) -> bytes | None:
    result = subprocess.run(
        ["git", "show", f"HEAD:{path}"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    return result.stdout


def restore_if_unchanged(payload: dict[str, Any]) -> bool:
    previous_eval = _git_show("models/xgb_evaluation_v1.json")
    previous_model = _git_show("models/xgb_sentinel_v1.pkl")
    if previous_eval is None or previous_model is None:
        return False

    previous_payload = json.loads(previous_eval.decode("utf-8"))
    current_model = MODEL_PATH.read_bytes()
    if metrics_changed(previous_payload, payload) or previous_model != current_model:
        return False

    EVAL_PATH.write_bytes(previous_eval)
    MODEL_PATH.write_bytes(previous_model)
    print("Holdout metrics and model match HEAD; restored committed artifacts.")
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--restore-if-unchanged",
        action="store_true",
        help="Keep committed artifacts when a retrain did not change the holdout.",
    )
    args = parser.parse_args()

    payload = load_evaluation()
    errors = health_errors(payload)
    print(summary_markdown(payload))
    if errors:
        print("Training metrics are not healthy:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1
    if args.restore_if_unchanged:
        restore_if_unchanged(payload)
    print("Training metrics are healthy.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
