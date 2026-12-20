from __future__ import annotations

import json
from pathlib import Path

from scripts.gate_xgb_training import health_errors, load_evaluation, metrics_changed

ROOT = Path(__file__).resolve().parents[1]
CURRENT_EVAL = ROOT / "models" / "xgb_evaluation_v1.json"


def test_current_holdout_metrics_are_healthy() -> None:
    payload = load_evaluation(CURRENT_EVAL)
    assert health_errors(payload) == []


def test_gate_rejects_a_random_split_and_weak_recall(tmp_path: Path) -> None:
    payload = json.loads(CURRENT_EVAL.read_text(encoding="utf-8"))
    payload["split_method"] = "random"
    payload["recall"] = 0.41
    payload["train_time_max"] = payload["test_time_min"]

    errors = health_errors(payload)
    assert any("temporal" in error for error in errors)
    assert any("recall" in error for error in errors)
    assert any("train_time_max" in error for error in errors)


def test_generated_at_alone_does_not_count_as_a_metric_change() -> None:
    payload = load_evaluation(CURRENT_EVAL)
    later = dict(payload)
    later["generated_at"] = "2099-01-01T00:00:00+00:00"
    assert metrics_changed(payload, later) is False
    later["f1"] = 0.5
    assert metrics_changed(payload, later) is True
