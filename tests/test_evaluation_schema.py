from __future__ import annotations

from fastapi.testclient import TestClient

from app.schemas.evaluation import XGBoostEvaluationResponse


def test_xgb_evaluation_endpoint_matches_schema() -> None:
    from app.main import app

    with TestClient(app) as client:
        response = client.get("/api/evaluation/xgb")

    assert response.status_code == 200
    payload = XGBoostEvaluationResponse.model_validate(response.json())

    assert payload.status == "ready"
    assert payload.model_name == "xgboost"
    assert payload.split_method == "temporal"
    assert payload.train_rows > 0
    assert payload.dataset_rows > 0
    assert payload.time_cutoff is not None
    assert payload.train_time_max is not None
    assert payload.test_time_min is not None
    assert payload.train_time_max < payload.test_time_min
    assert payload.threshold == 0.7
    for metric in (payload.precision, payload.recall, payload.f1, payload.roc_auc, payload.pr_auc):
        assert 0.0 <= metric <= 1.0
    assert payload.confusion_matrix.tn >= 0
    assert payload.shap_summary
    assert payload.shap_summary[0].feature
