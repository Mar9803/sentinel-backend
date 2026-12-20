from __future__ import annotations

from fastapi.testclient import TestClient


def test_embed_keeps_lab_stream_and_holdout_without_enterprise_snapshot() -> None:
    from app.main import app

    with TestClient(app) as client:
        response = client.get("/dashboard/embed")

    assert response.status_code == 200
    html = response.text
    assert "Three attacks" in html
    assert "Always legitimate" in html
    assert "Missed fraud" in html
    assert "Friction" in html
    assert "XGBoost evaluation" in html
    assert "Run date:" in html
    assert "PR AUC" in html
    assert "ROC curve" in html
    assert "Precision-Recall curve" in html
    assert "Threshold vs F1" in html
    assert "False positive rate" in html
    assert "Artifact not generated yet." not in html
    assert "SHAP explainability" in html
    assert "Enterprise snapshot" not in html
    assert "Database status" not in html
