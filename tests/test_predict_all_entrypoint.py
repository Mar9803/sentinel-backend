from __future__ import annotations

import ast
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_ML_ATTRS = {
    "predict",
    "predict_proba",
    "fit",
    "fit_transform",
    "decision_function",
    "score_dataframe",
}


def _function_calls(path: Path, function_name: str) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == function_name:
            names: set[str] = set()
            for child in ast.walk(node):
                if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute):
                    names.add(child.func.attr)
                if isinstance(child, ast.Call) and isinstance(child.func, ast.Name):
                    names.add(child.func.id)
            return names
    raise AssertionError(f"{path.name} non definisce {function_name}()")


def test_live_inference_enters_ml_only_through_predict_all() -> None:
    checks = (
        (ROOT / "app" / "main.py", "predict_transaction"),
        (ROOT / "src" / "web" / "dashboard.py", "run_inference"),
        (ROOT / "src" / "web" / "dashboard.py", "_run_lab_scenario"),
    )
    for path, function_name in checks:
        called = _function_calls(path, function_name)
        leaked = called & FORBIDDEN_ML_ATTRS
        assert not leaked, f"{function_name} chiama direttamente {sorted(leaked)}"
        if function_name != "_run_lab_scenario":
            assert "predict_all" in called
        else:
            assert "run_inference" in called


def test_predict_route_enters_ml_only_through_predict_all(monkeypatch) -> None:
    from app import main

    seen: dict[str, object] = {}

    def fake_predict_all(payload: dict) -> dict:
        seen["payload"] = payload
        return {
            "transaction_id": payload["transaction_id"],
            "user_id": payload["user_id"],
            "decision": "PASS",
            "final_score": 0.0,
            "rules": {
                "score": 0.0,
                "triggered": [],
                "ml_bypassed": False,
                "results": [],
            },
            "models": {"xgb": 0.01, "isolation_forest": 0.02, "autoencoder": 0.03},
        }

    monkeypatch.setattr(main.fraud_wrapper, "predict_all", fake_predict_all)

    with TestClient(main.app) as client:
        response = client.post(
            "/api/v1/predict",
            json={
                "transaction_id": "tx-entrypoint",
                "user_id": "user-entrypoint",
                "amount": 22.0,
                "country": "IT",
                "timestamp": "2026-05-31T12:05:00Z",
            },
        )

    assert response.status_code == 200
    assert seen["payload"]["transaction_id"] == "tx-entrypoint"
    assert response.json()["models"]["xgb"] == 0.01
