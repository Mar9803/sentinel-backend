from __future__ import annotations

import argparse
import json
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone

import httpx


BASE_URL = "http://127.0.0.1:8000"


def _base_time() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def build_scenario_payloads(scenario_name: str, events: int) -> list[dict]:
    base = _base_time()
    scenario = scenario_name.lower()
    payloads: list[dict] = []

    for i in range(events):
        timestamp = base + timedelta(seconds=i * 30)
        payload = {
            "transaction_id": f"{scenario}-{uuid.uuid4().hex[:10]}",
            "timestamp": timestamp.isoformat(),
            "source": "python-simulator",
            "scenario_name": scenario,
        }

        if scenario == "coarse-fraud":
            payload.update(
                {
                    "user_id": "user_scenario_c",
                    "amount": 22.0 + i,
                    "country": "SG",
                }
            )
        elif scenario == "zero-day":
            payload.update(
                {
                    "user_id": f"user_zero_day_{i % 3}",
                    "amount": 37.5 + (i * 2.5),
                    "country": "DE",
                    "merchant_type": "digital_goods",
                    "card_type": "virtual",
                }
            )
        else:
            payload.update(
                {
                    "user_id": f"user_known_pattern_{i % 2}",
                    "amount": 55.0 + i,
                    "country": "IT",
                    "merchant_type": "travel",
                    "card_type": "credit",
                }
            )
        payloads.append(payload)

    return payloads


def run_simulation(base_url: str, scenario_name: str, events: int) -> None:
    payloads = build_scenario_payloads(scenario_name, events)

    with httpx.Client(base_url=base_url, timeout=15.0) as client:
        run_response = client.post(
            "/api/v1/simulation-runs",
            json={
                "scenario_name": scenario_name,
                "source": "python-simulator",
                "notes": "Scenario batch sent through FastAPI for persistence and analytics.",
            },
        )
        run_response.raise_for_status()
        run = run_response.json()
        run_id = run["run_id"]

        decisions = Counter()
        results = []
        for payload in payloads:
            payload["simulation_run_id"] = run_id
            response = client.post("/api/v1/predict", json=payload)
            response.raise_for_status()
            prediction = response.json()
            decisions[prediction["decision"]] += 1
            results.append(prediction)

        complete_response = client.post(
            f"/api/v1/simulation-runs/{run_id}/complete",
            json={"total_events": len(payloads)},
        )
        complete_response.raise_for_status()

    summary = {
        "run_id": run_id,
        "scenario_name": scenario_name,
        "events": len(payloads),
        "decisions": dict(decisions),
        "sample_result": results[0] if results else None,
    }
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Send simulated Sentinel transactions to FastAPI.")
    parser.add_argument(
        "--base-url",
        default=BASE_URL,
        help="FastAPI base URL, e.g. http://127.0.0.1:8000",
    )
    parser.add_argument(
        "--scenario",
        default="zero-day",
        choices=["zero-day", "coarse-fraud", "known-pattern"],
        help="Scenario to send to the backend.",
    )
    parser.add_argument("--events", type=int, default=5, help="Number of events to generate.")
    args = parser.parse_args()

    run_simulation(args.base_url.rstrip("/"), args.scenario, args.events)


if __name__ == "__main__":
    main()
