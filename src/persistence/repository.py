from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import psycopg2
from psycopg2.extras import Json, RealDictCursor


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _json_ready(value: Any) -> Any:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        else:
            value = value.astimezone(timezone.utc)
        return value.isoformat()
    if isinstance(value, dict):
        return {k: _json_ready(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    return value


@dataclass
class DatabaseHealth:
    enabled: bool
    connected: bool
    backend: str = "postgresql"


class SentinelRepository:
    def __init__(self, database_url: str | None = None) -> None:
        self.database_url = self._normalize_database_url(database_url or os.getenv("DATABASE_URL"))
        self._enabled = bool(self.database_url)
        self._initialized = False

    @staticmethod
    def _normalize_database_url(url: str | None) -> str | None:
        if not url:
            return None
        return url.replace("postgresql+psycopg2://", "postgresql://")

    @property
    def enabled(self) -> bool:
        return self._enabled

    def health(self) -> DatabaseHealth:
        if not self._enabled:
            return DatabaseHealth(enabled=False, connected=False)
        try:
            with self._connect():
                return DatabaseHealth(enabled=True, connected=True)
        except psycopg2.Error:
            return DatabaseHealth(enabled=True, connected=False)

    def initialize(self) -> DatabaseHealth:
        if not self._enabled:
            return DatabaseHealth(enabled=False, connected=False)

        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS simulation_runs (
                            run_id TEXT PRIMARY KEY,
                            scenario_name TEXT,
                            source TEXT,
                            status TEXT NOT NULL DEFAULT 'running',
                            notes TEXT,
                            total_events INTEGER NOT NULL DEFAULT 0,
                            started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                            completed_at TIMESTAMPTZ,
                            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                        );
                        """
                    )
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS transactions (
                            transaction_id TEXT PRIMARY KEY,
                            user_id TEXT NOT NULL,
                            amount DOUBLE PRECISION NOT NULL,
                            country TEXT NOT NULL,
                            merchant_type TEXT,
                            card_type TEXT,
                            source TEXT NOT NULL DEFAULT 'api',
                            scenario_name TEXT,
                            simulation_run_id TEXT REFERENCES simulation_runs(run_id) ON DELETE SET NULL,
                            transaction_timestamp TIMESTAMPTZ NOT NULL,
                            received_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                            payload JSONB NOT NULL DEFAULT '{}'::jsonb
                        );
                        """
                    )
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS predictions (
                            id BIGSERIAL PRIMARY KEY,
                            transaction_id TEXT NOT NULL UNIQUE REFERENCES transactions(transaction_id) ON DELETE CASCADE,
                            decision TEXT NOT NULL,
                            final_score DOUBLE PRECISION NOT NULL,
                            rules_score DOUBLE PRECISION NOT NULL DEFAULT 0,
                            triggered_rules JSONB NOT NULL DEFAULT '[]'::jsonb,
                            ml_bypassed BOOLEAN NOT NULL DEFAULT FALSE,
                            rules_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
                            predicted_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                        );
                        """
                    )
                    cur.execute(
                        """
                        CREATE TABLE IF NOT EXISTS model_scores (
                            id BIGSERIAL PRIMARY KEY,
                            prediction_id BIGINT NOT NULL REFERENCES predictions(id) ON DELETE CASCADE,
                            model_name TEXT NOT NULL,
                            score DOUBLE PRECISION,
                            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                            UNIQUE (prediction_id, model_name)
                        );
                        """
                    )
                conn.commit()
            self._initialized = True
            return DatabaseHealth(enabled=True, connected=True)
        except psycopg2.Error:
            return DatabaseHealth(enabled=True, connected=False)

    def create_simulation_run(self, scenario_name: str, source: str, notes: str | None = None) -> dict[str, Any]:
        run_id = str(uuid.uuid4())
        started_at = _utcnow()
        payload = {
            "run_id": run_id,
            "scenario_name": scenario_name,
            "source": source,
            "status": "running",
            "total_events": 0,
            "started_at": started_at,
            "completed_at": None,
        }
        if not self._enabled:
            return payload

        with self._connect() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    INSERT INTO simulation_runs (run_id, scenario_name, source, status, notes, total_events, started_at)
                    VALUES (%s, %s, %s, 'running', %s, 0, %s)
                    RETURNING run_id, scenario_name, source, status, total_events, started_at, completed_at;
                    """,
                    (run_id, scenario_name, source, notes, started_at),
                )
                row = cur.fetchone()
            conn.commit()
        return dict(row)

    def complete_simulation_run(self, run_id: str, total_events: int | None = None) -> dict[str, Any] | None:
        if not self._enabled:
            return None

        with self._connect() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    UPDATE simulation_runs
                    SET status = 'completed',
                        total_events = COALESCE(%s, total_events),
                        completed_at = NOW(),
                        updated_at = NOW()
                    WHERE run_id = %s
                    RETURNING run_id, scenario_name, source, status, total_events, started_at, completed_at;
                    """,
                    (total_events, run_id),
                )
                row = cur.fetchone()
            conn.commit()
        return dict(row) if row else None

    def record_prediction(self, transaction: dict[str, Any], prediction: dict[str, Any]) -> None:
        if not self._enabled:
            return

        timestamp = transaction["timestamp"]
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)
        else:
            timestamp = timestamp.astimezone(timezone.utc)

        run_id = transaction.get("simulation_run_id")
        scenario_name = transaction.get("scenario_name")
        source = transaction.get("source", "api")

        with self._connect() as conn:
            with conn.cursor() as cur:
                if run_id:
                    cur.execute(
                        """
                        INSERT INTO simulation_runs (run_id, scenario_name, source, status, total_events, started_at)
                        VALUES (%s, %s, %s, 'running', 0, NOW())
                        ON CONFLICT (run_id) DO NOTHING;
                        """,
                        (run_id, scenario_name, source),
                    )

                cur.execute(
                    """
                    INSERT INTO transactions (
                        transaction_id,
                        user_id,
                        amount,
                        country,
                        merchant_type,
                        card_type,
                        source,
                        scenario_name,
                        simulation_run_id,
                        transaction_timestamp,
                        payload
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (transaction_id) DO UPDATE SET
                        user_id = EXCLUDED.user_id,
                        amount = EXCLUDED.amount,
                        country = EXCLUDED.country,
                        merchant_type = EXCLUDED.merchant_type,
                        card_type = EXCLUDED.card_type,
                        source = EXCLUDED.source,
                        scenario_name = EXCLUDED.scenario_name,
                        simulation_run_id = EXCLUDED.simulation_run_id,
                        transaction_timestamp = EXCLUDED.transaction_timestamp,
                        payload = EXCLUDED.payload;
                    """,
                    (
                        transaction["transaction_id"],
                        transaction["user_id"],
                        float(transaction["amount"]),
                        str(transaction["country"]).upper(),
                        transaction.get("merchant_type"),
                        transaction.get("card_type"),
                        source,
                        scenario_name,
                        run_id,
                        timestamp,
                        Json(_json_ready(transaction)),
                    ),
                )

                rules = prediction.get("rules") or {}
                cur.execute(
                    """
                    INSERT INTO predictions (
                        transaction_id,
                        decision,
                        final_score,
                        rules_score,
                        triggered_rules,
                        ml_bypassed,
                        rules_payload,
                        predicted_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, NOW())
                    ON CONFLICT (transaction_id) DO UPDATE SET
                        decision = EXCLUDED.decision,
                        final_score = EXCLUDED.final_score,
                        rules_score = EXCLUDED.rules_score,
                        triggered_rules = EXCLUDED.triggered_rules,
                        ml_bypassed = EXCLUDED.ml_bypassed,
                        rules_payload = EXCLUDED.rules_payload,
                        predicted_at = NOW()
                    RETURNING id;
                    """,
                    (
                        prediction["transaction_id"],
                        prediction["decision"],
                        float(prediction["final_score"]),
                        float(rules.get("score", 0.0)),
                        Json(rules.get("triggered", [])),
                        bool(rules.get("ml_bypassed", False)),
                        Json(rules),
                    ),
                )
                prediction_id = cur.fetchone()[0]

                cur.execute("DELETE FROM model_scores WHERE prediction_id = %s;", (prediction_id,))
                for model_name, score in (prediction.get("models") or {}).items():
                    cur.execute(
                        """
                        INSERT INTO model_scores (prediction_id, model_name, score)
                        VALUES (%s, %s, %s);
                        """,
                        (prediction_id, model_name, score),
                    )

                if run_id:
                    cur.execute(
                        """
                        UPDATE simulation_runs
                        SET total_events = total_events + 1,
                            updated_at = NOW(),
                            scenario_name = COALESCE(%s, scenario_name),
                            source = COALESCE(%s, source)
                        WHERE run_id = %s;
                        """,
                        (scenario_name, source, run_id),
                    )
            conn.commit()

    def get_stats(self) -> dict[str, Any]:
        health = self.health()
        base = {
            "status": "degraded" if health.enabled and not health.connected else "online",
            "engine": "Hybrid Rules + XGBoost + Anomaly",
            "alerts_today": 0,
            "total_predictions": 0,
            "blocked_total": 0,
            "risk_levels": {"Safe": 0, "Warning": 0, "Fraud": 0},
            "decision_breakdown": {"PASS": 0, "ALERT": 0, "BLOCK": 0},
            "recent_runs": [],
            "model_activity": [],
            "database": {
                "enabled": health.enabled,
                "connected": health.connected,
                "backend": health.backend,
            },
        }
        if not health.enabled or not health.connected:
            return base

        with self._connect() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT
                        COUNT(*) AS total_predictions,
                        COUNT(*) FILTER (WHERE decision = 'BLOCK') AS blocked_total,
                        COUNT(*) FILTER (
                            WHERE predicted_at >= date_trunc('day', NOW())
                              AND decision IN ('ALERT', 'BLOCK')
                        ) AS alerts_today
                    FROM predictions;
                    """
                )
                totals = cur.fetchone()

                cur.execute(
                    """
                    SELECT decision, COUNT(*) AS count
                    FROM predictions
                    GROUP BY decision;
                    """
                )
                decisions = {row["decision"]: row["count"] for row in cur.fetchall()}

                cur.execute(
                    """
                    SELECT run_id, scenario_name, source, status, total_events, started_at, completed_at
                    FROM simulation_runs
                    ORDER BY started_at DESC
                    LIMIT 5;
                    """
                )
                recent_runs = [dict(row) for row in cur.fetchall()]

                cur.execute(
                    """
                    SELECT
                        model_name,
                        AVG(score) AS average_score,
                        MAX(score) AS latest_score,
                        COUNT(*) AS samples
                    FROM model_scores
                    GROUP BY model_name
                    ORDER BY model_name;
                    """
                )
                model_activity = [dict(row) for row in cur.fetchall()]

        decision_breakdown = {
            "PASS": int(decisions.get("PASS", 0)),
            "ALERT": int(decisions.get("ALERT", 0)),
            "BLOCK": int(decisions.get("BLOCK", 0)),
        }
        base.update(
            {
                "alerts_today": int(totals["alerts_today"] or 0),
                "total_predictions": int(totals["total_predictions"] or 0),
                "blocked_total": int(totals["blocked_total"] or 0),
                "risk_levels": {
                    "Safe": decision_breakdown["PASS"],
                    "Warning": decision_breakdown["ALERT"],
                    "Fraud": decision_breakdown["BLOCK"],
                },
                "decision_breakdown": decision_breakdown,
                "recent_runs": recent_runs,
                "model_activity": model_activity,
            }
        )
        return base

    def get_recent_predictions(self, limit: int = 10) -> list[dict[str, Any]]:
        health = self.health()
        if not health.enabled or not health.connected:
            return []

        with self._connect() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT
                        t.transaction_id,
                        t.user_id,
                        t.amount,
                        t.country,
                        t.source,
                        t.scenario_name,
                        p.decision,
                        p.final_score,
                        p.triggered_rules,
                        p.predicted_at,
                        p.id AS prediction_id
                    FROM transactions t
                    JOIN predictions p ON p.transaction_id = t.transaction_id
                    ORDER BY p.predicted_at DESC
                    LIMIT %s;
                    """,
                    (limit,),
                )
                rows = [dict(row) for row in cur.fetchall()]

                if not rows:
                    return []

                prediction_ids = [row["prediction_id"] for row in rows]
                cur.execute(
                    """
                    SELECT prediction_id, model_name, score
                    FROM model_scores
                    WHERE prediction_id = ANY(%s);
                    """,
                    (prediction_ids,),
                )
                score_rows = cur.fetchall()

        scores_by_prediction: dict[int, dict[str, float | None]] = {}
        for row in score_rows:
            scores_by_prediction.setdefault(row["prediction_id"], {})[row["model_name"]] = row["score"]

        items = []
        for row in rows:
            row["models"] = scores_by_prediction.get(row["prediction_id"], {})
            row.pop("prediction_id", None)
            items.append(row)
        return items

    def _connect(self):
        if not self._enabled:
            raise RuntimeError("DATABASE_URL not configured")
        return psycopg2.connect(self.database_url)
