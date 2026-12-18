"""Stream di righe reali dal file delle carte, uno stato per sessione."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from src.web.card_data import LEGIT_PER_FRAUD, draw_positions, load_frame, payload_from_row
from src.web.stream_metrics import StreamMetrics

TICK_SECONDS = 3
_SESSION_TTL_SECONDS = 20 * 60
_SESSION_CAP = 200


class TransactionStreamGenerator:
    def __init__(self) -> None:
        self._tick = 0
        self._clock = datetime(2013, 9, 2, tzinfo=timezone.utc)
        self._running = False
        self._deck: list[int] = []
        self._rng = np.random.default_rng()

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> None:
        self._running = True

    def stop(self) -> None:
        self._running = False

    def reset(self) -> None:
        self._tick = 0
        self._clock = datetime(2013, 9, 2, tzinfo=timezone.utc)
        self._running = False
        self._deck = []
        self._rng = np.random.default_rng()

    def next_transaction(self) -> dict[str, Any]:
        frame = load_frame()
        if not self._deck:
            self._deck = draw_positions(self._rng)
        position = self._deck.pop()
        row = frame.iloc[position]
        self._tick += 1
        self._clock += timedelta(seconds=TICK_SECONDS)
        is_fraud = int(row["Class"]) == 1
        user_id = f"card-{self._tick}-{uuid.uuid4().hex[:6]}"
        payload = payload_from_row(
            row,
            transaction_id=f"card-{uuid.uuid4().hex[:10]}",
            user_id=user_id,
            source="card-file",
        )
        payload["timestamp"] = self._clock.replace(hour=int(row["hour"]) % 24)
        payload["_stream_meta"] = {
            "tick": self._tick,
            "is_fraud": is_fraud,
            "label": "Fraud in the file" if is_fraud else "Legitimate in the file",
            "draws": LEGIT_PER_FRAUD + 1,
        }
        return payload


@dataclass
class LabSession:
    generator: TransactionStreamGenerator = field(default_factory=TransactionStreamGenerator)
    metrics: StreamMetrics = field(default_factory=StreamMetrics)
    touched: float = field(default_factory=time.monotonic)


_SESSIONS: dict[str, LabSession] = {}


def lab_session(session_id: str) -> LabSession:
    sid = (session_id or "").strip() or "anonymous"
    now = time.monotonic()
    if len(_SESSIONS) > _SESSION_CAP:
        stale = [key for key, item in _SESSIONS.items() if now - item.touched > _SESSION_TTL_SECONDS]
        for key in stale:
            _SESSIONS.pop(key, None)
    session = _SESSIONS.get(sid)
    if session is None:
        session = LabSession()
        _SESSIONS[sid] = session
    session.touched = now
    return session
