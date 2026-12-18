"""
Righe reali di data/creditcard.csv per il lab e per lo stream.

Il file è il set pubblico dei pagamenti con carta del 2013: V1–V28 sono
componenti principali, non c'è paese né conto. Il tasso di frode nel file
è circa 0,17%. Lo stream ne mostra una ogni nove estrazioni, così il
visitatore la vede, e lo dice.
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "creditcard.csv"
FILE_ROWS = 284_807
FILE_FRAUDS = 492
FILE_FRAUD_RATE = FILE_FRAUDS / FILE_ROWS
LEGIT_PER_FRAUD = 8

_LOCK = threading.RLock()
_FRAME: pd.DataFrame | None = None
_LEGIT_INDEX: np.ndarray | None = None
_FRAUD_INDEX: np.ndarray | None = None
_CATALOG: dict[str, Any] | None = None


def load_frame() -> pd.DataFrame:
    global _FRAME, _LEGIT_INDEX, _FRAUD_INDEX
    if _FRAME is not None:
        return _FRAME
    with _LOCK:
        if _FRAME is None:
            columns = ["Time", "Amount", "Class", *[f"V{i}" for i in range(1, 29)]]
            frame = pd.read_csv(DATA_PATH, usecols=columns)
            frame["hour"] = (frame["Time"] // 3600) % 24
            frame = frame.reset_index(drop=True)
            labels = frame["Class"].to_numpy()
            _FRAME = frame
            _LEGIT_INDEX = np.flatnonzero(labels == 0)
            _FRAUD_INDEX = np.flatnonzero(labels == 1)
    return _FRAME


def draw_positions(rng: np.random.Generator) -> list[int]:
    """Otto legittimi e una frode, mescolati. Indici nel frame."""
    load_frame()
    assert _LEGIT_INDEX is not None and _FRAUD_INDEX is not None
    legit = rng.choice(_LEGIT_INDEX, size=LEGIT_PER_FRAUD, replace=False)
    fraud = rng.choice(_FRAUD_INDEX, size=1, replace=False)
    drawn = np.concatenate([legit, fraud])
    rng.shuffle(drawn)
    return [int(index) for index in drawn]


def fraud_catalog() -> dict[str, Any]:
    """La frode a score massimo e quella a score minimo, sul modello già fit."""
    global _CATALOG
    if _CATALOG is not None:
        return _CATALOG
    with _LOCK:
        if _CATALOG is None:
            from src.engine.xgb_scorer import XGBoostScorer

            frame = load_frame()
            fraud = frame.loc[frame["Class"] == 1]
            scores = XGBoostScorer().score_dataframe(fraud)
            high = int(np.argmax(scores))
            low = int(np.argmin(scores))
            _CATALOG = {
                "engineer": fraud.iloc[high],
                "lowest": fraud.iloc[low],
                "lowest_score": float(scores[low]),
                "highest_score": float(scores[high]),
            }
    return _CATALOG


def payload_from_row(
    row: pd.Series,
    *,
    transaction_id: str,
    user_id: str,
    source: str,
) -> dict[str, Any]:
    """Porta una riga del file nel dizionario di predict_all.

    Il paese è un segnaposto: il file non ne ha uno, e senza storico
    le regole di viaggio non scattano.
    """
    hour = int(row["hour"]) % 24
    amount = float(row["Amount"])
    payload: dict[str, Any] = {
        "transaction_id": transaction_id,
        "user_id": user_id,
        "amount": amount if amount > 0 else 0.01,
        "country": "IT",
        "timestamp": datetime(2013, 9, 2, hour, 0, tzinfo=timezone.utc),
        "source": source,
    }
    for index in range(1, 29):
        payload[f"V{index}"] = float(row[f"V{index}"])
    return payload
