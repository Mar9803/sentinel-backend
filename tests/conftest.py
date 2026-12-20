from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session", autouse=True)
def _repo_root() -> None:
    os.chdir(ROOT)


def make_card_frame(rows: int = 40) -> pd.DataFrame:
    """Mini file carte: Time crescente, frodi su entrambi i lati dello split."""
    if rows < 10:
        raise ValueError("Need at least 10 rows for a temporal split")

    index = np.arange(rows)
    frame = pd.DataFrame(
        {
            "Time": index.astype(float) * 100.0,
            "Amount": np.where(index < int(rows * 0.8), 12.0, 900.0),
            "Class": 0,
        }
    )
    frame.loc[2, "Class"] = 1
    frame.loc[rows - 3, "Class"] = 1
    for column in range(1, 29):
        frame[f"V{column}"] = np.where(index < int(rows * 0.8), 0.1, 4.0)
    frame["hour"] = (frame["Time"] // 3600) % 24
    return frame
