from __future__ import annotations

import pandas as pd

from src.engine.xgb_offline import temporal_split
from tests.conftest import make_card_frame


def test_temporal_split_keeps_train_strictly_before_test() -> None:
    frame = make_card_frame(40)
    shuffled = frame.sample(frac=1.0, random_state=7).reset_index(drop=True)

    train, test, cutoff = temporal_split(shuffled)

    assert float(train["Time"].max()) < float(test["Time"].min())
    assert float(train["Time"].max()) < cutoff
    assert float(test["Time"].min()) >= cutoff
    assert int((train["Class"] == 1).sum()) >= 1
    assert int((test["Class"] == 1).sum()) >= 1


def test_temporal_split_does_not_share_tied_cutoff_times() -> None:
    frame = make_card_frame(20)
    # Molte righe con lo stesso Time intorno al quantile 0.8: il taglio
    # deve comunque lasciare il train strettamente precedente al test.
    frame.loc[14:17, "Time"] = 1400.0
    frame = frame.sort_values("Time", kind="mergesort").reset_index(drop=True)
    frame["hour"] = (frame["Time"] // 3600) % 24

    train, test, cutoff = temporal_split(frame, train_fraction=0.8)

    assert cutoff == 1400.0
    assert float(train["Time"].max()) < float(test["Time"].min())
    assert set(train["Time"]).isdisjoint(set(test["Time"]))
    assert isinstance(train, pd.DataFrame)
