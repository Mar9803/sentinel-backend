from __future__ import annotations

import numpy as np

from src.engine.xgb_offline import FEATURE_COLUMNS, fit_pipeline, temporal_split
from tests.conftest import make_card_frame


def test_scaler_sees_only_training_rows() -> None:
    frame = make_card_frame(40)
    train, test, _cutoff = temporal_split(frame)

    pipeline, split_meta = fit_pipeline(train)
    scaler = pipeline.named_steps["preprocessor"].named_transformers_["num"]

    train_means = train[FEATURE_COLUMNS].mean().to_numpy(dtype=float)
    full_means = frame[FEATURE_COLUMNS].mean().to_numpy(dtype=float)

    assert int(scaler.n_samples_seen_) == len(train)
    assert int(scaler.n_samples_seen_) != len(frame)
    assert split_meta["scaler_samples_seen"] == len(train)
    np.testing.assert_allclose(scaler.mean_, train_means, rtol=1e-10, atol=1e-10)
    assert not np.allclose(scaler.mean_, full_means)
    assert float(test["Amount"].mean()) > float(train["Amount"].mean())
