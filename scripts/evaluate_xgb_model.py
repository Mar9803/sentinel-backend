"""
Generate offline evaluation artifacts for the Sentinel XGBoost model.

The saved model is scored on the later temporal holdout. Precision, recall
and F1 use the live wall threshold.

Usage:
    python scripts/evaluate_xgb_model.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.engine.xgb_offline import evaluate_saved_model


def main() -> None:
    evaluate_saved_model()


if __name__ == "__main__":
    main()
