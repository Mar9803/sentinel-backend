"""
Addestra XGBoost sullo split temporale e scrive modello + metriche holdout.

Uso:
    python scripts/train_and_evaluate_xgb.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.engine.xgb_offline import train_and_evaluate


def main() -> None:
    train_and_evaluate()


if __name__ == "__main__":
    main()
