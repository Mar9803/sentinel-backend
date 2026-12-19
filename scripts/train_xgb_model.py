"""
Addestra il Secondo Muro (XGBoost) sullo split temporale e salva modello + metriche.

Uso:
    python scripts/train_xgb_model.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.engine.xgb_offline import train_and_evaluate


def main() -> None:
    print("Addestramento XGBoost (Secondo Muro) sullo split temporale...")
    train_and_evaluate()


if __name__ == "__main__":
    main()
