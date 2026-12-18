"""Conteggi del feed, calcolati sulle etichette delle righe mostrate."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StreamMetrics:
    transactions_analyzed: int = 0
    always_correct: int = 0
    pipeline_correct: int = 0
    losses_avoided_eur: float = 0.0
    missed_fraud_eur: float = 0.0
    friction_eur: float = 0.0

    def reset(self) -> None:
        self.transactions_analyzed = 0
        self.always_correct = 0
        self.pipeline_correct = 0
        self.losses_avoided_eur = 0.0
        self.missed_fraud_eur = 0.0
        self.friction_eur = 0.0

    def apply_tick(self, *, amount: float, decision: str, is_fraud: bool) -> None:
        self.transactions_analyzed += 1
        blocked = decision == "BLOCK"
        if not is_fraud:
            self.always_correct += 1
        if blocked == is_fraud:
            self.pipeline_correct += 1
        if blocked and is_fraud:
            self.losses_avoided_eur += amount
        elif is_fraud:
            self.missed_fraud_eur += amount
        elif blocked:
            self.friction_eur += amount

    def _pct(self, correct: int) -> float | None:
        if self.transactions_analyzed == 0:
            return None
        return 100.0 * correct / self.transactions_analyzed

    @property
    def always_accuracy_pct(self) -> float | None:
        return self._pct(self.always_correct)

    @property
    def pipeline_accuracy_pct(self) -> float | None:
        return self._pct(self.pipeline_correct)
