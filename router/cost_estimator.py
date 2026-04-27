"""
Cost & Latency Estimator
────────────────────────
Evaluates the expected cost and latency for each candidate route
and adjusts routing scores accordingly.
"""

from __future__ import annotations

import config


class CostLatencyEstimator:
    """Adjusts classification scores by penalising expensive / slow routes."""

    def __init__(
        self,
        cost_map: dict[str, float] | None = None,
        latency_map: dict[str, float] | None = None,
        cost_weight: float = config.COST_WEIGHT,
        latency_weight: float = config.LATENCY_WEIGHT,
    ):
        self.cost_map = cost_map or config.ROUTE_COSTS
        self.latency_map = latency_map or config.ROUTE_LATENCY
        self.w_cost = cost_weight
        self.w_latency = latency_weight

    def adjust_scores(self, probabilities: dict[str, float]) -> dict[str, float]:
        """
        Given raw classifier probabilities {label: p}, return adjusted scores
        that incorporate cost and latency penalties.

        adjusted_score = p  -  w_cost * norm_cost  -  w_latency * norm_latency

        Higher adjusted score → preferred route.
        """
        max_cost = max(self.cost_map.values())
        max_lat = max(self.latency_map.values())

        adjusted: dict[str, float] = {}
        for label, p in probabilities.items():
            norm_cost = self.cost_map.get(label, 1.0) / max_cost
            norm_lat = self.latency_map.get(label, 1.0) / max_lat
            penalty = self.w_cost * norm_cost + self.w_latency * norm_lat
            adjusted[label] = p - penalty
        return adjusted

    def get_cost_info(self) -> dict:
        """Return raw cost and latency maps for logging / display."""
        return {
            "cost_map": self.cost_map,
            "latency_map": self.latency_map,
            "cost_weight": self.w_cost,
            "latency_weight": self.w_latency,
        }
