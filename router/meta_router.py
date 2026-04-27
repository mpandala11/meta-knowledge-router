"""
Meta-Knowledge Router
─────────────────────
Central decision unit that combines intent classification, uncertainty
estimation, and cost/latency signals to dynamically select the best
knowledge source for each incoming query.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

import config
from .query_encoder import QueryEncoder
from .intent_classifier import IntentClassifier
from .uncertainty_estimator import UncertaintyEstimator
from .cost_estimator import CostLatencyEstimator


@dataclass
class RoutingDecision:
    """Container for the full routing decision and diagnostics."""
    query: str
    selected_route: str
    confidence: float
    is_uncertain: bool
    raw_probabilities: dict[str, float]
    adjusted_scores: dict[str, float]
    entropy: float
    fallback_used: bool
    decision_time_ms: float
    metadata: dict[str, Any] = field(default_factory=dict)


class MetaKnowledgeRouter:
    """
    Orchestrates query encoding → classification → uncertainty check →
    cost adjustment → final route selection.
    """

    def __init__(
        self,
        encoder: QueryEncoder | None = None,
        classifier: IntentClassifier | None = None,
        uncertainty: UncertaintyEstimator | None = None,
        cost_estimator: CostLatencyEstimator | None = None,
    ):
        self.encoder = encoder or QueryEncoder()
        self.classifier = classifier or IntentClassifier(
            input_dim=self.encoder.embedding_dim
        )
        self.uncertainty = uncertainty or UncertaintyEstimator(self.classifier)
        self.cost_est = cost_estimator or CostLatencyEstimator()

    # ── Core routing logic ────────────────────────────────────────────────
    def route(self, query: str) -> RoutingDecision:
        """
        Full routing pipeline for a single query.

        1. Encode the query.
        2. Run MC-dropout to get probabilities + entropy.
        3. If uncertain → fallback to RAG (safe default).
        4. Adjust scores by cost/latency.
        5. Pick the route with the highest adjusted score.
        """
        t0 = time.perf_counter()

        # Step 1 – Encode
        embedding = self.encoder.encode(query)

        # Step 2 – Uncertainty-aware classification
        unc = self.uncertainty.estimate(embedding)
        raw_probs = unc["probabilities"]
        entropy = unc["entropy"]
        is_uncertain = unc["is_uncertain"]

        # Step 3 – Fallback
        fallback_used = False
        if is_uncertain:
            fallback_used = True
            # Boost RAG probability for safe fallback
            raw_probs = dict(raw_probs)
            raw_probs["rag"] = max(raw_probs["rag"], 0.6)
            # Re-normalise
            total = sum(raw_probs.values())
            raw_probs = {k: v / total for k, v in raw_probs.items()}

        # Step 4 – Cost/latency adjustment
        adjusted = self.cost_est.adjust_scores(raw_probs)

        # Step 5 – Select best route
        selected = max(adjusted, key=adjusted.get)
        confidence = raw_probs[selected]

        dt = (time.perf_counter() - t0) * 1000  # ms

        return RoutingDecision(
            query=query,
            selected_route=selected,
            confidence=confidence,
            is_uncertain=is_uncertain,
            raw_probabilities=raw_probs,
            adjusted_scores=adjusted,
            entropy=entropy,
            fallback_used=fallback_used,
            decision_time_ms=round(dt, 2),
        )

    # ── Batch routing ─────────────────────────────────────────────────────
    def route_batch(self, queries: list[str]) -> list[RoutingDecision]:
        return [self.route(q) for q in queries]

    # ── Training helper ───────────────────────────────────────────────────
    def train_classifier(
        self,
        queries: list[str],
        labels: list[int],
        **train_kwargs,
    ) -> list[float]:
        """Encode queries and train the intent classifier. Returns loss history."""
        embeddings = self.encoder.encode_batch(queries)
        labels_arr = np.array(labels)
        history = self.classifier.train(embeddings, labels_arr, **train_kwargs)
        return history

    def save_classifier(self, path: str = config.CLASSIFIER_MODEL_PATH):
        self.classifier.save(path)

    def load_classifier(self, path: str = config.CLASSIFIER_MODEL_PATH):
        self.classifier.load(path)
