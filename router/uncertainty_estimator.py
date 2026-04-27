"""
Uncertainty Estimator
─────────────────────
Wraps the classifier's MC-dropout predictions and exposes a clean API
for the meta-router to query confidence and decide on fallback behaviour.
"""

from __future__ import annotations

import numpy as np

import config
from .intent_classifier import IntentClassifier


class UncertaintyEstimator:
    """Estimates how confident the router should be about its routing decision."""

    def __init__(
        self,
        classifier: IntentClassifier,
        threshold: float = config.UNCERTAINTY_THRESHOLD,
        mc_samples: int = config.MC_DROPOUT_SAMPLES,
    ):
        self.classifier = classifier
        self.threshold = threshold
        self.mc_samples = mc_samples

    def estimate(self, embedding: np.ndarray) -> dict:
        """
        Returns
        -------
        {
            "probabilities": {label: float, …},
            "entropy":       float,
            "top_label":     str,
            "top_confidence": float,
            "is_uncertain":  bool,   # True when confidence < threshold
        }
        """
        probs, entropy = self.classifier.mc_dropout_predict(embedding, self.mc_samples)
        top_label = max(probs, key=probs.get)
        top_conf = probs[top_label]
        return {
            "probabilities": probs,
            "entropy": entropy,
            "top_label": top_label,
            "top_confidence": top_conf,
            "is_uncertain": top_conf < self.threshold,
        }
