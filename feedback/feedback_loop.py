"""
Feedback Loop
─────────────
Logs every routing decision and its outcome. Periodically retrains the
intent classifier on accumulated feedback to improve routing over time.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np

import config


class FeedbackLoop:
    """Logging and continuous learning from routing outcomes."""

    def __init__(self, log_path: str | None = None):
        self.log_path = log_path or config.FEEDBACK_LOG_PATH
        Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)
        self._count = self._count_entries()

    def _count_entries(self) -> int:
        if not os.path.exists(self.log_path):
            return 0
        with open(self.log_path) as f:
            return sum(1 for _ in f)

    def log(
        self,
        query: str,
        selected_route: str,
        confidence: float,
        is_uncertain: bool,
        fallback_used: bool,
        answer_quality: float | None = None,
        correct_route: str | None = None,
        latency_ms: float | None = None,
    ):
        """Append a routing event to the feedback log."""
        entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "query": query,
            "selected_route": selected_route,
            "confidence": confidence,
            "is_uncertain": is_uncertain,
            "fallback_used": fallback_used,
            "answer_quality": answer_quality,
            "correct_route": correct_route,
            "latency_ms": latency_ms,
        }
        with open(self.log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")
        self._count += 1

    def should_retrain(self) -> bool:
        return self._count > 0 and self._count % config.FEEDBACK_RETRAIN_EVERY == 0

    def get_training_data(self) -> tuple[list[str], list[str]]:
        """
        Extract (queries, correct_routes) from logs where correct_route
        was provided (i.e., supervised feedback).
        """
        queries, labels = [], []
        if not os.path.exists(self.log_path):
            return queries, labels
        with open(self.log_path) as f:
            for line in f:
                entry = json.loads(line.strip())
                if entry.get("correct_route"):
                    queries.append(entry["query"])
                    labels.append(entry["correct_route"])
        return queries, labels

    def get_stats(self) -> dict:
        """Compute summary statistics from the log."""
        if not os.path.exists(self.log_path):
            return {"total": 0}
        entries = []
        with open(self.log_path) as f:
            for line in f:
                entries.append(json.loads(line.strip()))
        if not entries:
            return {"total": 0}
        route_counts = {}
        fallback_count = 0
        quality_scores = []
        for e in entries:
            r = e["selected_route"]
            route_counts[r] = route_counts.get(r, 0) + 1
            if e.get("fallback_used"):
                fallback_count += 1
            if e.get("answer_quality") is not None:
                quality_scores.append(e["answer_quality"])
        return {
            "total": len(entries),
            "route_distribution": route_counts,
            "fallback_rate": fallback_count / len(entries),
            "avg_quality": float(np.mean(quality_scores)) if quality_scores else None,
        }
