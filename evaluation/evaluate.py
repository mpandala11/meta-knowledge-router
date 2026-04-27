"""
Evaluator
─────────
Evaluates the Meta-Knowledge Router on:
  1. Routing accuracy  – does the classifier pick the right source?
  2. Answer quality    – is the final answer correct / high quality?
  3. Efficiency        – latency and token savings vs always-RAG baseline.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

import config
from router.meta_router import MetaKnowledgeRouter, RoutingDecision


class Evaluator:
    """End-to-end evaluation harness for the KRR system."""

    def __init__(self, router: MetaKnowledgeRouter):
        self.router = router

    # ── Routing accuracy ──────────────────────────────────────────────────
    def evaluate_routing(
        self,
        queries: list[str],
        gold_labels: list[str],
    ) -> dict:
        """
        Evaluate how well the router classifies queries.

        Returns accuracy, per-class precision/recall/F1, and confusion matrix.
        """
        predictions = []
        latencies = []
        for q in queries:
            decision = self.router.route(q)
            predictions.append(decision.selected_route)
            latencies.append(decision.decision_time_ms)

        acc = accuracy_score(gold_labels, predictions)
        report = classification_report(
            gold_labels, predictions, labels=config.ROUTE_LABELS, output_dict=True
        )
        cm = confusion_matrix(gold_labels, predictions, labels=config.ROUTE_LABELS)

        return {
            "accuracy": float(acc),
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
            "avg_latency_ms": float(np.mean(latencies)),
            "predictions": predictions,
        }

    # ── Efficiency comparison ─────────────────────────────────────────────
    def compare_efficiency(
        self,
        queries: list[str],
        gold_labels: list[str],
    ) -> dict:
        """
        Compare routing decisions vs always-RAG baseline on cost and
        latency estimates.
        """
        router_costs = []
        baseline_costs = []
        parametric_count = 0

        for q, gold in zip(queries, gold_labels):
            decision = self.router.route(q)
            route = decision.selected_route
            router_costs.append(config.ROUTE_COSTS.get(route, 1.0))
            baseline_costs.append(config.ROUTE_COSTS["rag"])
            if route == "parametric":
                parametric_count += 1

        total_router = sum(router_costs)
        total_baseline = sum(baseline_costs)
        savings_pct = (1 - total_router / total_baseline) * 100

        return {
            "router_total_cost": total_router,
            "baseline_total_cost": total_baseline,
            "cost_savings_pct": round(savings_pct, 2),
            "queries_routed_to_parametric": parametric_count,
            "total_queries": len(queries),
        }

    # ── Full report ───────────────────────────────────────────────────────
    def full_report(
        self,
        queries: list[str],
        gold_labels: list[str],
    ) -> dict:
        """Run all evaluations and return a combined report."""
        routing = self.evaluate_routing(queries, gold_labels)
        efficiency = self.compare_efficiency(queries, gold_labels)
        return {
            "routing": routing,
            "efficiency": efficiency,
        }

    @staticmethod
    def print_report(report: dict):
        """Pretty-print an evaluation report."""
        from rich.console import Console
        from rich.table import Table

        console = Console()

        # Routing accuracy
        r = report["routing"]
        console.print(f"\n[bold green]Routing Accuracy:[/bold green] {r['accuracy']:.2%}")
        console.print(f"[dim]Avg routing latency: {r['avg_latency_ms']:.1f} ms[/dim]\n")

        # Per-class metrics
        table = Table(title="Per-Class Metrics")
        table.add_column("Route", style="cyan")
        table.add_column("Precision", justify="right")
        table.add_column("Recall", justify="right")
        table.add_column("F1", justify="right")
        table.add_column("Support", justify="right")

        cr = r["classification_report"]
        for label in config.ROUTE_LABELS:
            if label in cr:
                m = cr[label]
                table.add_row(
                    label,
                    f"{m['precision']:.2f}",
                    f"{m['recall']:.2f}",
                    f"{m['f1-score']:.2f}",
                    str(int(m['support'])),
                )
        console.print(table)

        # Confusion matrix
        console.print("\n[bold]Confusion Matrix:[/bold]")
        console.print(f"Labels: {config.ROUTE_LABELS}")
        for row in r["confusion_matrix"]:
            console.print(f"  {row}")

        # Efficiency
        e = report["efficiency"]
        console.print(f"\n[bold yellow]Efficiency vs Always-RAG:[/bold yellow]")
        console.print(f"  Cost savings:   {e['cost_savings_pct']:.1f}%")
        console.print(
            f"  Parametric use: {e['queries_routed_to_parametric']}/{e['total_queries']} queries"
        )
