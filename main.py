"""
Meta-Knowledge Router (KRR) – Main Pipeline
════════════════════════════════════════════
End-to-end pipeline that wires together:
  Query Encoder → Intent Classifier → Uncertainty → Cost →
  Meta-Router → Knowledge Sources → Response Synthesis → Feedback

Usage:
    python main.py --mode train       # Train the intent classifier
    python main.py --mode evaluate    # Evaluate routing accuracy
    python main.py --mode query "..." # Route and answer a single query
    python main.py --mode interactive # Interactive Q&A loop
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

import config
from router import (
    QueryEncoder,
    IntentClassifier,
    UncertaintyEstimator,
    CostLatencyEstimator,
    MetaKnowledgeRouter,
)
from sources import ParametricSource, RAGSource, KnowledgeGraphSource, ToolSource
from synthesis import ResponseSynthesizer
from feedback import FeedbackLoop
from evaluation import Evaluator

console = Console()


# ── Helpers ───────────────────────────────────────────────────────────────

def load_training_data(path: str = "data/training_queries.json"):
    """Load labelled queries and convert labels to integers."""
    with open(path) as f:
        data = json.load(f)
    queries = [item["text"] for item in data["queries"]]
    label_map = {l: i for i, l in enumerate(config.ROUTE_LABELS)}
    labels = [label_map[item["label"]] for item in data["queries"]]
    return queries, labels


def build_pipeline(load_classifier: bool = False):
    """Construct the full KRR pipeline."""
    encoder = QueryEncoder()
    classifier = IntentClassifier(input_dim=encoder.embedding_dim)
    if load_classifier and Path(config.CLASSIFIER_MODEL_PATH).exists():
        classifier.load()
        console.print("[green]✓ Loaded trained classifier[/green]")

    uncertainty = UncertaintyEstimator(classifier)
    cost_est = CostLatencyEstimator()
    router = MetaKnowledgeRouter(encoder, classifier, uncertainty, cost_est)

    # Knowledge sources (initialized lazily / with error handling)
    sources = {}
    try:
        sources["parametric"] = ParametricSource()
    except Exception as e:
        console.print(f"[yellow]⚠ Parametric source unavailable: {e}[/yellow]")

    try:
        sources["rag"] = RAGSource()
    except Exception as e:
        console.print(f"[yellow]⚠ RAG source unavailable: {e}[/yellow]")

    try:
        sources["knowledge_graph"] = KnowledgeGraphSource()
    except Exception as e:
        console.print(f"[yellow]⚠ KG source unavailable: {e}[/yellow]")

    try:
        sources["tool"] = ToolSource()
    except Exception as e:
        console.print(f"[yellow]⚠ Tool source unavailable: {e}[/yellow]")

    synthesizer = ResponseSynthesizer()
    feedback = FeedbackLoop()

    return router, sources, synthesizer, feedback


# ── Mode: Train ───────────────────────────────────────────────────────────

def mode_train():
    console.print(Panel("[bold]Training Intent Classifier[/bold]", style="blue"))
    queries, labels = load_training_data()
    console.print(f"Loaded {len(queries)} labelled queries")

    encoder = QueryEncoder()
    classifier = IntentClassifier(input_dim=encoder.embedding_dim)
    router = MetaKnowledgeRouter(encoder, classifier)

    history = router.train_classifier(queries, labels, epochs=config.CLASSIFIER_EPOCHS)
    router.save_classifier()

    console.print(f"[green]✓ Training complete. Final loss: {history[-1]:.4f}[/green]")
    console.print(f"  Model saved to {config.CLASSIFIER_MODEL_PATH}")

    # Quick check
    console.print("\n[bold]Quick routing test:[/bold]")
    test_queries = [
        "What is the capital of France?",
        "Summarize the uploaded report.",
        "What companies does Elon Musk own?",
        "Calculate 2^32.",
    ]
    for q in test_queries:
        decision = router.route(q)
        console.print(f"  {q}")
        console.print(
            f"    → [cyan]{decision.selected_route}[/cyan] "
            f"(conf: {decision.confidence:.2f}, "
            f"uncertain: {decision.is_uncertain})\n"
        )


# ── Mode: Evaluate ────────────────────────────────────────────────────────

def mode_evaluate():
    console.print(Panel("[bold]Evaluating Router[/bold]", style="blue"))

    # Training set
    train_queries, train_labels_int = load_training_data()
    train_gold = [config.ROUTE_LABELS[i] for i in train_labels_int]

    router, _, _, _ = build_pipeline(load_classifier=True)
    evaluator = Evaluator(router)

    console.print("\n[bold]Training Set:[/bold]")
    train_report = evaluator.full_report(train_queries, train_gold)
    Evaluator.print_report(train_report)

    # Held-out test set
    test_path = Path("data/test_queries.json")
    if test_path.exists():
        test_queries, test_labels_int = load_training_data(str(test_path))
        test_gold = [config.ROUTE_LABELS[i] for i in test_labels_int]
        console.print("\n[bold]Held-out Test Set (unseen queries):[/bold]")
        test_report = evaluator.full_report(test_queries, test_gold)
        Evaluator.print_report(test_report)
    else:
        console.print("[yellow]No test set found at data/test_queries.json[/yellow]")


# ── Mode: Query ───────────────────────────────────────────────────────────

def mode_query(query: str, validate: bool = True):
    console.print(Panel(f"[bold]Query:[/bold] {query}", style="blue"))
    router, sources, synthesizer, feedback = build_pipeline(load_classifier=True)

    # 1. Route
    decision = router.route(query)
    console.print(f"\n[bold]Routing Decision:[/bold]")

    table = Table()
    table.add_column("Route", style="cyan")
    table.add_column("Raw Prob", justify="right")
    table.add_column("Adjusted", justify="right")
    for label in config.ROUTE_LABELS:
        marker = " ← SELECTED" if label == decision.selected_route else ""
        table.add_row(
            label + marker,
            f"{decision.raw_probabilities[label]:.3f}",
            f"{decision.adjusted_scores[label]:.3f}",
        )
    console.print(table)
    console.print(
        f"  Confidence: {decision.confidence:.3f} | "
        f"Entropy: {decision.entropy:.3f} | "
        f"Uncertain: {decision.is_uncertain} | "
        f"Fallback: {decision.fallback_used} | "
        f"Time: {decision.decision_time_ms:.1f}ms"
    )

    # 2. Fetch answer from the selected source
    route = decision.selected_route
    if route in sources:
        console.print(f"\n[bold]Querying [{route}] source...[/bold]")
        source_output = sources[route].answer(query)

        # 3. Synthesize
        result = synthesizer.synthesize(query, source_output, validate=validate)
        console.print(f"\n[bold green]Answer:[/bold green] {result['final_answer']}")
        if result.get("confidence") is not None:
            console.print(f"  Validation confidence: {result['confidence']}/100")
            console.print(f"  Assessment: {result.get('assessment', 'N/A')}")

        # 4. Log feedback
        feedback.log(
            query=query,
            selected_route=route,
            confidence=decision.confidence,
            is_uncertain=decision.is_uncertain,
            fallback_used=decision.fallback_used,
            answer_quality=result.get("confidence"),
            latency_ms=decision.decision_time_ms,
        )
    else:
        console.print(f"[red]Source '{route}' is not available. Set OPENAI_API_KEY.[/red]")


# ── Mode: Interactive ─────────────────────────────────────────────────────

def mode_interactive():
    console.print(Panel(
        "[bold]Meta-Knowledge Router – Interactive Mode[/bold]\n"
        "Type a query and see routing + answer. Type 'quit' to exit.",
        style="blue"
    ))
    router, sources, synthesizer, feedback = build_pipeline(load_classifier=True)

    while True:
        try:
            query = console.input("\n[bold cyan]Query>[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not query or query.lower() in ("quit", "exit", "q"):
            break

        decision = router.route(query)
        console.print(
            f"  [dim]→ Route: [cyan]{decision.selected_route}[/cyan] "
            f"(conf: {decision.confidence:.2f}, "
            f"entropy: {decision.entropy:.3f})[/dim]"
        )

        route = decision.selected_route
        if route in sources:
            source_output = sources[route].answer(query)
            result = synthesizer.synthesize(query, source_output, validate=False)
            console.print(f"\n  [green]{result['final_answer']}[/green]")
        else:
            console.print(f"  [red]Source '{route}' unavailable.[/red]")


# ── CLI entry point ───────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Meta-Knowledge Router (KRR)")
    parser.add_argument(
        "--mode",
        choices=["train", "evaluate", "query", "interactive"],
        default="train",
        help="Operation mode",
    )
    parser.add_argument("query", nargs="?", default=None, help="Query string (for --mode query)")
    parser.add_argument("--no-validate", action="store_true", help="Skip answer validation")
    args = parser.parse_args()

    if args.mode == "train":
        mode_train()
    elif args.mode == "evaluate":
        mode_evaluate()
    elif args.mode == "query":
        if not args.query:
            console.print("[red]Provide a query string.[/red]")
            sys.exit(1)
        mode_query(args.query, validate=not args.no_validate)
    elif args.mode == "interactive":
        mode_interactive()


if __name__ == "__main__":
    main()
