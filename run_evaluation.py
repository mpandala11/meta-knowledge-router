"""
run_evaluation.py
─────────────────
Comprehensive evaluation script that:
  1. Trains the intent classifier on training data
  2. Evaluates on a held-out test set (generalization)
  3. Runs cross-validation
  4. Generates efficiency comparisons vs baselines
  5. Exports results to JSON and prints a full report

Usage:
    python run_evaluation.py
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold

import config
from router import (
    QueryEncoder,
    IntentClassifier,
    UncertaintyEstimator,
    CostLatencyEstimator,
    MetaKnowledgeRouter,
)

# ── Helpers ───────────────────────────────────────────────────────────────


def load_dataset(path: str) -> tuple[list[str], list[int], list[str]]:
    """Load queries, integer labels, and string labels from a JSON file."""
    with open(path) as f:
        data = json.load(f)
    label_map = {l: i for i, l in enumerate(config.ROUTE_LABELS)}
    queries = [item["text"] for item in data["queries"]]
    int_labels = [label_map[item["label"]] for item in data["queries"]]
    str_labels = [item["label"] for item in data["queries"]]
    return queries, int_labels, str_labels


def evaluate_on_set(
    router: MetaKnowledgeRouter,
    queries: list[str],
    gold_labels: list[str],
) -> dict:
    """Route all queries and compute classification metrics."""
    predictions = []
    latencies = []
    confidences = []
    uncertain_count = 0
    fallback_count = 0

    for q in queries:
        dec = router.route(q)
        predictions.append(dec.selected_route)
        latencies.append(dec.decision_time_ms)
        confidences.append(dec.confidence)
        if dec.is_uncertain:
            uncertain_count += 1
        if dec.fallback_used:
            fallback_count += 1

    acc = accuracy_score(gold_labels, predictions)
    macro_f1 = f1_score(gold_labels, predictions, labels=config.ROUTE_LABELS, average="macro")
    weighted_f1 = f1_score(
        gold_labels, predictions, labels=config.ROUTE_LABELS, average="weighted"
    )
    report = classification_report(
        gold_labels, predictions, labels=config.ROUTE_LABELS, output_dict=True
    )
    cm = confusion_matrix(gold_labels, predictions, labels=config.ROUTE_LABELS)

    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "avg_latency_ms": float(np.mean(latencies)),
        "std_latency_ms": float(np.std(latencies)),
        "avg_confidence": float(np.mean(confidences)),
        "uncertain_pct": uncertain_count / len(queries) * 100,
        "fallback_pct": fallback_count / len(queries) * 100,
        "predictions": predictions,
    }


def compute_efficiency(
    router: MetaKnowledgeRouter,
    queries: list[str],
    gold_labels: list[str],
) -> dict:
    """Compare KRR cost/latency vs always-RAG and always-parametric baselines."""
    route_counts = {r: 0 for r in config.ROUTE_LABELS}
    router_cost = 0.0
    router_latency = 0.0

    for q in queries:
        dec = router.route(q)
        r = dec.selected_route
        route_counts[r] += 1
        router_cost += config.ROUTE_COSTS.get(r, 1.0)
        router_latency += config.ROUTE_LATENCY.get(r, 1.0)

    n = len(queries)
    always_rag_cost = n * config.ROUTE_COSTS["rag"]
    always_rag_latency = n * config.ROUTE_LATENCY["rag"]
    always_param_cost = n * config.ROUTE_COSTS["parametric"]
    always_param_latency = n * config.ROUTE_LATENCY["parametric"]

    return {
        "route_distribution": route_counts,
        "krr_total_cost": router_cost,
        "krr_total_latency": router_latency,
        "always_rag_cost": always_rag_cost,
        "always_rag_latency": always_rag_latency,
        "always_parametric_cost": always_param_cost,
        "always_parametric_latency": always_param_latency,
        "cost_savings_vs_rag_pct": round((1 - router_cost / always_rag_cost) * 100, 2),
        "latency_savings_vs_rag_pct": round(
            (1 - router_latency / always_rag_latency) * 100, 2
        ),
    }


# ── Cross-validation ─────────────────────────────────────────────────────


def cross_validate(
    encoder: QueryEncoder,
    all_queries: list[str],
    all_labels_int: list[int],
    all_labels_str: list[str],
    n_folds: int = 5,
) -> dict:
    """Run stratified k-fold cross-validation and report mean/std metrics."""
    embeddings = encoder.encode_batch(all_queries)
    labels_arr = np.array(all_labels_int)

    kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    fold_accuracies = []
    fold_f1s = []

    for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(embeddings, labels_arr)):
        # Train
        classifier = IntentClassifier(input_dim=encoder.embedding_dim)
        classifier.train(embeddings[train_idx], labels_arr[train_idx], epochs=40)

        # Predict
        preds = []
        for i in val_idx:
            prob_dict = classifier.predict(embeddings[i])
            preds.append(max(prob_dict, key=prob_dict.get))

        gold = [all_labels_str[i] for i in val_idx]
        acc = accuracy_score(gold, preds)
        mf1 = f1_score(gold, preds, labels=config.ROUTE_LABELS, average="macro")
        fold_accuracies.append(acc)
        fold_f1s.append(mf1)
        print(f"  Fold {fold_idx + 1}/{n_folds}: Accuracy={acc:.2%}  F1={mf1:.4f}")

    return {
        "n_folds": n_folds,
        "mean_accuracy": float(np.mean(fold_accuracies)),
        "std_accuracy": float(np.std(fold_accuracies)),
        "mean_f1": float(np.mean(fold_f1s)),
        "std_f1": float(np.std(fold_f1s)),
        "fold_accuracies": [float(a) for a in fold_accuracies],
        "fold_f1s": [float(f) for f in fold_f1s],
    }


# ── Pretty printing ──────────────────────────────────────────────────────


def print_divider(title: str):
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def print_metrics(metrics: dict, title: str = ""):
    if title:
        print(f"\n── {title} ──")
    print(f"  Accuracy:       {metrics['accuracy']:.2%}")
    print(f"  Macro F1:       {metrics['macro_f1']:.4f}")
    print(f"  Weighted F1:    {metrics['weighted_f1']:.4f}")
    print(f"  Avg Latency:    {metrics['avg_latency_ms']:.1f} ± {metrics['std_latency_ms']:.1f} ms")
    print(f"  Avg Confidence: {metrics['avg_confidence']:.2%}")
    print(f"  Uncertain:      {metrics['uncertain_pct']:.1f}%")
    print(f"  Fallback:       {metrics['fallback_pct']:.1f}%")

    cr = metrics["classification_report"]
    print(f"\n  {'Route':<18} {'Prec':>6} {'Rec':>6} {'F1':>6} {'Supp':>6}")
    print(f"  {'-' * 44}")
    for label in config.ROUTE_LABELS:
        if label in cr:
            m = cr[label]
            print(
                f"  {label:<18} {m['precision']:>6.2f} {m['recall']:>6.2f} "
                f"{m['f1-score']:>6.2f} {int(m['support']):>6}"
            )

    print(f"\n  Confusion Matrix (rows=true, cols=predicted):")
    print(f"  Labels: {config.ROUTE_LABELS}")
    for row in metrics["confusion_matrix"]:
        print(f"    {row}")


def print_efficiency(eff: dict):
    print(f"\n── Efficiency Comparison ──")
    print(f"  Route distribution: {eff['route_distribution']}")
    print(f"\n  {'Metric':<25} {'KRR':>10} {'Always-RAG':>12} {'Always-Param':>14}")
    print(f"  {'-' * 63}")
    print(
        f"  {'Total cost':<25} {eff['krr_total_cost']:>10.1f} "
        f"{eff['always_rag_cost']:>12.1f} {eff['always_parametric_cost']:>14.1f}"
    )
    print(
        f"  {'Total latency':<25} {eff['krr_total_latency']:>10.1f} "
        f"{eff['always_rag_latency']:>12.1f} {eff['always_parametric_latency']:>14.1f}"
    )
    print(f"\n  Cost savings vs always-RAG:    {eff['cost_savings_vs_rag_pct']:.1f}%")
    print(f"  Latency savings vs always-RAG: {eff['latency_savings_vs_rag_pct']:.1f}%")


# ── Main ──────────────────────────────────────────────────────────────────


def main():
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    # Load data
    train_queries, train_labels_int, train_labels_str = load_dataset(
        "data/training_queries.json"
    )
    test_queries, test_labels_int, test_labels_str = load_dataset(
        "data/test_queries.json"
    )

    print(f"Training set: {len(train_queries)} queries")
    print(f"Test set:     {len(test_queries)} queries")

    # ── 1. Train ──────────────────────────────────────────────────────────
    print_divider("Step 1: Training Intent Classifier")

    encoder = QueryEncoder()
    classifier = IntentClassifier(input_dim=encoder.embedding_dim)
    uncertainty = UncertaintyEstimator(classifier)
    cost_est = CostLatencyEstimator()
    router = MetaKnowledgeRouter(encoder, classifier, uncertainty, cost_est)

    t0 = time.time()
    history = router.train_classifier(
        train_queries, train_labels_int, epochs=config.CLASSIFIER_EPOCHS
    )
    train_time = time.time() - t0
    router.save_classifier()

    print(f"  Training time:  {train_time:.1f}s")
    print(f"  Final loss:     {history[-1]:.6f}")
    print(f"  Loss reduction: {history[0]:.4f} → {history[-1]:.6f}")
    print(f"  Model saved to: {config.CLASSIFIER_MODEL_PATH}")

    # ── 2. Evaluate on training set ───────────────────────────────────────
    print_divider("Step 2: Training Set Evaluation")
    train_metrics = evaluate_on_set(router, train_queries, train_labels_str)
    print_metrics(train_metrics, "Training Set")

    # ── 3. Evaluate on held-out test set ──────────────────────────────────
    print_divider("Step 3: Test Set Evaluation (Generalization)")
    test_metrics = evaluate_on_set(router, test_queries, test_labels_str)
    print_metrics(test_metrics, "Test Set (unseen queries)")

    # ── 4. Cross-validation ───────────────────────────────────────────────
    print_divider("Step 4: 5-Fold Cross-Validation")
    all_queries = train_queries + test_queries
    all_labels_int = train_labels_int + test_labels_int
    all_labels_str = train_labels_str + test_labels_str
    cv_results = cross_validate(
        encoder, all_queries, all_labels_int, all_labels_str, n_folds=5
    )
    print(f"\n  Mean Accuracy: {cv_results['mean_accuracy']:.2%} ± {cv_results['std_accuracy']:.2%}")
    print(f"  Mean Macro F1: {cv_results['mean_f1']:.4f} ± {cv_results['std_f1']:.4f}")

    # ── 5. Efficiency analysis ────────────────────────────────────────────
    print_divider("Step 5: Efficiency Analysis")
    efficiency = compute_efficiency(router, test_queries, test_labels_str)
    print_efficiency(efficiency)

    # ── 6. Per-query analysis ─────────────────────────────────────────────
    print_divider("Step 6: Per-Query Routing Decisions (Test Set)")
    print(f"\n  {'Query':<60} {'Gold':<16} {'Pred':<16} {'Match'}")
    print(f"  {'-' * 100}")
    mismatches = []
    for q, gold, pred in zip(
        test_queries, test_labels_str, test_metrics["predictions"]
    ):
        match = "✓" if gold == pred else "✗"
        display_q = q[:57] + "..." if len(q) > 60 else q
        print(f"  {display_q:<60} {gold:<16} {pred:<16} {match}")
        if gold != pred:
            mismatches.append({"query": q, "gold": gold, "predicted": pred})

    if mismatches:
        print(f"\n  ⚠ {len(mismatches)} misclassified queries:")
        for m in mismatches:
            print(f"    - \"{m['query']}\" → gold={m['gold']}, pred={m['predicted']}")
    else:
        print(f"\n  ✓ All test queries correctly classified!")

    # ── 7. Save results ───────────────────────────────────────────────────
    print_divider("Step 7: Saving Results")
    full_results = {
        "train_metrics": {
            k: v
            for k, v in train_metrics.items()
            if k != "predictions"
        },
        "test_metrics": {
            k: v
            for k, v in test_metrics.items()
            if k != "predictions"
        },
        "cross_validation": cv_results,
        "efficiency": efficiency,
        "training": {
            "epochs": config.CLASSIFIER_EPOCHS,
            "final_loss": history[-1],
            "train_time_s": train_time,
            "n_train": len(train_queries),
            "n_test": len(test_queries),
        },
        "mismatches": mismatches,
    }

    output_path = results_dir / "evaluation_results.json"
    with open(output_path, "w") as f:
        json.dump(full_results, f, indent=2, default=str)
    print(f"  Results saved to {output_path}")

    # ── Summary ───────────────────────────────────────────────────────────
    print_divider("SUMMARY")
    print(f"  Train Accuracy:     {train_metrics['accuracy']:.2%}")
    print(f"  Test Accuracy:      {test_metrics['accuracy']:.2%}")
    print(f"  CV Accuracy:        {cv_results['mean_accuracy']:.2%} ± {cv_results['std_accuracy']:.2%}")
    print(f"  Test Macro F1:      {test_metrics['macro_f1']:.4f}")
    print(f"  Cost Savings (RAG): {efficiency['cost_savings_vs_rag_pct']:.1f}%")
    print(f"  Avg Routing Time:   {test_metrics['avg_latency_ms']:.1f} ms")
    print()


if __name__ == "__main__":
    main()
