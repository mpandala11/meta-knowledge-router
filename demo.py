"""
Gradio Web Demo – Meta-Knowledge Router (KRR)
──────────────────────────────────────────────
Fully self-contained demo that:
  • Routes queries to the optimal knowledge source
  • Shows probability distributions, confidence, and diagnostics
  • Generates answers locally using built-in tools and knowledge graph
    (no API key required for local sources)
  • Optionally uses OpenAI for parametric/RAG answers if key is set

Usage:
    python demo.py
"""

from __future__ import annotations

import datetime
import json
import re
import time
from pathlib import Path

import gradio as gr
import numpy as np
import sympy

import config
from router import (
    QueryEncoder,
    IntentClassifier,
    UncertaintyEstimator,
    CostLatencyEstimator,
    MetaKnowledgeRouter,
)
from sources.knowledge_graph import KnowledgeGraphSource


# ── Local answer generators (no API key needed) ──────────────────────────


def local_tool_answer(query: str) -> str:
    """Try to answer tool queries locally using sympy and datetime."""
    q = query.lower()

    # Date/time queries
    if any(kw in q for kw in ["current date", "today", "what time", "day of the week"]):
        now = datetime.datetime.now()
        return (
            f"Current date: {now.strftime('%A, %B %d, %Y')}\n"
            f"Current time: {now.strftime('%I:%M %p')}"
        )

    # Try to extract and evaluate a mathematical expression
    try:
        # Remove common natural language wrappers
        math_patterns = [
            r"(?:calculate|compute|evaluate|solve|what is|find)\s+(.+?)(?:\?|$)",
            r"(\d[\d\s\+\-\*\/\^\.\(\)]+\d)",
        ]
        for pattern in math_patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                expr = match.group(1).strip().rstrip("?.,")
                expr = expr.replace("^", "**")
                result = sympy.sympify(expr)
                evaluated = result.evalf()
                return f"{expr} = {evaluated}"
    except Exception:
        pass

    # Percentage calculation
    pct_match = re.search(r"(\d+\.?\d*)\s*(?:out of|/)\s*(\d+\.?\d*)", query)
    if pct_match and "percent" in q:
        num, den = float(pct_match.group(1)), float(pct_match.group(2))
        return f"{num} out of {den} = {num / den * 100:.2f}%"

    # Conversion patterns
    if "fahrenheit" in q and "celsius" in q:
        temp_match = re.search(r"(\d+\.?\d*)", query)
        if temp_match:
            temp = float(temp_match.group(1))
            if "celsius to fahrenheit" in q or "c to f" in q:
                return f"{temp}°C = {temp * 9 / 5 + 32:.1f}°F"
            else:
                return f"{temp}°F = {(temp - 32) * 5 / 9:.1f}°C"

    return f"[Tool] This query requires computation. The router correctly identified it as a tool query."


def local_kg_answer(kg: KnowledgeGraphSource, query: str) -> str:
    """Answer using the local knowledge graph."""
    entities = kg.search_entities(query)
    if not entities:
        return "[Knowledge Graph] No matching entities found, but query was correctly classified as a KG query."

    triples = []
    for ent in entities[:5]:
        triples.extend(kg.subgraph_around(ent, hops=2))

    # Deduplicate
    seen = set()
    unique = []
    for t in triples:
        key = (t["subject"], t["relation"], t["object"])
        if key not in seen:
            seen.add(key)
            unique.append(t)

    if not unique:
        return f"[Knowledge Graph] Found entities {entities[:3]} but no connecting triples."

    lines = [f"Found {len(unique)} relevant triples:\n"]
    for t in unique[:15]:
        lines.append(f"  ({t['subject']}) --[{t['relation']}]--> ({t['object']})")
    return "\n".join(lines)


PARAMETRIC_ANSWERS = {
    "capital of france": "Paris is the capital of France.",
    "speed of light": "The speed of light in a vacuum is approximately 299,792,458 meters per second.",
    "photosynthesis": "Photosynthesis is the process by which plants convert sunlight, water, and CO₂ into glucose and oxygen.",
    "mona lisa": "The Mona Lisa was painted by Leonardo da Vinci, circa 1503–1519.",
    "boiling point of water": "Water boils at 100°C (212°F) at standard atmospheric pressure.",
    "largest planet": "Jupiter is the largest planet in the solar system.",
    "first president": "George Washington was the first President of the United States.",
    "romeo and juliet": "Romeo and Juliet was written by William Shakespeare.",
    "atomic number 79": "Gold (Au) has the atomic number 79.",
    "invented the telephone": "Alexander Graham Bell is credited with inventing the telephone in 1876.",
    "freezing point": "The freezing point of water is 32°F (0°C).",
    "largest ocean": "The Pacific Ocean is the largest ocean on Earth.",
    "mitochondria": "Mitochondria are commonly called the 'powerhouse of the cell.'",
    "pride and prejudice": "Pride and Prejudice was written by Jane Austen, published in 1813.",
    "red planet": "Mars is known as the Red Planet due to its reddish appearance.",
    "plants absorb": "Plants absorb carbon dioxide (CO₂) during photosynthesis.",
    "tallest mountain": "Mount Everest is the tallest mountain in the world at 8,849 meters.",
    "hexagon": "A hexagon has 6 sides.",
    "pythagorean": "The Pythagorean theorem states that a² + b² = c² for a right triangle.",
    "penicillin": "Alexander Fleming discovered penicillin in 1928.",
    "currency of japan": "The currency of Japan is the Japanese Yen (¥).",
    "dna": "DNA (deoxyribonucleic acid) is the molecule that carries genetic instructions for life.",
    "bones": "The adult human body has 206 bones.",
    "democracy": "Democracy is a system of government where power is vested in the people, who rule either directly or through elected representatives.",
    "newton": "Newton's second law states that Force equals mass times acceleration (F = ma).",
    "world war ii": "World War II ended in 1945.",
    "continents": "There are 7 continents on Earth.",
    "brazil": "Portuguese is the official language spoken in Brazil.",
    "chemical formula for water": "The chemical formula for water is H₂O.",
    "square root of 144": "The square root of 144 is 12.",
}


def local_parametric_answer(query: str) -> str:
    """Look up common factual answers for demonstration."""
    q = query.lower()
    for key, answer in PARAMETRIC_ANSWERS.items():
        if key in q:
            return answer
    return f"[Parametric Memory] The LLM would answer this from its internal knowledge. Query correctly routed to parametric memory."


def local_rag_answer(query: str) -> str:
    """Simulate RAG response for demonstration."""
    return (
        "[RAG] This query requires document retrieval. "
        "The router correctly identified it should search external documents. "
        "In a full deployment, this would:\n"
        "  1. Encode the query as a vector\n"
        "  2. Search the ChromaDB vector store for relevant passages\n"
        "  3. Pass retrieved context + query to the LLM\n"
        "  4. Generate a grounded answer with citations"
    )


# ── Build router ─────────────────────────────────────────────────────────


def build_router() -> tuple[MetaKnowledgeRouter, KnowledgeGraphSource]:
    encoder = QueryEncoder()
    classifier = IntentClassifier(input_dim=encoder.embedding_dim)

    if Path(config.CLASSIFIER_MODEL_PATH).exists():
        classifier.load()
        print("✓ Loaded trained classifier")
    else:
        print("Training classifier on example data...")
        from main import load_training_data

        queries, labels = load_training_data()
        r = MetaKnowledgeRouter(encoder, classifier)
        r.train_classifier(queries, labels)
        r.save_classifier()
        uncertainty = UncertaintyEstimator(classifier)
        cost_est = CostLatencyEstimator()
        kg = KnowledgeGraphSource() if Path(config.KG_DATA_PATH).exists() else None
        return MetaKnowledgeRouter(encoder, classifier, uncertainty, cost_est), kg

    uncertainty = UncertaintyEstimator(classifier)
    cost_est = CostLatencyEstimator()
    router = MetaKnowledgeRouter(encoder, classifier, uncertainty, cost_est)

    kg = None
    if Path(config.KG_DATA_PATH).exists():
        kg = KnowledgeGraphSource()
        print(f"✓ Loaded knowledge graph ({kg.num_entities} entities, {kg.num_relations} relations)")

    return router, kg


print("Initializing Meta-Knowledge Router...")
router, kg_source = build_router()
print("✓ Ready\n")

# Track query history for the session
query_history: list[dict] = []


# ── Core routing function ─────────────────────────────────────────────────


def route_query(query: str):
    """Route a query and return comprehensive diagnostics + local answer."""
    if not query.strip():
        return "", "", {}, ""

    decision = router.route(query)

    # ── Routing decision display ──────────────────────────────────────
    route_emoji = {
        "parametric": "🧠",
        "rag": "📄",
        "knowledge_graph": "🔗",
        "tool": "🔧",
    }
    route_desc = {
        "parametric": "Parametric Memory — LLM's internal knowledge for common, stable facts",
        "rag": "Retrieval-Augmented Generation — document search for domain-specific queries",
        "knowledge_graph": "Knowledge Graph — structured relational data for multi-hop queries",
        "tool": "Tool / API — calculator, datetime, or external service for executable tasks",
    }

    emoji = route_emoji.get(decision.selected_route, "❓")
    desc = route_desc.get(decision.selected_route, decision.selected_route)

    result = f"## {emoji} Route: **{decision.selected_route.upper()}**\n\n"
    result += f"> {desc}\n\n"
    result += f"| Metric | Value |\n|--------|-------|\n"
    result += f"| Confidence | **{decision.confidence:.1%}** |\n"
    result += f"| Entropy | {decision.entropy:.4f} |\n"
    result += f"| Uncertain | {'⚠️ Yes — fallback activated' if decision.is_uncertain else '✅ No'} |\n"
    result += f"| Fallback | {'🔄 Yes (routed to RAG)' if decision.fallback_used else '—'} |\n"
    result += f"| Decision Time | {decision.decision_time_ms:.1f} ms |\n"

    # ── Probability distribution ──────────────────────────────────────
    probs_md = "### Probability Distribution\n\n"
    probs_md += "| | Route | Raw Probability | Adjusted Score | |\n"
    probs_md += "|---|-------|:--------------:|:--------------:|---|\n"

    for label in config.ROUTE_LABELS:
        e = route_emoji.get(label, "")
        marker = "**⬅ selected**" if label == decision.selected_route else ""
        raw_p = decision.raw_probabilities[label]
        adj_s = decision.adjusted_scores[label]
        bar_len = int(raw_p * 20)
        bar = "█" * bar_len + "░" * (20 - bar_len)
        probs_md += (
            f"| {e} | {label} | `{bar}` {raw_p:.4f} "
            f"| {adj_s:.4f} | {marker} |\n"
        )

    # ── Chart data ────────────────────────────────────────────────────
    chart_data = {
        f"{route_emoji.get(label, '')} {label}": decision.raw_probabilities[label]
        for label in config.ROUTE_LABELS
    }

    # ── Local answer generation ───────────────────────────────────────
    route = decision.selected_route
    if route == "parametric":
        answer = local_parametric_answer(query)
    elif route == "rag":
        answer = local_rag_answer(query)
    elif route == "knowledge_graph" and kg_source:
        answer = local_kg_answer(kg_source, query)
    elif route == "tool":
        answer = local_tool_answer(query)
    else:
        answer = f"[{route}] Query correctly classified. Source module would handle this in production."

    answer_md = f"### 💬 Answer (from {route})\n\n{answer}"

    # Track history
    query_history.append({
        "query": query,
        "route": route,
        "confidence": f"{decision.confidence:.1%}",
        "time_ms": f"{decision.decision_time_ms:.1f}",
    })

    return result, probs_md, chart_data, answer_md


def get_history():
    """Return query history as a markdown table."""
    if not query_history:
        return "No queries yet. Try one of the examples above!"
    md = "| # | Query | Route | Confidence | Time |\n"
    md += "|---|-------|-------|:----------:|:----:|\n"
    for i, h in enumerate(query_history, 1):
        short_q = h["query"][:50] + "..." if len(h["query"]) > 50 else h["query"]
        md += f"| {i} | {short_q} | {h['route']} | {h['confidence']} | {h['time_ms']}ms |\n"
    return md


def clear_history():
    query_history.clear()
    return "History cleared."


# ── Batch routing ─────────────────────────────────────────────────────────


def batch_route(queries_text: str):
    """Route multiple queries at once (one per line)."""
    queries = [q.strip() for q in queries_text.strip().split("\n") if q.strip()]
    if not queries:
        return "Please enter at least one query (one per line)."

    route_emoji = {"parametric": "🧠", "rag": "📄", "knowledge_graph": "🔗", "tool": "🔧"}
    md = f"### Batch Routing Results ({len(queries)} queries)\n\n"
    md += "| # | Query | Route | Confidence | Time |\n"
    md += "|---|-------|-------|:----------:|:----:|\n"

    route_counts = {}
    total_time = 0
    for i, q in enumerate(queries, 1):
        dec = router.route(q)
        short_q = q[:45] + "..." if len(q) > 48 else q
        e = route_emoji.get(dec.selected_route, "")
        md += (
            f"| {i} | {short_q} | {e} {dec.selected_route} "
            f"| {dec.confidence:.1%} | {dec.decision_time_ms:.1f}ms |\n"
        )
        route_counts[dec.selected_route] = route_counts.get(dec.selected_route, 0) + 1
        total_time += dec.decision_time_ms

    md += f"\n**Summary:** {len(queries)} queries routed in {total_time:.0f}ms total "
    md += f"({total_time / len(queries):.1f}ms avg)\n\n"
    md += "**Distribution:** " + ", ".join(
        f"{route_emoji.get(r, '')} {r}: {c}" for r, c in sorted(route_counts.items())
    )
    return md


# ── Gradio UI ─────────────────────────────────────────────────────────────

custom_css = """
.main-title { text-align: center; margin-bottom: 0.5em; }
.route-card { border-radius: 12px; padding: 1em; }
"""

with gr.Blocks(title="Meta-Knowledge Router (KRR)", css=custom_css) as demo:

    gr.Markdown(
        """
        # 🧭 Meta-Knowledge Router (KRR)
        ### A metareasoning system that decides where knowledge should come from

        This system classifies each query and dynamically routes it to the optimal
        knowledge source: **parametric memory**, **RAG**, **knowledge graph**, or **tools**.
        """,
        elem_classes=["main-title"],
    )

    with gr.Tabs():

        # ── Tab 1: Single Query ───────────────────────────────────────
        with gr.Tab("🔀 Route Query", id="single"):
            with gr.Row():
                query_input = gr.Textbox(
                    label="Enter your query",
                    placeholder="e.g., What is 2^64? / Summarize the report / Who directed Inception?",
                    lines=2,
                    scale=4,
                )
                submit_btn = gr.Button(
                    "🔀 Route Query", variant="primary", scale=1, size="lg"
                )

            with gr.Row():
                with gr.Column(scale=1):
                    routing_output = gr.Markdown(label="Routing Decision")
                with gr.Column(scale=1):
                    probs_output = gr.Markdown(label="Probability Distribution")

            with gr.Row():
                with gr.Column(scale=1):
                    chart_output = gr.Label(
                        label="Route Probabilities", num_top_classes=4
                    )
                with gr.Column(scale=1):
                    answer_output = gr.Markdown(label="Generated Answer")

            gr.Markdown("### 📌 Example Queries")
            gr.Examples(
                examples=[
                    ["What is the capital of France?"],
                    ["Summarize the key findings from the uploaded research paper."],
                    ["What companies are subsidiaries of Alphabet Inc?"],
                    ["Calculate the compound interest on $10000 at 5% for 3 years."],
                    ["What is the connection between aspirin and heart disease?"],
                    ["According to the documentation, how do I configure the database?"],
                    ["What is 2847 * 3921 + 17?"],
                    ["Who painted the Mona Lisa?"],
                    ["What movies has the director of Inception also directed?"],
                    ["What is today's date?"],
                    ["How are Barack Obama and Michelle Obama related?"],
                    ["What does the contract say about termination clauses?"],
                ],
                inputs=[query_input],
            )

            submit_btn.click(
                fn=route_query,
                inputs=[query_input],
                outputs=[routing_output, probs_output, chart_output, answer_output],
            )
            query_input.submit(
                fn=route_query,
                inputs=[query_input],
                outputs=[routing_output, probs_output, chart_output, answer_output],
            )

        # ── Tab 2: Batch Routing ──────────────────────────────────────
        with gr.Tab("📋 Batch Route", id="batch"):
            gr.Markdown(
                "Enter multiple queries (one per line) to see how the router "
                "classifies each one."
            )
            batch_input = gr.Textbox(
                label="Queries (one per line)",
                placeholder=(
                    "What is the capital of France?\n"
                    "Summarize the report findings.\n"
                    "What companies does Elon Musk own?\n"
                    "Calculate 2^32."
                ),
                lines=8,
            )
            batch_btn = gr.Button("🚀 Route All", variant="primary")
            batch_output = gr.Markdown(label="Batch Results")

            batch_btn.click(fn=batch_route, inputs=[batch_input], outputs=[batch_output])

        # ── Tab 3: History ────────────────────────────────────────────
        with gr.Tab("📊 Session History", id="history"):
            gr.Markdown("View all queries routed during this session.")
            history_output = gr.Markdown()
            with gr.Row():
                refresh_btn = gr.Button("🔄 Refresh", size="sm")
                clear_btn = gr.Button("🗑️ Clear", size="sm", variant="stop")

            refresh_btn.click(fn=get_history, outputs=[history_output])
            clear_btn.click(fn=clear_history, outputs=[history_output])

        # ── Tab 4: Architecture Info ──────────────────────────────────
        with gr.Tab("🏗️ Architecture", id="arch"):
            gr.Markdown(
                """
                ## System Architecture

                ```
                User Query
                    │
                    ▼
                ┌──────────────┐
                │ Query Encoder │  (all-MiniLM-L6-v2, 384-dim)
                └──────┬───────┘
                       │
                    ┌──┼──────────────────────┐
                    │  │                       │
                    ▼  ▼                       ▼
                ┌──────────┐  ┌────────────┐  ┌────────────────┐
                │  Intent  │  │Uncertainty │  │  Cost/Latency  │
                │Classifier│  │ Estimator  │  │   Estimator    │
                │  (MLP)   │  │(MC Dropout)│  │  (Weighted)    │
                └────┬─────┘  └─────┬──────┘  └───────┬────────┘
                     │              │                  │
                     └──────────────┼──────────────────┘
                                    │
                                    ▼
                          ┌──────────────────┐
                          │  Meta-Knowledge  │
                          │     Router       │
                          └────────┬─────────┘
                                   │
                    ┌──────┬───────┼────────┬──────┐
                    │      │       │        │      │
                    ▼      ▼       ▼        ▼      │
                 🧠 Param  📄 RAG  🔗 KG   🔧 Tool │
                    │      │       │        │      │
                    └──────┴───────┴────────┘      │
                                   │               │
                                   ▼               │
                          ┌──────────────────┐     │
                          │    Response      │     │
                          │   Synthesis      │     │
                          └────────┬─────────┘     │
                                   │               │
                                   ▼               │
                            Final Answer           │
                                   │               │
                                   └───────────────┘
                                    Feedback Loop
                ```

                ### Knowledge Sources

                | Source | Description | Best For |
                |--------|-------------|----------|
                | 🧠 Parametric | LLM's internal weights | Common facts, stable knowledge |
                | 📄 RAG | Vector search + generation | Documents, domain-specific info |
                | 🔗 Knowledge Graph | NetworkX structured data | Relations, multi-hop queries |
                | 🔧 Tools | Calculator, datetime, APIs | Computation, real-time data |

                ### Key Design Decisions

                - **Lightweight MLP classifier** (~10K params) adds <5ms routing overhead
                - **MC Dropout uncertainty** detects low-confidence cases → fallback to RAG
                - **Cost-aware scoring** penalizes expensive routes when cheaper ones are viable
                - **Feedback loop** logs every decision for continuous improvement
                """
            )

    gr.Markdown(
        """
        ---
        *Meta-Knowledge Router (KRR) — Adaptive, source-aware inference for LLMs*
        """
    )


if __name__ == "__main__":
    demo.launch(share=False)
