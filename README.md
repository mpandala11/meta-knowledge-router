# Meta-Knowledge Router (KRR)

A unified meta-reasoning system for LLMs that dynamically routes each query to the most appropriate knowledge source at inference time.

## Overview

Instead of treating every query the same way, KRR first reasons about *where the answer should come from*, then routes to the optimal knowledge source:

| Route | When to Use | Example |
|-------|-------------|---------|
| 🧠 **Parametric Memory** | Common, stable factual questions | "What is the capital of France?" |
| 📄 **RAG** | Document-heavy, domain-specific queries | "Summarize the uploaded report" |
| 🔗 **Knowledge Graph** | Structured, multi-hop relational queries | "What companies does Elon Musk own?" |
| 🔧 **Tools/APIs** | Calculations, real-time data, executable tasks | "Calculate 2^64" |

## Architecture

```
User Query → Query Encoder → [Intent Classification]
                              [Uncertainty Estimation] → Meta-Router → Source → Response Synthesis → Answer
                              [Cost/Latency Estimation]                  ↑                              |
                                                                         └──────── Feedback Loop ────────┘
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Intent Classifier

```bash
python main.py --mode train
```

### 3. Evaluate Routing Accuracy

```bash
python main.py --mode evaluate
```

### 4. Route a Single Query (routing only, no API key needed)

```bash
python main.py --mode query "What movies did Christopher Nolan direct?"
```

### 5. Interactive Mode

```bash
python main.py --mode interactive
```

### 6. Web Demo (Gradio)

```bash
python demo.py
```

## Setting Up Answer Generation (Optional)

To get actual generated answers (not just routing), set your OpenAI API key:

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

## Project Structure

```
├── config.py                  # Central configuration
├── main.py                    # CLI pipeline (train/evaluate/query/interactive)
├── demo.py                    # Gradio web demo
├── router/
│   ├── query_encoder.py       # Sentence-transformer embeddings
│   ├── intent_classifier.py   # MLP classifier with MC dropout
│   ├── uncertainty_estimator.py
│   ├── cost_estimator.py      # Cost/latency-aware scoring
│   └── meta_router.py         # Central routing decision unit
├── sources/
│   ├── parametric.py          # Direct LLM generation
│   ├── rag.py                 # ChromaDB + LLM synthesis
│   ├── knowledge_graph.py     # NetworkX graph querying
│   └── tools.py               # Calculator, datetime, etc.
├── synthesis/
│   └── response_synthesis.py  # Answer validation & integration
├── feedback/
│   └── feedback_loop.py       # Logging + continuous learning
├── evaluation/
│   └── evaluate.py            # Routing accuracy & efficiency metrics
└── data/
    ├── training_queries.json   # 80 labelled training examples
    └── knowledge_graph.json    # Sample KG triples
```

## Key Design Decisions

1. **Lightweight router** – MLP classifier (~10K params) adds <5ms overhead per query
2. **MC Dropout uncertainty** – Detects when the classifier is unsure and falls back to RAG
3. **Cost-aware scoring** – Penalizes expensive routes when a cheaper one is nearly as confident
4. **Feedback loop** – Logs every decision for continuous improvement
5. **Modular sources** – Each knowledge source is a pluggable module with a standard `.answer()` interface
