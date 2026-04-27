"""
Configuration for the Meta-Knowledge Router (KRR) system.
Centralizes all hyperparameters, model paths, and source settings.
"""

import os
from dotenv import load_dotenv

load_dotenv()


# ── LLM Backend ──────────────────────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-3.5-turbo")
LLM_TEMPERATURE = 0.3
LLM_MAX_TOKENS = 512

# ── Query Encoder ────────────────────────────────────────────────────────────
ENCODER_MODEL = "all-MiniLM-L6-v2"  # lightweight sentence-transformer
EMBEDDING_DIM = 384

# ── Intent Classifier ────────────────────────────────────────────────────────
NUM_CLASSES = 4
ROUTE_LABELS = ["parametric", "rag", "knowledge_graph", "tool"]
CLASSIFIER_HIDDEN_DIM = 128
CLASSIFIER_DROPOUT = 0.2
CLASSIFIER_LR = 1e-3
CLASSIFIER_EPOCHS = 50
CLASSIFIER_BATCH_SIZE = 32
CLASSIFIER_MODEL_PATH = "models/intent_classifier.pt"

# ── Uncertainty Estimation ───────────────────────────────────────────────────
UNCERTAINTY_THRESHOLD = 0.65  # below this confidence → fallback to RAG
MC_DROPOUT_SAMPLES = 10       # Monte Carlo dropout forward passes

# ── Cost / Latency Weights ───────────────────────────────────────────────────
# Relative cost multipliers for each route (lower = cheaper)
ROUTE_COSTS = {
    "parametric":      1.0,
    "rag":             3.0,
    "knowledge_graph": 2.5,
    "tool":            2.0,
}
# Relative latency multipliers (lower = faster)
ROUTE_LATENCY = {
    "parametric":      1.0,
    "rag":             4.0,
    "knowledge_graph": 3.0,
    "tool":            2.5,
}
COST_WEIGHT = 0.15   # how much cost influences routing (vs. accuracy)
LATENCY_WEIGHT = 0.10

# ── RAG Settings ─────────────────────────────────────────────────────────────
RAG_COLLECTION = "krr_documents"
RAG_CHUNK_SIZE = 500
RAG_CHUNK_OVERLAP = 50
RAG_TOP_K = 5
RAG_PERSIST_DIR = "data/chroma_db"

# ── Knowledge Graph ──────────────────────────────────────────────────────────
KG_DATA_PATH = "data/knowledge_graph.json"

# ── Feedback Loop ────────────────────────────────────────────────────────────
FEEDBACK_LOG_PATH = "logs/routing_feedback.jsonl"
FEEDBACK_RETRAIN_EVERY = 100  # retrain classifier every N logged queries

# ── Evaluation ───────────────────────────────────────────────────────────────
EVAL_DATASETS = ["hotpotqa", "triviaqa", "nq"]
