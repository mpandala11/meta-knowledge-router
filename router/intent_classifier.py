"""
Intent Classifier
─────────────────
A lightweight MLP that maps a query embedding to one of four knowledge-source
labels: parametric | rag | knowledge_graph | tool.

Supports:
  • training from labelled (embedding, label) pairs
  • single-query inference returning class probabilities
  • Monte Carlo dropout for uncertainty estimation
  • save / load checkpoints
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import config


class _ClassifierNet(nn.Module):
    """Two-hidden-layer MLP with dropout."""

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class IntentClassifier:
    """High-level wrapper around *_ClassifierNet*."""

    def __init__(
        self,
        input_dim: int = config.EMBEDDING_DIM,
        hidden_dim: int = config.CLASSIFIER_HIDDEN_DIM,
        num_classes: int = config.NUM_CLASSES,
        dropout: float = config.CLASSIFIER_DROPOUT,
        device: str | None = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.labels = config.ROUTE_LABELS
        self.model = _ClassifierNet(input_dim, hidden_dim, num_classes, dropout).to(self.device)

    # ── Training ──────────────────────────────────────────────────────────
    def train(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        epochs: int = config.CLASSIFIER_EPOCHS,
        lr: float = config.CLASSIFIER_LR,
        batch_size: int = config.CLASSIFIER_BATCH_SIZE,
    ) -> list[float]:
        """Train on (N, D) embeddings and (N,) integer labels. Returns per-epoch losses."""
        X = torch.tensor(embeddings, dtype=torch.float32)
        y = torch.tensor(labels, dtype=torch.long)
        dataset = TensorDataset(X, y)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        self.model.train()
        history: list[float] = []
        for epoch in range(epochs):
            total_loss = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                logits = self.model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(xb)
            avg = total_loss / len(dataset)
            history.append(avg)
        return history

    # ── Inference ─────────────────────────────────────────────────────────
    def predict(self, embedding: np.ndarray) -> dict:
        """
        Return {label: probability} dict for a single query embedding.
        """
        self.model.eval()
        with torch.no_grad():
            x = torch.tensor(embedding, dtype=torch.float32).unsqueeze(0).to(self.device)
            logits = self.model(x)
            probs = F.softmax(logits, dim=-1).squeeze().cpu().numpy()
        return {label: float(p) for label, p in zip(self.labels, probs)}

    def predict_top(self, embedding: np.ndarray) -> tuple[str, float]:
        """Return (best_label, confidence)."""
        probs = self.predict(embedding)
        best = max(probs, key=probs.get)
        return best, probs[best]

    # ── MC Dropout (for uncertainty) ──────────────────────────────────────
    def mc_dropout_predict(
        self, embedding: np.ndarray, n_samples: int = config.MC_DROPOUT_SAMPLES
    ) -> tuple[dict, float]:
        """
        Run *n_samples* stochastic forward passes with dropout enabled.
        Returns (mean_probs_dict, predictive_entropy).
        """
        self.model.train()  # keep dropout active
        x = torch.tensor(embedding, dtype=torch.float32).unsqueeze(0).to(self.device)
        all_probs = []
        for _ in range(n_samples):
            with torch.no_grad():
                logits = self.model(x)
                probs = F.softmax(logits, dim=-1).squeeze().cpu().numpy()
                all_probs.append(probs)
        mean_probs = np.mean(all_probs, axis=0)
        entropy = -np.sum(mean_probs * np.log(mean_probs + 1e-12))
        prob_dict = {label: float(p) for label, p in zip(self.labels, mean_probs)}
        return prob_dict, float(entropy)

    # ── Persistence ───────────────────────────────────────────────────────
    def save(self, path: str = config.CLASSIFIER_MODEL_PATH):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def load(self, path: str = config.CLASSIFIER_MODEL_PATH):
        self.model.load_state_dict(torch.load(path, map_location=self.device))
