"""
Query Encoder
─────────────
Converts a raw user query string into a dense vector representation
using a pre-trained sentence-transformer model.
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

import config


class QueryEncoder:
    """Thin wrapper around a SentenceTransformer for query embedding."""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or config.ENCODER_MODEL
        self._model = SentenceTransformer(self.model_name)

    # ── public API ────────────────────────────────────────────────────────
    def encode(self, query: str) -> np.ndarray:
        """Return a 1-D float32 embedding for *query*."""
        return self._model.encode(query, convert_to_numpy=True).astype(np.float32)

    def encode_batch(self, queries: list[str]) -> np.ndarray:
        """Return (N, D) embeddings for a list of queries."""
        return self._model.encode(queries, convert_to_numpy=True, show_progress_bar=True).astype(
            np.float32
        )

    @property
    def embedding_dim(self) -> int:
        return self._model.get_embedding_dimension()
