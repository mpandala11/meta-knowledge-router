"""
RAG Source
──────────
Retrieval-Augmented Generation: embeds documents in a ChromaDB vector store,
retrieves relevant passages at query time, and uses the LLM to synthesise
an answer grounded in the retrieved context.
"""

from __future__ import annotations

import os
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI

import config


class RAGSource:
    """Document retrieval + LLM synthesis."""

    SYSTEM_PROMPT = (
        "You are a helpful assistant. Use ONLY the provided context to answer "
        "the question. If the context does not contain enough information, "
        "say so. Cite the relevant parts of the context."
    )

    def __init__(
        self,
        persist_dir: str | None = None,
        collection_name: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
    ):
        self.persist_dir = persist_dir or config.RAG_PERSIST_DIR
        self.collection_name = collection_name or config.RAG_COLLECTION
        self.model = model or config.LLM_MODEL
        self.client_llm = OpenAI(api_key=api_key or config.OPENAI_API_KEY)

        # ChromaDB client
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
        self.chroma = chromadb.PersistentClient(path=self.persist_dir)

        # Use the same sentence-transformer for embeddings
        self.ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=config.ENCODER_MODEL
        )
        self.collection = self.chroma.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.ef,
        )

    # ── Indexing ──────────────────────────────────────────────────────────
    def add_documents(
        self,
        texts: list[str],
        metadatas: list[dict] | None = None,
        ids: list[str] | None = None,
    ):
        """Chunk and add documents to the vector store."""
        chunks, chunk_metas, chunk_ids = [], [], []
        for i, text in enumerate(texts):
            doc_chunks = self._chunk_text(text)
            for j, chunk in enumerate(doc_chunks):
                chunks.append(chunk)
                meta = (metadatas[i] if metadatas else {}).copy()
                meta["chunk_index"] = j
                chunk_metas.append(meta)
                cid = ids[i] if ids else f"doc_{i}"
                chunk_ids.append(f"{cid}_chunk_{j}")

        self.collection.add(documents=chunks, metadatas=chunk_metas, ids=chunk_ids)

    def _chunk_text(self, text: str) -> list[str]:
        """Simple fixed-window chunking with overlap."""
        words = text.split()
        size = config.RAG_CHUNK_SIZE
        overlap = config.RAG_CHUNK_OVERLAP
        chunks = []
        for start in range(0, len(words), size - overlap):
            chunk = " ".join(words[start : start + size])
            if chunk:
                chunks.append(chunk)
        return chunks

    # ── Retrieval + Generation ────────────────────────────────────────────
    def answer(self, query: str, top_k: int | None = None) -> dict:
        """
        Retrieve relevant passages and generate a grounded answer.

        Returns
        -------
        {
            "source":    "rag",
            "answer":    str,
            "passages":  list[str],
            "tokens_used": int,
        }
        """
        k = top_k or config.RAG_TOP_K
        results = self.collection.query(query_texts=[query], n_results=k)
        passages = results["documents"][0] if results["documents"] else []

        context = "\n\n---\n\n".join(passages) if passages else "No relevant documents found."

        response = self.client_llm.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {query}",
                },
            ],
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS,
        )
        answer_text = response.choices[0].message.content.strip()
        tokens = response.usage.total_tokens if response.usage else 0
        return {
            "source": "rag",
            "answer": answer_text,
            "passages": passages,
            "tokens_used": tokens,
        }
