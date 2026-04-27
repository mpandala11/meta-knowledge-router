"""
Parametric Memory Source
────────────────────────
Answers queries directly from the LLM's parametric (internal) knowledge
without any external retrieval. Best for common, stable factual questions.
"""

from __future__ import annotations

from openai import OpenAI

import config


class ParametricSource:
    """Generate answers purely from the LLM's learned weights."""

    SYSTEM_PROMPT = (
        "You are a knowledgeable assistant. Answer the following question "
        "using only your internal knowledge. Be concise and factual. "
        "If you are unsure, say so."
    )

    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.model = model or config.LLM_MODEL
        self.client = OpenAI(api_key=api_key or config.OPENAI_API_KEY)

    def answer(self, query: str) -> dict:
        """
        Returns
        -------
        {
            "source": "parametric",
            "answer": str,
            "tokens_used": int,
        }
        """
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": query},
            ],
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS,
        )
        answer_text = response.choices[0].message.content.strip()
        tokens = response.usage.total_tokens if response.usage else 0
        return {
            "source": "parametric",
            "answer": answer_text,
            "tokens_used": tokens,
        }
