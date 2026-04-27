"""
Response Synthesis
──────────────────
Integrates and validates outputs from the selected knowledge source(s)
to produce a coherent final answer. Optionally runs a self-consistency
check or confidence re-assessment.
"""

from __future__ import annotations

from openai import OpenAI

import config


class ResponseSynthesizer:
    """Post-process and optionally validate answers from knowledge sources."""

    VALIDATION_PROMPT = (
        "You are a quality-assurance assistant. You will be given a question "
        "and a proposed answer from a knowledge source. Your job is to:\n"
        "1. Check if the answer actually addresses the question.\n"
        "2. Flag any obvious factual errors or hallucinations.\n"
        "3. Provide a confidence score (0–100) for the answer.\n"
        "4. If the answer is poor, suggest what additional information is needed.\n\n"
        "Respond in this format:\n"
        "CONFIDENCE: <score>\n"
        "ASSESSMENT: <brief assessment>\n"
        "NEEDS_FALLBACK: <yes/no>\n"
        "IMPROVED_ANSWER: <improved answer or 'N/A'>"
    )

    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.model = model or config.LLM_MODEL
        self.client = OpenAI(api_key=api_key or config.OPENAI_API_KEY)

    def synthesize(self, query: str, source_output: dict, validate: bool = True) -> dict:
        """
        Take raw source output and produce the final response.

        Parameters
        ----------
        query : str
            Original user query.
        source_output : dict
            Output from the selected knowledge source (must have 'answer' key).
        validate : bool
            Whether to run a validation pass.

        Returns
        -------
        {
            "final_answer":   str,
            "source":         str,
            "confidence":     int | None,
            "assessment":     str | None,
            "needs_fallback": bool,
            "tokens_used":    int,
        }
        """
        answer = source_output.get("answer", "")
        source = source_output.get("source", "unknown")
        tokens_total = source_output.get("tokens_used", 0)

        if not validate:
            return {
                "final_answer": answer,
                "source": source,
                "confidence": None,
                "assessment": None,
                "needs_fallback": False,
                "tokens_used": tokens_total,
            }

        # Run validation
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.VALIDATION_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Question: {query}\n"
                        f"Source: {source}\n"
                        f"Proposed Answer: {answer}"
                    ),
                },
            ],
            temperature=0.1,
            max_tokens=300,
        )
        val_text = response.choices[0].message.content.strip()
        val_tokens = response.usage.total_tokens if response.usage else 0

        # Parse validation output
        confidence = self._parse_field(val_text, "CONFIDENCE", default="50")
        assessment = self._parse_field(val_text, "ASSESSMENT", default="No assessment")
        needs_fb = self._parse_field(val_text, "NEEDS_FALLBACK", default="no")
        improved = self._parse_field(val_text, "IMPROVED_ANSWER", default="N/A")

        final_answer = improved if improved != "N/A" and needs_fb.lower() == "yes" else answer

        return {
            "final_answer": final_answer,
            "source": source,
            "confidence": int(confidence) if confidence.isdigit() else 50,
            "assessment": assessment,
            "needs_fallback": needs_fb.lower() == "yes",
            "tokens_used": tokens_total + val_tokens,
        }

    @staticmethod
    def _parse_field(text: str, field: str, default: str = "") -> str:
        for line in text.split("\n"):
            if line.strip().upper().startswith(field.upper() + ":"):
                return line.split(":", 1)[1].strip()
        return default
