"""
Tool Source
───────────
Provides external tool access: calculator (sympy), date/time,
web search, and a generic API caller. The LLM is used to decide
which tool to invoke and to format the final answer.
"""

from __future__ import annotations

import datetime
import json
import re
from typing import Any, Callable

import sympy
from openai import OpenAI

import config


# ── Individual tool functions ─────────────────────────────────────────────

def calculator(expression: str) -> str:
    """Evaluate a mathematical expression using sympy."""
    try:
        result = sympy.sympify(expression)
        evaluated = float(result.evalf())
        return f"{expression} = {evaluated}"
    except Exception as e:
        return f"Calculator error: {e}"


def get_datetime(query: str = "") -> str:
    """Return current date and time information."""
    now = datetime.datetime.now()
    return (
        f"Current date: {now.strftime('%Y-%m-%d')}\n"
        f"Current time: {now.strftime('%H:%M:%S')}\n"
        f"Day of week: {now.strftime('%A')}\n"
        f"Timezone: {now.astimezone().tzinfo}"
    )


def unit_converter(query: str) -> str:
    """Simple unit conversions using sympy."""
    try:
        from sympy.physics.units import convert_to
        result = str(sympy.sympify(query))
        return f"Conversion result: {result}"
    except Exception as e:
        return f"Conversion error: {e}"


def word_counter(text: str) -> str:
    """Count words, characters, and sentences in text."""
    words = len(text.split())
    chars = len(text)
    sentences = len(re.split(r'[.!?]+', text))
    return f"Words: {words}, Characters: {chars}, Sentences: {sentences}"


# ── Registry ──────────────────────────────────────────────────────────────

TOOL_REGISTRY: dict[str, dict[str, Any]] = {
    "calculator": {
        "function": calculator,
        "description": "Evaluate mathematical expressions (arithmetic, algebra, calculus).",
        "example": "calculator('2**10 + sqrt(144)')",
    },
    "datetime": {
        "function": get_datetime,
        "description": "Get current date, time, day of week, and timezone.",
        "example": "datetime('')",
    },
    "unit_converter": {
        "function": unit_converter,
        "description": "Convert between units (e.g., miles to km, Fahrenheit to Celsius).",
        "example": "unit_converter('100 * 1.60934')",
    },
    "word_counter": {
        "function": word_counter,
        "description": "Count words, characters, and sentences in text.",
        "example": "word_counter('Hello world. This is a test.')",
    },
}


class ToolSource:
    """Use the LLM to select and invoke the right tool, then format the answer."""

    SYSTEM_PROMPT = (
        "You are a tool-use assistant. Given a question and a set of available tools, "
        "decide which tool to use and what input to provide. "
        "Respond in JSON format: {\"tool\": \"tool_name\", \"input\": \"tool_input\"}\n"
        "If no tool is needed, respond: {\"tool\": \"none\", \"input\": \"\"}\n\n"
        "Available tools:\n"
    )

    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.model = model or config.LLM_MODEL
        self.client_llm = OpenAI(api_key=api_key or config.OPENAI_API_KEY)
        self.tools = dict(TOOL_REGISTRY)

    def register_tool(self, name: str, function: Callable, description: str, example: str = ""):
        """Register a custom tool at runtime."""
        self.tools[name] = {
            "function": function,
            "description": description,
            "example": example,
        }

    def _build_tool_prompt(self) -> str:
        lines = []
        for name, info in self.tools.items():
            lines.append(f"  - {name}: {info['description']} (e.g., {info['example']})")
        return self.SYSTEM_PROMPT + "\n".join(lines)

    def answer(self, query: str) -> dict:
        """
        Use the LLM to select a tool, execute it, and format the answer.

        Returns
        -------
        {
            "source":      "tool",
            "answer":      str,
            "tool_used":   str,
            "tool_output": str,
            "tokens_used": int,
        }
        """
        # Step 1 – Ask LLM which tool to use
        tool_prompt = self._build_tool_prompt()
        response = self.client_llm.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": tool_prompt},
                {"role": "user", "content": query},
            ],
            temperature=0.0,
            max_tokens=200,
        )
        plan_text = response.choices[0].message.content.strip()
        tokens_planning = response.usage.total_tokens if response.usage else 0

        # Step 2 – Parse the tool selection
        try:
            # Extract JSON from the response
            json_match = re.search(r'\{.*\}', plan_text, re.DOTALL)
            if json_match:
                plan = json.loads(json_match.group())
            else:
                plan = {"tool": "none", "input": ""}
        except json.JSONDecodeError:
            plan = {"tool": "none", "input": ""}

        tool_name = plan.get("tool", "none")
        tool_input = plan.get("input", "")

        # Step 3 – Execute the tool
        if tool_name in self.tools:
            tool_fn = self.tools[tool_name]["function"]
            tool_output = tool_fn(tool_input)
        else:
            tool_output = "No applicable tool found."

        # Step 4 – Generate final answer using tool output
        response2 = self.client_llm.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful assistant. Use the tool output to answer the question concisely.",
                },
                {
                    "role": "user",
                    "content": f"Question: {query}\n\nTool used: {tool_name}\nTool output: {tool_output}",
                },
            ],
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS,
        )
        answer_text = response2.choices[0].message.content.strip()
        tokens_answer = response2.usage.total_tokens if response2.usage else 0

        return {
            "source": "tool",
            "answer": answer_text,
            "tool_used": tool_name,
            "tool_output": tool_output,
            "tokens_used": tokens_planning + tokens_answer,
        }
