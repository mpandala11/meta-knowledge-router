"""
Knowledge Graph Source
──────────────────────
Provides a simple in-memory knowledge graph (NetworkX) for structured,
relational, and multi-hop queries. Entities and relations can be loaded
from a JSON file or built programmatically.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx
from openai import OpenAI

import config


class KnowledgeGraphSource:
    """Query a structured knowledge graph and use the LLM to synthesise answers."""

    SYSTEM_PROMPT = (
        "You are a knowledge graph assistant. Use ONLY the provided graph "
        "triples and paths to answer the question. If the graph does not "
        "contain enough information, say so."
    )

    def __init__(self, kg_path: str | None = None, api_key: str | None = None, model: str | None = None):
        self.graph = nx.DiGraph()
        self.model = model or config.LLM_MODEL
        self.client_llm = OpenAI(api_key=api_key or config.OPENAI_API_KEY)

        kg_file = kg_path or config.KG_DATA_PATH
        if Path(kg_file).exists():
            self.load_from_json(kg_file)

    # ── Graph construction ────────────────────────────────────────────────
    def add_triple(self, subject: str, predicate: str, obj: str, **attrs):
        """Add a (subject, predicate, object) triple to the graph."""
        self.graph.add_node(subject, type="entity")
        self.graph.add_node(obj, type="entity")
        self.graph.add_edge(subject, obj, relation=predicate, **attrs)

    def add_triples(self, triples: list[tuple[str, str, str]]):
        for s, p, o in triples:
            self.add_triple(s, p, o)

    def load_from_json(self, path: str):
        """
        Load triples from a JSON file of the form:
        {"triples": [["subject", "predicate", "object"], …]}
        """
        with open(path) as f:
            data = json.load(f)
        for triple in data.get("triples", []):
            self.add_triple(*triple[:3])

    def save_to_json(self, path: str):
        triples = [
            [u, d.get("relation", "related_to"), v]
            for u, v, d in self.graph.edges(data=True)
        ]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump({"triples": triples}, f, indent=2)

    # ── Query helpers ─────────────────────────────────────────────────────
    def get_neighbors(self, entity: str) -> list[dict]:
        """Return all direct relations from *entity*."""
        results = []
        for _, target, data in self.graph.out_edges(entity, data=True):
            results.append({"subject": entity, "relation": data.get("relation"), "object": target})
        for source, _, data in self.graph.in_edges(entity, data=True):
            results.append({"subject": source, "relation": data.get("relation"), "object": entity})
        return results

    def find_paths(self, source: str, target: str, max_hops: int = 3) -> list[list[str]]:
        """Return all simple paths between *source* and *target* up to *max_hops*."""
        try:
            return list(nx.all_simple_paths(self.graph, source, target, cutoff=max_hops))
        except (nx.NodeNotFound, nx.NetworkXError):
            return []

    def subgraph_around(self, entity: str, hops: int = 2) -> list[dict]:
        """Extract triples within *hops* of *entity*."""
        nodes = set()
        frontier = {entity}
        for _ in range(hops):
            next_frontier = set()
            for n in frontier:
                for neighbor in self.graph.successors(n):
                    next_frontier.add(neighbor)
                for neighbor in self.graph.predecessors(n):
                    next_frontier.add(neighbor)
            nodes.update(frontier)
            frontier = next_frontier - nodes
        nodes.update(frontier)
        sub = self.graph.subgraph(nodes)
        triples = []
        for u, v, d in sub.edges(data=True):
            triples.append({"subject": u, "relation": d.get("relation"), "object": v})
        return triples

    def search_entities(self, query: str) -> list[str]:
        """Simple substring match to find entities related to a query."""
        query_lower = query.lower()
        return [n for n in self.graph.nodes if query_lower in n.lower()]

    # ── Answer generation ─────────────────────────────────────────────────
    def answer(self, query: str) -> dict:
        """
        Search the KG for relevant entities and triples, then use the LLM
        to produce a natural-language answer.

        Returns
        -------
        {
            "source":     "knowledge_graph",
            "answer":     str,
            "triples":    list[dict],
            "tokens_used": int,
        }
        """
        # Find entities mentioned in the query
        entities = self.search_entities(query)

        # Collect relevant triples
        all_triples: list[dict] = []
        for ent in entities[:5]:  # limit to avoid context overflow
            all_triples.extend(self.subgraph_around(ent, hops=2))

        # Deduplicate
        seen = set()
        unique_triples = []
        for t in all_triples:
            key = (t["subject"], t["relation"], t["object"])
            if key not in seen:
                seen.add(key)
                unique_triples.append(t)

        # Format triples as text
        if unique_triples:
            triple_text = "\n".join(
                f"({t['subject']}) --[{t['relation']}]--> ({t['object']})"
                for t in unique_triples
            )
        else:
            triple_text = "No relevant triples found in the knowledge graph."

        response = self.client_llm.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Knowledge Graph Triples:\n{triple_text}\n\nQuestion: {query}",
                },
            ],
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS,
        )
        answer_text = response.choices[0].message.content.strip()
        tokens = response.usage.total_tokens if response.usage else 0
        return {
            "source": "knowledge_graph",
            "answer": answer_text,
            "triples": unique_triples,
            "tokens_used": tokens,
        }

    @property
    def num_entities(self) -> int:
        return self.graph.number_of_nodes()

    @property
    def num_relations(self) -> int:
        return self.graph.number_of_edges()
