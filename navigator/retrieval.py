"""
Retrieval-first query engine for the Euro-BioImaging Research Navigator.

Architecture:
  1. Use a small LLM call to expand the user's question into focused search queries.
  2. Execute BM25 lookups against the local index.
  3. Optionally fetch all nodes in a detected country.
  4. Return grounded context the main LLM uses only for synthesis.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from openai import AsyncOpenAI

from navigator.eurobioimaging import (
    ensure_loaded,
    fulltext_search,
    read_node_details,
    read_nodes_by_country,
    read_tech_details,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Country detection (still deterministic — no need to waste LLM tokens)
# ---------------------------------------------------------------------------

_COUNTRY_ALIASES: Dict[str, str] = {
    "uk": "GB", "united kingdom": "GB", "great britain": "GB", "england": "GB",
    "germany": "DE", "german": "DE",
    "france": "FR", "french": "FR",
    "sweden": "SE", "swedish": "SE",
    "netherlands": "NL", "dutch": "NL", "holland": "NL",
    "italy": "IT", "italian": "IT",
    "spain": "ES", "spanish": "ES",
    "poland": "PL", "polish": "PL",
    "czech": "CZ", "czech republic": "CZ",
    "belgium": "BE", "belgian": "BE",
    "finland": "FI", "finnish": "FI",
    "hungary": "HU", "hungarian": "HU",
    "austria": "AT", "austrian": "AT",
    "denmark": "DK", "danish": "DK",
    "norway": "NO", "norwegian": "NO",
    "portugal": "PT", "portuguese": "PT",
    "israel": "IL",
    "estonia": "EE",
}


def _detect_country(text: str) -> Optional[str]:
    """Return ISO-2 code if the text mentions a known country."""
    import re
    lower = text.lower()
    for name, code in _COUNTRY_ALIASES.items():
        if name in lower:
            return code
    m = re.search(r'\bin\s+([A-Z]{2})\b', text)
    if m:
        return m.group(1)
    return None


# ---------------------------------------------------------------------------
# LLM-based query generation
# ---------------------------------------------------------------------------

_QUERY_SYSTEM = (
    "You are a search query generator for the Euro-BioImaging database, which contains "
    "imaging technologies, research facilities (nodes), and website pages.\n"
    "Given a user question, output 1-3 short, focused keyword queries for BM25 search.\n"
    "Rules:\n"
    "- Each query should be 2-5 specific technical keywords, NOT a full sentence.\n"
    "- Prefer specific technique names, biological terms, or instrument names.\n"
    "- Output one query per line, nothing else."
)


async def _llm_generate_queries(
    client: AsyncOpenAI,
    model: str,
    user_message: str,
    history: Optional[List[Dict]] = None,
) -> List[str]:
    """Ask the LLM to produce focused BM25 search queries for the user's question."""
    context = ""
    if history:
        for m in reversed(history[-4:]):
            if m.get("role") == "user":
                context = f"Previous context: {m['content'][:200]}\n"
                break

    messages = [
        {"role": "system", "content": _QUERY_SYSTEM},
        {"role": "user", "content": f"{context}User question: {user_message}"},
    ]
    try:
        resp = await client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0,
            max_tokens=80,
        )
        raw = resp.choices[0].message.content or ""
        queries = [q.strip() for q in raw.strip().splitlines() if q.strip()]
        return queries[:3]
    except Exception as exc:
        logger.warning("Query generation failed: %s", exc)
        return [user_message]


# ---------------------------------------------------------------------------
# Retrieval context
# ---------------------------------------------------------------------------

@dataclass
class RetrievalContext:
    """Fully-grounded context built from the local DB. The LLM only sees this."""
    technologies: List[Dict[str, Any]] = field(default_factory=list)
    nodes: List[Dict[str, Any]] = field(default_factory=list)
    pages: List[Dict[str, Any]] = field(default_factory=list)
    country_filter: Optional[str] = None
    search_queries: List[str] = field(default_factory=list)

    def is_empty(self) -> bool:
        return not self.technologies and not self.nodes and not self.pages

    def to_prompt_block(self) -> str:
        return json.dumps({
            "technologies": self.technologies,
            "nodes": self.nodes,
            "pages": self.pages,
            "country_filter": self.country_filter,
        }, ensure_ascii=False, indent=2)


async def build_retrieval_context(
    client: AsyncOpenAI,
    model: str,
    user_message: str,
    history: Optional[List[Dict]] = None,
    max_techs: int = 8,
    max_nodes: int = 8,
) -> RetrievalContext:
    """
    Build a grounded context from the local index.
    Uses the LLM to generate focused BM25 queries, then deterministic DB lookups.
    """
    await ensure_loaded()
    ctx = RetrievalContext()

    # 1. Detect country intent (deterministic)
    full_text = user_message
    if history:
        for m in reversed(history[-4:]):
            if m.get("role") == "user":
                full_text = m["content"] + " " + full_text
                break
    ctx.country_filter = _detect_country(full_text)

    # 2. LLM-generated search queries
    queries = await _llm_generate_queries(client, model, user_message, history)
    ctx.search_queries = queries
    logger.info("LLM-generated queries: %s", queries)

    tech_ids_seen: set[str] = set()
    node_ids_seen: set[str] = set()

    for query in queries:
        results = await fulltext_search(query, k=6)
        for r in results:
            if r["type"] == "technology" and r["id"] not in tech_ids_seen:
                tech_ids_seen.add(r["id"])
                detail = await read_tech_details(r["id"])
                if "error" not in detail:
                    ctx.technologies.append(detail)
            elif r["type"] == "node" and r["id"] not in node_ids_seen:
                node_ids_seen.add(r["id"])
                detail = await read_node_details(r["id"])
                if "error" not in detail:
                    ctx.nodes.append(detail)
            elif r["type"] == "page":
                ctx.pages.append(r)

    # 3. Country-filtered node lookup
    if ctx.country_filter:
        country_nodes = await read_nodes_by_country(ctx.country_filter)
        for cn in country_nodes:
            if cn["id"] not in node_ids_seen:
                node_ids_seen.add(cn["id"])
                detail = await read_node_details(cn["id"])
                if "error" not in detail:
                    ctx.nodes.append(detail)

    # 4. Provider nodes for found technologies
    for tech in list(ctx.technologies)[:max_techs]:
        for nid in tech.get("provider_node_ids", [])[:3]:
            if nid not in node_ids_seen and len(ctx.nodes) < max_nodes:
                node_ids_seen.add(nid)
                detail = await read_node_details(nid)
                if "error" not in detail:
                    ctx.nodes.append(detail)

    # 5. Trim
    ctx.technologies = ctx.technologies[:max_techs]
    ctx.nodes = ctx.nodes[:max_nodes]

    logger.info(
        "Retrieved %d technologies, %d nodes, %d pages | queries=%s",
        len(ctx.technologies), len(ctx.nodes), len(ctx.pages), queries,
    )
    return ctx
