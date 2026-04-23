"""
Combined retrieval + ReAct pipeline for the Euro-BioImaging Research Navigator.

Flow:
  1. Deterministically retrieve grounded context from the DB (BM25 + keyword).
  2. Inject retrieved context into the system prompt.
  3. Run the full ReAct agent loop (up to MAX_ITERATIONS) so the LLM can
     do additional targeted tool calls if the initial retrieval missed anything.

This gives the agent a reliable head start from real DB data while still
allowing it to refine or expand its search iteratively.
"""
from __future__ import annotations

import logging
from typing import AsyncIterator

from openai import AsyncOpenAI

from navigator.agent import run_agent_stream
from navigator.retrieval import build_retrieval_context

logger = logging.getLogger(__name__)


async def stream_combined_pipeline(
    client: AsyncOpenAI,
    model: str,
    system_prompt: str,
    user_message: str,
    history: list[dict] | None = None,
) -> AsyncIterator[str]:
    """
    Retrieval-first + ReAct agent pipeline.

    Yields __STEP__:<text> markers and final answer tokens.
    """
    # --- Phase 1: LLM query generation + deterministic DB retrieval ---
    try:
        ctx = await build_retrieval_context(client, model, user_message, history)
    except Exception as exc:
        logger.error("Retrieval failed: %s", exc)
        ctx = None

    if ctx and not ctx.is_empty():
        n_tech = len(ctx.technologies)
        n_nodes = len(ctx.nodes)
        parts = []
        if n_tech:
            parts.append(f"{n_tech} technolog{'y' if n_tech == 1 else 'ies'}")
        if n_nodes:
            parts.append(f"{n_nodes} facilit{'y' if n_nodes == 1 else 'ies'}")
        if len(ctx.pages):
            parts.append(f"{len(ctx.pages)} page{'s' if len(ctx.pages) != 1 else ''}")
        summary = ", ".join(parts)
        yield f"__STEP__:Pre-loaded {summary} — running agent…"
        logger.info(
            "Retrieval: %d techs, %d nodes, %d pages | country=%s",
            n_tech, n_nodes, len(ctx.pages), ctx.country_filter,
        )

        # Augment system prompt with the pre-retrieved context
        augmented_system = (
            system_prompt
            + "\n\n## Pre-Retrieved Context (from Euro-BioImaging database)\n"
            "The following data was fetched from the database before your reasoning loop. "
            "Use it as a reliable starting point — you can still call tools to dig deeper.\n"
            "```json\n"
            + ctx.to_prompt_block()
            + "\n```\n"
        )
    else:
        logger.info("Retrieval returned empty context, running agent without pre-context")
        augmented_system = system_prompt

    # --- Phase 2: ReAct agent loop ---
    async for token in run_agent_stream(
        client, model, augmented_system, user_message, history=history
    ):
        yield token
