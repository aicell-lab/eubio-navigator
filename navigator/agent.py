"""
ReAct agent loop for the Euro-BioImaging Research Navigator.

Design:
  - Tools are defined as OpenAI function-calling schemas.
  - Each iteration: reason (OpenAI) → act (call tools in parallel) → observe (feed results back).
  - Intermediate steps are yielded as __STEP__:<text> markers (parsed by main.py into SSE events).
  - Final answer is streamed token-by-token.
  - Maximum 25 iterations to prevent runaway loops.
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import AsyncIterator

from openai import AsyncOpenAI, RateLimitError

from navigator.eurobioimaging import (
    fulltext_search,
    get_country_codes,
    read_node_details,
    read_nodes_by_country,
    read_tech_details,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tool definitions (OpenAI function-calling format)
# ---------------------------------------------------------------------------

TOOLS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "fulltext_search",
            "description": (
                "Full-text search across Euro-BioImaging technologies, facilities (nodes), "
                "and website pages. Use this as your primary discovery tool — it returns IDs "
                "you can pass to read_tech_details or read_node_details for full information. "
                "You may call this multiple times with refined queries."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query (keywords, technique name, country, etc.)",
                    },
                    "k": {
                        "type": "integer",
                        "description": "Number of results to return (default 5, max 10).",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_tech_details",
            "description": (
                "Get full details of a specific imaging technology by its ID "
                "(IDs come from fulltext_search results). "
                "Returns description, documentation, category, and which nodes offer it."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "tech_id": {
                        "type": "string",
                        "description": "Technology ID (8-character hex, e.g. '02e4459a').",
                    },
                },
                "required": ["tech_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_node_details",
            "description": (
                "Get full details of a Euro-BioImaging facility/node by its ID "
                "(IDs come from fulltext_search results or provider_node_ids in tech details). "
                "Returns location, description, and technologies offered."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "node_id": {
                        "type": "string",
                        "description": "Node/facility ID (8-character hex).",
                    },
                },
                "required": ["node_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_nodes_by_country",
            "description": (
                "List all Euro-BioImaging facilities in a specific country. "
                "Use get_country_codes first if you are unsure of the ISO code."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "country_code": {
                        "type": "string",
                        "description": "ISO 2-letter country code (e.g. 'DE', 'SE', 'FR', 'PL').",
                    },
                },
                "required": ["country_code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_country_codes",
            "description": (
                "Return all countries that have Euro-BioImaging nodes and their ISO-2 codes. "
                "Call this when the user asks about a country and you are unsure of its code."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
]

# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------

_TOOL_REGISTRY: dict = {
    "fulltext_search": fulltext_search,
    "read_tech_details": read_tech_details,
    "read_node_details": read_node_details,
    "read_nodes_by_country": read_nodes_by_country,
    "get_country_codes": get_country_codes,
}


async def _execute_tool(name: str, arguments: str) -> str:
    """Parse arguments and execute a single tool call. Returns a JSON string."""
    func = _TOOL_REGISTRY.get(name)
    if func is None:
        return json.dumps({"error": f"Unknown tool: {name}"})
    try:
        args = json.loads(arguments)
        result = await func(**args)
        return json.dumps(result, ensure_ascii=False)
    except Exception as exc:
        logger.warning("Tool %s failed: %s", name, exc)
        return json.dumps({"error": str(exc)})


def _step_message(tool_calls) -> str:
    """Build a user-friendly step description for a batch of tool calls."""
    parts = []
    for tc in tool_calls:
        name = tc.function.name
        try:
            args = json.loads(tc.function.arguments)
        except Exception:
            args = {}

        if name == "fulltext_search":
            q = args.get("query", "")
            k = args.get("k", 5)
            parts.append(
                f'Searching Euro-BioImaging database for "{q}" '
                f'— scanning technologies, facilities, and website pages (top {k} results)'
            )
        elif name == "read_tech_details":
            tid = args.get("tech_id", "")
            parts.append(
                f"Loading full profile of technology {tid} "
                f"— description, documentation, category, and provider facilities"
            )
        elif name == "read_node_details":
            nid = args.get("node_id", "")
            parts.append(
                f"Loading facility profile for node {nid} "
                f"— location, description, and offered imaging technologies"
            )
        elif name == "read_nodes_by_country":
            code = args.get("country_code", "").upper()
            parts.append(
                f"Retrieving all Euro-BioImaging facilities in {code} "
                f"— listing nodes and their available technologies"
            )
        elif name == "get_country_codes":
            parts.append(
                "Fetching the list of countries with Euro-BioImaging presence "
                "— mapping country names to ISO-2 codes"
            )
        else:
            parts.append(f"Calling tool: {name}")
    return " · ".join(parts) if parts else "Using tools…"


# ---------------------------------------------------------------------------
# ReAct loop
# ---------------------------------------------------------------------------

MAX_ITERATIONS = 25

# Approximate token budget for chat history before we trigger compression.
# gpt-4o-mini has a 128k context; we leave plenty of room for tool results and
# the new query, so we compress when accumulated history exceeds ~6 000 words.
_HISTORY_COMPRESS_WORDS = 6_000


def _word_count(messages: list[dict]) -> int:
    """Rough word count across all message contents (for history sizing)."""
    total = 0
    for m in messages:
        content = m.get("content") or ""
        if isinstance(content, list):
            for part in content:
                total += len(str(part).split())
        else:
            total += len(str(content).split())
    return total


async def _compress_history(
    client: AsyncOpenAI,
    model: str,
    system_prompt: str,
    history: list[dict],
) -> list[dict]:
    """
    Ask the model to summarise the existing conversation into a compact block,
    then return a fresh history containing only that summary as an assistant
    message. The caller will append the new user turn afterwards.
    """
    logger.info("Compressing chat history (%d messages)…", len(history))
    compress_messages = [
        {"role": "system", "content": system_prompt},
        *history,
        {
            "role": "user",
            "content": (
                "Please write a concise summary of our conversation so far "
                "(key questions asked, technologies and nodes discussed, "
                "conclusions reached). This summary will replace the full "
                "history to keep context manageable. Be thorough but brief."
            ),
        },
    ]
    try:
        resp = await client.chat.completions.create(
            model=model,
            messages=compress_messages,
            temperature=0.3,
            max_tokens=512,
        )
        summary = resp.choices[0].message.content or ""
    except Exception as exc:
        logger.warning("History compression failed: %s", exc)
        # Fall back to keeping only the last 4 turns
        return history[-4:]

    return [
        {
            "role": "assistant",
            "content": (
                f"[Context summary from earlier in this conversation]\n{summary}"
            ),
        }
    ]


async def run_agent_stream(
    client: AsyncOpenAI,
    model: str,
    system_prompt: str,
    user_message: str,
    history: list[dict] | None = None,
    max_iterations: int = MAX_ITERATIONS,
) -> AsyncIterator[str]:
    """
    ReAct agent loop that streams the final answer token-by-token.
    Intermediate step descriptions are yielded as __STEP__:<text>.

    Args:
        history: list of prior {role, content} dicts (alternating user/assistant).
                 These are prepended after the system prompt so the model has
                 multi-turn context. When the accumulated word count exceeds
                 _HISTORY_COMPRESS_WORDS, history is automatically compressed.

    Flow per iteration:
      1. Call OpenAI (non-streaming) with tools enabled.
      2. tool_calls → yield __STEP__, execute in parallel, append results, loop.
      3. Final content → yield __STEP__:Composing answer…, then stream.
      4. max_iterations reached → force a final streaming answer.
    """
    # --- Build history, compressing if too long ---
    prior: list[dict] = list(history) if history else []
    if _word_count(prior) > _HISTORY_COMPRESS_WORDS:
        prior = await _compress_history(client, model, system_prompt, prior)

    messages: list[dict] = [
        {"role": "system", "content": system_prompt},
        *prior,
        {"role": "user", "content": user_message},
    ]

    for iteration in range(max_iterations):
        is_final_forced = iteration == max_iterations - 1

        if is_final_forced:
            yield "__STEP__:Composing answer…"
            yield "\n\n*(Reached reasoning limit — summarising what I found so far…)*\n\n"
            async for token in _stream_final(client, model, messages):
                yield token
            return

        # --- Reasoning step (non-streaming, tools enabled) ---
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                temperature=0.7,
                max_tokens=2048,
            )
        except RateLimitError:
            yield "\n\n⚠️ OpenAI quota exceeded. Please check your API key billing."
            return
        except Exception as exc:
            yield f"\n\n⚠️ AI service error: {exc}"
            return

        choice = response.choices[0]
        msg = choice.message
        finish_reason = choice.finish_reason

        # --- Action step: execute tool calls in parallel ---
        if finish_reason == "tool_calls" and msg.tool_calls:
            yield "__STEP__:" + _step_message(msg.tool_calls)
            messages.append(msg)  # assistant message with tool_calls

            tasks = [
                _execute_tool(tc.function.name, tc.function.arguments)
                for tc in msg.tool_calls
            ]
            results = await asyncio.gather(*tasks)

            for tc, result in zip(msg.tool_calls, results):
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })
            continue

        # --- Final answer ---
        if msg.content:
            yield "__STEP__:Composing answer…"
            messages.append({"role": "assistant", "content": msg.content})
            async for token in _stream_text(msg.content):
                yield token
            return

        # No content, no tool calls — unexpected
        return


async def _stream_final(
    client: AsyncOpenAI,
    model: str,
    messages: list[dict],
) -> AsyncIterator[str]:
    """Make a final streaming call without tools."""
    try:
        stream = await client.chat.completions.create(
            model=model,
            messages=messages,
            stream=True,
            temperature=0.7,
            max_tokens=2048,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
    except Exception as exc:
        yield f"\n\n⚠️ Error generating final answer: {exc}"


async def _stream_text(text: str, chunk_size: int = 4) -> AsyncIterator[str]:
    """Yield a string in small chunks to simulate a streaming typing effect."""
    for i in range(0, len(text), chunk_size):
        yield text[i: i + chunk_size]
        await asyncio.sleep(0)
