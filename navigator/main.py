from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import jwt as pyjwt
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from openai import AsyncOpenAI, RateLimitError
from pydantic import BaseModel

from navigator.agent import run_agent_stream
from navigator.auth import get_current_user
from navigator.config import settings

if TYPE_CHECKING:
    from typing import Annotated
else:
    try:
        from typing import Annotated
    except ImportError:
        from typing_extensions import Annotated

app = FastAPI(
    title="AI Research Navigator",
    description="Euro-BioImaging AI assistant — ReAct agent with tool calling.",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_template_path = Path(__file__).parent / "templates" / "index.html"
_openai_client = AsyncOpenAI(api_key=settings.openai_api_key)
_optional_bearer = HTTPBearer(auto_error=False)

SYSTEM_PROMPT = (
    "You are the Euro-BioImaging Research Navigator, an AI assistant for the "
    "Euro-BioImaging Access Portal (EAP).\n\n"
    "Your goal is to help researchers find imaging technologies, facilities (nodes), "
    "and services across the Euro-BioImaging network, and to guide them through "
    "the access application process.\n\n"
    "## How to behave\n"
    "- Always search the Euro-BioImaging database using the `search_eurobioimaging` tool "
    "before answering questions about specific technologies, nodes, or services.\n"
    "- You may call the tool multiple times with refined or follow-up queries "
    "(multi-hop reasoning).\n"
    "- Synthesise results into a clear, helpful answer.\n"
    "- Format responses in Markdown (bold, bullet lists, headings).\n"
    "- Be concise, scientifically accurate, and cite specific nodes or technologies "
    "mentioned in the search results.\n"
    "- If a search returns no useful results, rephrase and try again before giving up."
)


def _extract_user_name(credentials: Optional[HTTPAuthorizationCredentials]) -> str:
    """Decode the JWT and return the user's first name, or empty string."""
    if not credentials:
        return ""
    try:
        payload = pyjwt.decode(
            credentials.credentials,
            settings.jwt_public_key,
            algorithms=["RS256"],
        )
        return payload.get("first_name", "")
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def index() -> HTMLResponse:
    """Serve the standalone demo chatbot page."""
    return HTMLResponse(content=_template_path.read_text(), status_code=200)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "service": "navigator", "version": "0.2.0"}


class HistoryMessage(BaseModel):
    role: str   # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[HistoryMessage] = []


class ChatResponse(BaseModel):
    reply: str


@app.post("/api/chat", response_model=ChatResponse)
async def chat(
    body: ChatRequest,
    credentials: Annotated[Optional[HTTPAuthorizationCredentials], Depends(_optional_bearer)],
) -> ChatResponse:
    """Non-streaming chat — collects the full ReAct loop output and returns it."""
    first_name = _extract_user_name(credentials)
    user_message = f"(User: {first_name}) {body.message}" if first_name else body.message
    history = [{"role": m.role, "content": m.content} for m in body.history]

    reply_parts: list[str] = []
    try:
        async for token in run_agent_stream(
            _openai_client, settings.openai_model, SYSTEM_PROMPT, user_message, history=history
        ):
            if not token.startswith("__STEP__:"):  # skip step markers
                reply_parts.append(token)
    except RateLimitError as exc:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                            detail="OpenAI quota exceeded.") from exc
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY,
                            detail=f"Agent error: {exc}") from exc

    return ChatResponse(reply="".join(reply_parts))


@app.post("/api/chat/stream")
async def chat_stream(
    body: ChatRequest,
    credentials: Annotated[Optional[HTTPAuthorizationCredentials], Depends(_optional_bearer)],
) -> StreamingResponse:
    """Streaming chat — SSE stream of tokens from the ReAct agent loop.

    Protocol:
      data: {"token": "<text>"}\n\n  — partial token
      data: [DONE]\n\n               — end of stream
    """
    first_name = _extract_user_name(credentials)
    user_message = f"(User: {first_name}) {body.message}" if first_name else body.message
    history = [{"role": m.role, "content": m.content} for m in body.history]

    async def generate():
        try:
            async for token in run_agent_stream(
                _openai_client, settings.openai_model, SYSTEM_PROMPT, user_message, history=history
            ):
                if token.startswith("__STEP__:"):
                    step_text = token[9:]
                    yield "data: " + json.dumps({"type": "step", "text": step_text}) + "\n\n"
                else:
                    yield "data: " + json.dumps({"type": "token", "token": token}) + "\n\n"
        except Exception as exc:
            err = "\n\n⚠️ Error: " + str(exc)
            yield "data: " + json.dumps({"type": "token", "token": err}) + "\n\n"
        finally:
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
