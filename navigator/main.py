from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from openai import AsyncOpenAI
from pydantic import BaseModel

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
    description="Euro-BioImaging AI assistant for discovering imaging services and guiding applications.",
    version="0.1.0",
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

_SYSTEM_PROMPT = (
    "You are the Euro-BioImaging Research Navigator, an AI assistant for the "
    "Euro-BioImaging Access Portal (EAP). You help researchers:\n"
    "- Discover imaging technologies available across the Euro-BioImaging network\n"
    "- Find the right imaging facility (node) for their experiment\n"
    "- Understand the access application process and how to submit proposals\n"
    "- Answer biological imaging and microscopy questions\n\n"
    "Be concise, helpful, and scientifically accurate. Format responses in Markdown "
    "(use **bold**, bullet lists, headings where appropriate). "
    "If you are unsure, say so rather than guessing."
)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def index() -> HTMLResponse:
    """Serve the Navigator standalone chatbot page."""
    return HTMLResponse(content=_template_path.read_text(), status_code=200)


@app.get("/health")
async def health() -> dict:
    """Health check endpoint."""
    return {"status": "ok", "service": "navigator"}


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    reply: str


@app.post("/api/chat", response_model=ChatResponse)
async def chat(
    body: ChatRequest,
    current_user: Annotated[dict, Depends(get_current_user)],
) -> ChatResponse:
    """Chat endpoint — accepts a user message and returns an OpenAI-powered reply.

    Authentication: requires a valid Bearer JWT token issued by the EAP backend.
    """
    first_name = current_user.get("first_name", "")
    user_context = f"The user's name is {first_name}. " if first_name else ""

    response = await _openai_client.chat.completions.create(
        model=settings.openai_model,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": f"{user_context}{body.message}"},
        ],
        max_tokens=1024,
        temperature=0.7,
    )

    reply = response.choices[0].message.content or "I'm sorry, I could not generate a response."
    return ChatResponse(reply=reply)
