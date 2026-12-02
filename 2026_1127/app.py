"""FastAPI service for the humorous chat assistant.

Run from the parent directory:
    python -m uvicorn chat_service.app:app --host 127.0.0.1 --port 8000 --reload
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from .config import Settings, settings
from .llm import LLMClient, LLMConfigError, LLMError
from .sessions import SessionStore, SessionView

logger = logging.getLogger("chat_service")
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
SESSION_RE = r"^[A-Za-z0-9_-]{1,64}$"


# --------------------------------------------------------------------------- #
# schemas
# --------------------------------------------------------------------------- #
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, pattern=SESSION_RE)
    system_prompt: str | None = Field(default=None, max_length=2000)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, ge=1, le=4096)

    @field_validator("message")
    @classmethod
    def message_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("message 不能为空")
        return value

    @field_validator("system_prompt")
    @classmethod
    def prompt_not_blank(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    model: str
    mock: bool
    usage: dict | None = None


class SessionResponse(BaseModel):
    session_id: str
    system_prompt: str
    messages: list[dict[str, str]]
    updated_at: str


class SessionListResponse(BaseModel):
    sessions: list[str]
    count: int


class DeleteResponse(BaseModel):
    deleted: bool


# --------------------------------------------------------------------------- #
# app lifecycle
# --------------------------------------------------------------------------- #
@asynccontextmanager
async def lifespan(app: FastAPI):
    timeout = httpx.Timeout(settings.request_timeout, connect=10.0)
    http_client = httpx.AsyncClient(timeout=timeout)
    app.state.settings = settings
    app.state.llm = LLMClient(settings, http_client)
    app.state.sessions = SessionStore(
        max_history_messages=settings.max_history_messages,
        max_sessions=settings.max_sessions,
        ttl_seconds=settings.session_ttl_seconds,
    )
    logger.info(
        "chat service starting: model=%s mock=%s key_configured=%s",
        settings.model, settings.mock, settings.api_key_configured,
    )
    try:
        yield
    finally:
        await http_client.aclose()
        logger.info("chat service stopped")


app = FastAPI(
    title="商超智能聊天助手 API",
    description="把 20261127 中的 LangChain 聊天助手包装成 FastAPI 服务。",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _store(request: Request) -> SessionStore:
    return request.app.state.sessions


def _llm(request: Request) -> LLMClient:
    return request.app.state.llm


def _cfg(request: Request) -> Settings:
    return request.app.state.settings


def _sse(event: str, data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


def _build_messages(session: SessionView, message: str,
                    max_history: int) -> list[dict[str, str]]:
    history = session.messages[-max_history:]
    while history and history[0].get("role") != "user":
        history = history[1:]
    return (
        [{"role": "system", "content": session.system_prompt}]
        + history
        + [{"role": "user", "content": message}]
    )


def _resolve(req: ChatRequest, cfg: Settings) -> tuple[float, float, int]:
    temperature = cfg.temperature if req.temperature is None else req.temperature
    top_p = cfg.top_p if req.top_p is None else req.top_p
    max_tokens = cfg.max_tokens if req.max_tokens is None else req.max_tokens
    return temperature, top_p, max_tokens


async def _prepare_session(request: Request, req: ChatRequest) -> tuple[str, SessionView]:
    cfg = _cfg(request)
    store = _store(request)
    sid = req.session_id or uuid.uuid4().hex

    # A request-level prompt only overrides an existing session when the
    # caller explicitly supplies it; otherwise keep the session's persona.
    if req.session_id:
        existing = await store.get(sid)
        if existing is not None:
            if req.system_prompt and req.system_prompt != existing.system_prompt:
                existing = await store.get_or_create(sid, req.system_prompt)
            return sid, existing

    prompt = req.system_prompt or cfg.system_prompt
    session = await store.get_or_create(sid, prompt)
    return sid, session


# --------------------------------------------------------------------------- #
# UI + health
# --------------------------------------------------------------------------- #
@app.get("/", response_class=HTMLResponse)
async def index():
    html = STATIC_DIR / "index.html"
    if html.is_file():
        return FileResponse(html, media_type="text/html")
    return HTMLResponse(
        "<h1>商超智能聊天助手</h1><p>static/index.html 不存在，"
        "请直接调用 <code>/api/chat</code>。</p>"
    )


@app.get("/health")
async def health(request: Request) -> dict:
    cfg = _cfg(request)
    return {
        "status": "ok",
        "model": cfg.model,
        "mock": cfg.mock,
        "api_key_configured": cfg.api_key_configured,
        "active_sessions": await _store(request).count(),
        "upstream": "mock" if cfg.mock else "openai-compatible",
    }


# --------------------------------------------------------------------------- #
# chat
# --------------------------------------------------------------------------- #
@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, request: Request) -> ChatResponse:
    cfg = _cfg(request)
    sid, session = await _prepare_session(request, req)
    temperature, top_p, max_tokens = _resolve(req, cfg)
    messages = _build_messages(session, req.message, cfg.max_history_messages)

    try:
        result = await _llm(request).chat(messages, temperature, top_p, max_tokens)
    except LLMConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    await _store(request).append_turn(sid, req.message, result.content)
    return ChatResponse(
        session_id=sid,
        reply=result.content,
        model=result.model,
        mock=cfg.mock,
        usage=result.usage,
    )


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest, request: Request) -> StreamingResponse:
    cfg = _cfg(request)
    sid, session = await _prepare_session(request, req)
    temperature, top_p, max_tokens = _resolve(req, cfg)
    messages = _build_messages(session, req.message, cfg.max_history_messages)

    async def event_generator():
        yield _sse("meta", {"session_id": sid, "model": cfg.model, "mock": cfg.mock})
        chunks: list[str] = []
        try:
            async for delta in _llm(request).stream(
                messages, temperature, top_p, max_tokens
            ):
                chunks.append(delta)
                yield _sse("delta", {"content": delta})
            reply = "".join(chunks).strip()
            if not reply:
                raise LLMError("上游返回了空内容。")
            await _store(request).append_turn(sid, req.message, reply)
            yield _sse("done", {
                "session_id": sid,
                "reply": reply,
                "model": cfg.model,
                "mock": cfg.mock,
            })
        except asyncio.CancelledError:
            # Client disconnected: don't write a partial turn into history.
            raise
        except LLMError as exc:
            yield _sse("error", {"message": str(exc), "status": exc.status_code})
        except Exception:
            logger.exception("unexpected streaming error")
            yield _sse("error", {"message": "服务内部错误，请查看服务端日志。"})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# --------------------------------------------------------------------------- #
# session management
# --------------------------------------------------------------------------- #
@app.get("/api/sessions", response_model=SessionListResponse)
async def list_sessions(request: Request) -> SessionListResponse:
    ids = await _store(request).list_ids()
    return SessionListResponse(sessions=ids, count=len(ids))


@app.get("/api/sessions/{session_id}", response_model=SessionResponse)
async def get_session(session_id: str, request: Request) -> SessionResponse:
    session = await _store(request).get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="会话不存在或已过期")
    return SessionResponse(
        session_id=session.session_id,
        system_prompt=session.system_prompt,
        messages=session.messages,
        updated_at=session.updated_at,
    )


@app.delete("/api/sessions/{session_id}", response_model=DeleteResponse)
async def delete_session(session_id: str, request: Request) -> DeleteResponse:
    deleted = await _store(request).clear(session_id)
    return DeleteResponse(deleted=deleted)
