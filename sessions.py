"""In-memory session store with TTL and simple LRU eviction."""
from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class Session:
    session_id: str
    system_prompt: str
    messages: list[dict[str, str]] = field(default_factory=list)
    created_at: float = field(default_factory=time.monotonic)
    updated_at: float = field(default_factory=time.monotonic)
    updated_iso: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


@dataclass
class SessionView:
    session_id: str
    system_prompt: str
    messages: list[dict[str, str]]
    updated_at: str


class SessionStore:
    def __init__(self, max_history_messages: int = 24, max_sessions: int = 1000,
                 ttl_seconds: int = 7200) -> None:
        self.max_history_messages = max(2, max_history_messages)
        self.max_sessions = max(10, max_sessions)
        self.ttl_seconds = max(60, ttl_seconds)
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._lock = asyncio.Lock()

    def _purge_expired_locked(self) -> None:
        now = time.monotonic()
        expired = [
            sid for sid, session in self._sessions.items()
            if now - session.updated_at > self.ttl_seconds
        ]
        for sid in expired:
            self._sessions.pop(sid, None)

    def _view(self, session: Session) -> SessionView:
        return SessionView(
            session_id=session.session_id,
            system_prompt=session.system_prompt,
            messages=[dict(m) for m in session.messages],
            updated_at=session.updated_iso,
        )

    def _trim_locked(self, session: Session) -> None:
        messages = session.messages
        if len(messages) > self.max_history_messages:
            session.messages = messages[-self.max_history_messages:]
            messages = session.messages
        while messages and messages[0].get("role") != "user":
            messages.pop(0)

    async def get_or_create(self, session_id: str, system_prompt: str) -> SessionView:
        async with self._lock:
            self._purge_expired_locked()
            session = self._sessions.get(session_id)
            if session is None:
                session = Session(session_id=session_id, system_prompt=system_prompt)
                self._sessions[session_id] = session
                if len(self._sessions) > self.max_sessions:
                    self._sessions.popitem(last=False)
            else:
                self._sessions.move_to_end(session_id)
                if system_prompt and system_prompt != session.system_prompt:
                    session.system_prompt = system_prompt
            session.updated_at = time.monotonic()
            session.updated_iso = datetime.now(timezone.utc).isoformat()
            return self._view(session)

    async def get(self, session_id: str) -> SessionView | None:
        async with self._lock:
            self._purge_expired_locked()
            session = self._sessions.get(session_id)
            if session is None:
                return None
            self._sessions.move_to_end(session_id)
            return self._view(session)

    async def append_turn(self, session_id: str, user_text: str, assistant_text: str) -> SessionView | None:
        async with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return None
            session.messages.append({"role": "user", "content": user_text})
            session.messages.append({"role": "assistant", "content": assistant_text})
            self._trim_locked(session)
            session.updated_at = time.monotonic()
            session.updated_iso = datetime.now(timezone.utc).isoformat()
            self._sessions.move_to_end(session_id)
            return self._view(session)

    async def clear(self, session_id: str) -> bool:
        async with self._lock:
            return self._sessions.pop(session_id, None) is not None

    async def list_ids(self) -> list[str]:
        async with self._lock:
            self._purge_expired_locked()
            return list(self._sessions.keys())

    async def count(self) -> int:
        async with self._lock:
            self._purge_expired_locked()
            return len(self._sessions)
