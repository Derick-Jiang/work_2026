"""OpenAI-compatible chat client with a deterministic mock fallback."""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import AsyncIterator

import httpx

from .config import Settings


class LLMError(Exception):
    """An upstream / protocol error that should become a 502."""

    status_code = 502


class LLMConfigError(LLMError):
    """Missing or unusable local configuration; becomes a 503."""

    status_code = 503


@dataclass
class LLMResult:
    content: str
    usage: dict | None
    model: str


class LLMClient:
    def __init__(self, settings: Settings, client: httpx.AsyncClient) -> None:
        self.settings = settings
        self.client = client

    # ------------------------------------------------------------------ #
    # public API
    # ------------------------------------------------------------------ #
    async def chat(self, messages: list[dict], temperature: float,
                   top_p: float, max_tokens: int) -> LLMResult:
        if self.settings.mock:
            text = self._mock_text(messages)
            return LLMResult(content=text, usage=None, model=self.settings.model)

        if not self.settings.api_key:
            raise LLMConfigError(
                "未配置 CHAT_API_KEY。请复制 .env.example 为 .env 并填入有效 Key，"
                "或设置 CHAT_MOCK=1 先使用本地模拟模式。"
            )

        payload = self._payload(messages, temperature, top_p, max_tokens, stream=False)
        try:
            response = await self.client.post(
                self.settings.chat_url,
                headers=self._headers(stream=False),
                json=payload,
            )
        except httpx.TimeoutException as exc:
            raise LLMError("上游模型超时，请稍后重试。") from exc
        except httpx.RequestError as exc:
            raise LLMError(f"无法连接上游模型：{type(exc).__name__}") from exc

        self._raise_for_status(response)
        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError("上游返回了非 JSON 响应。") from exc

        choices = data.get("choices") or []
        if not choices:
            raise LLMError("上游没有返回 choices。")
        content = self._message_content(choices[0].get("message") or {})
        if not content.strip():
            raise LLMError("上游返回了空内容。")
        return LLMResult(
            content=content,
            usage=data.get("usage"),
            model=data.get("model") or self.settings.model,
        )

    async def stream(self, messages: list[dict], temperature: float,
                     top_p: float, max_tokens: int) -> AsyncIterator[str]:
        if self.settings.mock:
            text = self._mock_text(messages)
            for chunk in self._chunks(text):
                await asyncio.sleep(0.012)
                yield chunk
            return

        if not self.settings.api_key:
            raise LLMConfigError(
                "未配置 CHAT_API_KEY。请复制 .env.example 为 .env 并填入有效 Key，"
                "或设置 CHAT_MOCK=1 先使用本地模拟模式。"
            )

        payload = self._payload(messages, temperature, top_p, max_tokens, stream=True)
        try:
            async with self.client.stream(
                "POST",
                self.settings.chat_url,
                headers=self._headers(stream=True),
                json=payload,
            ) as response:
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", errors="replace")
                    self._raise_status(response.status_code, body)

                async for line in response.aiter_lines():
                    if not line:
                        continue
                    if line.startswith(":"):
                        continue
                    if line.startswith("data:"):
                        raw = line[5:].strip()
                    elif line.startswith("{"):
                        raw = line.strip()
                    else:
                        continue
                    if raw == "[DONE]":
                        break
                    try:
                        event = json.loads(raw)
                    except ValueError:
                        continue
                    if event.get("error"):
                        message = event["error"].get("message", "上游流式返回错误")
                        raise LLMError(str(message)[:300])
                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    delta = self._message_content(choices[0].get("delta") or {})
                    if delta:
                        yield delta
        except httpx.TimeoutException as exc:
            raise LLMError("上游模型超时，请稍后重试。") from exc
        except httpx.RequestError as exc:
            raise LLMError(f"无法连接上游模型：{type(exc).__name__}") from exc

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def _payload(self, messages: list[dict], temperature: float,
                 top_p: float, max_tokens: int, stream: bool) -> dict:
        return {
            "model": self.settings.model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "stream": stream,
            "enable_thinking": self.settings.enable_thinking,
        }

    def _headers(self, stream: bool = False) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.settings.api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
        }

    def _raise_for_status(self, response: httpx.Response) -> None:
        if response.status_code < 400:
            return
        body = response.text[:600].replace("\n", " ")
        self._raise_status(response.status_code, body)

    def _raise_status(self, status: int, body: str) -> None:
        if status == 401:
            raise LLMError("上游鉴权失败（401），请检查 CHAT_API_KEY 是否有效。")
        if status == 403:
            raise LLMError("上游拒绝访问（403），请检查 Key 的模型权限。")
        if status == 429:
            raise LLMError("上游限流（429），请稍后重试。")
        raise LLMError(f"上游返回 HTTP {status}：{body[:300]}")

    @staticmethod
    def _message_content(message: dict) -> str:
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text")
                    if isinstance(text, str):
                        parts.append(text)
            return "".join(parts)
        return ""

    @staticmethod
    def _chunks(text: str, size: int = 12) -> list[str]:
        return [text[i:i + size] for i in range(0, len(text), size)]

    @staticmethod
    def _mock_text(messages: list[dict]) -> str:
        user_text = ""
        for message in reversed(messages):
            if message.get("role") == "user":
                user_text = str(message.get("content", "")).strip()
                break
        if not user_text:
            user_text = "你好"
        if any(word in user_text.lower() for word in ("你好", "hello", "hi", "在吗")):
            return (
                "（本地 Mock 模式）您好呀！我是您的商超聊天助手，先给您捧个人场。"
                "现在没有配置可用的模型 Key，所以先用模拟回复把链路跑通；"
                "配置 CHAT_API_KEY 之后，我就会变成 qwen4-max 的真身。"
            )
        return (
            "（本地 Mock 模式）收到您的问题："
            f"“{user_text[:120]}”\n\n"
            "这话我先接住了。当前是模拟回复，方便您测试 FastAPI 的会话、"
            "流式输出和接口联调；把 CHAT_API_KEY 配好，就能换成真实模型回答。"
        )
