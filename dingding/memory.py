"""基于 Redis 的长期对话记忆。

每个用户一个 Redis List（按时间顺序保存消息 JSON），默认保留最近 200 条，
不做自动过期（MEMORY_TTL_SECONDS=0）。支持：
- 按 userid 读取最近 N 轮上下文
- 按 userid + 关键词检索历史
- 查看统计、清空记忆

数据格式：
    key   = "{prefix}:memory:user:{userid}"
    value = List[JSON: {role, content, timestamp, ts, message_id, metadata}]
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import redis

from config import Settings, get_settings

logger = logging.getLogger(__name__)


class ConversationMemory:
    def __init__(
        self,
        *,
        settings: Settings | None = None,
        client: redis.Redis | None = None,
        max_messages: int | None = None,
        ttl_seconds: int | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.client = client or redis.Redis.from_url(
            self.settings.redis_url,
            decode_responses=True,
            socket_connect_timeout=5,
            socket_timeout=30,
        )
        self.max_messages = max_messages or self.settings.memory_max_messages
        self.ttl_seconds = (
            self.settings.memory_ttl_seconds if ttl_seconds is None else ttl_seconds
        )
        self.key_prefix = self.settings.memory_key_prefix
        self.users_key = self.settings.memory_users_key

    def _key(self, user_id: str) -> str:
        return f"{self.key_prefix}{user_id}"

    def add_message(
        self,
        user_id: str,
        role: str,
        content: str,
        *,
        message_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        timestamp: float | None = None,
    ) -> int:
        """追加一条消息并裁剪到 max_messages，返回该用户当前消息总数。"""
        if not user_id:
            raise ValueError("user_id 不能为空")
        if role not in {"user", "assistant", "system"}:
            raise ValueError("role 必须是 user / assistant / system")
        now = time.time() if timestamp is None else float(timestamp)
        entry = {
            "role": role,
            "content": content,
            "ts": int(now * 1000),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
            "message_id": message_id,
            "metadata": metadata or {},
        }
        key = self._key(user_id)
        pipe = self.client.pipeline(transaction=True)
        pipe.rpush(key, json.dumps(entry, ensure_ascii=False))
        pipe.ltrim(key, -self.max_messages, -1)
        pipe.sadd(self.users_key, user_id)
        if self.ttl_seconds > 0:
            pipe.expire(key, self.ttl_seconds)
        result = pipe.execute()
        return int(result[0]) if result and isinstance(result[0], int) else 0

    def _load(self, raw: str) -> dict[str, Any] | None:
        try:
            item = json.loads(raw)
        except (TypeError, ValueError):
            logger.warning("跳过损坏的记忆条目：%r", raw[:200])
            return None
        return item if isinstance(item, dict) else None

    def get_history(self, user_id: str, limit: int = 20) -> list[dict[str, Any]]:
        """返回最近 limit 条消息，按时间从旧到新。"""
        if limit <= 0:
            return []
        raws = self.client.lrange(self._key(user_id), -limit, -1)
        items = [self._load(raw) for raw in raws]
        return [item for item in items if item is not None]

    def get_context(self, user_id: str, limit: int = 20) -> list[dict[str, str]]:
        """返回可直接喂给 LLM 的 role/content 列表。"""
        return [
            {"role": item["role"], "content": item["content"]}
            for item in self.get_history(user_id, limit)
            if item.get("role") in {"user", "assistant", "system"}
            and item.get("content") is not None
        ]

    def search(
        self, user_id: str, keyword: str, limit: int = 10
    ) -> list[dict[str, Any]]:
        """按关键词（空格分隔时要求全部命中）检索该用户的历史记忆，新的在前。"""
        tokens = [token.lower() for token in keyword.split() if token.strip()]
        if not tokens:
            return []
        raws = self.client.lrange(self._key(user_id), 0, -1)
        matches: list[dict[str, Any]] = []
        for raw in reversed(raws):
            item = self._load(raw)
            if not item:
                continue
            text = str(item.get("content", "")).lower()
            if all(token in text for token in tokens):
                matches.append(item)
                if len(matches) >= limit:
                    break
        return matches

    def stats(self, user_id: str) -> dict[str, Any]:
        items = self.get_history(user_id, self.max_messages)
        return {
            "user_id": user_id,
            "count": len(items),
            "oldest": items[0]["timestamp"] if items else None,
            "newest": items[-1]["timestamp"] if items else None,
            "max_messages": self.max_messages,
            "ttl_seconds": self.ttl_seconds,
        }

    def count(self, user_id: str) -> int:
        return int(self.client.llen(self._key(user_id)))

    def clear(self, user_id: str) -> int:
        """清空指定用户的长期记忆，返回删除的消息条数。"""
        key = self._key(user_id)
        removed = int(self.client.llen(key))
        pipe = self.client.pipeline(transaction=True)
        pipe.delete(key)
        pipe.srem(self.users_key, user_id)
        pipe.execute()
        return removed

    def list_users(self) -> list[str]:
        return sorted(self.client.smembers(self.users_key))

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:  # noqa: BLE001
            pass


def demo() -> int:
    """不依赖钉钉和 LLM，本地验证记忆的写入、读取和检索。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    memory = ConversationMemory()
    user_id = f"demo-user-{int(time.time())}"
    try:
        if not memory.client.ping():
            print("无法连接 Redis")
            return 1
        memory.add_message(user_id, "user", "我喜欢喝美式咖啡")
        memory.add_message(user_id, "assistant", "好的，我记住了。")
        history = memory.get_history(user_id, limit=10)
        print(f"当前用户：{user_id}，记忆条数：{memory.count(user_id)}")
        for item in history:
            print(f"  {item['timestamp']} [{item['role']}] {item['content']}")
        hits = memory.search(user_id, "咖啡")
        print(f"关键词「咖啡」命中 {len(hits)} 条")
        removed = memory.clear(user_id)
        print(f"清理演示用户记忆：{removed} 条")
        return 0
    finally:
        memory.close()


if __name__ == "__main__":
    raise SystemExit(demo())
