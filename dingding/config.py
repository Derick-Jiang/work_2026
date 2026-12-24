"""项目统一配置。

所有运行时配置都从项目根目录的 .env 读取，代码里不写死任何密钥。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"环境变量 {name} 必须是整数，当前值：{value!r}") from exc


@dataclass(frozen=True)
class Settings:
    dingding_app_key: str
    dingding_app_secret: str
    ding_test_userid: str

    redis_url: str
    redis_channel: str
    redis_key_prefix: str

    memory_max_messages: int
    memory_ttl_seconds: int
    reply_enabled: bool

    llm_api_key: str
    llm_base_url: str
    llm_model: str
    llm_timeout: int
    llm_reasoning_effort: str

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            dingding_app_key=os.getenv("DINGDING_ID", "").strip(),
            dingding_app_secret=os.getenv("DINGDING_SECRET", "").strip(),
            ding_test_userid=os.getenv(
                "DING_TEST_USERID", "042067163052894912"
            ).strip(),
            redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0").strip(),
            redis_channel=os.getenv("REDIS_CHANNEL", "dingding:chatbot:messages").strip(),
            redis_key_prefix=os.getenv("REDIS_KEY_PREFIX", "dingding").strip(),
            memory_max_messages=_env_int("MEMORY_MAX_MESSAGES", 200),
            memory_ttl_seconds=_env_int("MEMORY_TTL_SECONDS", 0),
            reply_enabled=_env_bool("WORKER_REPLY_ENABLED", True),
            llm_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            llm_base_url=os.getenv("BASE_URL", "https://api.openai.com/v1").strip().rstrip("/"),
            llm_model=os.getenv("MODEL_NAME", "").strip(),
            llm_timeout=_env_int("LLM_TIMEOUT", 60),
            llm_reasoning_effort=os.getenv("LLM_REASONING_EFFORT", "").strip(),
        )

    @property
    def memory_key_prefix(self) -> str:
        return f"{self.redis_key_prefix}:memory:user:"

    @property
    def memory_users_key(self) -> str:
        return f"{self.redis_key_prefix}:memory:users"

    @property
    def dedup_key_prefix(self) -> str:
        return f"{self.redis_key_prefix}:dedup:"

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_api_key and self.llm_model)

    def require_dingtalk_credentials(self) -> None:
        missing = [
            name
            for name, value in (
                ("DINGDING_ID", self.dingding_app_key),
                ("DINGDING_SECRET", self.dingding_app_secret),
            )
            if not value
        ]
        if missing:
            raise ValueError(f"缺少钉钉配置：{', '.join(missing)}，请检查 {BASE_DIR / '.env'}")


def get_settings() -> Settings:
    return Settings.from_env()
