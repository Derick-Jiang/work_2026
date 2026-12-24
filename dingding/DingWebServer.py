"""钉钉 Stream 机器人入口。

收到钉钉消息后不再同步处理，而是发布到 Redis Pub/Sub 频道；
worker.py 订阅该频道，负责调用模型、维护长期记忆并回复用户。
这样 WebServer 可以快速 ACK，慢任务（LLM、检索等）不会阻塞钉钉回调。
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from typing import Any

try:
    from dingtalk_stream import AckMessage
    from dingtalk_stream import (
        ChatbotMessage,
        ChatbotHandler,
        Credential,
        DingTalkStreamClient,
    )
    from dotenv import load_dotenv

    from config import get_settings
    from redis_bus import RedisBus
except ModuleNotFoundError as exc:
    raise SystemExit(
        f"缺少依赖 {exc.name}。\n"
        "请不要直接使用系统 python，请在项目目录改用项目虚拟环境：\n"
        r"  .\.venv\Scripts\python.exe DingWebServer.py" "\n"
        "或双击 run_webserver.bat。"
    ) from exc

load_dotenv()

logger = logging.getLogger(__name__)


def setup_logger() -> logging.Logger:
    root = logging.getLogger()
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(name)-10s %(levelname)-8s %(message)s "
                "[%(filename)s:%(lineno)d]"
            )
        )
        root.addHandler(handler)
    root.setLevel(logging.INFO)
    return logging.getLogger("dingtalk.web")


def define_options() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="钉钉 Stream 机器人 WebServer")
    parser.add_argument(
        "--client_id",
        default=settings.dingding_app_key,
        dest="client_id",
        help="钉钉应用 appKey，默认读取 .env 的 DINGDING_ID",
    )
    parser.add_argument(
        "--client_secret",
        default=settings.dingding_app_secret,
        dest="client_secret",
        help="钉钉应用 appSecret，默认读取 .env 的 DINGDING_SECRET",
    )
    parser.add_argument(
        "--channel",
        default=settings.redis_channel,
        help="Redis 广播频道，默认读取 .env 的 REDIS_CHANNEL",
    )
    return parser.parse_args()


def build_event(callback: Any, *, source: str = "DingWebServer") -> dict[str, Any] | None:
    """把钉钉回调转换为要发布到 Redis 的消息事件；非文本消息返回 None。"""
    incoming = ChatbotMessage.from_dict(callback.data)
    message_type = incoming.message_type

    text = ""
    if message_type == "text" and incoming.text is not None:
        text = (incoming.text.content or "").strip()
    elif message_type == "richText":
        text = "\n".join(incoming.get_text_list() or []).strip()
    if not text:
        return None

    return {
        "event": "chatbot.message",
        "source": source,
        "message_id": incoming.message_id,
        "user_id": incoming.sender_staff_id or incoming.sender_id,
        "sender_nick": incoming.sender_nick,
        "conversation_id": incoming.conversation_id,
        "conversation_type": incoming.conversation_type,
        "text": text,
        "session_webhook": incoming.session_webhook,
        "session_webhook_expired_time": incoming.session_webhook_expired_time,
        "received_at": datetime.now().isoformat(timespec="seconds"),
    }


class ChatMessageHandler(ChatbotHandler):
    """收到钉钉消息 -> 发布 Redis 广播。"""

    def __init__(self, bus: RedisBus, logger: logging.Logger | None = None) -> None:
        super().__init__()
        self.bus = bus
        if logger:
            self.logger = logger

    async def process(self, callback: Any):  # noqa: ANN201 - 与 SDK 签名保持一致
        event = build_event(callback)
        if event is None:
            self.logger.info("收到非文本消息，已忽略")
            return AckMessage.STATUS_OK, "OK"

        self.logger.info(
            "收到钉钉消息：user_id=%s message_id=%s text=%r",
            event["user_id"],
            event["message_id"],
            event["text"],
        )
        try:
            receivers = self.bus.publish(event)
        except Exception as exc:  # noqa: BLE001 - 发布失败时直接告知用户
            self.logger.exception("发布到 Redis 失败：%s", exc)
            self._notify_error(callback, "消息队列暂时不可用，请稍后重试。")
            return AckMessage.STATUS_OK, "OK"

        if receivers <= 0:
            self.logger.warning("channel=%s 当前没有订阅者", self.bus.channel)
            self._notify_error(
                callback, "消息队列暂无在线消费者，请确认 worker.py 已启动。"
            )
        return AckMessage.STATUS_OK, "OK"

    def _notify_error(self, callback: Any, text: str) -> None:
        try:
            incoming = ChatbotMessage.from_dict(callback.data)
            self.reply_text(text, incoming)
        except Exception:  # noqa: BLE001
            self.logger.exception("发送错误提示失败")


def main() -> int:
    log = setup_logger()
    options = define_options()
    settings = get_settings()
    if not options.client_id or not options.client_secret:
        log.error("缺少 DINGDING_ID / DINGDING_SECRET，请检查 .env")
        return 1

    bus = RedisBus(channel=options.channel)
    try:
        bus.ping()
    except Exception as exc:  # noqa: BLE001
        log.error(
            "无法连接 Redis（%s）：%s。请先启动 Redis，或检查 REDIS_URL。",
            settings.redis_url,
            exc,
        )
        return 1

    credential = Credential(options.client_id, options.client_secret)
    client = DingTalkStreamClient(credential)
    client.register_callback_handler(
        ChatbotMessage.TOPIC, ChatMessageHandler(bus, log)
    )
    log.info(
        "DingWebServer 启动：channel=%s，queue_mode=Redis Pub/Sub",
        bus.channel,
    )
    try:
        client.start_forever()
    except KeyboardInterrupt:
        log.info("收到 Ctrl+C，已停止。")
    finally:
        bus.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
