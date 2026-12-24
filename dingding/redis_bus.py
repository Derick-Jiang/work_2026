"""Redis Pub/Sub 广播封装。

Redis 的 Pub/Sub 是广播语义：一条消息会发送给所有当前订阅该 channel 的客户端。
本项目中的约定：
- DingWebServer 收到钉钉消息后调用 publish() 发布事件
- worker.py 订阅 channel 并消费
- 后续如果增加审计、日志、其他 Agent 服务，只需再订阅同一个 channel
"""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, Callable, Mapping

import redis

from config import get_settings

logger = logging.getLogger(__name__)

MessageHandler = Callable[[dict[str, Any]], None]


class RedisBus:
    def __init__(
        self,
        url: str | None = None,
        channel: str | None = None,
        *,
        client: redis.Redis | None = None,
    ) -> None:
        settings = get_settings()
        self.url = url or settings.redis_url
        self.channel = channel or settings.redis_channel
        self.client = client or redis.Redis.from_url(
            self.url, decode_responses=True, socket_connect_timeout=5, socket_timeout=30
        )

    def ping(self) -> bool:
        return bool(self.client.ping())

    def publish(self, payload: Mapping[str, Any], *, channel: str | None = None) -> int:
        """发布一条 JSON 消息，返回接收到消息的订阅者数量。"""
        target = channel or self.channel
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        receivers = int(self.client.publish(target, body))
        logger.info(
            "发布消息到 channel=%s，subscribers=%d，event=%s，message_id=%s",
            target,
            receivers,
            payload.get("event"),
            payload.get("message_id"),
        )
        return receivers

    def listen(
        self,
        handler: MessageHandler,
        *,
        stop_event: threading.Event | None = None,
        poll_timeout: float = 1.0,
        reconnect_delay: float = 2.0,
        channel: str | None = None,
        on_subscribe: Callable[[], None] | None = None,
    ) -> None:
        """阻塞订阅 channel，把每条 JSON 消息交给 handler。

        断线后会自动重连；Ctrl+C 或 stop_event.set() 退出。
        on_subscribe 在每次订阅成功后回调，便于测试/探活等待。
        """
        target = channel or self.channel
        stopping = stop_event or threading.Event()
        while not stopping.is_set():
            pubsub = self.client.pubsub(ignore_subscribe_messages=True)
            try:
                pubsub.subscribe(target)
                logger.info("已订阅 Redis channel=%s，等待消息...", target)
                if on_subscribe is not None:
                    try:
                        on_subscribe()
                    except Exception:  # noqa: BLE001
                        logger.exception("on_subscribe 回调失败")
                while not stopping.is_set():
                    message = pubsub.get_message(timeout=poll_timeout)
                    if not message or message.get("type") != "message":
                        continue
                    raw = message.get("data")
                    try:
                        payload = json.loads(raw)
                    except (TypeError, ValueError):
                        logger.error("收到非 JSON 消息，已忽略：%r", raw)
                        continue
                    if not isinstance(payload, dict):
                        logger.error("消息不是 JSON 对象，已忽略：%r", payload)
                        continue
                    try:
                        handler(payload)
                    except Exception:  # noqa: BLE001 - 单条消息失败不能拖垮订阅循环
                        logger.exception(
                            "处理消息失败，message_id=%s", payload.get("message_id")
                        )
            except redis.RedisError as exc:
                logger.warning(
                    "Redis 订阅异常（%s），%.0f 秒后重连", exc, reconnect_delay
                )
                if stopping.wait(reconnect_delay):
                    break
            finally:
                try:
                    pubsub.unsubscribe(target)
                    pubsub.close()
                except Exception:  # noqa: BLE001
                    pass

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:  # noqa: BLE001
            pass


def demo() -> int:
    """验证广播：启动两个订阅者，发布一条消息，确认两边都收到。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    bus = RedisBus()
    if not bus.ping():
        print("无法连接 Redis")
        return 1
    print(f"Redis 已连接：{bus.url}，channel={bus.channel}")

    received: dict[str, list[dict[str, Any]]] = {"sub1": [], "sub2": []}
    got_both = threading.Event()
    stop = threading.Event()
    lock = threading.Lock()

    def make_handler(name: str) -> MessageHandler:
        def handler(payload: dict[str, Any]) -> None:
            with lock:
                received[name].append(payload)
                if received["sub1"] and received["sub2"]:
                    got_both.set()

        return handler

    threads = [
        threading.Thread(
            target=bus.listen,
            kwargs={
                "handler": make_handler(name),
                "stop_event": stop,
                "poll_timeout": 0.2,
            },
            daemon=True,
        )
        for name in ("sub1", "sub2")
    ]
    for thread in threads:
        thread.start()

    time.sleep(1.0)  # 等订阅建立
    receivers = bus.publish(
        {"event": "bus.demo", "message_id": f"demo-{int(time.time())}", "text": "hello"}
    )
    got_both.wait(timeout=3.0)
    stop.set()
    bus.close()

    print(f"publish 返回订阅者数量：{receivers}")
    for name, items in received.items():
        print(f"{name} 收到 {len(items)} 条：{items}")
    ok = receivers == 2 and all(len(items) == 1 for items in received.values())
    print("广播验证：" + ("通过" if ok else "失败"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(demo())
