"""把 DingTalkClient 包装成模型可调用的工具（OpenAI function calling 格式）。

工具会绑定“当前发消息的用户”：待办的 unionId、公告的 operation_userid、
签到查询的默认部门都从当前 userid 自动获取，模型只需要关心业务参数。
"""

from __future__ import annotations

import logging
import time
from typing import Any

from acctoken import DingTalkAPIError, DingTalkClient
from config import Settings, get_settings

logger = logging.getLogger(__name__)

# 需要用户明确确认才会执行的操作
DELETE_TOOLS = {"delete_todo", "delete_announcement"}
CONFIRM_PHRASES = (
    "确认删除",
    "确定删除",
    "确认执行",
    "确认发送",
    "确认全员",
    "确认通知",
    "同意删除",
    "删吧",
)
EXACT_CONFIRM = {"确认", "确定", "是的", "同意", "好", "可以", "执行", "继续", "确认继续"}


def _prop(type_: str, description: str, **extra: Any) -> dict[str, Any]:
    return {"type": type_, "description": description, **extra}


def _function(
    name: str,
    description: str,
    properties: dict[str, Any] | None = None,
    required: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties or {},
                "required": required or [],
            },
        },
    }


TOOLS: list[dict[str, Any]] = [
    _function(
        "get_user_info",
        "查询钉钉用户信息（姓名、userid、unionid、部门、角色等）。不传 user_id 时查询当前用户。",
        {"user_id": _prop("string", "要查询的钉钉 userid，可选；不传则查询当前用户")},
    ),
    _function(
        "create_todo",
        "为当前用户创建一个钉钉待办任务。",
        {
            "subject": _prop("string", "待办标题"),
            "description": _prop("string", "待办描述，可选"),
            "due_time": _prop("integer", "截止时间，毫秒时间戳，可选"),
        },
        ["subject"],
    ),
    _function(
        "update_todo_executor_status",
        "更新当前用户某个待办的执行者完成状态。",
        {
            "task_id": _prop("string", "待办 taskId"),
            "done": _prop("boolean", "true 表示已完成，false 表示未完成"),
        },
        ["task_id", "done"],
    ),
    _function(
        "update_todo",
        "更新当前用户某个待办的标题、描述或完成状态，至少提供一个要修改的字段。",
        {
            "task_id": _prop("string", "待办 taskId"),
            "subject": _prop("string", "新的待办标题，可选"),
            "description": _prop("string", "新的待办描述，可选"),
            "done": _prop("boolean", "是否完成，可选"),
        },
        ["task_id"],
    ),
    _function(
        "delete_todo",
        "删除当前用户的某个待办任务。该操作需要用户明确确认后才能执行。",
        {"task_id": _prop("string", "要删除的待办 taskId")},
        ["task_id"],
    ),
    _function(
        "get_checkin_records",
        "查询部门用户的签到记录，默认查询当前用户所在部门最近 7 天。",
        {
            "department_id": _prop("string", "部门 ID，可选；不传则用当前用户的第一个部门"),
            "days": _prop("integer", "查询最近多少天，默认 7"),
            "offset": _prop("integer", "分页偏移，默认 0"),
            "size": _prop("integer", "每页数量，默认 20，最大 100"),
        },
    ),
    _function(
        "create_announcement",
        "创建一条钉钉公告。不传接收人时默认只发给当前用户；deptid_list 包含 -1 表示全员，需要用户明确确认。",
        {
            "title": _prop("string", "公告标题"),
            "content": _prop("string", "公告正文"),
            "userid_list": _prop(
                "array",
                "接收人 userid 列表，可选",
                items={"type": "string"},
            ),
            "deptid_list": _prop(
                "array",
                "接收部门 ID 列表，可选；-1 表示全员",
                items={"type": "integer"},
            ),
        },
        ["title", "content"],
    ),
    _function(
        "list_announcements",
        "查询当前用户操作过的公告 ID 列表。",
        {
            "page": _prop("integer", "页码，默认 1"),
            "page_size": _prop("integer", "每页数量，默认 10"),
            "start_time": _prop("string", "开始时间，格式 YYYY-MM-DD HH:MM:SS，可选"),
            "end_time": _prop("string", "结束时间，格式 YYYY-MM-DD HH:MM:SS，可选"),
            "category_id": _prop("string", "公告分类 ID，可选"),
        },
    ),
    _function(
        "get_announcement_detail",
        "根据 blackboardId 获取公告详情。",
        {"blackboard_id": _prop("string", "公告 ID（blackboardId）")},
        ["blackboard_id"],
    ),
    _function(
        "update_announcement",
        "更新一条公告。需要提供 blackboard_id、标题和正文；ding/notify 为 true 时会发通知，需要用户明确确认。",
        {
            "blackboard_id": _prop("string", "公告 ID（blackboardId）"),
            "title": _prop("string", "公告标题"),
            "content": _prop("string", "公告正文"),
            "author": _prop("string", "作者，可选"),
            "ding": _prop("boolean", "是否钉一下，默认 false"),
            "notify": _prop("boolean", "是否通知接收人，默认 false"),
            "category_id": _prop("string", "公告分类 ID，可选"),
            "coverpic_mediaid": _prop("string", "封面 mediaId，可选"),
        },
        ["blackboard_id", "title", "content"],
    ),
    _function(
        "delete_announcement",
        "删除一条公告。该操作需要用户明确确认后才能执行。",
        {"blackboard_id": _prop("string", "要删除的公告 ID（blackboardId）")},
        ["blackboard_id"],
    ),
]


def _as_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y", "是", "完成", "已完成"}
    return bool(value)


def _as_int(value: Any, default: int | None = None) -> int | None:
    if value is None or value == "":
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class DingTalkToolExecutor:
    def __init__(
        self,
        client: DingTalkClient | None = None,
        *,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.client = client or DingTalkClient(settings=self.settings)
        self._union_cache: dict[str, str] = {}
        self._user_cache: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # 工具分发与确认策略
    # ------------------------------------------------------------------
    def _is_confirmed(self, user_text: str) -> bool:
        text = (user_text or "").strip()
        if text in EXACT_CONFIRM:
            return True
        return any(phrase in text for phrase in CONFIRM_PHRASES)

    def needs_confirmation(
        self, name: str, arguments: dict[str, Any], user_text: str
    ) -> bool:
        if self._is_confirmed(user_text):
            return False
        if name in DELETE_TOOLS:
            return True
        if name == "create_announcement":
            deptid_list = arguments.get("deptid_list") or []
            try:
                if any(int(item) == -1 for item in deptid_list):
                    return True
            except (TypeError, ValueError):
                pass
        if name == "update_announcement":
            if _as_bool(arguments.get("notify")) or _as_bool(arguments.get("ding")):
                return True
        return False

    def describe(self, name: str, arguments: dict[str, Any]) -> str:
        if name == "delete_todo":
            return f"删除待办 taskId={arguments.get('task_id')}"
        if name == "delete_announcement":
            return f"删除公告 blackboardId={arguments.get('blackboard_id')}"
        if name == "create_announcement" and -1 in [
            _as_int(item) for item in (arguments.get("deptid_list") or [])
        ]:
            return f"创建全员公告「{arguments.get('title')}」"
        if name == "update_announcement" and (
            _as_bool(arguments.get("notify")) or _as_bool(arguments.get("ding"))
        ):
            return f"更新公告并发送通知「{arguments.get('title')}」"
        return name

    def confirmation_prompt(self, name: str, arguments: dict[str, Any]) -> str:
        action = self.describe(name, arguments)
        return f"检测到需要确认的操作：{action}。请回复「确认」继续，或回复「取消」。"

    def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        user_id: str,
        user_text: str = "",
    ) -> dict[str, Any]:
        handler = getattr(self, f"_tool_{name}", None)
        if handler is None:
            return {"ok": False, "error": f"未知工具：{name}"}
        if not isinstance(arguments, dict):
            return {"ok": False, "error": "工具参数必须是 JSON 对象"}
        if self.needs_confirmation(name, arguments, user_text):
            return {
                "ok": False,
                "needs_confirmation": True,
                "action": self.describe(name, arguments),
                "message": "该操作需要用户明确确认后才能执行，请不要直接执行。",
            }
        try:
            logger.info("执行钉钉工具：%s，参数=%s", name, arguments)
            result = handler(arguments, user_id)
            logger.info("钉钉工具 %s 完成：ok=%s", name, result.get("ok"))
            return result
        except DingTalkAPIError as exc:
            logger.warning("工具 %s 调用失败：%s", name, exc)
            return {"ok": False, "error": str(exc)}
        except Exception as exc:  # noqa: BLE001 - 工具失败要反馈给模型，不能拖垮 worker
            logger.exception("工具 %s 执行异常：%s", name, exc)
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    # ------------------------------------------------------------------
    # 用户上下文
    # ------------------------------------------------------------------
    def _user_info(self, user_id: str) -> dict[str, Any]:
        if not user_id:
            raise ValueError("缺少当前用户 userid")
        if user_id not in self._user_cache:
            data = self.client.get_user(user_id)
            self._user_cache[user_id] = data.get("result") or {}
        return self._user_cache[user_id]

    def _union_id(self, user_id: str) -> str:
        if not user_id:
            raise ValueError("缺少当前用户 userid")
        if user_id not in self._union_cache:
            info = self._user_info(user_id)
            union_id = info.get("unionid")
            if not union_id:
                union_id = self.client.get_union_id(user_id)
            self._union_cache[user_id] = str(union_id)
        return self._union_cache[user_id]

    def _default_department(self, user_id: str) -> str:
        info = self._user_info(user_id)
        departments = info.get("dept_id_list") or []
        return str(departments[0]) if departments else "1"

    # ------------------------------------------------------------------
    # 工具实现
    # ------------------------------------------------------------------
    def _tool_get_user_info(
        self, arguments: dict[str, Any], user_id: str
    ) -> dict[str, Any]:
        target = str(arguments.get("user_id") or user_id)
        data = self.client.get_user(target)
        return {"ok": True, "user_id": target, "user": data.get("result") or {}}

    def _tool_create_todo(
        self, arguments: dict[str, Any], user_id: str
    ) -> dict[str, Any]:
        subject = str(arguments.get("subject") or "").strip()
        if not subject:
            raise ValueError("subject 不能为空")
        union_id = self._union_id(user_id)
        data = self.client.create_todo(
            union_id,
            subject=subject,
            description=str(arguments.get("description") or ""),
            due_time=_as_int(arguments.get("due_time")),
            executor_ids=[union_id],
        )
        task_id = data.get("id") or data.get("taskId")
        return {"ok": True, "task_id": task_id, "result": data}

    def _tool_update_todo_executor_status(
        self, arguments: dict[str, Any], user_id: str
    ) -> dict[str, Any]:
        task_id = str(arguments.get("task_id") or "").strip()
        if not task_id:
            raise ValueError("task_id 不能为空")
        done = _as_bool(arguments.get("done"))
        if done is None:
            raise ValueError("done 必须为 true 或 false")
        union_id = self._union_id(user_id)
        data = self.client.update_todo_executor_status(
            union_id,
            task_id,
            [{"id": union_id, "isDone": done}],
            operator_id=union_id,
        )
        return {"ok": True, "task_id": task_id, "done": done, "result": data}

    def _tool_update_todo(
        self, arguments: dict[str, Any], user_id: str
    ) -> dict[str, Any]:
        task_id = str(arguments.get("task_id") or "").strip()
        if not task_id:
            raise ValueError("task_id 不能为空")
        subject = arguments.get("subject")
        description = arguments.get("description")
        done = _as_bool(arguments.get("done")) if "done" in arguments else None
        if subject is None and description is None and done is None:
            raise ValueError("至少提供 subject / description / done 之一")
        union_id = self._union_id(user_id)
        data = self.client.update_todo(
            union_id,
            task_id,
            subject=str(subject) if subject is not None else None,
            description=str(description) if description is not None else None,
            done=done,
            operator_id=union_id,
        )
        return {"ok": True, "task_id": task_id, "result": data}

    def _tool_delete_todo(
        self, arguments: dict[str, Any], user_id: str
    ) -> dict[str, Any]:
        task_id = str(arguments.get("task_id") or "").strip()
        if not task_id:
            raise ValueError("task_id 不能为空")
        union_id = self._union_id(user_id)
        data = self.client.delete_todo(
            union_id, task_id, operator_id=union_id
        )
        return {"ok": True, "task_id": task_id, "result": data}

    def _tool_get_checkin_records(
        self, arguments: dict[str, Any], user_id: str
    ) -> dict[str, Any]:
        department_id = str(
            arguments.get("department_id") or self._default_department(user_id)
        )
        days = max(_as_int(arguments.get("days"), 7) or 7, 1)
        size = min(max(_as_int(arguments.get("size"), 20) or 20, 1), 100)
        offset = max(_as_int(arguments.get("offset"), 0) or 0, 0)
        end_ms = int(time.time() * 1000)
        start_ms = end_ms - days * 24 * 3600 * 1000
        data = self.client.get_checkin_records(
            department_id=department_id,
            start_time=start_ms,
            end_time=end_ms,
            offset=offset,
            size=size,
            order="asc",
        )
        records = data.get("data") or []
        return {
            "ok": True,
            "department_id": department_id,
            "days": days,
            "count": len(records),
            "records": records[:20],
            "truncated": len(records) > 20,
        }

    def _find_announcement_id(
        self, operation_userid: str, title: str, attempts: int = 3
    ) -> str | None:
        for attempt in range(attempts):
            data = self.client.list_announcement_ids(
                operation_userid=operation_userid, page=1, page_size=20
            )
            ids = data.get("result") or []
            for blackboard_id in ids:
                detail = self.client.get_announcement_detail(
                    str(blackboard_id), operation_user_id=operation_userid
                )
                if detail.get("title") == title:
                    return str(blackboard_id)
            if attempt < attempts - 1:
                time.sleep(0.5)
        return None

    def _tool_create_announcement(
        self, arguments: dict[str, Any], user_id: str
    ) -> dict[str, Any]:
        title = str(arguments.get("title") or "").strip()
        content = str(arguments.get("content") or "").strip()
        if not title or not content:
            raise ValueError("title 和 content 不能为空")
        userid_list = [str(item) for item in (arguments.get("userid_list") or [])]
        deptid_list = [
            int(item) for item in (arguments.get("deptid_list") or [])
        ]
        if not userid_list and not deptid_list:
            userid_list = [user_id]
        data = self.client.create_announcement(
            operation_userid=user_id,
            title=title,
            content=content,
            userid_list=userid_list,
            deptid_list=deptid_list,
        )
        blackboard_id = None
        try:
            blackboard_id = self._find_announcement_id(user_id, title)
        except Exception as exc:  # noqa: BLE001 - 创建成功但暂时查不到 ID 不影响主流程
            logger.warning("创建公告后查找 blackboardId 失败：%s", exc)
        return {
            "ok": True,
            "blackboard_id": blackboard_id,
            "title": title,
            "result": data,
        }

    def _tool_list_announcements(
        self, arguments: dict[str, Any], user_id: str
    ) -> dict[str, Any]:
        data = self.client.list_announcement_ids(
            operation_userid=user_id,
            page=max(_as_int(arguments.get("page"), 1) or 1, 1),
            page_size=min(
                max(_as_int(arguments.get("page_size"), 10) or 10, 1), 50
            ),
            start_time=arguments.get("start_time"),
            end_time=arguments.get("end_time"),
            category_id=arguments.get("category_id"),
        )
        return {"ok": True, "ids": data.get("result") or [], "result": data}

    def _tool_get_announcement_detail(
        self, arguments: dict[str, Any], user_id: str
    ) -> dict[str, Any]:
        blackboard_id = str(arguments.get("blackboard_id") or "").strip()
        if not blackboard_id:
            raise ValueError("blackboard_id 不能为空")
        data = self.client.get_announcement_detail(
            blackboard_id, operation_user_id=user_id
        )
        return {"ok": True, "detail": data}

    def _tool_update_announcement(
        self, arguments: dict[str, Any], user_id: str
    ) -> dict[str, Any]:
        blackboard_id = str(arguments.get("blackboard_id") or "").strip()
        title = str(arguments.get("title") or "").strip()
        content = str(arguments.get("content") or "").strip()
        if not blackboard_id or not title or not content:
            raise ValueError("blackboard_id、title、content 不能为空")
        data = self.client.update_announcement(
            operation_userid=user_id,
            blackboard_id=blackboard_id,
            title=title,
            content=content,
            author=arguments.get("author"),
            ding=bool(_as_bool(arguments.get("ding"))),
            notify=bool(_as_bool(arguments.get("notify"))),
            category_id=arguments.get("category_id"),
            coverpic_mediaid=arguments.get("coverpic_mediaid"),
        )
        return {"ok": True, "blackboard_id": blackboard_id, "result": data}

    def _tool_delete_announcement(
        self, arguments: dict[str, Any], user_id: str
    ) -> dict[str, Any]:
        blackboard_id = str(arguments.get("blackboard_id") or "").strip()
        if not blackboard_id:
            raise ValueError("blackboard_id 不能为空")
        data = self.client.delete_announcement(
            operation_userid=user_id, blackboard_id=blackboard_id
        )
        return {"ok": True, "blackboard_id": blackboard_id, "result": data}

    def close(self) -> None:
        self.client.close()
