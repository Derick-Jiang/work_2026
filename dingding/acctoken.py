"""钉钉开放平台接口封装。

把原先散落在脚本里的接口调用整理为 ``DingTalkClient``：
- 自动获取并缓存 access_token，过期前自动刷新
- 统一超时、异常和业务错误处理
- 每个接口一个方法，参数和返回值清晰
- 直接运行本文件可对 10 个业务接口做一次完整自检（结束后清理测试数据）

用法：
    python acctoken.py                # 完整自检
    python acctoken.py --skip-writes  # 只调用只读接口
    python acctoken.py --keep         # 保留创建的待办和公告
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
from datetime import datetime
from typing import Any, Iterable

import requests

from config import Settings, get_settings

logger = logging.getLogger(__name__)

DINGTALK_API = "https://api.dingtalk.com"
DINGTALK_OAPI = "https://oapi.dingtalk.com"


class DingTalkAPIError(RuntimeError):
    """钉钉接口调用失败（HTTP 错误或业务 errcode 非 0）。"""

    def __init__(
        self,
        message: str,
        *,
        api: str = "",
        status_code: int | None = None,
        payload: Any = None,
    ) -> None:
        super().__init__(message)
        self.api = api
        self.status_code = status_code
        self.payload = payload

    def __str__(self) -> str:  # pragma: no cover - 仅用于展示
        parts = [super().__str__()]
        if self.api:
            parts.append(f"api={self.api}")
        if self.status_code is not None:
            parts.append(f"http={self.status_code}")
        return " | ".join(parts)


class DingTalkClient:
    """钉钉开放平台客户端。"""

    def __init__(
        self,
        app_key: str | None = None,
        app_secret: str | None = None,
        *,
        settings: Settings | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.settings = settings or get_settings()
        self.app_key = app_key or self.settings.dingding_app_key
        self.app_secret = app_secret or self.settings.dingding_app_secret
        if not self.app_key or not self.app_secret:
            raise ValueError(
                "缺少钉钉配置 DINGDING_ID / DINGDING_SECRET，请检查项目根目录 .env"
            )
        self.timeout = timeout
        # 钉钉公告等接口会返回 30001「发送过于频繁」，按退避重试
        self.rate_limit_error_codes = {30001, 90018}
        self.rate_limit_delays = (5.0, 15.0, 30.0)
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "20261218-dingtalk-client/1.0"})

        self._token_lock = threading.Lock()
        self._access_token: str | None = None
        self._token_expires_at: float = 0.0
        self._token_expire_in: int = 0

    # ------------------------------------------------------------------
    # 基础请求与 Token
    # ------------------------------------------------------------------
    def get_access_token(self, force_refresh: bool = False) -> str:
        """获取 access_token；默认使用缓存，过期前 60 秒自动刷新。"""
        with self._token_lock:
            now = time.time()
            if (
                not force_refresh
                and self._access_token
                and now < self._token_expires_at
            ):
                return self._access_token

            resp = self.session.post(
                f"{DINGTALK_API}/v1.0/oauth2/accessToken",
                json={"appKey": self.app_key, "appSecret": self.app_secret},
                headers={"Content-Type": "application/json"},
                timeout=self.timeout,
            )
            data = self._parse_response(resp, "获取 access_token")
            token = data.get("accessToken")
            if not token:
                raise DingTalkAPIError(
                    "获取 access_token 失败：响应中没有 accessToken",
                    api="get_access_token",
                    status_code=resp.status_code,
                    payload=data,
                )
            expire_in = int(data.get("expireIn") or 7200)
            self._access_token = token
            self._token_expire_in = expire_in
            # 提前 60 秒过期，避免临界点失效
            self._token_expires_at = now + max(expire_in - 60, 30)
            return token

    def _parse_response(self, resp: requests.Response, api: str) -> dict[str, Any]:
        """解析响应并检查 HTTP / 业务错误。"""
        try:
            data: Any = resp.json()
        except ValueError:
            if resp.status_code >= 400:
                raise DingTalkAPIError(
                    f"{api} 失败：HTTP {resp.status_code}，{resp.text[:300]}",
                    api=api,
                    status_code=resp.status_code,
                    payload=resp.text,
                ) from None
            # 极少数 DELETE 接口 200 但无响应体
            return {}

        if resp.status_code >= 400:
            message = (
                data.get("message")
                or data.get("errmsg")
                or data.get("errorMsg")
                or str(data)
            )
            raise DingTalkAPIError(
                f"{api} 失败：HTTP {resp.status_code}，{message}",
                api=api,
                status_code=resp.status_code,
                payload=data,
            )

        if isinstance(data, dict):
            errcode = data.get("errcode")
            if errcode not in (None, 0, "0"):
                raise DingTalkAPIError(
                    f"{api} 失败：errcode={errcode}，errmsg={data.get('errmsg') or data.get('message')}",
                    api=api,
                    status_code=resp.status_code,
                    payload=data,
                )
            if data.get("success") is False:
                message = (
                    data.get("errmsg")
                    or data.get("message")
                    or data.get("errorMsg")
                    or str(data)
                )
                raise DingTalkAPIError(
                    f"{api} 失败：{message}",
                    api=api,
                    status_code=resp.status_code,
                    payload=data,
                )
        return data if isinstance(data, dict) else {"data": data}

    def _request(
        self,
        method: str,
        url: str,
        api: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """发送请求。GET 请求网络失败自动重试 2 次；限流按退避表重试。"""
        network_retries = 2 if method.upper() == "GET" else 0
        network_attempt = 0
        rate_limit_attempt = 0
        while True:
            try:
                resp = self.session.request(
                    method,
                    url,
                    headers=headers,
                    params=params,
                    json=json,
                    data=data,
                    timeout=self.timeout,
                )
                return self._parse_response(resp, api)
            except DingTalkAPIError as exc:
                errcode = (
                    exc.payload.get("errcode")
                    if isinstance(exc.payload, dict)
                    else None
                )
                if (
                    errcode in self.rate_limit_error_codes
                    and rate_limit_attempt < len(self.rate_limit_delays)
                ):
                    delay = self.rate_limit_delays[rate_limit_attempt]
                    rate_limit_attempt += 1
                    logger.warning(
                        "%s 触发钉钉限流（errcode=%s），%.0f 秒后重试（%d/%d）",
                        api,
                        errcode,
                        delay,
                        rate_limit_attempt,
                        len(self.rate_limit_delays),
                    )
                    time.sleep(delay)
                    continue
                raise
            except (requests.ConnectionError, requests.Timeout) as exc:
                if network_attempt >= network_retries:
                    raise DingTalkAPIError(
                        f"{api} 网络异常：{exc}", api=api
                    ) from exc
                network_attempt += 1
                time.sleep(0.5 * network_attempt)

    def _auth_headers(self, content_type: str = "application/json") -> dict[str, str]:
        return {
            "x-acs-dingtalk-access-token": self.get_access_token(),
            "Content-Type": content_type,
        }

    def close(self) -> None:
        try:
            self.session.close()
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------
    # 1. 用户信息
    # ------------------------------------------------------------------
    def get_user(self, user_id: str) -> dict[str, Any]:
        """根据 userid 获取用户详情。"""
        return self._request(
            "POST",
            f"{DINGTALK_OAPI}/topapi/v2/user/get",
            "get_user",
            params={"access_token": self.get_access_token()},
            json={"userid": user_id, "language": "zh_CN"},
        )

    def get_union_id(self, user_id: str) -> str:
        """根据 userid 获取 unionid。"""
        data = self.get_user(user_id)
        try:
            union_id = data["result"]["unionid"]
        except (KeyError, TypeError) as exc:
            raise DingTalkAPIError(
                f"获取 unionid 失败：{data}",
                api="get_union_id",
                payload=data,
            ) from exc
        return union_id

    # ------------------------------------------------------------------
    # 2. 待办任务
    # ------------------------------------------------------------------
    def create_todo(
        self,
        union_id: str,
        *,
        subject: str,
        description: str = "",
        detail_url: str | None = None,
        executor_ids: Iterable[str] | None = None,
        due_time: int | None = None,
    ) -> dict[str, Any]:
        """创建待办任务。"""
        payload: dict[str, Any] = {
            "subject": subject,
            "description": description,
        }
        if detail_url:
            payload["detailUrl"] = {"appUrl": detail_url, "pcUrl": detail_url}
        if executor_ids:
            payload["executorIds"] = list(executor_ids)
        if due_time is not None:
            payload["dueTime"] = due_time
        return self._request(
            "POST",
            f"{DINGTALK_API}/v1.0/todo/users/{union_id}/tasks",
            "create_todo",
            headers=self._auth_headers(),
            json=payload,
        )

    def update_todo_executor_status(
        self,
        union_id: str,
        task_id: str,
        executor_status_list: list[dict[str, Any]],
        *,
        operator_id: str | None = None,
    ) -> dict[str, Any]:
        """更新待办执行者状态（例如标记为已完成）。"""
        params = {"operatorId": operator_id} if operator_id else None
        return self._request(
            "PUT",
            f"{DINGTALK_API}/v1.0/todo/users/{union_id}/tasks/{task_id}/executorStatus",
            "update_todo_executor_status",
            headers=self._auth_headers(),
            params=params,
            json={"executorStatusList": executor_status_list},
        )

    def update_todo(
        self,
        union_id: str,
        task_id: str,
        *,
        subject: str | None = None,
        description: str | None = None,
        done: bool | None = None,
        operator_id: str | None = None,
    ) -> dict[str, Any]:
        """更新待办任务信息。"""
        payload: dict[str, Any] = {}
        if subject is not None:
            payload["subject"] = subject
        if description is not None:
            payload["description"] = description
        if done is not None:
            payload["done"] = done
        if not payload:
            raise ValueError("update_todo 至少需要 subject / description / done 之一")
        params = {"operatorId": operator_id} if operator_id else None
        return self._request(
            "PUT",
            f"{DINGTALK_API}/v1.0/todo/users/{union_id}/tasks/{task_id}",
            "update_todo",
            headers=self._auth_headers(),
            params=params,
            json=payload,
        )

    def delete_todo(
        self,
        union_id: str,
        task_id: str,
        *,
        operator_id: str | None = None,
    ) -> dict[str, Any]:
        """删除待办任务。"""
        params = {"operatorId": operator_id} if operator_id else None
        return self._request(
            "DELETE",
            f"{DINGTALK_API}/v1.0/todo/users/{union_id}/tasks/{task_id}",
            "delete_todo",
            headers=self._auth_headers(),
            params=params,
        )

    # ------------------------------------------------------------------
    # 3. 签到记录（只读）
    # ------------------------------------------------------------------
    def get_checkin_records(
        self,
        *,
        department_id: str = "1",
        start_time: int | None = None,
        end_time: int | None = None,
        offset: int = 0,
        size: int = 100,
        order: str = "asc",
    ) -> dict[str, Any]:
        """获取部门用户签到记录。时间戳单位为毫秒。"""
        now_ms = int(time.time() * 1000)
        if end_time is None:
            end_time = now_ms
        if start_time is None:
            start_time = end_time - 7 * 24 * 3600 * 1000
        params = {
            "access_token": self.get_access_token(),
            "department_id": department_id,
            "start_time": start_time,
            "end_time": end_time,
            "offset": offset,
            "size": size,
            "order": order,
        }
        return self._request(
            "GET",
            f"{DINGTALK_OAPI}/checkin/record",
            "get_checkin_records",
            params=params,
        )

    # ------------------------------------------------------------------
    # 4. 公告
    # ------------------------------------------------------------------
    def create_announcement(
        self,
        *,
        operation_userid: str,
        title: str,
        content: str,
        userid_list: Iterable[str] | None = None,
        deptid_list: Iterable[int] | None = None,
    ) -> dict[str, Any]:
        """创建公告。"""
        create_request: dict[str, Any] = {
            "operation_userid": operation_userid,
            "title": title,
            "content": content,
            "blackboard_receiver": {
                "userid_list": list(userid_list or []),
                "deptid_list": list(deptid_list or []),
            },
        }
        return self._request(
            "POST",
            f"{DINGTALK_OAPI}/topapi/blackboard/create",
            "create_announcement",
            params={"access_token": self.get_access_token()},
            headers={"Content-Type": "application/json"},
            json={"create_request": create_request},
        )

    def list_announcement_ids(
        self,
        *,
        operation_userid: str,
        page: int = 1,
        page_size: int = 10,
        start_time: str | None = None,
        end_time: str | None = None,
        category_id: str | None = None,
    ) -> dict[str, Any]:
        """获取公告 ID 列表。start_time/end_time 格式：YYYY-MM-DD HH:MM:SS。"""
        query_request: dict[str, Any] = {
            "operation_userid": operation_userid,
            "page_size": page_size,
            "page": page,
        }
        if start_time:
            query_request["start_time"] = start_time
        if end_time:
            query_request["end_time"] = end_time
        if category_id:
            query_request["category_id"] = category_id
        return self._request(
            "POST",
            f"{DINGTALK_OAPI}/topapi/blackboard/listids",
            "list_announcement_ids",
            params={"access_token": self.get_access_token()},
            headers={"Content-Type": "application/json"},
            json={"query_request": query_request},
        )

    def get_announcement_detail(
        self,
        blackboard_id: str,
        *,
        operation_user_id: str | None = None,
    ) -> dict[str, Any]:
        """获取公告详情。"""
        params: dict[str, Any] = {"blackboardId": blackboard_id}
        if operation_user_id:
            params["operationUserId"] = operation_user_id
        return self._request(
            "GET",
            f"{DINGTALK_API}/v1.0/blackboard/get_blackboard",
            "get_announcement_detail",
            headers={"x-acs-dingtalk-access-token": self.get_access_token()},
            params=params,
        )

    def update_announcement(
        self,
        *,
        operation_userid: str,
        blackboard_id: str,
        title: str,
        content: str,
        author: str | None = None,
        ding: bool = False,
        notify: bool = False,
        category_id: str | None = None,
        coverpic_mediaid: str | None = None,
    ) -> dict[str, Any]:
        """更新公告。"""
        update_request: dict[str, Any] = {
            "operation_userid": operation_userid,
            "blackboard_id": blackboard_id,
            "title": title,
            "content": content,
            "ding": ding,
            "notify": notify,
        }
        if author is not None:
            update_request["author"] = author
        if category_id:
            update_request["category_id"] = category_id
        if coverpic_mediaid:
            update_request["coverpic_mediaid"] = coverpic_mediaid
        return self._request(
            "POST",
            f"{DINGTALK_OAPI}/topapi/blackboard/update",
            "update_announcement",
            params={"access_token": self.get_access_token()},
            headers={"Content-Type": "application/json"},
            json={"update_request": update_request},
        )

    def delete_announcement(
        self,
        *,
        operation_userid: str,
        blackboard_id: str,
    ) -> dict[str, Any]:
        """删除公告。"""
        return self._request(
            "POST",
            f"{DINGTALK_OAPI}/topapi/blackboard/delete",
            "delete_announcement",
            params={"access_token": self.get_access_token()},
            headers={"Content-Type": "application/json"},
            json={
                "operation_userid": operation_userid,
                "blackboard_id": blackboard_id,
            },
        )


# ----------------------------------------------------------------------
# 自检
# ----------------------------------------------------------------------
def _find_announcement(
    client: DingTalkClient,
    operation_userid: str,
    title: str,
    *,
    attempts: int = 6,
    delay: float = 1.0,
) -> str:
    """创建接口不返回公告 ID，通过列表 + 标题匹配找到刚创建的公告。"""
    for attempt in range(attempts):
        data = client.list_announcement_ids(
            operation_userid=operation_userid, page=1, page_size=20
        )
        ids = data.get("result") or []
        if isinstance(ids, dict):
            ids = ids.get("result") or ids.get("list") or []
        for blackboard_id in ids:
            detail = client.get_announcement_detail(
                str(blackboard_id), operation_user_id=operation_userid
            )
            if detail.get("title") == title:
                return str(blackboard_id)
        if attempt < attempts - 1:
            time.sleep(delay)
    raise DingTalkAPIError(
        f"创建公告后未在列表中找到标题为 {title!r} 的公告",
        api="find_announcement",
    )


def run_self_check(
    client: DingTalkClient,
    *,
    userid: str,
    department_id: str = "1",
    days: int = 7,
    skip_writes: bool = False,
    keep: bool = False,
) -> int:
    """执行完整自检，返回失败数量。"""
    failures: list[str] = []
    todo_to_cleanup: tuple[str, str] | None = None
    announcement_to_cleanup: str | None = None
    run_mark = datetime.now().strftime("%Y%m%d-%H%M%S")

    def step(name: str, func):
        try:
            result = func()
            print(f"[PASS] {name}")
            return result
        except Exception as exc:  # noqa: BLE001 - 自检需要收集全部失败
            failures.append(f"{name}: {exc}")
            print(f"[FAIL] {name}: {exc}")
            return None

    print("=" * 70)
    print("钉钉接口自检")
    print(f"userid={userid}  department_id={department_id}  skip_writes={skip_writes}")
    print("=" * 70)

    def token_step():
        token = client.get_access_token()
        print(f"  access_token 已获取（长度 {len(token)}），前 6 位：{token[:6]}...")
        return token

    step("1. 获取 access_token", token_step)

    user_data = step("2. 获取用户信息", lambda: client.get_user(userid))
    union_id = None
    if user_data:
        union_id = (user_data.get("result") or {}).get("unionid")
        if union_id:
            print(f"  unionid={union_id}")
        else:
            failures.append("2. 获取用户信息: 响应中缺少 result.unionid")
            print("  [FAIL] 响应中缺少 result.unionid")

    if not union_id:
        print("\n没有 unionid，跳过待办相关接口。")
    elif skip_writes:
        print("\n[SKIP] 待办写接口（--skip-writes）")
    else:
        def create_todo_step():
            data = client.create_todo(
                union_id,
                subject=f"接口自检待办 {run_mark}",
                description="acctoken.py 自动创建，自检结束后会删除。",
                detail_url="https://www.dingtalk.com",
                executor_ids=[union_id],
            )
            task_id = data.get("id")
            if not task_id:
                raise DingTalkAPIError("创建待办成功但响应缺少 id", payload=data)
            print(f"  taskId={task_id}")
            nonlocal todo_to_cleanup
            todo_to_cleanup = (union_id, task_id)
            return data

        todo_data = step("3. 创建待办", create_todo_step)
        task_id = (todo_data or {}).get("id")
        if task_id:
            step(
                "4. 更新待办执行者状态",
                lambda: client.update_todo_executor_status(
                    union_id,
                    task_id,
                    [{"id": union_id, "isDone": True}],
                    operator_id=union_id,
                ),
            )
            step(
                "5. 更新待办内容",
                lambda: client.update_todo(
                    union_id,
                    task_id,
                    subject=f"接口自检待办（已更新） {run_mark}",
                    description="更新接口自检",
                    done=True,
                    operator_id=union_id,
                ),
            )
            if not keep:
                cleanup = step(
                    "6. 删除待办",
                    lambda: client.delete_todo(union_id, task_id, operator_id=union_id),
                )
                if cleanup is not None:
                    todo_to_cleanup = None
            else:
                print("[KEEP] 保留待办，taskId=%s" % task_id)
        else:
            print("[SKIP] 待办创建失败，跳过更新/删除")

    def checkin_step():
        end_ms = int(time.time() * 1000)
        start_ms = end_ms - days * 24 * 3600 * 1000
        data = client.get_checkin_records(
            department_id=department_id,
            start_time=start_ms,
            end_time=end_ms,
            offset=0,
            size=100,
        )
        records = data.get("data") or []
        print(f"  errcode={data.get('errcode')}，近 {days} 天记录 {len(records)} 条")
        for item in records[:5]:
            print(
                f"  - userId={item.get('userId')} name={item.get('name')} "
                f"time={item.get('timestamp')} place={item.get('place')}"
            )
        return data

    step("7. 获取签到记录", checkin_step)

    if skip_writes:
        print("\n[SKIP] 公告写接口（--skip-writes）")
    else:
        announcement_title = f"接口自检公告 {run_mark}"
        created = step(
            "8. 创建公告",
            lambda: client.create_announcement(
                operation_userid=userid,
                title=announcement_title,
                content="这是一条接口自检公告，自检结束后会被删除。",
                userid_list=[userid],
                deptid_list=[],
            ),
        )

        # 即使创建调用报错，也尝试找回可能已经落库的公告，避免遗留测试数据。
        blackboard_id = step(
            "9. 获取公告 ID 列表并定位新公告",
            lambda: _find_announcement(client, userid, announcement_title),
        )
        if blackboard_id:
            announcement_to_cleanup = blackboard_id
            step(
                "10. 获取公告详情",
                lambda: client.get_announcement_detail(
                    blackboard_id, operation_user_id=userid
                ),
            )
            step(
                "11. 更新公告",
                lambda: client.update_announcement(
                    operation_userid=userid,
                    blackboard_id=blackboard_id,
                    title=announcement_title + "（已更新）",
                    content="公告内容已通过 update_announcement 更新。",
                    author="acctoken自检",
                    ding=False,
                    notify=False,
                ),
            )
            if not keep:
                cleanup = step(
                    "12. 删除公告",
                    lambda: client.delete_announcement(
                        operation_userid=userid, blackboard_id=blackboard_id
                    ),
                )
                if cleanup is not None:
                    announcement_to_cleanup = None
            else:
                print("[KEEP] 保留公告，blackboardId=%s" % blackboard_id)
        else:
            print("[SKIP] 未找到新公告，跳过详情/更新/删除")
            if created is not None:
                # 创建成功但没找到，记录失败
                if not any(f.startswith("9.") for f in failures):
                    failures.append("9. 未能在公告列表中定位新创建的公告")

    print("-" * 70)
    if failures:
        print(f"自检结束：{len(failures)} 个失败")
        for item in failures:
            print(f"  - {item}")
        if todo_to_cleanup:
            print(
                f"  [提示] 待办未清理：unionid={todo_to_cleanup[0]}, taskId={todo_to_cleanup[1]}"
            )
        if announcement_to_cleanup:
            print(f"  [提示] 公告未清理：blackboardId={announcement_to_cleanup}")
        return len(failures)

    print("自检结束：全部通过")
    if todo_to_cleanup or announcement_to_cleanup:
        print("警告：仍有测试数据保留（--keep 或清理失败），见上方提示。")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="钉钉开放平台接口自检")
    parser.add_argument(
        "--userid",
        default=get_settings().ding_test_userid,
        help="用于自检的钉钉 userid（默认读取 .env 的 DING_TEST_USERID）",
    )
    parser.add_argument("--department-id", default="1", help="签到查询部门 ID")
    parser.add_argument("--days", type=int, default=7, help="签到查询最近天数")
    parser.add_argument(
        "--skip-writes",
        action="store_true",
        help="只调用只读接口，不创建/更新/删除待办和公告",
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        help="保留创建的待办和公告（默认结束后删除）",
    )
    parser.add_argument("--verbose", action="store_true", help="输出调试日志")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    client = DingTalkClient()
    return run_self_check(
        client,
        userid=args.userid,
        department_id=args.department_id,
        days=args.days,
        skip_writes=args.skip_writes,
        keep=args.keep,
    )


if __name__ == "__main__":
    sys.exit(main())
