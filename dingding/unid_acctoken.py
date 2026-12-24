import os
import time
import requests
from dotenv import load_dotenv

load_dotenv()

UNID_APP_ID = os.getenv("DINGDING_ID")
UNID_APP_SECRET = os.getenv("DINGDING_SECRET")


def get_acctoken():
    url = "https://api.dingtalk.com/v1.0/oauth2/accessToken"

    header = {
        "Content-Type": "application/json"
    }

    json_data = {
        "appKey": UNID_APP_ID,
        "appSecret": UNID_APP_SECRET
    }

    return requests.post(url=url, json=json_data, headers=header).json()


def get_unid(userid, accessToken):
    url = "https://oapi.dingtalk.com/topapi/v2/user/get"

    header = {
        "Content-Type": "application/x-www-form-urlencoded;charset=utf-8"
    }

    data = {
        "userid": userid,
        "access_token": accessToken
    }

    return requests.post(url=url, data=data, headers=header).json()


def creat_task(unionId, accessToken):
    url = f"https://api.dingtalk.com/v1.0/todo/users/{unionId}/tasks"

    header = {
        "x-acs-dingtalk-access-token": accessToken,
        "Content-Type": "application/json"
    }

    data = {
        "subject": "创建钉钉待办任务",
        "description": "应用可以调用该接口发起一个钉钉待办任务",
        "detailUrl": {
            "appUrl": "https://www.dingtalk.com",
            "pcUrl": "https://www.dingtalk.com"
        }
    }

    res = requests.post(url=url, headers=header, json=data)
    return res


def update_user_task(unionId, taskId, accessToken, operatorId=None, executorStatusList=None):   # 更新待办执行者状态
    url = f"https://api.dingtalk.com/v1.0/todo/users/{unionId}/tasks/{taskId}/executorStatus"

    header = {
        "x-acs-dingtalk-access-token": accessToken,
        "Content-Type": "application/json"
    }

    params = {}
    if operatorId:
        params["operatorId"] = operatorId

    data = {
        "executorStatusList": executorStatusList or [
            {"id": unionId, "isDone": True}
        ]
    }

    res2 = requests.put(url=url, headers=header, params=params, json=data)
    return res2


def update_task(unionId, taskId, accessToken, operatorId=None):   # 更新待办任务信息
    url = f"https://api.dingtalk.com/v1.0/todo/users/{unionId}/tasks/{taskId}"

    header = {
        "x-acs-dingtalk-access-token": accessToken,
        "Content-Type": "application/json"
    }

    params = {}
    if operatorId:
        params["operatorId"] = operatorId

    data = {
        "subject": "更新钉钉待办任务",
        "description": "应用可以调用该接口更新待办任务信息及状态",
        "done": True
    }

    res3 = requests.put(url=url, headers=header, params=params, json=data)
    return res3


def delete_task(unionId, taskId, accessToken, operatorId=None):   # 删除待办
    url = f"https://api.dingtalk.com/v1.0/todo/users/{unionId}/tasks/{taskId}"

    header = {
        "x-acs-dingtalk-access-token": accessToken,
        "Content-Type": "application/json"
    }

    params = {}
    if operatorId:
        params["operatorId"] = operatorId

    res4 = requests.delete(url=url, headers=header, params=params)
    return res4

def get_checkin_record(accessToken, department_id="1", start_time=0, end_time=0,
                       offset=0, size=100, order="asc"):   # 获取部门用户签到记录
    url = "https://oapi.dingtalk.com/checkin/record"
    header = {
        "Content-Type": "application/x-www-form-urlencoded;charset=utf-8"
    }
    params = {
        "access_token": accessToken,
        "department_id": department_id,
        "start_time": start_time,
        "end_time": end_time,
        "offset": offset,
        "size": size,
        "order": order
    }
    res5 = requests.get(url=url, params=params, headers=header)
    return res5

# 创建公告
def create_announcement(accessToken, create_request):
    url = f'https://oapi.dingtalk.com/topapi/blackboard/create?access_token={accessToken}'

    header = {
        "Content-Type": "application/json"
    }
    data = {
        "create_request": create_request
    }
    res6 = requests.post(url=url, headers=header, json=data, timeout=10)
    res6.raise_for_status()
    request_id = res6.json().get("request_id")
    return res6

def get_announcement_id(accessToken, operation_userid, page=1, page_size=10,start_time=None, end_time=None, category_id=None):   # 获取公告ID列表
    url = "https://oapi.dingtalk.com/topapi/blackboard/listids"
    header = {
        "Content-Type": "application/json"
    }
    params = {
        "access_token": accessToken
    }
    query_request = {
        "operation_userid": operation_userid,
        "page_size": page_size,
        "page": page
    }
    if start_time:
        query_request["start_time"] = start_time      # "2019-10-07 10:10:10"
    if end_time:
        query_request["end_time"] = end_time
    if category_id:
        query_request["category_id"] = category_id
    data = {
        "query_request": query_request
    }
    res7 = requests.post(url=url, params=params, headers=header, json=data)
    return res7

def get_announcement_details(accessToken, operationUserId=None, blackboardId=None):   # 获取公告详情
    url = "https://api.dingtalk.com/v1.0/blackboard/get_blackboard"
    header = {
        "x-acs-dingtalk-access-token": accessToken,
        "Content-Type": "application/json"
    }
    params = {}
    if operationUserId:
        params["operationUserId"] = operationUserId
    if blackboardId:
        params["blackboardId"] = blackboardId
    res8 = requests.get(url=url, params=params, headers=header)
    return res8

def update_announcement(accessToken, operation_userid, blackboard_id, title, content,author=None, ding=False, notify=False,category_id=None, coverpic_mediaid=None):   # 更新公告
    url = "https://oapi.dingtalk.com/topapi/blackboard/update"
    header = {
        "Content-Type": "application/json"
    }
    params = {
        "access_token": accessToken
    }
    update_request = {
        "operation_userid": operation_userid,
        "blackboard_id": blackboard_id,
        "title": title,
        "content": content
    }
    if author is not None:
        update_request["author"] = author
    if ding is not None:
        update_request["ding"] = ding
    if notify is not None:
        update_request["notify"] = notify
    if category_id:
        update_request["category_id"] = category_id
    if coverpic_mediaid:
        update_request["coverpic_mediaid"] = coverpic_mediaid
    data = {
        "update_request": update_request
    }
    res9 = requests.post(url=url, params=params, headers=header, json=data)
    return res9

def delete_announcement(accessToken, operation_userid, blackboard_id):   # 删除公告
    url = "https://oapi.dingtalk.com/topapi/blackboard/delete"
    header = {
        "Content-Type": "application/json"
    }
    params = {
        "access_token": accessToken
    }

    data = {
        "operation_userid": operation_userid,
        "blackboard_id": blackboard_id
    }

    res10 = requests.post(url=url, params=params, headers=header, json=data)
    return res10





if __name__ == "__main__":
    accessToken = get_acctoken().get("accessToken")

    unid = get_unid("042067163052894912",accessToken).get("result").get("unionid")
    print(unid)

    res = creat_task(unid,accessToken)
    print(res.status_code)
    print(res.json())

    if res.status_code == 200:
        taskId = res.json().get("id")
        res2 = update_user_task(unionId=unid,taskId=taskId,accessToken=accessToken,operatorId=unid,
            executorStatusList=[{"id": unid, "isDone": True}])
        print(res2.status_code)
        print(res2.json())

    res3 = update_task(unid, taskId, accessToken, operatorId=unid)
    print(res3.status_code)
    print(res.json())

    res4 = delete_task(unid, taskId, accessToken, operatorId=unid)
    print(res4.status_code)
    print(res4.json())

    now = int(time.time() * 1000)
    start = now - 7 * 24 * 3600 * 1000
    res5 = get_checkin_record(accessToken, department_id="1",start_time=start, end_time=now, offset=0, size=100)
    body5 = res5.json()
    print("errcode:", body5.get("errcode"), "errmsg:", body5.get("errmsg"))
    print("记录条数:", len(body5.get("data", [])))
    for item in body5.get("data", [])[:5]:
        print(item.get("userId"), item.get("name"), item.get("timestamp"),
              item.get("place"), item.get("remark"))


    create_request = {
        "operation_userid": "042067163052894912",
        "title": "公告",
        "content": "这是一条公告",
        "blackboard_receiver": {
            "userid_list": ["接收人userId"],
            "deptid_list": [1]  # -1 代表全员
        }
    }
    res6= create_announcement(accessToken, create_request)
    print(res6.status_code)
    print(res6.json())

    res7 = get_announcement_id(accessToken, operation_userid="042067163052894912",page=1, page_size=10)
    body7 = res7.json()
    print("errcode:", body7.get("errcode"),
          "success:", body7.get("success"),
          "requestId:", body7.get("request_id"))
    ids = body7.get("result") or []
    print("公告条数:", len(ids))
    for i in ids:
        print("公告ID:", i)


    if ids:
        res8 = get_announcement_details(accessToken,
                                       operationUserId="042067163052894912",
                                       blackboardId=ids[0])
        print("详情状态码:", res8.status_code)
        if res8.status_code == 200:
            b8 = res8.json()
            print("标题:", b8.get("title"))
            print("内容:", b8.get("content"))
            print("发布人:", b8.get("senderStaffId"))
            print("保密等级:", b8.get("privateLevel"), "置顶:", b8.get("isPushTop"))
            print("已读/未读:", b8.get("readCount"), "/", b8.get("unReadCount"))
            print("接收部门:", b8.get("depNameList"))
            print("附件:", b8.get("attachments"))
        else:
            print("详情失败:", res8.text)


    if ids:
            res9 = update_announcement(
                accessToken,
                operation_userid="042067163052894912",
                blackboard_id="6c273c5476c3788e776051d15d2e1f7e",
                title="公告（已更新）",
                content="公告内容已通过接口更新。",
                author="小包",
                ding=False,
                notify=False
            )
            body9 = res9.json()
            print("errcode:", body9.get("errcode"),
                "result:", body9.get("result"),
                "success:", body9.get("success"),
                "requestId:", body9.get("request_id"))
            print("完整返回:", res9.text)
            print("errmsg:", body9.get("errmsg"))

    # 删除公告
    if ids:
        res10 = delete_announcement(accessToken,
                                    operation_userid="042067163052894912",
                                    blackboard_id=ids[0])
        body10 = res10.json()
        print("errcode:", body10.get("errcode"), "errmsg:", body10.get("errmsg"),
              "result:", body10.get("result"), "success:", body10.get("success"))



