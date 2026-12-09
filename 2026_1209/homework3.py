from dataclasses import replace
from typing import Annotated, Literal, Any
from typing_extensions import TypedDict, NotRequired

from langchain.agents import create_agent, AgentState
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    dynamic_prompt,
    wrap_tool_call,
)
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, AIMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from langgraph.types import Command

import os
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("API_KEY")

ds_model = ChatOpenAI(
    model="deepseek-flash",
    api_key=api_key,
    base_url="https://api.deepseek.com",
)


PENDING = "pending"
RUNNING = "in_progress"
DONE = "completed"
STATUS_ALIAS = {
    "pending": PENDING,
    "in_progress": RUNNING,
    "completed": DONE,
    "未进行": PENDING,
    "正在进行": RUNNING,
    "完成": DONE,
}



@tool
def get_weather(city: str) -> str:
    """查询指定城市的当前天气。"""
    data = {
        "北京": "晴，18°C，北风 2 级",
        "上海": "多云，22°C，东风 3 级",
        "广州": "小雨，26°C，南风 2 级",
    }
    return data.get(city, f"{city}：晴，20°C")


@tool
def calculate(expression: str) -> str:
    """计算只含数字和 + - * / 括号的算术表达式。"""
    allowed = set("0123456789+-*/(). ")
    if not expression or any(ch not in allowed for ch in expression):
        return "无法计算：表达式只允许数字和 + - * / 括号"
    return str(eval(expression, {"__builtins__": {}}, {}))



SUB_SYSTEM = "你是从智能体。完成交给你的这一项任务，然后用简短中文给出最终答案。你不能再派发任务。"

worker_agent = create_agent(
    model=ds_model,
    tools=[get_weather, calculate],
    system_prompt=SUB_SYSTEM,
)



class Todo(BaseModel):
    content: str = Field(description="任务内容")
    status: Literal[
        "pending", "in_progress", "completed", "未进行", "正在进行", "完成"
    ] = Field(description="pending 未进行，in_progress 正在进行，completed 完成")


def validate_todos(todos: list) -> list[dict]:
    if not isinstance(todos, list):
        raise ValueError("todos must be a list")
    if len(todos) > 20:
        raise ValueError("Max 20 todos allowed")

    validated = []
    in_progress_count = 0
    for index, todo in enumerate(todos):
        if isinstance(todo, Todo):
            todo = todo.model_dump()
        if not isinstance(todo, dict):
            raise ValueError(f"todos[{index}] must be an object")
        content = str(todo.get("content", "")).strip()
        status = STATUS_ALIAS.get(str(todo.get("status", PENDING)).strip(), "")
        if not content:
            raise ValueError(f"todos[{index}] requires content")
        if not status:
            raise ValueError(f"todos[{index}] has invalid status '{todo.get('status')}'")
        if status == RUNNING:
            in_progress_count += 1
        validated.append({"content": content, "status": status})

    if in_progress_count > 1:
        raise ValueError("Only one todo can be in_progress at a time")
    return validated


def render_todos(todos: list[dict]) -> str:
    if not todos:
        return "No todos."
    lines = []
    for todo in todos:
        marker = {PENDING: "[ ]", RUNNING: "[>]", DONE: "[x]"}[todo["status"]]
        lines.append(f"{marker} {todo['content']}")
    done = sum(todo["status"] == DONE for todo in todos)
    lines.append(f"\n({done}/{len(todos)} completed)")
    return "\n".join(lines)


def _reply(text: str, tool_call_id: str, **state_update) -> Command:
    update = {
        "messages": [ToolMessage(content=text, tool_call_id=tool_call_id)],
        **state_update,
    }
    return Command(update=update)


@tool
def todo_write(todos: list[Todo], runtime) -> Command:
    """提交完整任务列表并更新每项状态。根据最新执行结果改写整表，不要只改一条。"""
    tool_call_id = runtime.tool_call_id or ""
    try:
        validated = validate_todos(todos)
    except ValueError as exc:
        return _reply(f"Error: {exc}", tool_call_id)
    board = render_todos(validated)
    return _reply(board, tool_call_id, todos=validated, rounds_since_todo=0)


def _final_text(messages: list) -> str:
    for message in reversed(messages):
        if getattr(message, "tool_calls", None):
            continue
        if getattr(message, "type", "") == "ai":
            content = message.content
            return content if isinstance(content, str) else str(content)
    return "(no summary)"


@tool
def task(prompt: str, runtime) -> Command:
    """用全新对话启动从智能体，只把最终文字交回主对话。从智能体不能再调用 task。"""
    tool_call_id = runtime.tool_call_id or ""
    if not prompt.strip():
        return _reply("Error: prompt is required", tool_call_id)

    todos = list(runtime.state.get("todos") or [])
    running = [item for item in todos if item["status"] == RUNNING]
    if len(running) != 1:
        if not running:
            return _reply(
                "没有 in_progress 的任务。请先用 todo_write 把一项标为 in_progress。",
                tool_call_id,
            )
        return _reply("in_progress 的任务超过一个，无法执行。", tool_call_id)

    print("\n[Subagent started]")
    result = worker_agent.invoke(
        {"messages": [HumanMessage(content=prompt)]},
        config={"recursion_limit": 60},
    )
    for message in result["messages"]:
        for call in getattr(message, "tool_calls", None) or []:
            print(f"  [sub] {call['name']}: {call['args']}")
    print("[Subagent done]")
    return _reply(_final_text(result["messages"]), tool_call_id)


class DuoState(AgentState):
    """继承 AgentState（TypedDict），扩展 todos 和轮次计数。"""
    todos: NotRequired[list[dict]]
    rounds_since_todo: NotRequired[int]



class TodoReminderMiddleware(AgentMiddleware):
    """
    在原代码的 tools 节点中，手动检测“连续 3 轮没有 todo_write 就提醒”。
    这里用 after_model 钩子复现：模型返回后检查是否有 todo_write 调用，
    没有则递增计数，达到 3 时注入 HumanMessage 提醒并重置计数。
    """
    state_schema = DuoState

    def after_model(self, state: DuoState, runtime) -> dict[str, Any] | None:
        last = state["messages"][-1]
        used_todo = any(
            getattr(tc, "name", "") == "todo_write"
            for tc in getattr(last, "tool_calls", [])
        )

        rounds = state.get("rounds_since_todo", 0)

        if used_todo:
            return {"rounds_since_todo": 0}

        rounds += 1
        if rounds >= 3:
            return {
                "messages": [HumanMessage(content="<reminder>Update your todos.</reminder>")],
                "rounds_since_todo": 0,
            }
        return {"rounds_since_todo": rounds}

# 工具真正执行前拦截，条件不满足直接返回
@wrap_tool_call
def validate_task_call(request, handler):

    if request.tool_call["name"] == "task":
        todos = request.state.get("todos") or []
        running = [t for t in todos if t.get("status") == RUNNING]
        if len(running) != 1:
            if not running:
                msg = "没有 in_progress 的任务。请先用 todo_write 把一项标为 in_progress。"
            else:
                msg = "in_progress 的任务超过一个，无法执行。"
            return ToolMessage(
                content=msg,
                tool_call_id=request.tool_call["id"],
            )
    return handler(request)


@dynamic_prompt
def inject_todo_board(request: ModelRequest) -> str:
    """
    原 master 节点每次把 render_todos 拼进 SystemMessage。
    这里用 dynamic_prompt 在每次模型调用前根据 state 注入当前任务列表。
    """
    base = """你是主智能体，自己不查天气、不算数。
用 todo_write 维护任务列表。每次调用都提交完整列表，每一项包含 content 和 status。
status 只能是 pending（未进行）、in_progress（正在进行）、completed（完成）。
同时只能有一个 in_progress。列表最多 20 项。
用 task 把当前 in_progress 的任务派给从智能体。从智能体有一份全新对话，只能查天气和做算术，不能再调用 task，也不能改任务列表。你只能看到它的最终文字，看不到它的工具过程。

规则：
- 多步任务开始前，先 todo_write。一项设为 in_progress，其余设为 pending。
- 然后调用 task。prompt 必须自包含：从智能体看不到主对话，前面已经得到的数字要写进 prompt。
- 看到最终文字后，再 todo_write 提交整表。结果足够就改为 completed，并把下一项改为 in_progress；结果不够就改回 pending。
- 一次回复里只调用一个工具。
- 如果收到 <reminder>Update your todos.</reminder>，下一动作必须是 todo_write。
- 全部 completed 后，用中文汇总最终答案，不要再调用工具。
"""
    todos = request.state.get("todos") or []
    board = render_todos(todos)
    return f"{base}\n\n当前任务列表：\n{board}"


master_agent = create_agent(
    model=ds_model,
    tools=[todo_write, task],
    middleware=[
        TodoReminderMiddleware(),
        validate_task_call,
        inject_todo_board,
    ],
    state_schema=DuoState,
)


def _show(message) -> None:
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        for call in tool_calls:
            print(f"  -> {call['name']}({call['args']})")
        return
    if getattr(message, "type", "") == "tool":
        print(f"  <- {message.name}: {message.content}")
        return
    print(f"  {message.content}")


if __name__ == "__main__":
    question = "北京今天天气怎么样？如果气温是数字，再帮我算气温乘以 2 是多少。"
    result = master_agent.invoke(
        {
            "messages": [HumanMessage(content=question)],
            "todos": [],
            "rounds_since_todo": 0,
        }
    )
    print("\n[Final result]")
    for msg in result["messages"]:
        _show(msg)