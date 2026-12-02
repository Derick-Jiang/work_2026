import os
import sys
from typing import Annotated, TypedDict

from langchain.messages import (
    AnyMessage,   
    HumanMessage,    
    SystemMessage,  
    ToolMessage,    
)
from langchain.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages   
from pydantic import BaseModel, Field
from bash_tool import (
    evaluate_from_args,
    execute_from_args,
    run_bash_command,
    set_allowed_root,
)

model = ChatOllama(model="qwen3.5:4b", base_url="http://127.0.0.1:11434")

set_allowed_root(os.getcwd())

class GetWeatherInput(BaseModel):
    city: str = Field(description="城市名称")


class AddInput(BaseModel):
    a: int = Field(description="第一个数")
    b: int = Field(description="第二个数")


@tool(args_schema=GetWeatherInput)
def get_weather(city) -> str:
    """获取城市天气"""
    return f"The weather in {city} is sunny."


@tool(args_schema=AddInput)
def add(a, b) -> int:
    """相加"""
    return a + b

def run_tool(tool_name: str, parameters: dict) -> str:
    """按工具名分发。test3 在 while 循环里直接调它，这里搬到 tools 节点里调。"""
    if tool_name == "get_weather":
        result = get_weather.invoke(parameters)
        return str(result)
    if tool_name == "add":
        result = add.invoke(parameters)
        return f"The result of adding {parameters['a']} and {parameters['b']} is {result}"
    if tool_name == "run_bash_command":
        evaluation = evaluate_from_args(parameters)  
        if evaluation.action == "ask":              
            print("需要确认后才会执行")
            print(f"命令: {evaluation.command}")
            print(f"原因: {evaluation.reason}")
            answer = input("允许执行? [y/N] ").strip().lower()
            if answer == "y":
                result = execute_from_args(parameters, user_approved=True)
            else:
                result = "Error: 用户拒绝执行该命令。"
        else:                                         # allow 直接跑；deny/error 由 execute 自己返回原因
            result = execute_from_args(parameters, user_approved=False)
        return f"The result of running the command {parameters.get('command', '')} is {result}"
    return "工具不存在"


# 把三个工具交给模型，模型产出 tool_calls；run_bash_command 是 bash_tool.py 里的 @tool
model_with_tools = model.bind_tools([get_weather, add, run_bash_command])

SYSTEM_PROMPT = (
    f"你是一个 coding agent，当前工作目录是 {os.getcwd()}。"
    "需要查看或修改文件时，调用 run_bash_command。"
    "只读命令会直接执行。写入、删除和网络命令必须等用户确认后才会执行。"
    "sudo、shutdown、reboot、删除根目录、命令替换，以及写入 /dev、/proc、/sys 会被直接拒绝。"
    "你可以看到之前所有轮次的对话，回答时可以直接引用它们。"
)


class AgentState(TypedDict):
    # 原 test5 的 State 是 foo / a / b 这种业务字段；
    # 现在改成只存 messages，用 add_messages 做“累加”：
    #   节点里 return {"messages": [新消息]}，框架会 append 而不是覆盖。
    # 注意：add_messages 只在“一次 invoke 之内”累加，跨轮记忆不靠它，靠外层手写的 history。
    messages: Annotated[list[AnyMessage], add_messages]


def agent_node(state: AgentState) -> dict:
    """原 node1 的位置换成“问模型”。有 tool_calls 就交给条件边去走 tools。"""

    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    res = model_with_tools.invoke(messages)
    return {"messages": [res]}   # add_messages 自动 append


def tools_node(state: AgentState) -> dict:
    """test3 while 循环里那段 `for tools in res.tool_calls` 搬到这里。"""
    last = state["messages"][-1]
    outputs: list[ToolMessage] = []
    for call in last.tool_calls:
        print(f"[工具调用] {call['name']}({call['args']})")
        result = run_tool(call["name"], call["args"])
        outputs.append(
            ToolMessage(content=str(result), tool_call_id=call["id"], name=call["name"])
        )
    return {"messages": outputs}

def route(state: AgentState) -> str:
    """原 cond_edge 是判断 foo[-1] > 10；这里判断“最后一条 AI 消息有没有要求调工具”。"""
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"    # 有工具要调 -> 去 tools 节点
    return END           # 没有 -> 模型已经给出最终回答，结束


builder = StateGraph(AgentState)

builder.add_node("agent", agent_node)
builder.add_node("tools", tools_node)

builder.add_edge(START, "agent")                                   # 入口固定进 agent
builder.add_conditional_edges(                                     # agent 之后分两路
    "agent",
    route,
    {"tools": "tools", END: END},
)
builder.add_edge("tools", "agent")                             


compiled_graph = builder.compile()

# 手写的记忆就是这一个 list，和 test3 的 history 完全同一个东西
history: list[AnyMessage] = []


def chat() -> None:
    global history                      # 下面要给 history 整体重新赋值，所以得声明 global
    history = []                        # 手写记忆：只在内存里，程序退出即丢
    config = {"recursion_limit": 25}    # 防止模型无限自问自答（每次经过节点算一步）

    print("输入 exit 退出；清空历史输入 /new")
    while True:
        user_input = input("有什么问题: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            break
        if user_input == "/new":
            history = []                # 手写记忆的好处：想清就清，一行搞定
            print("[记忆] 历史已清空")
            continue

        # 1. 这一轮的用户消息先 append 进 history（等价 test3 的 history.append({"role": "user", ...})）
        history.append(HumanMessage(content=user_input))

        # 2. 整段 history 塞进 State 交给图；图内部的 add_messages 会在后面接着追加
        #    AI(tool_calls) -> ToolMessage -> AI，这一段的循环由图自己跑完
        result = compiled_graph.invoke({"messages": history}, config=config)

        # 3. 图跑完后把整段消息写回 history
        #    （等价 test3 里逐条 history.append(ToolMessage(...)) / history.append({"role": "assistant", ...})）
        history = result["messages"]

        answer = result["messages"][-1].content
        print(f"{answer}")
        print(f"[记忆] 当前 history 累计 {len(history)} 条消息\n")


def demo_graph() -> None:
    """原 test5：单节点自循环 + 条件边，用来验证“成环和退出条件”是否正常。"""

    class State(TypedDict):
        foo: list[int]
        a: int
        b: int

    def node1(state: State) -> State:
        foo_int = state["a"] + state["b"]
        return {"foo": state["foo"] + [foo_int], "a": state["a"] + 1, "b": state["b"] + 1}

    # 条件边函数
    def cond_edge(state: State) -> str:
        if state["foo"][-1] > 10:
            return END
        return "node1"

    graph = StateGraph(State)
    graph.add_node("node1", node1)
    graph.add_edge(START, "node1")
    graph.add_conditional_edges("node1", cond_edge, ["node1", END])

    checkpoint = InMemorySaver()
    compiled = graph.compile(checkpointer=checkpoint)

    res = compiled.invoke({"a": 1, "b": 2, "foo": []}, {"configurable": {"thread_id": "demo-1"}})
    print(res)

    res2 = compiled.invoke({"a": 10, "b": 10, "foo": []}, {"configurable": {"thread_id": "demo-2"}})
    print(res2)


if __name__ == "__main__":
    if "--demo" in sys.argv:
        demo_graph()
    else:
        chat()
