from langgraph.graph import StateGraph, START, END
from langgraph.types import Send
from typing import TypedDict
from langgraph.graph.message import AnyMessage
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain.tools import tool
from pydantic import BaseModel


class GetWeatherInput(BaseModel):
    city: str

class AddInput(BaseModel):
    a: int
    b: int

@tool(args_schema=GetWeatherInput)
def get_weather(city: str) -> str:
    """获取城市天气"""
    return f"{city} 今日天气晴朗。"

@tool(args_schema=AddInput)
def add(a: int, b: int) -> str:
    """相加"""
    return f"{a} + {b} = {a+b}"


main_sub = ChatOllama(model="qwen3.5:4b", base_url="http://127.0.0.1:11434")
main_sub_weather = main_sub.bind_tools([get_weather])
main_sub_add = main_sub.bind_tools([add])


# Slave子图通用State
class SlaveState(TypedDict):
    task: str
    agent_type: str
    result: str


# 天气节点
def slave_weather_node(state: SlaveState) -> SlaveState:
    task = state["task"]
    prompt = "你是天气查询助手，调用get_weather工具获取城市天气。"
    res = main_sub_weather.invoke(prompt + "\n用户请求：" + task)
    if res.tool_calls:
        for call in res.tool_calls:
            if call["name"] == "get_weather":
                tool_out = get_weather.invoke(call["args"])
                return {"result": tool_out}
    return {"result": "暂时无法获取天气（工具调用失败）"}


# 计算节点
def slave_add_node(state: SlaveState) -> SlaveState:
    task = state["task"]
    prompt = "你是加法计算助手，调用add工具完成两个数字相加。"
    res = main_sub_add.invoke(prompt + "\n用户请求：" + task)
    if res.tool_calls:
        for call in res.tool_calls:
            if call["name"] == "add":
                tool_out = add.invoke(call["args"])
                return {"result": tool_out}
    return {"result": "计算工具调用失败"}

# 构建两个独立Slave子图
def build_weather_slave():
    sub_graph = StateGraph(SlaveState)
    sub_graph.add_node("weather_worker", slave_weather_node)
    sub_graph.add_edge(START, "weather_worker")
    sub_graph.add_edge("weather_worker", END)
    return sub_graph.compile()

def build_add_slave():
    sub_graph = StateGraph(SlaveState)
    sub_graph.add_node("add_worker", slave_add_node)
    sub_graph.add_edge(START, "add_worker")
    sub_graph.add_edge("add_worker", END)
    return sub_graph.compile()

slave_weather = build_weather_slave()
slave_add = build_add_slave()


# 包装节点
def call_slave_weather(state: SlaveState):
    sub_result = slave_weather.invoke(state)
    return {
        "slave_outputs": [
            {"agent_type": "weather", "result": sub_result["result"]}
        ]
    }

def call_slave_add(state: SlaveState):
    sub_result = slave_add.invoke(state)
    return {
        "slave_outputs": [
            {"agent_type": "add", "result": sub_result["result"]}
        ]
    }

# Master主图State
from typing import Annotated
from langgraph.graph.message import add_messages
class MasterState(TypedDict):
    messages: list[AnyMessage]
    task_list: list[dict]
    slave_outputs: Annotated[list[dict], add_messages]
    final_answer: str


# ========== 节点1：master_split 只判断任务，写到state ==========
def master_split(state: MasterState):
    user_input = state["messages"][-1].content
    task_list = []
    if any(k in user_input for k in ["天气"]):
        task_list.append({"task": user_input, "agent_type": "weather"})
    if any(k in user_input for k in ["加", "计算", "+"]):
        task_list.append({"task": user_input, "agent_type": "add"})
    if not task_list:
        return {"final_answer": "我不会", "slave_outputs": []}
    return {"task_list": task_list, "slave_outputs": []}


def route_send(state: MasterState):
    sends = []
    type2node = {
        "weather": "call_slave_weather",
        "add": "call_slave_add"
    }
    for t in state["task_list"]:
        node_name = type2node[t["agent_type"]]
        sends.append(Send(node_name, {"task": t["task"], "agent_type": t["agent_type"]}))
    return sends


def master_merge(state: MasterState) -> MasterState:
    outputs = state["slave_outputs"]
    ans = ""
    for item in outputs:
        if item["agent_type"] == "weather":
            ans += f"🌤 天气结果：{item['result']}\n"
        elif item["agent_type"] == "add":
            ans += f"🧮 计算结果：{item['result']}\n"
    if ans == "":
        ans = "没有获取到结果"
    return {"final_answer": ans}


# 组装主图
main_graph = StateGraph(MasterState)
main_graph.add_node("master_split", master_split)
main_graph.add_node("master_merge", master_merge)
main_graph.add_node("call_slave_weather", call_slave_weather)
main_graph.add_node("call_slave_add", call_slave_add)

main_graph.set_entry_point("master_split")
main_graph.add_conditional_edges("master_split", route_send, ["call_slave_weather", "call_slave_add"])
main_graph.add_edge(["call_slave_weather", "call_slave_add"], "master_merge")
main_graph.add_edge("master_merge", END)

main_compiled = main_graph.compile()


if __name__ == "__main__":
    print("提示：输入问题，输入 exit 退出程序")
    while True:
        user_input = input("\n请输入你的问题：")
        user_input = user_input.strip()
        if user_input.lower() in ["exit", "quit"]:
            print("程序退出")
            break
        conversation_state = {
            "messages": [HumanMessage(content=user_input)],
            "task_list": [],
            "slave_outputs": [],
            "final_answer": ""
        }
        conversation_state = main_compiled.invoke(conversation_state)
        print("\n回答：")
        print(conversation_state["final_answer"])
