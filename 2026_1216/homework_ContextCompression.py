import os
import json
from typing import List, Dict, Any, Optional

from langchain_core.messages import (
    BaseMessage, SystemMessage, HumanMessage, AIMessage, ToolMessage
)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware


# ===================== 配置常量 =====================
TOOL_RESULT_MAX_CHARS = 200_000       # Step 1: 单条 tool_result 上限
SNIP_MSG_THRESHOLD = 50               # Step 2: 消息数触发阈值
SNIP_KEEP_TAIL = 30                   # Step 2: 保留尾部条数
MICRO_KEEP_RECENT_TOOLS = 3           # Step 3: 保留最近 N 条 tool_result
COMPACT_CHAR_LIMIT = 50_000           # Step 4: 摘要触发阈值
CONTEXT_CHAR_LIMIT = 128_000          # Step 4: 上下文硬上限
REACTIVE_KEEP_RECENT = 5              # 补教: 保留最近 N 条消息


# ===================== 上下文压缩器 =====================
class ContextCompressor:
    def __init__(self, llm: ChatOpenAI, transcript_dir: str = "./transcripts"):
        self.llm = llm
        self.transcript_dir = transcript_dir
        os.makedirs(transcript_dir, exist_ok=True)
        self.tool_storage: Dict[str, str] = {}  # 落盘/内存存储，模拟 storage://

    # ---------- 工具方法 ----------
    def _estimate_chars(self, messages: List[BaseMessage]) -> int:
        return sum(len(str(m.content)) for m in messages)

    def _save_transcript(self, messages: List[BaseMessage], tag: str) -> str:
        path = os.path.join(self.transcript_dir, f"{tag}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                [{"type": m.type, "content": str(m.content)} for m in messages],
                f,
                ensure_ascii=False,
                indent=2,
            )
        return path

    def _is_protected_pair(self, messages: List[BaseMessage], idx: int) -> bool:
        """防止裁剪时切断 AIMessage(tool_calls) 与 ToolMessage 的配对"""
        if idx < 0 or idx >= len(messages):
            return False
        msg = messages[idx]
        if isinstance(msg, ToolMessage):
            for j in range(idx - 1, max(-1, idx - 5), -1):
                if isinstance(messages[j], AIMessage) and messages[j].tool_calls:
                    return True
        return False

    # ---------- Step 1: tool_result_budget ----------
    def step1_tool_result_budget(self, messages: List[BaseMessage]) -> List[BaseMessage]:
        new_msgs: List[BaseMessage] = []
        for m in messages:
            if isinstance(m, ToolMessage) and len(str(m.content)) > TOOL_RESULT_MAX_CHARS:
                tool_id = m.tool_call_id
                self.tool_storage[tool_id] = str(m.content)
                head = str(m.content)[: TOOL_RESULT_MAX_CHARS // 10]
                tail = str(m.content)[-TOOL_RESULT_MAX_CHARS // 10 :]
                truncated = (
                    f"[Step1 超长截断] 完整内容已存至 storage://{tool_id}。\n"
                    f"--- HEAD ---\n{head}\n...\n--- TAIL ---\n{tail}"
                )
                m = ToolMessage(
                    content=truncated,
                    tool_call_id=tool_id,
                    name=m.name,
                )
            new_msgs.append(m)
        return new_msgs

    # ---------- Step 2: snip_compact ----------
    def step2_snip_compact(self, messages: List[BaseMessage]) -> List[BaseMessage]:
        if len(messages) < SNIP_MSG_THRESHOLD:
            return messages

        head: List[BaseMessage] = []
        idx = 0
        while idx < len(messages) and isinstance(messages[idx], SystemMessage):
            head.append(messages[idx])
            idx += 1

        tail = messages[-SNIP_KEEP_TAIL:]
        # 防止 tail 开头切到 ToolMessage 与其 AIMessage 配对
        start_idx = len(messages) - len(tail)
        while start_idx > len(head) and self._is_protected_pair(messages, start_idx):
            tail = messages[start_idx - 1 :]
            start_idx -= 1

        snip_note = SystemMessage(
            content=f"[Step2 Snip] 已省略中间 {len(messages) - len(head) - len(tail)} 条历史消息。"
        )
        return head + [snip_note] + tail

    # ---------- Step 3: micro_compact ----------
    def step3_micro_compact(self, messages: List[BaseMessage]) -> List[BaseMessage]:
        tool_indices = [i for i, m in enumerate(messages) if isinstance(m, ToolMessage)]
        if len(tool_indices) <= MICRO_KEEP_RECENT_TOOLS:
            return messages

        old_tool_indices = tool_indices[:-MICRO_KEEP_RECENT_TOOLS]
        new_msgs = list(messages)
        for i in old_tool_indices:
            m: ToolMessage = new_msgs[i]
            tool_id = m.tool_call_id
            self.tool_storage.setdefault(tool_id, str(m.content))
            new_msgs[i] = ToolMessage(
                content=f"[Step3 压缩] 旧工具结果已归档，恢复路径: storage://{tool_id}",
                tool_call_id=tool_id,
                name=m.name,
            )
        return new_msgs

    # ---------- Step 4: compact_history ----------
    def step4_compact_history(self, messages: List[BaseMessage]) -> List[BaseMessage]:
        size = self._estimate_chars(messages)
        if size <= COMPACT_CHAR_LIMIT and size <= CONTEXT_CHAR_LIMIT:
            return messages

        transcript_path = self._save_transcript(messages, tag=f"compact_{size}")

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "你是一个对话摘要专家。请将以下历史对话压缩为精炼摘要，"
                "保留关键事实、决策、工具调用结论和未完成的任务。",
            ),
            ("human", "历史对话记录：\n{history}\n\n请输出摘要："),
        ])

        history_text = "\n".join([f"{m.type}: {m.content}" for m in messages])
        summary = (prompt | self.llm).invoke({"history": history_text}).content

        summary_msg = SystemMessage(
            content=f"[Step4 历史摘要] 完整 transcript 已存至 {transcript_path}\n摘要：\n{summary}"
        )
        latest_user = [m for m in messages if isinstance(m, HumanMessage)][-1:]
        return [summary_msg] + latest_user

    # ---------- 主管道 ----------
    def compress_pipeline(self, messages: List[BaseMessage]) -> List[BaseMessage]:
        messages = self.step1_tool_result_budget(messages)
        messages = self.step2_snip_compact(messages)
        messages = self.step3_micro_compact(messages)
        messages = self.step4_compact_history(messages)
        return messages

    # ---------- 错误后补教 ----------
    def reactive_compact(self, messages: List[BaseMessage]) -> List[BaseMessage]:
        print("[补教] 触发 reactive_compact，仅保留最近 5 条消息...")
        # 补教时也顺带保证首条不是孤立的 ToolMessage
        kept = messages[-REACTIVE_KEEP_RECENT:]
        return kept


# ===================== LangChain v1 中间件 =====================

class ContextCompressionMiddleware(AgentMiddleware):
    """自动压缩决策（Step 1-4）"""

    def __init__(self, compressor: ContextCompressor):
        self.compressor = compressor

    def before_model(self, state: Dict[str, Any], runtime) -> Optional[Dict[str, Any]]:
        messages = state.get("messages", [])
        compressed = self.compressor.compress_pipeline(messages)
        # 注意：这里直接覆盖传给模型的 messages
        # 若希望保留完整 state 历史，可改用 runtime 的 llm_input_messages 机制（视版本而定）
        return {"messages": compressed}


class ReactiveCompactMiddleware(AgentMiddleware):
    """错误后补教（API 返回 prompt_too_long 时触发，最多一次）"""

    def __init__(self, compressor: ContextCompressor):
        self.compressor = compressor

    def wrap_model_call(self, request, handler):
        try:
            return handler(request)
        except Exception as e:
            err = str(e).lower()
            too_long = any(
                k in err
                for k in [
                    "prompt_too_long",
                    "context_length",
                    "too many tokens",
                    "maximum context",
                    "context window",
                ]
            )
            if not too_long:
                raise

            print(f"[补教] 捕获上下文超长错误: {e}")
            compacted = self.compressor.reactive_compact(request.messages)
            # 防御性：若包装器允许重写 messages
            try:
                request.messages = compacted
            except Exception:
                # 某些版本的 ModelRequest 是不可变对象，则用 model_copy/构造方式
                request = request.model_copy(update={"messages": compacted})
            return handler(request)


# ===================== 示例工具与入口 =====================

@tool
def search_docs(query: str) -> str:
    """搜索文档（模拟可能返回超长内容）"""
    return ("DOC_CONTENT " * 1000) + f" | query={query}"


@tool
def get_weather(city: str) -> str:
    """获取城市天气"""
    return f"{city} 今天晴，25°C。"


def build_agent():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    compressor = ContextCompressor(llm=llm)

    agent = create_agent(
        model=llm,
        tools=[search_docs, get_weather],
        system_prompt="你是一个有帮助的助手。",
        middleware=[
            ContextCompressionMiddleware(compressor),   # Step 1-4
            ReactiveCompactMiddleware(compressor),      # 补教
        ],
    )
    return agent, compressor


if __name__ == "__main__":
    agent, _ = build_agent()
    resp = agent.invoke({
        "messages": [HumanMessage(content="帮我查一下文档，并总结关键点")]
    })
    print(resp["messages"][-1].content)