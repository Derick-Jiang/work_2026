# -*- coding: utf-8 -*-
"""
使用 LangGraph 开发 SQL 查询工具
================================

流程：

    用户问题
      └→ 意图/权限校验
            └→ Schema 检索
                  └→ SQL 生成 ←──────────────────┐
                        └→ 多层 SQL 校验          │
                              ├─(失败)→ SQL 生成   │
                              └─(通过)→ EXPLAIN + 执行
                                          └→ 结果校验
                                                ├─(空/异常)→ SQL 生成
                                                └─(正常)→ 自然语言回答 → 结束

实现要点：
1. 多层 SQL 校验共 6 层，按代价从低到高排：
   结构 → 语句类型 → 危险关键字 → 表白名单 → 字段级权限 → 强制 LIMIT。
   语法正确性不靠 sqlglot，而是由 EXPLAIN 预演兜底：
   真语法错误会在 EXPLAIN 阶段抛出，经「结果校验」回到 SQL 生成重试。
2. 状态持久化只做 MySQL：langgraph-checkpoint-mysql 的 PyMySQLSaver。
3. 业务库与模型都可替换：configure_db() 指库，set_llm() 指模型。

用法：

    configure_db("/data/your.db")
    set_llm(my_llm)

    with open_checkpointer("mysql", mysql_dsn="mysql://u:p@host:3306/db") as (saver, _):
        app = build_graph(saver)
        print(ask("成都的天气怎么样", app=app, thread_id="u1"))

依赖：langgraph、langgraph-checkpoint-mysql、pymysql
"""

from __future__ import annotations

import operator
import re
import sqlite3
from contextlib import ExitStack, contextmanager
from typing import Annotated, Any, Callable, Dict, Iterator, List, Optional, Tuple, TypedDict

from langgraph.graph import END, START, StateGraph

# ---------------------------------------------------------------- 配置

MAX_SQL_RETRY = 2       # 多层校验失败后最多重生成几次
MAX_RESULT_RETRY = 1    # 结果为空/异常时最多重生成几次
ROW_LIMIT = 200         # 单次查询最大返回行数
QUERY_TIMEOUT = 10      # 查询超时（秒）

# 写操作 / 结构变更关键字，命中即拒绝
_DANGEROUS_KEYWORDS = re.compile(
    r"\b(insert|update|delete|drop|alter|create|truncate|attach|detach|"
    r"pragma|vacuum|replace|grant|revoke|load_extension|into\s+outfile)\b"
    r"|删除|删掉|移除|清空|更新|修改|插入|新增|建表|删表|改表|导入|写入",
    re.I,
)
# 只允许只读查询
_ALLOWED_STATEMENT = re.compile(r"^\s*(select|with)\b", re.I)

_DB_PATH: Optional[str] = None
_LLM_FN: Optional[Callable[[str], str]] = None


def configure_db(db_path: str) -> None:
    """指定业务库（SQLite 文件）。"""
    global _DB_PATH
    _DB_PATH = db_path


def set_llm(fn: Callable[[str], str]) -> None:
    """注入大模型调用函数：入参 prompt，返回纯文本。"""
    global _LLM_FN
    _LLM_FN = fn


# ---------------------------------------------------------------- 状态

class AgentState(TypedDict, total=False):
    """在节点间流转的共享状态。"""

    # 输入
    question: str
    user_role: str             # "analyst" / "guest"
    allowed_tables: List[str]  # 可访问表，空表示不限制

    # 意图/权限
    intent_ok: bool
    reject_reason: str

    # Schema 检索
    schema_text: str
    schema_map: Dict[str, List[str]]

    # SQL 生成与校验
    sql: str
    sql_ok: bool
    sql_error: str
    sql_retry: int

    # 执行
    explain_plan: str
    columns: List[str]
    rows: List[List[Any]]
    exec_error: str

    # 结果校验
    result_ok: bool
    result_feedback: str
    result_retry: int

    # 输出
    answer: str

    # 多轮历史：checkpointer 恢复状态后由 reducer 追加
    history: Annotated[List[Dict[str, str]], operator.add]


# ---------------------------------------------------------------- 底层数据访问

def _get_db_path() -> str:
    if not _DB_PATH:
        raise RuntimeError("业务库未配置，请先调用 configure_db(path)")
    return _DB_PATH


def _connect() -> sqlite3.Connection:
    """只读连接：从连接层再兜一道“不允许写”。"""
    conn = sqlite3.connect(f"file:{_get_db_path()}?mode=ro", uri=True, timeout=5)
    conn.row_factory = sqlite3.Row
    return conn


def _read_schema() -> Dict[str, List[str]]:
    """读取整库表结构：{表名: [字段名, ...]}。"""
    schema: Dict[str, List[str]] = {}
    with _connect() as conn:
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        for row in tables:
            table = row["name"]
            cols = conn.execute(f"PRAGMA table_info('{table}')").fetchall()
            schema[table] = [c["name"] for c in cols]
    return schema


def _schema_to_text(schema_map: Dict[str, List[str]]) -> str:
    return "\n".join(f"- {table}({', '.join(cols)})" for table, cols in schema_map.items())


def _strip_code_fence(text: str) -> str:
    """去掉模型输出里常见的 ```sql ... ``` 包裹。"""
    text = text.strip()
    fence = re.match(r"^```[a-zA-Z]*\s*(.*?)```$", text, re.S)
    if fence:
        text = fence.group(1)
    return text.strip().rstrip(";").strip()


def _call_llm(prompt: str) -> str:
    if _LLM_FN is None:
        raise RuntimeError("未配置大模型，请先调用 set_llm(fn)")
    return _LLM_FN(prompt)


# ---------------------------------------------------------------- 节点

def intent_permission_check(state: AgentState) -> Dict[str, Any]:
    """意图/权限校验：拦截写操作意图与越权提问。"""
    question = (state.get("question") or "").strip()
    role = state.get("user_role") or "analyst"

    if not question:
        return {"intent_ok": False, "reject_reason": "问题为空，请补充要查询的内容。"}

    if _DANGEROUS_KEYWORDS.search(question):
        return {
            "intent_ok": False,
            "reject_reason": "本工具只支持查询（SELECT），不接受新增、修改、删除等写操作。",
        }

    if role == "guest" and re.search(r"\b(id|name|city|amount)\b", question, re.I):
        return {
            "intent_ok": False,
            "reject_reason": "当前账号权限不足：访客仅能查看统计类结果，不能查询明细字段。",
        }

    return {"intent_ok": True, "reject_reason": ""}


def retrieve_schema(state: AgentState) -> Dict[str, Any]:
    """Schema 检索：按权限裁剪可访问表，产出结构描述。"""
    schema = _read_schema()
    allowed = state.get("allowed_tables") or []
    if allowed:
        schema = {t: c for t, c in schema.items() if t in allowed}

    if not schema:
        return {"schema_map": {}, "schema_text": "", "sql_ok": False,
                "sql_error": "当前账号没有可访问的数据表。"}

    return {"schema_map": schema, "schema_text": _schema_to_text(schema)}


def generate_sql(state: AgentState) -> Dict[str, Any]:
    """SQL 生成：问题 + Schema + 上一轮错误反馈。"""
    schema_text = state.get("schema_text", "")
    feedback = state.get("sql_error") or state.get("result_feedback") or ""
    retry = state.get("sql_retry", 0)

    prompt = f"""你是资深数据分析师，请把用户问题翻译成一条 SQLite 只读 SQL。

                【可访问的表结构】
                {schema_text}

                【用户问题】
                {state.get('question', '')}
            """

    # 多轮
    history = (state.get("history") or [])[-2:]
    if history:
        prompt += "\n【历史对话】\n" + "\n".join(
            f"- 上轮问题：{h.get('question', '')}\n  上轮 SQL：{h.get('sql', '')}"
            for h in history
        ) + "\n"

    prompt += f"""
【约束】
1. 只能使用上面列出的表和字段，只能写单条 SELECT（可用 WITH）。
2. 不要写 INSERT/UPDATE/DELETE/DDL，不要用多语句。
3. 除非用户明确要求全部数据，否则带上 LIMIT {ROW_LIMIT}。
4. 只输出 SQL 本身，不要解释。
"""
    if feedback:
        prompt += f"\n【上一轮的问题，务必修正】\n{feedback}\n"

    try:
        sql = _strip_code_fence(_call_llm(prompt))
        if not sql:
            raise RuntimeError("模型返回为空")
        return {"sql": sql, "sql_error": "", "result_feedback": ""}
    except Exception as exc:
        return {"sql": "", "sql_ok": False, "sql_error": f"SQL 生成失败：{exc}",
                "sql_retry": retry + 1}


def validate_sql(state: AgentState) -> Dict[str, Any]:
    """多层 SQL 校验：结构 → 类型 → 关键字 → 白名单 → 字段权限 → LIMIT。"""
    sql = (state.get("sql") or "").strip()
    schema_map = state.get("schema_map") or {}
    allowed_tables = {t.lower() for t in schema_map}
    retry = state.get("sql_retry", 0)

    def fail(msg: str) -> Dict[str, Any]:
        return {"sql_ok": False, "sql_error": msg, "sql_retry": retry + 1}

    if not sql:
        return fail("没有生成任何 SQL。")

    # 第 1 层：结构（单语句、括号配平、无注释注入）
    body = sql.rstrip(";")
    if ";" in body:
        return fail("只允许单条语句，检测到多条语句。")
    if "--" in body or "/*" in body:
        return fail("SQL 中不允许出现注释。")
    if body.count("(") != body.count(")"):
        return fail("括号不匹配，SQL 结构有问题。")

    # 第 2 层：语句类型
    if not _ALLOWED_STATEMENT.match(body):
        return fail("只允许 SELECT 查询，当前语句不是查询语句。")

    # 第 3 层：危险关键字
    hit = _DANGEROUS_KEYWORDS.search(body)
    if hit:
        return fail(f"包含被禁止的关键字：{hit.group(0)}。")

    # 第 4 层：表白名单
    tables = _extract_tables(body)
    if not tables:
        return fail("未能识别出查询的表。")
    illegal = [t for t in tables if t.lower() not in allowed_tables]
    if illegal:
        return fail(f"使用了未授权或不存在的表：{', '.join(illegal)}，"
                    f"可用表为 {', '.join(sorted(allowed_tables))}。")

    # 第 5 层：字段级权限（访客不能拉明细行）
    role = state.get("user_role") or "analyst"
    if role == "guest":
        sensitive = ("name", "city", "created_at", "customer_id", "product")
        hit_cols = [c for c in sensitive if re.search(rf"\b{c}\b", body, re.I)]
        if re.search(r"select\s+\*", body, re.I) or hit_cols:
            return fail(f"访客账号只能查看聚合统计，不能查询字段："
                        f"{'、'.join(hit_cols) or '*'}，请改成 COUNT/SUM 这类聚合写法。")

    # 第 6 层：强制行数上限
    return {"sql": _ensure_limit(body), "sql_ok": True, "sql_error": "", "sql_retry": 0}


def _extract_tables(sql: str) -> List[str]:
    """提取 FROM / JOIN 后引用的表名。"""
    names = re.findall(r"\b(?:from|join)\s+([A-Za-z_]\w*)", sql, re.I)
    return list(dict.fromkeys(names))


def _ensure_limit(sql: str) -> str:
    """没有 LIMIT 就补上；已有则收敛到 ROW_LIMIT 以内。"""
    if re.search(r"\blimit\s+\d+", sql, re.I):
        return re.sub(
            r"\blimit\s+(\d+)",
            lambda m: f"LIMIT {min(int(m.group(1)), ROW_LIMIT)}",
            sql, flags=re.I,
        )
    return f"{sql}\nLIMIT {ROW_LIMIT}"


def explain_execute(state: AgentState) -> Dict[str, Any]:
    """EXPLAIN 预演 + 执行：预演顺带兜住真语法错误。"""
    sql = state.get("sql", "")
    if not sql:
        return {"exec_error": "没有可执行的 SQL。"}

    try:
        with _connect() as conn:
            conn.execute(f"PRAGMA busy_timeout = {QUERY_TIMEOUT * 1000}")
            plan_rows = conn.execute(f"EXPLAIN QUERY PLAN {sql}").fetchall()
            plan = "\n".join(str(tuple(r)) for r in plan_rows)

            cur = conn.execute(sql)
            rows = cur.fetchmany(ROW_LIMIT)
            columns = [d[0] for d in (cur.description or [])]
            data = [list(r) for r in rows]
        return {"explain_plan": plan, "columns": columns, "rows": data, "exec_error": ""}
    except Exception as exc:
        return {"explain_plan": "", "columns": [], "rows": [],
                "exec_error": f"执行失败：{exc}"}


def validate_result(state: AgentState) -> Dict[str, Any]:
    """结果校验：执行报错、空结果、异常规模都打回重生成。"""
    retry = state.get("result_retry", 0)

    if state.get("exec_error"):
        return {"result_ok": False, "result_retry": retry + 1,
                "result_feedback": f"上一条 SQL 执行报错，请修正：{state['exec_error']}"}

    rows = state.get("rows") or []
    columns = state.get("columns") or []

    if not rows:
        return {"result_ok": False, "result_retry": retry + 1,
                "result_feedback": "查询结果为空（0 行），可能条件过严或表/字段选错，"
                                   "请放宽条件或换一个聚合口径重写 SQL。"}
    if not columns:
        return {"result_ok": False, "result_retry": retry + 1,
                "result_feedback": "查询没有返回任何列，SQL 结构可能有问题。"}
    if len(rows) >= ROW_LIMIT:
        return {"result_ok": False, "result_retry": retry + 1,
                "result_feedback": f"结果触达行数上限 {ROW_LIMIT}，疑似全表扫描，"
                                   "请加聚合或更精确的过滤条件。"}

    return {"result_ok": True, "result_feedback": ""}


def generate_answer(state: AgentState) -> Dict[str, Any]:
    """自然语言回答：结果转成人话 + 少量明细。"""
    rows = state.get("rows") or []
    columns = state.get("columns") or []
    question = state.get("question", "")
    sql = state.get("sql", "")

    if len(rows) == 1 and len(columns) == 1:
        core = f"查询结果是 **{rows[0][0]}**。"
    elif len(rows) == 1 and len(columns) <= 3:
        core = "查询结果为：" + "，".join(f"{c} = {v}" for c, v in zip(columns, rows[0])) + "。"
    else:
        core = f"共查到 **{len(rows)}** 行数据（列：{'、'.join(columns)}）。"

    preview = ["| " + " | ".join(columns) + " |",
               "| " + " | ".join(["---"] * len(columns)) + " |"]
    for r in rows[:5]:
        preview.append("| " + " | ".join("" if v is None else str(v) for v in r) + " |")

    answer = f"{core}\n\n" + "\n".join(preview)
    if len(rows) > 5:
        answer += f"\n\n（仅展示前 5 行，共 {len(rows)} 行）"
    answer += f"\n\n<details><summary>查看执行 SQL</summary>\n\n```sql\n{sql}\n```\n</details>"

    # 有模型时润色成结论句（模型若又把 SQL 吐回来，就忽略）
    try:
        polished = _strip_code_fence(_call_llm(
            f"用户问：{question}\nSQL 结果：列={columns}，前 5 行={rows[:5]}，共 {len(rows)} 行。\n"
            "请用中文一两句话总结结论，不要编造数字。"
        ) or "")
        if polished and not re.match(r"^\s*(select|with)\b", polished, re.I):
            answer = polished + "\n\n" + "\n".join(preview)
    except Exception:
        pass

    return {"answer": answer,
            "history": [{"question": question, "sql": sql, "answer": answer}]}


def reject(state: AgentState) -> Dict[str, Any]:
    """终止节点：整理拒绝原因。"""
    reason = (state.get("reject_reason") or state.get("sql_error")
              or state.get("result_feedback") or "查询未能完成。")
    detail = f"\n\n最后一条 SQL：\n```sql\n{state['sql']}\n```" if state.get("sql") else ""
    return {"answer": f"暂时无法完成该查询：{reason}{detail}"}


# ---------------------------------------------------------------- 路由

def route_after_intent(state: AgentState) -> str:
    return "retrieve_schema" if state.get("intent_ok") else "reject"


def route_after_validate_sql(state: AgentState) -> str:
    if state.get("sql_ok"):
        return "explain_execute"
    return "generate_sql" if state.get("sql_retry", 0) < MAX_SQL_RETRY else "reject"


def route_after_result(state: AgentState) -> str:
    if state.get("result_ok"):
        return "generate_answer"
    return "generate_sql" if state.get("result_retry", 0) <= MAX_RESULT_RETRY else "reject"


# ---------------------------------------------------------------- 构图

def build_graph(saver: Any = None):
    """组装状态图并编译；传入 saver 即启用 checkpoint 持久化。"""
    graph = StateGraph(AgentState)

    graph.add_node("intent_check", intent_permission_check)
    graph.add_node("retrieve_schema", retrieve_schema)
    graph.add_node("generate_sql", generate_sql)
    graph.add_node("validate_sql", validate_sql)
    graph.add_node("explain_execute", explain_execute)
    graph.add_node("validate_result", validate_result)
    graph.add_node("generate_answer", generate_answer)
    graph.add_node("reject", reject)

    graph.add_edge(START, "intent_check")
    graph.add_conditional_edges(
        "intent_check", route_after_intent,
        {"retrieve_schema": "retrieve_schema", "reject": "reject"},
    )
    graph.add_edge("retrieve_schema", "generate_sql")
    graph.add_edge("generate_sql", "validate_sql")
    graph.add_conditional_edges(
        "validate_sql", route_after_validate_sql,
        {"explain_execute": "explain_execute", "generate_sql": "generate_sql", "reject": "reject"},
    )
    graph.add_edge("explain_execute", "validate_result")
    graph.add_conditional_edges(
        "validate_result", route_after_result,
        {"generate_answer": "generate_answer", "generate_sql": "generate_sql", "reject": "reject"},
    )
    graph.add_edge("generate_answer", END)
    graph.add_edge("reject", END)

    return graph.compile(checkpointer=saver)


# ---------------------------------------------------------------- MySQL 持久化
#
# langgraph-checkpoint-mysql → langgraph.checkpoint.mysql.pymysql.PyMySQLSaver
#
# from_conn_string 是上下文管理器（内部持有 pymysql 连接），
# 所以 compile / invoke 都要在 with 块内完成。

def _mask_dsn(dsn: str) -> str:
    return re.sub(r"(://[^:/@]+:)[^@]*@", r"\1***@", dsn)


def open_checkpointer(
    backend: str = "mysql",
    mysql_dsn: Optional[str] = None,
    setup: bool = True,
    fallback: bool = True,
) -> Iterator[Tuple[Any, str]]:
    """打开 checkpointer，yield (saver, 描述)。

    backend : mysql | memory
    setup   : 是否执行 saver.setup()（建表 + 跑迁移，靠 checkpoint_migrations 保证幂等）
    fallback: 连接失败是否降级到 InMemorySaver
    """
    stack = ExitStack()
    saver: Any = None
    desc = ""
    try:
        if backend.lower() == "mysql":
            if not mysql_dsn:
                raise ValueError("MySQL 后端需要连接串，例如 mysql://user:pass@host:3306/db")
            from langgraph.checkpoint.mysql.pymysql import PyMySQLSaver

            # database 要事先建好：setup() 只建表/迁移，不建库
            saver = stack.enter_context(PyMySQLSaver.from_conn_string(mysql_dsn))
            if setup:
                saver.setup()
            desc = f"mysql · {_mask_dsn(mysql_dsn)}"
        elif backend.lower() in ("memory", "mem", ""):
            from langgraph.checkpoint.memory import InMemorySaver

            saver = InMemorySaver()
            desc = "memory"
        else:
            raise ValueError(f"未知的 checkpointer 后端：{backend}（只支持 mysql / memory）")
    except Exception as exc:
        stack.close()
        if not fallback:
            raise
        from langgraph.checkpoint.memory import InMemorySaver

        saver = InMemorySaver()
        desc = f"memory（{backend} 不可用，已降级：{type(exc).__name__}: {exc}）"

    try:
        yield saver, desc
    finally:
        stack.close()


# ---------------------------------------------------------------- 对外入口

_APP = None
_THREAD = "default"


def ask(
    question: str,
    user_role: str = "analyst",
    allowed_tables: Optional[List[str]] = None,
    app: Any = None,
    thread_id: Optional[str] = None,
) -> str:
    """传入自然语言问题，返回最终回答。

    app       : 带 checkpointer 的已编译图；不传则用进程内内存图
    thread_id : 会话 ID，同一个 ID 会续接上次落库的状态与历史
    """
    global _APP
    if app is None:
        if _APP is None:
            _APP = build_graph()
        app = _APP

    initial: AgentState = {
        "question": question,
        "user_role": user_role,
        "allowed_tables": allowed_tables or [],
        "sql_retry": 0,
        "result_retry": 0,
    }
    config = {"configurable": {"thread_id": thread_id or _THREAD}, "recursion_limit": 50}
    return app.invoke(initial, config=config).get("answer", "（没有产生回答）")