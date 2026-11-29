幽默人设 + 多轮对话————————包装成一个可直接调用的FastAPI服务。

├─ chat_service/
│  ├─ app.py            # FastAPI 入口、会话、SSE 流式接口
│  ├─ config.py         # 从环境变量 / .env 读取配置
│  ├─ llm.py            # OpenAI-compatible 调用 + Mock 模式
│  ├─ sessions.py       # 内存会话存储（TTL + LRU）
│  ├─ static/index.html # 浏览器聊天界面
│  ├─ tests/test_api.py # 冒烟测试
│  ├─ .env.example
│  └─ requirements.txt
└─ ...


```powershell
cd chat_service



# 启动
D:\anaconda\envs\study\python.exe -m uvicorn chat_service.app:app `
  --host 127.0.0.1 --port 8000 --reload


浏览器打开：<http://127.0.0.1:8000>


| 变量 | 默认值 | 说明 |
|---|---|---|
| `CHAT_API_KEY` | 空 | 必填；也兼容 `DASHSCOPE_API_KEY` / `OPENAI_API_KEY` |
| `CHAT_BASE_URL` | 千问兼容地址 | OpenAI-compatible base URL |
| `CHAT_MODEL` | `qwen4-max` | 模型名 |
| `CHAT_TEMPERATURE` | `1.2` | 采样温度 |
| `CHAT_TOP_P` | `0.9` | 核采样 |
| `CHAT_MAX_TOKENS` | `1024` | 单次最大输出 |
| `CHAT_ENABLE_THINKING` | `false` | 关闭思考过程 |
| `CHAT_MOCK` | `0` | `1`：不调用上游，返回本地模拟回复 |
| `MAX_HISTORY_MESSAGES` | `24` | 每个会话保留的消息条数 |
| `MAX_SESSIONS` | `1000` | 内存会话上限（LRU） |
| `SESSION_TTL_SECONDS` | `7200` | 会话过期时间 |
| `REQUEST_TIMEOUT` | `60` | 上游超时（秒） |
| `CORS_ORIGINS` | `*` | 逗号分隔的允许来源 |

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/` | 浏览器聊天页 |
| `GET` | `/health` | 健康检查、模型/Mock/Key 配置状态 |
| `POST` | `/api/chat` | 非流式对话 |
| `POST` | `/api/chat/stream` | SSE 流式对话 |
| `GET` | `/api/sessions/{id}` | 查看某个会话历史 |
| `GET` | `/api/sessions` | 列出所有会话 ID |
| `DELETE` | `/api/sessions/{id}` | 删除会话 |

### 非流式
```bash
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"你好，介绍一下你自己","session_id":"demo-1"}'
```

响应：
```json
{
  "session_id": "demo-1",
  "reply": "……",
  "model": "qwen4-max",
  "mock": false,
  "usage": {"prompt_tokens": 30, "completion_tokens": 60, "total_tokens": 90}
}
```

### 流式
```bash
curl -N -X POST http://127.0.0.1:8000/api/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"message":"讲个笑话","session_id":"demo-2"}'
```

事件：
```text
event: meta
data: {"session_id":"demo-2","model":"qwen4-max","mock":false}

event: delta
data: {"content":"从前"}

event: done
data: {"session_id":"demo-2","reply":"……","model":"qwen4-max","mock":false}
```

出错时返回 `event: error`，例如：

```text
event: error
data: {"message":"上游鉴权失败（401），请检查 CHAT_API_KEY 是否有效。","status":502}
```

## Mock 模式

没有有效 Key 时，可先把 `.env` 设置为：

```dotenv
CHAT_MOCK=1
```

服务不会访问上游，但仍能完整演示：

- 多轮会话与历史记录
- 非流式 `/api/chat`
- SSE 流式 `/api/chat/stream`
- 浏览器聊天界面
- 会话查询/删除

## 测试

```powershell
cd D:\DSHworkarea\20261127
$env:CHAT_MOCK="1"
D:\anaconda\envs\study\python.exe -m unittest discover -s chat_service\tests -v
```

或者直接运行：

```powershell
D:\anaconda\envs\study\python.exe chat_service\tests\test_api.py
```

## 设计说明

- **人设**：默认系统提示词沿用“幽默、郭德纲风格、网络流行语”。
- **多轮会话**：`session_id` 维度保存历史；请求不传则自动生成。
- **流式**：服务端把上游 OpenAI-compatible SSE 转成统一事件（`meta` / `delta` / `done` / `error`），前端用 `ReadableStream` 解析。
- **无 LangChain 依赖**：直接用 `httpx` 调 OpenAI-compatible `/chat/completions`，减少部署依赖；提示词和参数与 LangChain 版本保持一致。
- **内存会话**：适合单进程演示。多 worker / 多实例部署时请换 Redis，或使用 `SQLChatMessageHistory`（对应 notebook 里的 Redis/MySQL 方案）。

## 生产化建议

1. 用 `CHAT_API_KEY` 从密钥管理服务注入，不要写进 `.env` 或代码。
2. 多实例部署时把 `SessionStore` 换成 Redis。
3. 增加鉴权（API Key / JWT）、限流和审计日志。
4. 对上游 429/5xx 增加指数退避重试。
5. 按业务需要开启 CORS 白名单，不要长期使用 `*`。
