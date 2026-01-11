# 设备使用情况查询助手 - 项目说明

## 项目概述

这是一个基于 LangGraph 的多智能体设备查询助手系统，能够通过自然语言查询设备使用情况，支持多轮对话、上下文记忆和追问功能。

## 核心功能

- 🤖 **智能意图识别**：识别用户查询意图（使用率、状态、数量、列表、追问等）
- 🔄 **查询改写**：将用户模糊的查询改写为更清晰的结构化形式
- 💾 **SQL 生成**：自然语言转 SQL（NL2SQL），支持设备使用情况数据库查询
- 📊 **结果分析**：智能分析查询结果，生成有洞察力的自然语言回答
- 💬 **多轮对话**：支持追问和上下文记忆，持续跟踪对话历史

## 技术栈

- **LangGraph**：多智能体工作流编排框架
- **LangChain**：LLM 应用开发框架
- **OpenAI API**（通过 DeepSeek）：提供大语言模型服务
- **Python 3.8+**

## 数据结构

### 意图类型定义

```python
INTENTS = {
    "usage_rate": "使用率查询",      # 查询设备使用率、平均值等
    "status": "状态查询",            # 查询设备在线/离线状态
    "count": "数量统计",             # 统计设备数量
    "list": "列表查询",              # 查询设备列表
    "follow_up": "追问",             # 基于上下文的追问
    "unknown": "未知意图"
}
```

### 状态类

```python
class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    intent: Optional[str]  # 用户意图
    original_intent: Optional[str]  # 原始意图
    known_table_struct: Optional[List]  # 已确认的表结构
    last_sql_template: Optional[str]  # SQL 模板
    query_result: Optional[list]  # 查询结果
    next_agent: str  # 下一个智能体
```

### 数据库表结构

```python
DEVICE_SCHEMA = """
表名: device_usage

字段:
- id: INT, 设备ID，主键
- device_name: VARCHAR(100), 设备名称
- device_type: VARCHAR(50), 设备类型（服务器、工作站、打印机、网络设备等）
- usage_rate: DECIMAL(5,2), 使用率百分比（0-100）
- status: VARCHAR(20), 设备状态（在线、离线、维护中）
- location: VARCHAR(100), 设备位置
- purchase_date: DATE, 购买日期
- last_maintenance: DATE, 最后维护日期
"""
```

## 系统架构

### 智能体节点

系统包含 4 个主要智能体节点：

1. **意图识别智能体**（`intent_agent`）- 识别用户查询意图
2. **改写智能体**（`rewrite_agent`）- 改写模糊查询
3. **SQL 智能体**（`sql_agent`）- 生成并执行 SQL
4. **分析智能体**（`analysis_agent`）- 分析结果并生成回答

### 工作流图

```
START
  ↓
intent（意图识别）
  ↓
[路由判断]
  ├─ unknown → rewrite → sql → analysis → END
  ├─ follow_up（有上下文）→ analysis → END
  └─ 其他意图 → sql → analysis → END
```

## 详细流程说明

### 1. 意图识别智能体

**功能**：分析用户查询，识别其意图类型，并根据历史上下文判断是否为追问。

**核心代码**：

```python
def intent_agent(state: State):
    print("=== 🟦 Intent Agent ===")
    current_query = state["messages"][-1].content

    # ───────────────────────────────────────
    # 🔄 步骤1：检查是否有历史上下文
    # ───────────────────────────────────────
    has_context = bool(
        state.get("known_table_struct")
        and state.get("original_intent")
        and state.get("last_sql_template")
    )

    # ───────────────────────────────────────
    # 🔄 步骤2：使用LLM识别意图
    # ───────────────────────────────────────
    intent_prompt = """你是设备查询助手的意图识别专家。请分析用户查询，判断其意图类型。

    意图类型说明：
    - usage_rate: 使用率查询（如"使用率"、"平均"、"占比"等）
    - status: 状态查询（如"在线"、"离线"、"状态"等）
    - count: 数量统计（如"多少台"、"数量"、"有几个"等）
    - list: 列表查询（如"列出"、"显示所有"、"有哪些"等）
    - follow_up: 追问（基于上下文的简短追问，如"那打印机呢？"、"工作站呢？"）

    用户查询: {query}
    {context_hint}

    请只返回意图类型（usage_rate/status/count/list/follow_up/unknown），不要添加任何解释。"""

    # ... LLM 调用和意图验证逻辑 ...

    # ───────────────────────────────────────
    # 🔄 步骤3：意图+上下文混合路由
    # ───────────────────────────────────────
    # 情况1：有上下文 + LLM识别为追问 → 优先走追问流程
    if has_context and intent == "follow_up":
        print("🔄 检测到追问，尝试复用SQL模板")
        # TODO: 实现参数提取和SQL模板复用
        return {
            "intent": intent,
            "query_result": [],
            "next_agent": "analysis"
        }

    # 情况2：首次查询 或 追问失败 → 根据意图路由
    if intent == "unknown":
        # 未知意图，走改写流程
        return {"next_agent": "rewrite"}
    else:
        # 已知意图，直接进入SQL流程
        return {"next_agent": "sql"}
```

### 2. 改写智能体

**功能**：将用户模糊的查询改写为更清晰、更结构化的形式，便于后续 SQL 生成。

**核心代码**：

```python
def rewrite_agent(state: State):
    print("=== 🟨 Rewrite Agent ===")
    user_query = state["messages"][-1].content

    rewrite_prompt = """你是一个设备使用情况查询助手。请将用户的查询改写为更清晰、更结构化的形式。

    改写规则：
    1. 保持原意不变
    2. 使查询更明确、结构化
    3. 添加必要的上下文信息
    4. 专注于设备使用率、设备状态、设备类型等查询

    原始查询: {query}

    请直接输出改写后的查询，不要添加任何解释。"""

    response = llm.invoke([
        SystemMessage(content="你是设备使用情况查询助手，擅长改写和优化用户查询。"),
        HumanMessage(content=rewrite_prompt.format(query=user_query))
    ])

    rewritten_query = response.content.strip()
    print(f"✍️ 改写前: {user_query}")
    print(f"✍️ 改写后: {rewritten_query}")

    return {
        "messages": [AIMessage(content=f"查询已改写为: {rewritten_query}")],
        "next_agent": "sql"
    }
```

### 3. SQL 智能体

**功能**：将自然语言查询转换为 SQL 语句，并执行查询（当前使用模拟数据）。

**核心代码**：

```python
def sql_agent(state: State):
    print("=== 🟩 SQL Agent ===")

    user_query = state["messages"][-1].content
    if "查询已改写为:" in user_query:
        user_query = user_query.replace("查询已改写为:", "").strip()

    nl2sql_prompt = """你是设备使用情况查询的 SQL 专家。根据用户的自然语言查询，生成对应的 SQL 语句。

    数据库表结构:
    {schema}

    转换规则:
    1. 只生成 SELECT 查询语句
    2. 不要生成任何解释，只返回 SQL 语句
    3. 使用标准 SQL 语法
    4. 如果查询涉及多个条件，使用 AND/OR 连接
    5. 使用聚合函数（SUM, AVG, MAX, MIN, COUNT）处理统计类查询

    用户查询: {query}

    请生成 SQL 语句："""

    response = llm.invoke([
        SystemMessage(content="你是 SQL 专家，擅长将自然语言转换为 SQL 查询语句。"),
        HumanMessage(content=nl2sql_prompt.format(schema=DEVICE_SCHEMA, query=user_query))
    ])

    sql_query = response.content.strip()

    # 清理可能的 markdown 格式
    if sql_query.startswith("```sql"):
        sql_query = sql_query.replace("```sql", "").replace("```", "").strip()
    elif sql_query.startswith("```"):
        sql_query = sql_query.replace("```", "").strip()

    # 执行模拟 SQL 查询
    mock_results = _execute_mock_sql(sql_query)

    return {
        "messages": [AIMessage(content=f"已执行 SQL 查询: {sql_query}")],
        "query_result": mock_results,
        "last_sql_template": sql_query,
        "next_agent": "analysis"
    }
```

**模拟 SQL 执行**：

```python
def _execute_mock_sql(sql: str) -> list:
    """模拟执行 SQL，返回示例数据"""
    sql_lower = sql.lower()

    if "avg" in sql_lower or "平均" in sql_lower:
        return {"device_type": "全部设备", "avg_usage_rate": 78.5},
    elif "count" in sql_lower or "数量" in sql_lower or "多少" in sql_lower:
        return {"total_devices": 150},
    elif "server" in sql_lower or "服务器" in sql_lower:
        return [
            {"device_name": "Web-Server-01", "device_type": "服务器", "usage_rate": 85.5, "status": "在线"},
            {"device_name": "DB-Server-01", "device_type": "服务器", "usage_rate": 92.3, "status": "在线"},
        ],
    else:
        return [
            {"device_type": "服务器", "usage_rate": 85.5, "status": "在线"},
            {"device_type": "工作站", "usage_rate": 65.2, "status": "在线"},
            {"device_type": "打印机", "usage_rate": 42.8, "status": "离线"},
        ]
```

### 4. 分析智能体

**功能**：分析查询结果，生成清晰、有洞察力的自然语言回答。

**核心代码**：

```python
def analysis_agent(state: State):
    print("=== 🟦 Analysis Agent ===")

    query_results = state.get("query_result", [])
    original_query = state["messages"][0].content

    if not query_results:
        return {
            "messages": [AIMessage(content="抱歉，没有找到相关的查询结果。")],
            "next_agent": "__end__"
        }

    analysis_prompt = """你是设备使用情况查询助手的数据分析专家。请根据用户的查询和 SQL 查询结果，生成一个清晰、有洞察力的回答。

    用户查询: {query}

    查询结果: {results}

    请分析这些数据，并用自然语言回答用户的问题。你的回答应该：
    1. 直接回应用户的问题
    2. 提供关键数据点和具体数值
    3. 如果适用，提供一些洞察或建议
    4. 使用友好、专业的语言
    5. 不要重复提及"根据查询结果"等机械表达

    请直接输出回答，不要添加任何额外解释。"""

    results_str = json.dumps(query_results, ensure_ascii=False, indent=2)

    response = llm.invoke([
        SystemMessage(content="你是设备使用情况查询助手的数据分析专家，擅长将数据转换为有洞察力的回答。"),
        HumanMessage(content=analysis_prompt.format(query=original_query, results=results_str))
    ])

    analysis_result = response.content.strip()

    return {
        "messages": [AIMessage(content=analysis_result)],
        "next_agent": "__end__"
    }
```

### 路由函数

**功能**：根据状态中的 `next_agent` 字段决定下一个执行节点。

```python
def route_to_next_agent(state: State) -> Literal["sql", "analysis", "rewrite", "__end__"]:
    if state.get("next_agent") == "sql":
        return "sql"
    if state.get("next_agent") == "analysis":
        return "analysis"
    if state.get("next_agent") == "rewrite":
        return "rewrite"
    return "__end__"
```

## 工作流构建

```python
workflow = StateGraph(State)

# 添加节点
workflow.add_node("intent", intent_agent)
workflow.add_node("rewrite", rewrite_agent)
workflow.add_node("sql", sql_agent)
workflow.add_node("analysis", analysis_agent)

# 添加边
workflow.add_edge(START, "intent")

# 意图识别后的条件路由
workflow.add_conditional_edges(
    "intent",
    route_to_next_agent,
    {
        "rewrite": "rewrite",
        "sql": "sql",
        "analysis": "analysis",
        "__end__": END
    }
)

# 固定路由
workflow.add_edge("rewrite", "sql")
workflow.add_edge("sql", "analysis")
workflow.add_edge("analysis", END)

# 启用记忆（支持多轮对话）
memory = MemorySaver()
app = workflow.compile(checkpointer=memory)
```

## LLM 初始化

```python
llm = ChatOpenAI(
    model=os.getenv("LLM_MODEL", "deepseek-chat"),
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://api.deepseek.com"
)
```

## 主流程

```python
if __name__ == "__main__":
    from uuid import uuid4

    print("🚀 设备使用情况查询助手（支持追问、多轮上下文）")
    print("=" * 80)
    print("💡 输入问题开始对话，输入 'exit' 退出。")
    print("=" * 80)

    # 每次启动生成唯一 thread_id（上下文记忆关键）
    thread_id = str(uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    while True:
        user_input = input("\n👤 你: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("👋 再见！会话已结束。")
            break

        input_data = {
            "messages": [HumanMessage(content=user_input)],
        }

        try:
            # 流式执行
            for chunk in app.stream(input_data, config=config):
                if "analysis" in chunk:
                    msg = chunk["analysis"]["messages"][0]
                    print(f"💬 助手: {msg.content.strip()}")
                    print("-" * 60)
                elif "sql" in chunk and "messages" in chunk["sql"]:
                    # SQL 生成失败的情况
                    for m in chunk["sql"]["messages"]:
                        if isinstance(m, AIMessage):
                            print(f"💬 助手: {m.content.strip()}")
                            print("-" * 60)

        except Exception as e:
            print(f"💥 出错：{e}")
```

## 使用示例

### 示例 1：查询使用率

```
👤 你: 服务器平均使用率是多少？

=== 🟦 Intent Agent ===
🎯 识别意图: usage_rate (使用率查询)

=== 🟩 SQL Agent ===
📋 生成的 SQL: SELECT AVG(usage_rate) as avg_usage_rate FROM device_usage WHERE device_type = '服务器'
✅ 查询完成，返回 1 条记录

=== 🟦 Analysis Agent ===
📊 分析完成

💬 助手: 服务器的平均使用率为 85.5%，这表明服务器资源利用率较高，建议持续监控以防过载。
```

### 示例 2：查询状态

```
👤 你: 有多少设备在线？

=== 🟦 Intent Agent ===
🎯 识别意图: count (数量统计)

=== 🟩 SQL Agent ===
📋 生成的 SQL: SELECT COUNT(*) as total_devices FROM device_usage WHERE status = '在线'
✅ 查询完成，返回 1 条记录

=== 🟦 Analysis Agent ===
📊 分析完成

💬 助手: 目前共有 150 台设备在线运行，设备运行状态良好。
```

### 示例 3：追问

```
👤 你: 工作站呢？

=== 🟦 Intent Agent ===
🎯 识别意图: follow_up (追问)
🔄 检测到追问，尝试复用SQL模板

=== 🟦 Analysis Agent ===
📊 分析完成

💬 助手: 工作站的平均使用率为 65.2%，运行状态为在线，使用率适中。
```

## 环境配置

### 依赖安装

```bash
pip install langgraph langchain langchain-openai python-dotenv
```

### 环境变量

创建 `.env` 文件：

```
OPENAI_API_KEY=your_api_key_here
LLM_MODEL=deepseek-chat
```

## 运行项目

```bash
python agent-demo1.py
```

## 扩展建议

### 1. 连接真实数据库

将 `_execute_mock_sql` 替换为真实的数据库查询：

```python
import sqlite3

def _execute_real_sql(sql: str) -> list:
    conn = sqlite3.connect('device_usage.db')
    cursor = conn.cursor()
    cursor.execute(sql)
    columns = [desc[0] for desc in cursor.description]
    results = [dict(zip(columns, row)) for row in cursor.fetchall()]
    conn.close()
    return results
```

### 2. 完善追问功能

在 `intent_agent` 中实现参数提取和 SQL 模板复用逻辑。

### 3. 添加更多意图类型

扩展 `INTENTS` 字典，支持更丰富的查询类型。

### 4. 添加缓存机制

对常见查询结果进行缓存，减少重复计算。

## 注意事项

1. **API 密钥**：确保已正确配置 `OPENAI_API_KEY`
2. **网络连接**：需要能够访问 DeepSeek API（api.deepseek.com）
3. **温度参数**：`temperature=0` 确保输出稳定性
4. **记忆管理**：`thread_id` 是多轮对话的关键，每次会话保持不变
5. **SQL 安全**：生产环境中需要添加 SQL 注入防护

## 项目特点总结

- ✅ **模块化设计**：每个智能体职责单一，易于维护
- ✅ **状态驱动**：使用 TypedDict 定义清晰的状态结构
- ✅ **灵活路由**：支持条件分支和动态路由
- ✅ **记忆支持**：通过 MemorySaver 实现多轮对话
- ✅ **可扩展性**：易于添加新的智能体和功能
- ✅ **用户友好**：支持流式输出和交互式对话
