# ========================
# 导入必要的模块
# ========================
from typing import TypedDict, Annotated, List, Optional, Literal
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_openai import ChatOpenAI
import json
import os
from dotenv import load_dotenv

load_dotenv()

# ========================
# 🧠 增强状态定义
# ========================

# 意图类型定义
INTENTS = {
    "usage_rate": "使用率查询",      # 查询设备使用率、平均值等
    "status": "状态查询",            # 查询设备在线/离线状态
    "count": "数量统计",             # 统计设备数量
    "list": "列表查询",              # 查询设备列表
    "follow_up": "追问",             # 基于上下文的追问
    "unknown": "未知意图"
}

class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    intent: Optional[str]  # 用户意图：usage_rate/status/count/list/follow_up/unknown
    original_intent: Optional[str]  # 如 "设备使用率"
    known_table_struct: Optional[List]  # 已确认的表结构
    last_sql_template: Optional[str]  # 带占位符的 SQL 模板，如 "SELECT ... WHERE device_type = {type}"
    query_result: Optional[list]  # 最近一次查询结果
    next_agent: str


# ========================
# 🧹 改写智能体
# ========================
def rewrite_agent(state: State):
    print("=== 🟨 Rewrite Agent ===")
    print("📝 改写用户查询，使其更清晰")

    # 获取用户原始查询
    user_query = state["messages"][-1].content

    # 定义改写提示词
    rewrite_prompt = """你是一个设备使用情况查询助手。请将用户的查询改写为更清晰、更结构化的形式。

改写规则：
1. 保持原意不变
2. 使查询更明确、结构化
3. 添加必要的上下文信息
4. 专注于设备使用率、设备状态、设备类型等查询

原始查询: {query}

请直接输出改写后的查询，不要添加任何解释。"""

    # 调用 LLM 改写查询
    response = llm.invoke([
        SystemMessage(content="你是设备使用情况查询助手，擅长改写和优化用户查询。"),
        HumanMessage(content=rewrite_prompt.format(query=user_query))
    ])

    rewritten_query = response.content.strip()
    print(f"✍️ 改写前: {user_query}")
    print(f"✍️ 改写后: {rewritten_query}")

    # 将改写后的查询作为新的消息添加到状态中
    return {
        "messages": [AIMessage(content=f"查询已改写为: {rewritten_query}")],
        "next_agent": "sql"
    }


# ========================
# 🗄️ SQL 智能体
# ========================

# 数据库表结构定义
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

def sql_agent(state: State):
    print("=== 🟩 SQL Agent ===")
    print("🔍 生成并执行 SQL 查询")

    # 获取用户查询（可能是改写后的查询）
    user_query = state["messages"][-1].content
    if "查询已改写为:" in user_query:
        # 如果是改写后的查询，提取改写内容
        user_query = user_query.replace("查询已改写为:", "").strip()

    # NL2SQL 提示词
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

    # 调用 LLM 生成 SQL
    try:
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

        print(f"📋 生成的 SQL: {sql_query}")

        # 这里应该是实际的数据库执行
        # 为了演示，我们使用模拟数据
        mock_results = _execute_mock_sql(sql_query)
        print(f"✅ 查询完成，返回 {len(mock_results)} 条记录")

        return {
            "messages": [AIMessage(content=f"已执行 SQL 查询: {sql_query}")],
            "query_result": mock_results,
            "last_sql_template": sql_query,  # 保存 SQL 模板用于后续追问
            "next_agent": "analysis"
        }

    except Exception as e:
        print(f"❌ SQL 生成失败: {e}")
        return {
            "messages": [AIMessage(content=f"SQL 生成失败: {str(e)}")],
            "next_agent": "__end__"
        }


def _execute_mock_sql(sql: str) -> list:
    """模拟执行 SQL，返回示例数据"""
    sql_lower = sql.lower()

    # 根据查询类型返回不同的模拟数据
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
        # 默认返回设备列表
        return [
            {"device_type": "服务器", "usage_rate": 85.5, "status": "在线"},
            {"device_type": "工作站", "usage_rate": 65.2, "status": "在线"},
            {"device_type": "打印机", "usage_rate": 42.8, "status": "离线"},
        ]


# ========================
# 📊 分析智能体
# ========================
def analysis_agent(state: State):
    print("=== 🟦 Analysis Agent ===")
    print("📈 分析查询结果并生成回答")

    # 获取查询结果
    query_results = state.get("query_result", [])

    # 获取原始用户查询（第一条消息）
    original_query = state["messages"][0].content

    # 如果没有查询结果，返回提示
    if not query_results:
        return {
            "messages": [AIMessage(content="抱歉，没有找到相关的查询结果。")],
            "next_agent": "__end__"
        }

    # 构建分析提示词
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

    try:
        # 格式化查询结果为字符串
        results_str = json.dumps(query_results, ensure_ascii=False, indent=2)

        # 调用 LLM 分析结果
        response = llm.invoke([
            SystemMessage(content="你是设备使用情况查询助手的数据分析专家，擅长将数据转换为有洞察力的回答。"),
            HumanMessage(content=analysis_prompt.format(query=original_query, results=results_str))
        ])

        analysis_result = response.content.strip()
        print(f"📊 分析完成: {analysis_result[:50]}...")

        return {
            "messages": [AIMessage(content=analysis_result)],
            "next_agent": "__end__"
        }

    except Exception as e:
        print(f"❌ 分析失败: {e}")
        # 降级处理：直接返回查询结果的简单描述
        fallback_message = f"查询完成，共找到 {len(query_results)} 条记录。"
        return {
            "messages": [AIMessage(content=fallback_message)],
            "next_agent": "__end__"
        }


# ========================
# 🎯 意图识别智能体（Intent Agent）
# ========================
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

    # 构建上下文提示
    context_hint = ""
    if has_context:
        context_hint = f"上下文: 上次查询了 {state.get('original_intent', '')}"

    try:
        response = llm.invoke([
            SystemMessage(content="你是意图识别专家，擅长分析用户查询意图。"),
            HumanMessage(content=intent_prompt.format(query=current_query, context_hint=context_hint))
        ])

        intent = response.content.strip().lower()
        # 清理可能的格式
        intent = intent.replace("```", "").replace("'", "").replace('"', "").strip()

        # 验证意图是否有效
        if intent not in INTENTS:
            print(f"⚠️ 无效意图: {intent}，使用默认意图")
            intent = "unknown"

        print(f"🎯 识别意图: {intent} ({INTENTS.get(intent, '未知')})")

    except Exception as e:
        print(f"❌ 意图识别失败: {e}")
        intent = "unknown"

    # ───────────────────────────────────────
    # 🔄 步骤3：意图+上下文混合路由
    # ───────────────────────────────────────
    # 情况1：有上下文 + LLM识别为追问 → 优先走追问流程
    if has_context and intent == "follow_up":
        print("🔄 检测到追问，尝试复用SQL模板")
        try:
            # TODO: 实现参数提取和SQL模板复用
            print(f"✅ 追问查询成功，进入分析流程")
            return {
                "intent": intent,
                "query_result": [],
                "next_agent": "analysis"
            }
        except Exception as e:
            print(f"❌ 追问处理失败: {e}")

    # 情况2：首次查询 或 追问失败 → 根据意图路由
    print(f"📍 路由: intent={intent}, has_context={has_context}")

    # 根据意图决定下一步
    if intent == "unknown":
        # 未知意图，走改写流程让LLM理解
        print("⚠️ 意图不明确，进入改写流程")
        return {
            "intent": intent,
            "messages": state["messages"],
            "next_agent": "rewrite"
        }
    else:
        # 已知意图，直接进入SQL流程
        print(f"✅ 意图明确: {INTENTS.get(intent)}，进入SQL流程")
        return {
            "intent": intent,
            "original_intent": intent,  # 保存意图
            "messages": state["messages"],
            "next_agent": "sql"
        }


# ========================
# 🧭 路由函数
# ========================
def route_to_next_agent(state: State) -> Literal["sql", "analysis", "rewrite", "__end__"]:
    if state.get("next_agent") == "sql":
        return "sql"
    if state.get("next_agent") == "analysis":
        return "analysis"
    if state.get("next_agent") == "rewrite":
        return "rewrite"
    return "__end__"


# ========================
# 🔨 构建工作流
# ========================
workflow = StateGraph(State)

workflow.add_node("intent", intent_agent)     # 意图识别智能体
workflow.add_node("rewrite", rewrite_agent)   # 改写智能体
workflow.add_node("sql", sql_agent)
workflow.add_node("analysis", analysis_agent)

workflow.add_edge(START, "intent")

# Intent 之后根据条件流向
workflow.add_conditional_edges(
    "intent",
    route_to_next_agent,
    {
        "rewrite": "rewrite",     # rewrite 分支
        "sql": "sql",
        "analysis": "analysis",
        "__end__": END
    }
)

# 改写智能体完成后交给 SQL
workflow.add_edge("rewrite", "sql")

# SQL 执行后流向分析
workflow.add_edge("sql", "analysis")
workflow.add_edge("analysis", END)

# 启用记忆（支持多轮对话）
memory = MemorySaver()

# ========================
# 🤖 LLM 初始化
# ========================
llm = ChatOpenAI(
    model=os.getenv("LLM_MODEL", "deepseek-chat"),
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://api.deepseek.com"
)

app = workflow.compile(checkpointer=memory)


# ========================
# ▶️ 主流程
# ========================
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

        # 构造输入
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
                elif "__end__" in chunk:
                    print("✅ 对话结束")

        except json.JSONDecodeError:
            print("⚠️ JSON 解析失败，可能是 LLM 返回了非结构化内容。")
        except KeyboardInterrupt:
            print("\n⏹️ 中断。输入 exit 可退出。")
        except Exception as e:
            print(f"💥 出错：{e}")
