"""
================================================================
 10 - 子图（Subgraph）：把一个 Agent 封装进另一个 Agent 里

 概念：
 ================================================================
 你之前建的所有 Agent 都是"一层"的：
   agent → tool → agent → END

 子图的思路是：
   大图（外层流程）        子图 1（内层 Agent）     子图 2（另一个内层 Agent）
   ┌──────────────┐       ┌─────────────┐        ┌─────────────┐
   │ 入口           │       │ agent       │        │ agent       │
   │  ↓            │       │  ↕          │        │  ↕          │
   │ 库存分析子图    │──────→│ tool        │        │ tool        │
   │  ↓            │       │  ↕          │        │  ↕          │
   │ 销售分析子图    │──────→│ ... → END   │        │ ... → END   │
   │  ↓            │       └─────────────┘        └─────────────┘
   │ 汇总 → END     │
   └──────────────┘

 场景：用户说"帮我全面分析一下业务状况"
   → 大图先派发"库存分析"子 Agent（内部自己循环，查库存+给采购建议）
   → 再派发"销售分析"子 Agent（内部自己循环，查销售+给优化建议）
   → 汇总两个子 Agent 的结果，输出综合报告

 ================================================================
 核心 API：graph.add_node("子图名", 子图.compile())
 ================================================================

 运行：python 10-子图Subgraph.py
================================================================
"""
import json, sys, time

from typing import TypedDict, Literal, Annotated
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

from langchain_openai import ChatOpenAI

api_key = "sk-464b05ba1a6c4b98b3b88c059d7b24c9"
llm = ChatOpenAI(
    model="deepseek-v4-pro",
    api_key=api_key,
    base_url="https://api.deepseek.com",
    temperature=0.3,
)


# ╔══════════════════════════════════════════════════════════════╗
# ║  子图 1：库存分析 Agent（就是一个完整的 Agentic Loop）      ║
# ║  和大图的关系：大图调它，它自己查库存，完了把结果交回去     ║
# ╚══════════════════════════════════════════════════════════════╝

def query_all_stocks() -> str:
    return "\n".join([
        "Type-C数据线: 库存80, 安全库存100, 严重不足",
        "无线充电器: 库存45, 安全库存80, 库存不足",
        "iPhone手机壳: 库存520, 安全库存100, 充足",
    ])

STOCK_TOOLS = [
    {"type": "function", "function": {"name": "query_all_stocks", "description": "查全部库存", "parameters": {"type": "object", "properties": {}, "required": []}}},
]
STOCK_TOOL_MAP = {"query_all_stocks": query_all_stocks}

STOCK_SYSTEM_PROMPT = """你是库存分析专家。工具: query_all_stocks()。
任务：查询库存，识别不足的商品，给出补货建议（采购量 = 安全库存×1.5 - 当前库存）。
输出：Markdown 表格，包含商品、库存、状态、建议采购量。"""


# ── 建子图 1（和大图的建法完全一样）──
class StockState(TypedDict):
    messages: Annotated[list, add_messages]
    stock_report: str    # 子图的产出：库存分析报告

stock_graph = StateGraph(StockState)

def stock_agent_node(state: StockState) -> dict:
    msgs = list(state["messages"])
    if not any(hasattr(m, "type") and m.type == "system" for m in msgs if hasattr(m, "type")):
        msgs = [{"role": "system", "content": STOCK_SYSTEM_PROMPT}] + msgs
    r = llm.invoke(msgs, tools=STOCK_TOOLS)
    tcs = getattr(r, "tool_calls", None) or []
    result = {"messages": [r]}
    if not tcs:
        result["stock_report"] = r.content
    return result

def stock_tool_node(state: StockState) -> dict:
    last = state["messages"][-1]
    tcs = getattr(last, "tool_calls", None) or []
    tms = []
    for tc in tcs:
        name = tc.get("name") or tc.get("function", {}).get("name", "")
        raw = tc.get("args") or tc.get("function", {}).get("arguments", "{}")
        args = raw if isinstance(raw, dict) else json.loads(raw)
        print(f"    [子图1-工具] {name}()")
        func = STOCK_TOOL_MAP.get(name)
        result = func(**args) if func else "Unknown"
        tms.append(ToolMessage(content=result, tool_call_id=tc["id"], name=name))
    return {"messages": tms}

def stock_should_continue(state: StockState) -> Literal["stock_tool", END]:
    tcs = getattr(state["messages"][-1], "tool_calls", None) or []
    return "stock_tool" if tcs else END

stock_graph.add_node("stock_agent", stock_agent_node)
stock_graph.add_node("stock_tool", stock_tool_node)
stock_graph.set_entry_point("stock_agent")
stock_graph.add_conditional_edges("stock_agent", stock_should_continue, {"stock_tool": "stock_tool", END: END})
stock_graph.add_edge("stock_tool", "stock_agent")


# ╔══════════════════════════════════════════════════════════════╗
# ║  子图 2：销售分析 Agent                                     ║
# ╚══════════════════════════════════════════════════════════════╝

def query_sales(period: str) -> str:
    return f"{period}销售额12.8万, 环比+8%。Top3:手机配件3.2万/电脑外设2.8万/智能家居2.1万"

SALES_TOOLS = [
    {"type": "function", "function": {"name": "query_sales", "description": "查销售数据", "parameters": {"type": "object", "properties": {"period": {"type": "string", "description": "本月/上月"}}, "required": ["period"]}}},
]
SALES_TOOL_MAP = {"query_sales": query_sales}

SALES_SYSTEM_PROMPT = """你是销售分析专家。工具: query_sales(period)。
任务：查本月和上月销售，做对比分析，给出 2-3 条优化建议。
输出：Markdown 格式。"""


class SalesState(TypedDict):
    messages: Annotated[list, add_messages]
    sales_report: str

sales_graph = StateGraph(SalesState)

def sales_agent_node(state: SalesState) -> dict:
    msgs = list(state["messages"])
    if not any(hasattr(m, "type") and m.type == "system" for m in msgs if hasattr(m, "type")):
        msgs = [{"role": "system", "content": SALES_SYSTEM_PROMPT}] + msgs
    r = llm.invoke(msgs, tools=SALES_TOOLS)
    tcs = getattr(r, "tool_calls", None) or []
    result = {"messages": [r]}
    if not tcs:
        result["sales_report"] = r.content
    return result

def sales_tool_node(state: SalesState) -> dict:
    last = state["messages"][-1]
    tcs = getattr(last, "tool_calls", None) or []
    tms = []
    for tc in tcs:
        name = tc.get("name") or tc.get("function", {}).get("name", "")
        raw = tc.get("args") or tc.get("function", {}).get("arguments", "{}")
        args = raw if isinstance(raw, dict) else json.loads(raw)
        print(f"    [子图2-工具] {name}({args})")
        func = SALES_TOOL_MAP.get(name)
        result = func(**args) if func else "Unknown"
        tms.append(ToolMessage(content=result, tool_call_id=tc["id"], name=name))
    return {"messages": tms}

def sales_should_continue(state: SalesState) -> Literal["sales_tool", END]:
    tcs = getattr(state["messages"][-1], "tool_calls", None) or []
    return "sales_tool" if tcs else END

sales_graph.add_node("sales_agent", sales_agent_node)
sales_graph.add_node("sales_tool", sales_tool_node)
sales_graph.set_entry_point("sales_agent")
sales_graph.add_conditional_edges("sales_agent", sales_should_continue, {"sales_tool": "sales_tool", END: END})
sales_graph.add_edge("sales_tool", "sales_agent")


# ╔══════════════════════════════════════════════════════════════╗
# ║  ★ 大图（父图）：把两个子图当节点用                         ║
# ║  流程：入口 → 库存分析子图 → 销售分析子图 → 汇总 → END     ║
# ╚══════════════════════════════════════════════════════════════╝

class MainState(TypedDict):
    user_query: str         # 用户原始请求
    stock_report: str       # 子图 1 的输出
    sales_report: str       # 子图 2 的输出
    final_summary: str      # 最终汇总
    messages: Annotated[list, add_messages]  # 用于给子图传初始消息

main_graph = StateGraph(MainState)


def entry_node(state: MainState) -> dict:
    """入口节点：准备给子图的初始消息"""
    print("\n[大图] 入口 — 准备分析任务")
    return {
        "messages": [
            HumanMessage(content="请做库存分析：查库存，识别不足商品，给补货建议")
        ]
    }


def after_stock(state: MainState) -> dict:
    """库存分析完成后，准备销售分析的消息"""
    print(f"[大图] 库存分析完成 — 报告长度 {len(state.get('stock_report', ''))} 字符")
    return {
        "messages": [
            HumanMessage(content="请做销售分析：查本月和上月数据，做对比，给优化建议")
        ]
    }


def summarizer(state: MainState) -> dict:
    """汇总节点：把两个子报告拼成综合报告"""
    stock = state.get("stock_report", "")
    sales = state.get("sales_report", "")

    # 用 LLM 汇总
    prompt = f"""请把以下两份分析报告汇总成一份综合业务报告。

## 库存分析报告
{stock}

## 销售分析报告
{sales}

输出格式：
1. 总体概况（2-3 句）
2. 库存关键发现
3. 销售关键发现
4. 综合建议（3 条）
"""

    r = llm.invoke([{"role": "user", "content": prompt}])
    return {"final_summary": r.content}


# ★ 关键：把子图编译后，当作节点加入大图
main_graph.add_node("entry", entry_node)
main_graph.add_node("stock_subgraph", stock_graph.compile())   # ← 整张子图作为一个节点！
main_graph.add_node("after_stock", after_stock)
main_graph.add_node("sales_subgraph", sales_graph.compile())   # ← 又一个子图节点
main_graph.add_node("summarizer", summarizer)

main_graph.set_entry_point("entry")
main_graph.add_edge("entry", "stock_subgraph")          # entry → 库存子 Agent
main_graph.add_edge("stock_subgraph", "after_stock")    # 库存完成 → 准备下一阶段
main_graph.add_edge("after_stock", "sales_subgraph")    # → 销售子 Agent
main_graph.add_edge("sales_subgraph", "summarizer")     # → 汇总
main_graph.add_edge("summarizer", END)

memory = MemorySaver()
app = main_graph.compile(checkpointer=memory)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 60)
    print("子图（Subgraph）示例")
    print("大图包含两个子 Agent：库存分析 + 销售分析")
    print("=" * 60)

    config = {"configurable": {"thread_id": "user-001"}}

    result = app.invoke(
        {
            "user_query": "全面分析当前业务状况",
            "stock_report": "",
            "sales_report": "",
            "final_summary": "",
            "messages": [],
        },
        config,
    )

    print(f"\n{'='*60}")
    print("最终综合报告")
    print(f"{'='*60}")
    print(result["final_summary"])
