"""
================================================================
 09 - 并行执行（一次调多个工具，同时执行）

 串行（之前）：                   并行（现在）：
 Agent 调 tool_a                  Agent 调 tool_a ─┐
 等结果                            Agent 调 tool_b ─┼─ 同时执行
 Agent 看结果，调 tool_b            Agent 调 tool_c ─┘
 等结果                            全部完成后 Agent 看汇总结果
 ...

 关键变化：工具节点里用线程池并发执行多个工具调用

 ================================================================
 运行：python 09-并行执行.py
================================================================
"""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

from typing import TypedDict, Literal, Annotated
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    final_answer: str

graph = StateGraph(AgentState)

from langchain_openai import ChatOpenAI

api_key = "sk-464b05ba1a6c4b98b3b88c059d7b24c9"
llm = ChatOpenAI(
    model="deepseek-v4-pro",
    api_key=api_key,
    base_url="https://api.deepseek.com",
    temperature=0.3,
)


# ================================================================
# 工具层：每个工具加延迟模拟"耗时操作"
# ================================================================

def query_stock(product_name: str) -> str:
    """查询单个商品库存（模拟 1 秒网络延迟）"""
    stocks = {
        "Type-C数据线": "Type-C数据线：库存80,安全库存100,日均30件,严重不足",
        "无线充电器": "无线充电器：库存45,安全库存80,日均15件,库存不足",
        "笔记本支架": "笔记本支架：库存60,安全库存60,日均8件,接近警戒线",
        "iPhone手机壳": "iPhone手机壳：库存520,安全库存100,日均35件,充足",
        "蓝牙耳机": "蓝牙耳机：库存210,安全库存50,日均10件,充足",
        "USB-C转换头": "USB-C转换头：库存55,安全库存60,日均12件,库存不足",
    }
    time.sleep(1)  # 模拟网络延迟
    for k, v in stocks.items():
        if product_name in k or k in product_name:
            return v
    return f"{product_name}：库存约150件"

def query_sales(period: str) -> str:
    """查询销售数据"""
    time.sleep(0.8)
    data = {
        "本月": "本月销售额12.8万,环比+8%。Top3:手机配件/电脑外设/智能家居",
        "上月": "上月销售额11.9万。Top3:手机配件/电脑外设/办公用品",
    }
    return data.get(period, f"暂无{period}数据")

def query_order(order_id: str) -> str:
    """查询订单"""
    time.sleep(0.8)
    orders = {
        "001": "订单001:已发货,SF123456,预计6月28日到达",
        "002": "订单002:正在拣货,预计今日发货",
    }
    return orders.get(order_id, f"未找到订单{order_id}")


TOOLS = [
    {"type": "function", "function": {"name": "query_stock", "description": "查单个商品库存", "parameters": {"type": "object", "properties": {"product_name": {"type": "string", "description": "商品名"}}, "required": ["product_name"]}}},
    {"type": "function", "function": {"name": "query_sales", "description": "查销售数据", "parameters": {"type": "object", "properties": {"period": {"type": "string", "description": "本月/上月"}}, "required": ["period"]}}},
    {"type": "function", "function": {"name": "query_order", "description": "查订单", "parameters": {"type": "object", "properties": {"order_id": {"type": "string", "description": "订单号"}}, "required": ["order_id"]}}},
]
TOOL_MAP = {"query_stock": query_stock, "query_sales": query_sales, "query_order": query_order}


SYSTEM_PROMPT = """你是业务助手。当用户需要查询多个商品时，在一次回复里同时列出所有 tool_calls（不用等第一个结果再调第二个）。系统会自动并行执行。

举例：用户说"查数据线、充电器、支架的库存"→ 你一次返回 3 个 query_stock tool_calls。"""


# ================================================================
# 框架层 - agent_node（不变）
# ================================================================

def agent_node(state: AgentState) -> dict:
    msgs = list(state["messages"])
    has_sys = any(hasattr(m, "type") and m.type == "system" for m in msgs if hasattr(m, "type"))
    if not has_sys:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + msgs

    r = llm.invoke(msgs, tools=TOOLS)
    tcs = getattr(r, "tool_calls", None) or []

    result = {"messages": [r]}
    if not tcs:
        result["final_answer"] = r.content
    return result


# ╔══════════════════════════════════════════════════════════════╗
# ║  ★ 并行执行：用线程池同时跑多个工具                         ║
# ╚══════════════════════════════════════════════════════════════╝

def tool_node(state: AgentState) -> dict:
    """
    工具执行节点。
    如果一个消息里有多个 tool_calls，用线程池同时执行。
    """
    last = state["messages"][-1]
    tcs = getattr(last, "tool_calls", None) or []

    if not tcs:
        return {"messages": []}

    # 只有 1 个工具调用 → 不用并行
    if len(tcs) == 1:
        tc = tcs[0]
        name = tc.get("name") or tc.get("function", {}).get("name", "")
        raw = tc.get("args") or tc.get("function", {}).get("arguments", "{}")
        args = raw if isinstance(raw, dict) else json.loads(raw)
        print(f"  [串行] {name}({args})")
        func = TOOL_MAP.get(name)
        result = func(**args) if func else f"Unknown: {name}"
        return {"messages": [ToolMessage(content=result, tool_call_id=tc["id"], name=name)]}

    # 多个工具调用 → 线程池并行执行
    print(f"\n  [并行] 开始同时执行 {len(tcs)} 个工具...")
    start = time.time()

    def execute_one(tc):
        """在线程里执行一个工具调用"""
        name = tc.get("name") or tc.get("function", {}).get("name", "")
        raw = tc.get("args") or tc.get("function", {}).get("arguments", "{}")
        args = raw if isinstance(raw, dict) else json.loads(raw)
        func = TOOL_MAP.get(name)
        result = func(**args) if func else f"Unknown: {name}"
        print(f"  [完成] {name}({args}) → {result[:60]}")
        return ToolMessage(content=result, tool_call_id=tc["id"], name=name)

    with ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(execute_one, tc) for tc in tcs]
        tool_messages = [f.result() for f in as_completed(futures)]

    elapsed = time.time() - start
    print(f"  [并行] {len(tcs)} 个工具完成，耗时 {elapsed:.1f} 秒")
    print(f"  [对比] 串行需要 {len(tcs)} 秒，并行只需 {elapsed:.1f} 秒\n")

    return {"messages": tool_messages}


def should_continue(state: AgentState) -> Literal["tool_node", END]:
    tcs = getattr(state["messages"][-1], "tool_calls", None) or []
    return "tool_node" if tcs else END


# ================================================================
# 组装图
# ================================================================

graph.add_node("agent", agent_node)
graph.add_node("tool_node", tool_node)
graph.set_entry_point("agent")
graph.add_conditional_edges("agent", should_continue, {"tool_node": "tool_node", END: END})
graph.add_edge("tool_node", "agent")

memory = MemorySaver()
app = graph.compile(checkpointer=memory)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 60)
    print("并行执行版 Agent（线程池）")
    print("=" * 60)

    config = {"configurable": {"thread_id": "user-001"}}

    tests = [
        "帮我查一下数据线、充电器、支架这三个商品的库存",
        "同时查本月销售额和订单001的状态",
    ]

    for test in tests:
        print(f"\n{'='*60}")
        print(f"[用户] {test}")
        print(f"{'='*60}")

        result = app.invoke(
            {"messages": [HumanMessage(content=test)]},
            config,
        )

        print(f"[Agent]\n{result['final_answer']}")
