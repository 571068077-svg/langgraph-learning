"""
================================================================
 04 - 库存采购 Agent（在 03 基础上新增查库存 + 采购建议能力）

 改动位置说明：
 ================================================================
 1. 新增工具: query_all_stocks()  — 一键查全部库存
 2. System Prompt 改了          — 增加"自动生成采购建议"的行为指令
 3. 其他全部不变                 — 图结构、节点、循环逻辑都沿用 03 的
 ================================================================

 运行：python 04-库存采购Agent.py
 试试输入：
   "帮我看一下哪些商品库存不足，给个采购建议"
 输入 quit 退出
================================================================
"""
import json, os, sys

# ================================================================
# 框架层（和 03 完全一样）
# ================================================================
from typing import TypedDict, Literal, Annotated
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    iteration_count: int
    final_answer: str

graph = StateGraph(AgentState)

# ================================================================
# LLM
# ================================================================
from langchain_openai import ChatOpenAI

api_key = "sk-464b05ba1a6c4b98b3b88c059d7b24c9"

llm = ChatOpenAI(
    model="deepseek-v4-pro",
    api_key=api_key,
    base_url="https://api.deepseek.com",
    temperature=0.3,
)


# ╔══════════════════════════════════════════════════════════════╗
# ║  工具层：5 个工具（4 个老的 + 1 个新的）                   ║
# ╚══════════════════════════════════════════════════════════════╝

# --- 原有工具 ---

def query_sales(period: str) -> str:
    """查询指定时段的销售数据"""
    data = {
        "本月": "本月销售额 12.8 万，环比增长 8%。Top3 品类：手机配件(3.2万)、电脑外设(2.8万)、智能家居(2.1万)",
        "上月": "上月销售额 11.9 万。Top3 品类：手机配件(3.1万)、电脑外设(2.5万)、办公用品(2.0万)",
        "本季度": "本季度销售额 36.5 万，同比增长 15%。月均 12.2 万，客单价 320 元",
    }
    return data.get(period, f"暂无 {period} 数据")

def query_order(order_id: str) -> str:
    """查询订单状态"""
    orders = {
        "001": "订单001：已发货，快递单号 SF123456，预计 6月28日 到达",
        "002": "订单002：正在仓库拣货中，预计今日发货",
        "003": "订单003：已签收，签收时间 6月20日",
    }
    return orders.get(order_id, f"未找到订单 {order_id}")

def query_stock(product_name: str) -> str:
    """查询单个商品库存"""
    stock = {
        "iPhone手机壳": "iPhone手机壳：当前库存 520 件，安全库存 100 件，日均销量 ~35 件，预计可支撑 15 天",
        "Type-C数据线": "Type-C数据线：当前库存 80 件，安全库存 100 件，日均销量 ~30 件，预计可支撑 2.7 天 ⚠️ 严重不足",
        "蓝牙耳机": "蓝牙耳机：当前库存 210 件，安全库存 50 件，日均销量 ~10 件，预计可支撑 21 天",
        "无线充电器": "无线充电器：当前库存 45 件，安全库存 80 件，日均销量 ~15 件，预计可支撑 3 天 ⚠️ 库存不足",
        "笔记本支架": "笔记本支架：当前库存 60 件，安全库存 60 件，日均销量 ~8 件，预计可支撑 7.5 天 ⚠️ 接近警戒线",
    }
    for key, val in stock.items():
        if product_name in key or key in product_name:
            return val
    return f"{product_name}：当前库存约 150 件（模拟数据）"

def create_return(order_id: str, reason: str = "用户申请退货") -> str:
    """创建退货工单"""
    ticket_id = f"TK-{abs(hash(order_id + reason)) % 10000:04d}"
    return f"退货工单已创建：工单号 {ticket_id}，订单 {order_id}，原因：{reason}"


# ═══════════════════════════════════════════════════════════════
# ★ 新增工具 5：一键查全部库存
# ═══════════════════════════════════════════════════════════════

def query_all_stocks() -> str:
    """查询所有商品的库存状态，返回完整库存列表"""
    all_stocks = [
        "iPhone手机壳：库存 520 件，安全库存 100 件，日均销量 35 件，可支撑 15 天，状态：充足",
        "Type-C数据线：库存 80 件，安全库存 100 件，日均销量 30 件，可支撑 2.7 天，状态：严重不足",
        "蓝牙耳机：库存 210 件，安全库存 50 件，日均销量 10 件，可支撑 21 天，状态：充足",
        "无线充电器：库存 45 件，安全库存 80 件，日均销量 15 件，可支撑 3 天，状态：库存不足",
        "笔记本支架：库存 60 件，安全库存 60 件，日均销量 8 件，可支撑 7.5 天，状态：接近警戒线",
        "iPad保护壳：库存 320 件，安全库存 120 件，日均销量 22 件，可支撑 14.5 天，状态：充足",
        "USB-C 转换头：库存 55 件，安全库存 60 件，日均销量 12 件，可支撑 4.6 天，状态：库存不足",
    ]
    return "\n".join(all_stocks)


# ---- 工具注册 ----
TOOLS = [
    {"type": "function", "function": {"name": "query_sales", "description": "查询指定时段的销售数据（本月/上月/本季度）", "parameters": {"type": "object", "properties": {"period": {"type": "string", "description": "时间段：本月、上月、本季度"}}, "required": ["period"]}}},
    {"type": "function", "function": {"name": "query_order", "description": "查询订单状态", "parameters": {"type": "object", "properties": {"order_id": {"type": "string", "description": "订单号"}}, "required": ["order_id"]}}},
    {"type": "function", "function": {"name": "query_stock", "description": "查询单个商品库存", "parameters": {"type": "object", "properties": {"product_name": {"type": "string", "description": "商品名称"}}, "required": ["product_name"]}}},
    {"type": "function", "function": {"name": "query_all_stocks", "description": "查询全部商品库存状态，返回完整库存列表（库存量、安全库存、日均销量、可支撑天数、状态）", "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {"name": "create_return", "description": "创建退货工单", "parameters": {"type": "object", "properties": {"order_id": {"type": "string", "description": "订单号"}, "reason": {"type": "string", "description": "退货原因"}}, "required": ["order_id", "reason"]}}},
]

TOOL_MAP = {
    "query_sales": query_sales,
    "query_order": query_order,
    "query_stock": query_stock,
    "query_all_stocks": query_all_stocks,
    "create_return": create_return,
}


# ╔══════════════════════════════════════════════════════════════╗
# ║  ★ System Prompt 改了：增加"自动采购建议"的行为指令       ║
# ╚══════════════════════════════════════════════════════════════╝

SYSTEM_PROMPT = """你是一个智能业务助手，兼具库存管理和采购规划能力。你可以使用以下工具：

可用工具：
- query_sales(period): 查询销售数据，了解哪些品类在增长
- query_order(order_id): 查询订单状态
- query_stock(product_name): 查询单个商品的库存详情
- query_all_stocks(): 一键查询全部商品库存状态
- create_return(order_id, reason): 创建退货工单

工作方式：
1. 理解用户的任务，拆成需要查询的步骤
2. 主动调用合适的工具获取信息
3. 如果信息不够，继续调用工具补充
4. 收集完所有信息后，给出完整分析

★ 库存采购规则（重要！）：
当你完成库存查询后，必须主动做以下判断——
- 识别库存不足的商品（库存低于安全库存，或支撑天数 < 7 天）
- 给出采购建议：每个不足的商品建议采购数量 = (安全库存 × 1.5 - 当前库存)，向上取整
- 预估采购总金额（假设单价：数据线 8 元、充电器 25 元、支架 35 元、转换头 12 元，其他 20 元）
- 标注采购优先级：支撑天数越少的越优先

输出采购计划时用表格格式，按优先级排序。

注意：
- 如果用户问的是库存/采购相关，使用 query_all_stocks 一次性获取全部数据
- 如果用户问的是其他问题（订单、退货等），按需调用对应工具即可
- 不要在不需要的时候强行调用工具
"""


# ================================================================
# 框架层：agent_node + tool_node + should_continue（完全沿用 03）
# ================================================================

def agent_node(state: AgentState) -> dict:
    messages = state["messages"]
    if not any(m.type == "system" for m in messages if hasattr(m, "type")):
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + list(messages)

    response = llm.invoke(messages, tools=TOOLS)
    tool_calls = getattr(response, "tool_calls", None) or []

    if tool_calls:
        return {"messages": [response]}
    else:
        return {"messages": [response], "final_answer": response.content}


def tool_node(state: AgentState) -> dict:
    messages = list(state["messages"])
    last_message = messages[-1]
    tool_calls = getattr(last_message, "tool_calls", None) or []
    tool_messages = []

    for tc in tool_calls:
        func_name = tc.get("name") or tc.get("function", {}).get("name", "")
        raw_args = tc.get("args") or tc.get("function", {}).get("arguments", "{}")
        func_args = raw_args if isinstance(raw_args, dict) else json.loads(raw_args)

        print(f"  [工具] {func_name}({func_args})")

        tool_func = TOOL_MAP.get(func_name)
        if tool_func:
            result = tool_func(**func_args)
        else:
            result = f"未知工具: {func_name}"

        print(f"  [结果] {result[:100]}...")
        tool_messages.append(ToolMessage(content=result, tool_call_id=tc["id"]))

    return {"messages": tool_messages}


def should_continue(state: AgentState) -> Literal["tool_node", END]:
    last_message = state["messages"][-1]
    if state.get("iteration_count", 0) >= 10:
        print("  [安全阀] 达到最大循环次数")
        return END
    tool_calls = getattr(last_message, "tool_calls", None) or []
    return "tool_node" if tool_calls else END


# ================================================================
# 组装图（和 03 一模一样）
# ================================================================

graph.add_node("agent", agent_node)
graph.add_node("tool_node", tool_node)
graph.set_entry_point("agent")
graph.add_conditional_edges("agent", should_continue, {"tool_node": "tool_node", END: END})
graph.add_edge("tool_node", "agent")
app = graph.compile()


# ================================================================
# 交互式运行
# ================================================================
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 60)
    print("库存采购 Agent (Agentic Loop)")
    print("工具: 销售查询 | 订单查询 | 单商品库存 | 全量库存 | 退货")
    print("输入 quit 退出")
    print("=" * 60)
    print()
    print("试试: 帮我看看哪些商品库存不足，给个采购建议")
    print()

    while True:
        try:
            user_input = input("\n[你]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break
        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "退出", "q"):
            print("再见！")
            break

        print(f"\n{'='*60}")
        print(f"[任务] {user_input}")
        print(f"{'='*60}")

        result = app.invoke({
            "messages": [HumanMessage(content=user_input)],
            "iteration_count": 0,
            "final_answer": "",
        })

        print(f"\n[Agent 回复]\n{result['final_answer']}")
