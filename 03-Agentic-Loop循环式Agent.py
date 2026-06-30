"""
================================================================
 模式 3：Agentic Loop（循环式 Agent）— 业界"真正的 Agent"

 和模式 1 的核心区别：
 ================================================================
 模式 1（你之前的）：                    模式 3（这个）：
 ┌──────────┐                           ┌──────────────────┐
 │ 用户问题  │                           │ 用户给一个任务     │
 │   ↓      │                           │   ↓              │
 │ 判断类型  │  ← 规则/路由决定           │ Agent 自己思考    │
 │  / | \   │                           │   ↓              │
 │ 专人处理  │  ← 不同的 Agent 节点       │ 调用工具获取信息   │ ← Agent 决定调哪个
 │   ↓      │                           │   ↓              │
 │ 输出结果  │                           │ 看结果，够了吗？    │ ← Agent 自己判断
 └──────────┘                           │   ├ 不够 → 循环    │
                                         │   └ 够了 → 输出   │
 重点：人在编排，Agent 是被动的             └──────────────────┘
                                         重点：Agent 自己决定下一步
 ================================================================

 运行：python 03-Agentic-Loop循环式Agent.py
 输入一个需要多步操作的任务，比如：
   "帮我查一下这个月销售额，然后根据数据给三个优化建议"
   "查订单001的状态，如果已发货，估算到达时间"
 输入 quit 退出
================================================================
"""
import json, os

# ================================================================
# 框架层：和之前一样的状态图骨架
# ================================================================
from typing import TypedDict, Literal, Annotated
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage

# ---- State：这次用 messages 列表承载完整对话历史 ----
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]  # 对话历史（框架提供的累加器）
    iteration_count: int                      # 循环计数（防止死循环）
    final_answer: str                         # 最终输出

graph = StateGraph(AgentState)


# ================================================================
# 业务层：LLM + 工具配置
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
# ║  业务层：定义工具（Agent 可以调用的"手"）                   ║
# ║  这些是 Agent 的能力边界，类比 Claude Code 里的             ║
# ║  Read / Write / Bash / WebSearch 工具                      ║
# ╚══════════════════════════════════════════════════════════════╝

# 工具 1：查销售数据
def query_sales(period: str) -> str:
    """查询指定时段的销售数据。period 可以是：本月、上月、本季度"""
    data = {
        "本月": "本月销售额 12.8 万，环比增长 8%。Top3 品类：手机配件(3.2万)、电脑外设(2.8万)、智能家居(2.1万)",
        "上月": "上月销售额 11.9 万。Top3 品类：手机配件(3.1万)、电脑外设(2.5万)、办公用品(2.0万)",
        "本季度": "本季度销售额 36.5 万，同比增长 15%。月均 12.2 万，客单价 320 元",
    }
    return data.get(period, f"暂无 {period} 数据")

# 工具 2：查订单
def query_order(order_id: str) -> str:
    """查询订单状态。order_id：订单号"""
    orders = {
        "001": "订单001：已发货，快递单号 SF123456，预计 6月28日 到达",
        "002": "订单002：正在仓库拣货中，预计今日发货",
        "003": "订单003：已签收，签收时间 6月20日",
    }
    return orders.get(order_id, f"未找到订单 {order_id}")

# 工具 3：查库存
def query_stock(product_name: str) -> str:
    """查询商品库存。product_name：商品名称"""
    stock = {
        "iPhone手机壳": "iPhone手机壳：当前库存 520 件，安全库存 100 件，状态正常",
        "Type-C数据线": "Type-C数据线：当前库存 80 件，安全库存 100 件，⚠️ 库存不足，建议补货",
        "蓝牙耳机": "蓝牙耳机：当前库存 210 件，安全库存 50 件，状态正常",
    }
    # 模糊匹配
    for key, val in stock.items():
        if product_name in key or key in product_name:
            return val
    return f"{product_name}：当前库存约 150 件（模拟数据）"

# 工具 4：创建退货工单
def create_return(order_id: str, reason: str = "用户申请退货") -> str:
    """创建退货工单。order_id：订单号，reason：退货原因"""
    ticket_id = f"TK-{abs(hash(order_id + reason)) % 10000:04d}"
    return f"退货工单已创建：工单号 {ticket_id}，订单 {order_id}，原因：{reason}"


# ---- 把工具注册为 Agent 可调用的格式 ----
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "query_sales",
            "description": "查询指定时段的销售数据",
            "parameters": {
                "type": "object",
                "properties": {
                    "period": {"type": "string", "description": "时间段：本月、上月、本季度"}
                },
                "required": ["period"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "query_order",
            "description": "查询订单状态",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "订单号"}
                },
                "required": ["order_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "query_stock",
            "description": "查询商品库存",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_name": {"type": "string", "description": "商品名称"}
                },
                "required": ["product_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "create_return",
            "description": "创建退货工单",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "订单号"},
                    "reason": {"type": "string", "description": "退货原因"}
                },
                "required": ["order_id", "reason"]
            }
        }
    },
]

# 工具执行映射表
TOOL_MAP = {
    "query_sales": query_sales,
    "query_order": query_order,
    "query_stock": query_stock,
    "create_return": create_return,
}


# ╔══════════════════════════════════════════════════════════════╗
# ║  业务层：Agent 系统提示词（定义 Agent 的"人格"和行为边界） ║
# ╚══════════════════════════════════════════════════════════════╝

SYSTEM_PROMPT = """你是一个智能业务助手。你可以使用以下工具来完成用户的任务：

可用工具：
- query_sales(period): 查询销售数据，period 可选：本月、上月、本季度
- query_order(order_id): 查询订单状态
- query_stock(product_name): 查询商品库存
- create_return(order_id, reason): 创建退货工单

工作方式：
1. 理解用户的任务，把它拆成需要查询的步骤
2. 调用工具获取需要的信息
3. 如果一次查询不够，继续调用工具
4. 收集完所有信息后，给出完整的分析和建议

注意：
- 用户可能给的是一个"任务"而不是"问题"，你需要主动调用工具
- 如果用户只问了一个简单问题，用工具查完直接回答即可
- 不要在不需要的时候强行调用工具
"""


# ================================================================
# 框架层：两个核心节点
# ================================================================

def agent_node(state: AgentState) -> dict:
    """
    Agent 节点：LLM 思考 + 决定是否调用工具

    这是整个循环的核心。每次进入这个节点，Agent 会：
    1. 看当前的对话历史
    2. 决定：调用工具？还是直接输出答案？
    """
    messages = state["messages"]

    # 如果没有 system prompt，加上
    if not any(m.type == "system" for m in messages if hasattr(m, "type")):
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + list(messages)

    response = llm.invoke(messages, tools=TOOLS)

    # 检查 LLM 是否想调用工具
    tool_calls = getattr(response, "tool_calls", None) or []

    if tool_calls:
        # LLM 想调用工具 → 返回工具调用请求
        return {"messages": [response]}
    else:
        # LLM 直接输出答案 → 任务完成
        return {
            "messages": [response],
            "final_answer": response.content,
        }


def tool_node(state: AgentState) -> dict:
    """
    工具执行节点：执行 Agent 请求的工具调用，把结果写回对话

    这个节点不思考，只管执行。执行完的结果塞回 messages，
    然后自动回到 agent_node 让 Agent 看结果再决定。
    """
    messages = list(state["messages"])
    last_message = messages[-1]

    tool_calls = getattr(last_message, "tool_calls", None) or []
    tool_messages = []

    for tc in tool_calls:
        # 兼容两种格式：
        # DeepSeek: {"name": "...", "args": {...}, "id": "..."}
        # OpenAI:   {"function": {"name": "...", "arguments": "..."}, "id": "..."}
        func_name = tc.get("name") or tc.get("function", {}).get("name", "")
        raw_args = tc.get("args") or tc.get("function", {}).get("arguments", "{}")
        func_args = raw_args if isinstance(raw_args, dict) else json.loads(raw_args)

        print(f"  [工具调用] {func_name}({func_args})")

        # 执行工具
        tool_func = TOOL_MAP.get(func_name)
        if tool_func:
            result = tool_func(**func_args)
        else:
            result = f"未知工具: {func_name}"

        print(f"  [工具结果] {result[:80]}...")

        tool_messages.append(
            ToolMessage(content=result, tool_call_id=tc["id"])
        )

    return {"messages": tool_messages}


# ================================================================
# 框架层：条件路由 — Agent 自己决定：继续还是结束？（核心！）
# ================================================================

def should_continue(state: AgentState) -> Literal["tool_node", END]:
    """
    判断下一步：继续执行工具？还是结束？

    这是 Agentic Loop 的"大脑"——
    不是代码规定的路由，而是根据 LLM 的输出动态决定
    """
    messages = state["messages"]
    last_message = messages[-1]

    # 安全阀：超过 10 轮强制停止
    if state.get("iteration_count", 0) >= 10:
        print("  [安全阀] 达到最大循环次数，强制结束")
        return END

    # 检查 LLM 是否想调用工具
    tool_calls = getattr(last_message, "tool_calls", None) or []

    if tool_calls:
        return "tool_node"   # 有工具要调 → 进入 tool_node
    else:
        return END            # 没有工具要调 → 结束



# ================================================================
# 框架层：组装图
# ================================================================

graph.add_node("agent", agent_node)
graph.add_node("tool_node", tool_node)

graph.set_entry_point("agent")

# 这是最关键的一行：Agent 输出后，自己决定下一条路
graph.add_conditional_edges(
    "agent",
    should_continue,
    {
        "tool_node": "tool_node",
        END: END,
    }
)

# 工具执行完，总是回到 agent（让 Agent 看结果）
graph.add_edge("tool_node", "agent")

app = graph.compile()


# ================================================================
# 交互式运行
# ================================================================
if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 60)
    print("Agentic Loop — 循环式 Agent")
    print("Agent 有自己的工具，可以自己决定调什么、调几次")
    print("输入 quit 退出")
    print("=" * 60)
    print()
    print("试试这些任务：")
    print("  1. 查本月销售数据，然后给我三个优化建议")
    print("  2. 查一下订单001的状态，如果已发货告诉我大概什么时候到")
    print("  3. iPhone手机壳库存还够吗？不够的话建议补多少")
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

        print(f"\n[Agent 最终回复]\n{result['final_answer']}")
