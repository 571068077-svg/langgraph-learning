"""
================================================================
 08 - 人工确认（Human-in-the-Loop / interrupt）

 场景：Agent 要执行敏感操作时，暂停等用户点头。

 比如：
   Agent: "检测到库存不足，建议下单采购 70 件 Type-C 数据线，金额 560 元"
   你: "确认" → 执行
   你: "太多了，改成 40 件" → Agent 按你的修改重新执行

 ================================================================
 核心机制：LangGraph 的 interrupt()
 ================================================================

 正常循环：agent → tool → agent → tool → agent → END
 加了 interrupt：
   agent → tool → 执行到敏感节点时暂停 → 把状态交给你
                                           ↓
                                  你看结果，决定：确认 / 修改 / 取消
                                           ↓
                                  用 Command(resume=...) 继续

 ================================================================
 这一站要改的：
 1. tool_node 里加一个判断：哪些操作要暂停
 2. 用 interrupt() 暂停
 3. 交互循环里处理暂停状态，让用户确认后再继续

 图结构 → 不变
 agent_node / should_continue → 不变
 ================================================================

 运行：python 08-人工确认.py
================================================================
"""
import json, sys

from typing import TypedDict, Literal, Annotated
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command     # ← 新增：暂停 + 继续

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    final_answer: str

graph = StateGraph(AgentState)

from langchain_openai import ChatOpenAI

api_key = "sk-464b05ba1a6c4b98b3b88c059d7b24c9"
llm = ChatOpenAI(model="deepseek-v4-pro", api_key=api_key, base_url="https://api.deepseek.com", temperature=0.3)


# ================================================================
# 工具层：库存 + 采购（和 04 类似）
# ================================================================

def query_all_stocks() -> str:
    return "\n".join([
        "iPhone手机壳：库存520件，安全库存100件，状态: 充足",
        "Type-C数据线：库存80件，安全库存100件，状态: 严重不足",
        "蓝牙耳机：库存210件，安全库存50件，状态: 充足",
        "无线充电器：库存45件，安全库存80件，状态: 库存不足",
        "笔记本支架：库存60件，安全库存60件，状态: 接近警戒线",
        "USB-C转换头：库存55件，安全库存60件，状态: 库存不足",
    ])


def get_product_price(product_name: str) -> str:
    """查询商品单价"""
    prices = {
        "Type-C数据线": "8元/件",
        "无线充电器": "25元/件",
        "USB-C转换头": "12元/件",
        "笔记本支架": "35元/件",
        "iPhone手机壳": "15元/件",
        "蓝牙耳机": "45元/件",
    }
    for key, price in prices.items():
        if product_name in key or key in product_name:
            return f"{key}：单价 {price}"
    return f"{product_name}：单价约 20元/件"


# ╔══════════════════════════════════════════════════════════════╗
# ║  ★ 关键工具：create_purchase_order                          ║
# ║  这个操作"花钱"，所以需要用户确认                            ║
# ╚══════════════════════════════════════════════════════════════╝

def create_purchase_order(product_name: str, quantity: int, unit_price: float) -> str:
    """创建采购单（需要用户确认后才能执行）"""
    total = quantity * unit_price
    return (
        f"采购单已生成：\n"
        f"  商品：{product_name}\n"
        f"  数量：{quantity} 件\n"
        f"  单价：{unit_price} 元\n"
        f"  总金额：{total} 元\n"
        f"  状态：待发货"
    )


TOOLS = [
    {"type": "function", "function": {"name": "query_all_stocks", "description": "查询全部库存", "parameters": {"type": "object", "properties": {}, "required": []}}},
    {"type": "function", "function": {"name": "get_product_price", "description": "查询商品单价", "parameters": {"type": "object", "properties": {"product_name": {"type": "string", "description": "商品名"}}, "required": ["product_name"]}}},
    {"type": "function", "function": {"name": "create_purchase_order", "description": "创建采购单（需要人工确认！）", "parameters": {"type": "object", "properties": {"product_name": {"type": "string", "description": "商品名"}, "quantity": {"type": "integer", "description": "数量"}, "unit_price": {"type": "number", "description": "单价：元"}}, "required": ["product_name", "quantity", "unit_price"]}}},
]

TOOL_MAP = {
    "query_all_stocks": query_all_stocks,
    "get_product_price": get_product_price,
    "create_purchase_order": create_purchase_order,
}

# ╔══════════════════════════════════════════════════════════════╗
# ║  ★ 定义：哪些操作是"敏感操作"，需要暂停确认                 ║
# ╚══════════════════════════════════════════════════════════════╝

SENSITIVE_TOOLS = {"create_purchase_order"}  # 以后可以加更多


SYSTEM_PROMPT = """你是库存管理助手。

工具：
- query_all_stocks(): 查全部库存
- get_product_price(product_name): 查单价
- create_purchase_order(product_name, quantity, unit_price): 创建采购单（需人工确认）

规则：
1. 先查库存，识别不足的商品（库存 < 安全库存）
2. 再查单价
3. 先给出采购建议让用户确认，不要直接调 create_purchase_order
4. 用户明确说"确认""下单""执行"时，才调 create_purchase_order
5. 采购数量公式：采购量 = 安全库存 × 1.5 - 当前库存，向上取整"""


# ================================================================
# 框架层：agent_node（不变）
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
# ║  ★ tool_node 的变化：执行敏感工具前，先暂停                ║
# ╚══════════════════════════════════════════════════════════════╝

def tool_node(state: AgentState) -> dict:
    """执行工具。如果是敏感操作，先暂停让用户确认。"""
    last = state["messages"][-1]
    tcs = getattr(last, "tool_calls", None) or []
    tms = []

    for tc in tcs:
        name = tc.get("name") or tc.get("function", {}).get("name", "")
        raw = tc.get("args") or tc.get("function", {}).get("arguments", "{}")
        args = raw if isinstance(raw, dict) else json.loads(raw)

        # ┌─────────────────────────────────────────────────┐
        # │ ★ 核心逻辑：如果是敏感操作，暂停               │
        # └─────────────────────────────────────────────────┘
        if name in SENSITIVE_TOOLS:
            print(f"\n  ⏸  暂停！需要人工确认：{name}({args})")
            # interrupt() 会暂停图执行，把当前状态返回给调用方
            # 用户确认后，传入的 decision 会作为 interrupt 的返回值
            decision = interrupt(f"即将执行 {name}，参数：{args}")
            # decision 是用户返回的，比如 "确认" / "取消" / {"quantity": 40}
            if decision == "取消":
                tms.append(ToolMessage(
                    content=f"用户取消了 {name} 操作",
                    tool_call_id=tc["id"]
                ))
                continue
            elif isinstance(decision, dict):
                # 用户修改了参数 → 用修改后的参数
                args = decision
                print(f"  ✅ 用户修改了参数: {args}")

        # ┌─────────────────────────────────────────────────┐
        # │ 执行工具（和之前一样）                          │
        # └─────────────────────────────────────────────────┘
        print(f"  [Tool] {name}({args})")
        func = TOOL_MAP.get(name)
        result = func(**args) if func else f"Unknown: {name}"
        print(f"  [Result] {result[:120]}")
        tms.append(ToolMessage(content=result, tool_call_id=tc["id"]))

    return {"messages": tms}


def should_continue(state: AgentState) -> Literal["tool_node", END]:
    tcs = getattr(state["messages"][-1], "tool_calls", None) or []
    return "tool_node" if tcs else END


# ================================================================
# 组装图（和 07 一样，有 MemorySaver）
# ================================================================

graph.add_node("agent", agent_node)
graph.add_node("tool_node", tool_node)
graph.set_entry_point("agent")
graph.add_conditional_edges("agent", should_continue, {"tool_node": "tool_node", END: END})
graph.add_edge("tool_node", "agent")

memory = MemorySaver()
app = graph.compile(checkpointer=memory)


# ================================================================
# ★ 交互循环的变化：需要处理暂停状态
# ================================================================
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 60)
    print("人工确认版 Agent（敏感操作需你点头）")
    print("试试：帮我看看哪些库存不足，给个采购建议")
    print("=" * 60)

    thread_id = "user-001"
    config = {"configurable": {"thread_id": thread_id}}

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

        # ┌── 如果用户输入是"确认"/"取消"/修改参数 ──┐
        # │ 说明当前有暂停等待确认的操作               │
        # │ 用 Command(resume=...) 继续               │
        # └───────────────────────────────────────────┘
        if user_input in ("确认", "ok", "yes", "y"):
            resume_value = "确认"
        elif user_input.startswith("取消"):
            resume_value = "取消"
        elif user_input.startswith("{"):
            # 用户传了 JSON，比如 {"quantity": 40}
            try:
                resume_value = json.loads(user_input)
            except json.JSONDecodeError:
                resume_value = user_input
        else:
            resume_value = None

        if resume_value is not None:
            # 这是对暂停的响应 → 继续执行
            result = app.invoke(Command(resume=resume_value), config)
        else:
            # 这是新的对话 → 正常 invoke
            result = app.invoke(
                {"messages": [HumanMessage(content=user_input)]},
                config,
            )

        # 检查是否被暂停了
        if "__interrupt__" in result:
            interrupt_info = result["__interrupt__"][0]
            print(f"\n⏸  [暂停等待确认]")
            print(f"   操作: {interrupt_info.value}")
            print(f"   输入「确认」执行 / 输入「取消」放弃")
            print(f"   或输入修改后的参数，如：{{\"quantity\": 40}}")
        else:
            print(f"\n[Agent]\n{result.get('final_answer', '处理中...')}")
