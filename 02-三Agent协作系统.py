"""
================================================================
 三 Agent 协作系统 — 对应 Dify 多 Agent 项目的 LangGraph 版

 你的 Dify 项目                    LangGraph 翻译后
 =============================================================
 入口 -> 意图识别                  router 节点
   |-> 客服 Agent                   |-> service_agent 节点
   |-> 数据 Agent                   |-> data_agent 节点
   |-> 知识问答 Agent                |-> qa_agent 节点
 汇总 -> 输出给用户                  finalizer 节点

 运行：python 02-三Agent协作系统.py
 输入问题，输入 quit 退出
================================================================
"""
import json, os, sys

# ================================================================
# 第一部分：框架固定写法（所有 LangGraph 项目都一样）
# ================================================================

from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END

# ---- State 定义：声明节点之间传递什么数据 ----
class AgentState(TypedDict):
    user_input: str       # 用户原始输入
    route: str            # 路由结果（哪个 Agent 处理）
    agent_results: dict   # 各 Agent 的执行结果
    final_answer: str     # 最终回复

# ---- 创建图 ----
graph = StateGraph(AgentState)


# ================================================================
# 第二部分：LLM 配置 — 接 DeepSeek
# ================================================================
from langchain_openai import ChatOpenAI

api_key = "sk-464b05ba1a6c4b98b3b88c059d7b24c9"

llm = ChatOpenAI(
    model="deepseek-v4-pro",
    api_key="sk-464b05ba1a6c4b98b3b88c059d7b24c9",
    base_url="https://api.deepseek.com",
    temperature=0.3,
)


# ================================================================
# 第三部分：业务逻辑 —— 定义每个节点"干什么"
# ================================================================

# ---- Router：意图识别（对应 Dify 里的条件判断节点）----
ROUTER_PROMPT = """你是一个意图分类器。根据用户输入，判断应该交给哪个 Agent 处理。

分类规则：
- 涉及数据查询、销售统计、报表、排行 -> data_agent
- 涉及退货、退款、投诉、订单 -> service_agent
- 涉及知识问答、使用方法、政策咨询 -> qa_agent

只返回 agent 名称，不要解释。
选项：data_agent / service_agent / qa_agent

用户输入：{user_input}"""

def router(state: AgentState) -> dict:
    """路由节点：判断用户意图"""
    prompt = ROUTER_PROMPT.format(user_input=state["user_input"])
    response = llm.invoke([{"role": "user", "content": prompt}])
    route = response.content.strip().lower()

    # 兜底：LLM 输出不规范时用关键词
    if route not in ["data_agent", "service_agent", "qa_agent"]:
        text = state["user_input"]
        if any(w in text for w in ["数据", "统计", "多少", "排行"]):
            route = "data_agent"
        elif any(w in text for w in ["退货", "退款", "投诉", "订单"]):
            route = "service_agent"
        else:
            route = "qa_agent"

    print(f"  [路由] -> {route}")
    return {"route": route}


# ---- 客服 Agent ----
SERVICE_PROMPT = """你是客服助手。职责：处理退货、退款、订单查询、投诉。

回复要求：简洁、有同理心、给出明确操作指引。需要查订单时询问订单号。"""

def service_agent(state: AgentState) -> dict:
    """客服 Agent"""
    msgs = [
        {"role": "system", "content": SERVICE_PROMPT},
        {"role": "user", "content": state["user_input"]},
    ]
    r = llm.invoke(msgs)
    return {"agent_results": {"service": r.content}}


# ---- 数据分析 Agent ----
DATA_PROMPT = """你是数据分析助手。当前数据库中有以下真实数据：

本月销售：12.8万，环比增长8%，Top品类：手机配件/电脑外设/智能家居
热销排行：iPhone手机壳(3200件)、Type-C数据线(2800件)、蓝牙耳机(2100件)

请基于以上数据回答用户问题。回复要结构化，给结论不只给数字。"""

def data_agent(state: AgentState) -> dict:
    """数据分析 Agent"""
    msgs = [
        {"role": "system", "content": DATA_PROMPT},
        {"role": "user", "content": state["user_input"]},
    ]
    r = llm.invoke(msgs)
    return {"agent_results": {"data": r.content}}


# ---- 知识问答 Agent ----
QA_PROMPT = """你是知识问答助手。可回答以下类型的知识：

- 技术问题（Python、数据分析等）
- 政策咨询（退货政策、发货时间、会员权益）
- 使用指南

不确定时诚实告知，建议咨询人工客服。"""

def qa_agent(state: AgentState) -> dict:
    """知识问答 Agent"""
    msgs = [
        {"role": "system", "content": QA_PROMPT},
        {"role": "user", "content": state["user_input"]},
    ]
    r = llm.invoke(msgs)
    return {"agent_results": {"qa": r.content}}


# ---- Finalizer：汇总输出 ----
def finalizer(state: AgentState) -> dict:
    """从执行结果中取出对应 Agent 的回复"""
    route = state["route"]
    results = state.get("agent_results", {})

    route_map = {
        "service_agent": "service",
        "data_agent": "data",
        "qa_agent": "qa",
    }
    key = route_map.get(route, "")
    answer = results.get(key, "处理中，请稍候...")

    return {"final_answer": answer}


# ================================================================
# 第四部分：框架固定写法 —— 组装图
# ================================================================

# 1. 注册节点
graph.add_node("router", router)
graph.add_node("service_agent", service_agent)
graph.add_node("data_agent", data_agent)
graph.add_node("qa_agent", qa_agent)
graph.add_node("finalizer", finalizer)

# 2. 设置入口
graph.set_entry_point("router")

# 3. 条件分支：router -> 三个 Agent 之一
def decide_route(state: AgentState) -> Literal["service_agent", "data_agent", "qa_agent"]:
    return state["route"]

graph.add_conditional_edges("router", decide_route, {
    "service_agent": "service_agent",
    "data_agent": "data_agent",
    "qa_agent": "qa_agent",
})

# 4. 所有 Agent 都流向 finalizer
graph.add_edge("service_agent", "finalizer")
graph.add_edge("data_agent", "finalizer")
graph.add_edge("qa_agent", "finalizer")

# 5. finalizer 结束
graph.add_edge("finalizer", END)

# 6. 编译
app = graph.compile()


# ================================================================
# 第五部分：交互式运行
# ================================================================
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 50)
    print("三 Agent 协作系统")
    print("客服 | 数据分析 | 知识问答")
    print("输入 quit 退出")
    print("=" * 50)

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

        result = app.invoke({
            "user_input": user_input,
            "route": "",
            "agent_results": {},
            "final_answer": "",
        })

        print(f"[Agent]: {result['final_answer']}")
