"""
══════════════════════════════════════════════════════════════
  LangGraph 框架 vs 业务逻辑 — 一眼看穿的对照版
══════════════════════════════════════════════════════════════

学习目标：读完这个文件，你就能指着代码说
         "这一段是 LangGraph 框架的固定写法，那一段是我自己的业务逻辑"

运行方式：终端执行 python 01-框架vs业务逻辑.py
"""

import os

# ╔══════════════════════════════════════════════════════════════╗
# ║  第一部分：框架层 — LangGraph 规定你怎么写，写法基本固定   ║
# ╚══════════════════════════════════════════════════════════════╝

from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END          # ← 这俩是框架的核心：图的容器 + 结束标记
from langchain_core.messages import HumanMessage     # ← 框架规定的消息格式

# ── ① 定义状态（State）─────────────────────────────────────────
# 这是「框架规定」的写法：必须用 TypedDict，字段可以自定义
# ───────────────────────────────────────────────────────────────
class AgentState(TypedDict):          # ← TypedDict 是框架要求的写法
    user_input: str                   # ← 下面这些字段是你按需定义的
    route: str
    final_answer: str

# ── ② 创建图 ───────────────────────────────────────────────────
# 这是「框架规定」的写法，每个 LangGraph 项目都一样
# ───────────────────────────────────────────────────────────────
graph = StateGraph(AgentState)        # ← 告诉框架：我的状态结构长这样


# ╔══════════════════════════════════════════════════════════════╗
# ║  第二部分：业务逻辑层 — 你定义"每个节点干什么"             ║
# ╚══════════════════════════════════════════════════════════════╝

# ── ③ 节点函数：路由决策 ──────────────────────────────────────
# 这个函数的「签名和返回值格式」是框架要求的，
# 但「里面怎么判断」是你自己的业务逻辑
# ───────────────────────────────────────────────────────────────
def router(state: AgentState) -> AgentState:
    """根据用户输入判断该走哪个 Agent"""
    # ┌────────────── 以下是你自己的业务逻辑 ──────────────┐
    text = state["user_input"]
    if "数据" in text or "统计" in text:
        route = "data_agent"
    elif "怎么" in text or "如何" in text:
        route = "qa_agent"
    else:
        route = "service_agent"
    # └────────────────────────────────────────────────────┘
    return {"route": route}           # ← 返回字典是框架要求的

# ── ③ 节点函数：客服 Agent ────────────────────────────────────
def service_agent(state: AgentState) -> AgentState:
    # ┌── 业务逻辑 ──────────────────────────────────────┐
    answer = f"[客服] 收到您的问题：{state['user_input']}，已为您转接人工"
    # └──────────────────────────────────────────────────┘
    return {"final_answer": answer}

# ── ③ 节点函数：数据 Agent ────────────────────────────────────
def data_agent(state: AgentState) -> AgentState:
    answer = f"[数据分析] 查询中… 您问的是：{state['user_input']}"
    return {"final_answer": answer}

# ── ③ 节点函数：知识问答 Agent ─────────────────────────────────
def qa_agent(state: AgentState) -> AgentState:
    answer = f"[知识问答] 正在检索知识库，问题：{state['user_input']}"
    return {"final_answer": answer}


# ╔══════════════════════════════════════════════════════════════╗
# ║  第三部分：回到框架层 — 把节点"注册"到图里，编排流程      ║
# ╚══════════════════════════════════════════════════════════════╝

# ── ④ 添加节点 ────────────────────────────────────────────────
# add_node("图中叫这个名字", 对应的函数)
graph.add_node("router", router)          # ← add_node 是框架方法
graph.add_node("service_agent", service_agent)
graph.add_node("data_agent", data_agent)
graph.add_node("qa_agent", qa_agent)

# ── ⑤ 设置入口 ────────────────────────────────────────────────
graph.set_entry_point("router")           # ← 框架方法：从哪个节点开始

# ── ⑥ 条件分支（核心！）───────────────────────────────────────
# 这是 LangGraph 最重要的框架特性：
# 根据 router 的输出，自动走到不同的 Agent
def decide_route(state: AgentState) -> Literal["service_agent", "data_agent", "qa_agent"]:
    # ┌── 业务逻辑：读状态，返回下一个节点名 ────────────┐
    return state["route"]
    # └──────────────────────────────────────────────────┘

graph.add_conditional_edges(
    "router",           # ← 从哪个节点出发
    decide_route,       # ← 用哪个函数做判断
    {                   # ← 映射表：函数的返回值 → 下一个节点
        "service_agent": "service_agent",
        "data_agent": "data_agent",
        "qa_agent": "qa_agent",
    }
)

# ── ⑦ 所有 Agent 执行完后，结束 ───────────────────────────────
graph.add_edge("service_agent", END)      # ← END 是框架常量
graph.add_edge("data_agent", END)
graph.add_edge("qa_agent", END)

# ── ⑧ 编译 — 框架的"打包"步骤，必须调用 ──────────────────────
app = graph.compile()                     # ← 框架方法：把图变成可执行的 app


# ╔══════════════════════════════════════════════════════════════╗
# ║  第四部分：运行测试                                         ║
# ╚══════════════════════════════════════════════════════════════╝

if __name__ == "__main__":
    test_inputs = [
        "我想查这个月的销售数据",
        "Python怎么读取Excel文件",
        "我要退货",
    ]

    for user_input in test_inputs:
        result = app.invoke({"user_input": user_input})   # ← invoke 是框架方法
        print(f"输入: {user_input}")
        print(f"路由: {result['route']}")
        print(f"回复: {result['final_answer']}")
        print("-" * 50)


# ╔══════════════════════════════════════════════════════════════╗
# ║  框架语法速查（所有 LangGraph 项目都一样）                  ║
# ╠══════════════════════════════════════════════════════════════╣
# ║                                                              ║
# ║  StateGraph(YourState)  →  创建图，绑定你的状态结构          ║
# ║  graph.add_node()       →  注册一个节点（处理步骤）          ║
# ║  graph.add_edge()       →  固定连线 A → B                    ║
# ║  graph.add_conditional_edges() → 条件分支 A → B/C/D          ║
# ║  graph.set_entry_point() →  指定起点                        ║
# ║  graph.compile()        →  编译为可执行 App                  ║
# ║  app.invoke(state)      →  运行图，输入初始状态              ║
# ║  END                    →  终止标记                           ║
# ║                                                              ║
# ╚══════════════════════════════════════════════════════════════╝
