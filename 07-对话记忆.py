"""
================================================================
 07 - 对话记忆（MemorySaver / Checkpoint）

 问题：之前的 Agent 每次 invoke 都是"失忆"的

 用户: "推荐粤菜"     → Agent 推荐了白切鸡、清蒸鲈鱼...
 用户: "第一道怎么做？" → Agent: "什么第一道？" ← 不记得了！

 解决方案：LangGraph 的 MemorySaver（检查点机制）

 原理（一句话）：
 每次 invoke 完，LangGraph 把整个 state 存下来。
 下一次 invoke 带着同一个 thread_id，自动恢复上次的 state。
 效果就是：Agent 记得上一轮聊了什么。

 ================================================================
 改变的只有两样东西：
 1. 创建 MemorySaver
 2. compile 时传进去：graph.compile(checkpointer=memory)
 3. invoke 时传 thread_id：app.invoke(..., {"configurable": {"thread_id": "user-123"}})

 图结构、工具、System Prompt → 全都不变
 ================================================================

 运行：python 07-对话记忆.py
 试试连续对话：
   "推荐几道粤菜"
   "第一道怎么做？"     ← Agent 能记住"第一道"是上一轮推荐的
   "换换口味，推荐川菜"  ← Agent 能记住之前聊过粤菜

 输入 quit 退出
================================================================
"""
import json, sys

from typing import TypedDict, Literal, Annotated
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver   # ← 新增：记忆组件
from langchain_core.messages import HumanMessage, ToolMessage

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
# 工具层（和 05 一样，菜谱相关）
# ================================================================

RECIPE_DB = {
    "粤菜": [
        {"name": "白切鸡", "time": 40, "method": "煮", "taste": "清淡"},
        {"name": "清蒸鲈鱼", "time": 25, "method": "蒸", "taste": "清淡"},
        {"name": "干炒牛河", "time": 15, "method": "炒", "taste": "咸香"},
        {"name": "白灼虾", "time": 10, "method": "煮", "taste": "清淡"},
        {"name": "煲仔饭", "time": 35, "method": "煲", "taste": "咸香"},
    ],
    "川菜": [
        {"name": "麻婆豆腐", "time": 15, "method": "炒", "taste": "麻辣"},
        {"name": "宫保鸡丁", "time": 20, "method": "炒", "taste": "麻辣"},
        {"name": "回锅肉", "time": 25, "method": "炒", "taste": "麻辣"},
        {"name": "水煮鱼", "time": 35, "method": "煮", "taste": "麻辣"},
        {"name": "鱼香肉丝", "time": 20, "method": "炒", "taste": "酸甜微辣"},
    ],
    "湘菜": [
        {"name": "剁椒鱼头", "time": 35, "method": "蒸", "taste": "辣"},
        {"name": "辣椒炒肉", "time": 15, "method": "炒", "taste": "辣"},
        {"name": "小炒黄牛肉", "time": 20, "method": "炒", "taste": "辣"},
        {"name": "酸豆角炒肉末", "time": 12, "method": "炒", "taste": "酸辣"},
    ],
}

def search_recipes(cuisine: str = "", keyword: str = "") -> str:
    """搜索菜谱"""
    candidates = []
    if cuisine and cuisine in RECIPE_DB:
        candidates = RECIPE_DB[cuisine]
    else:
        for cuis, recipes in RECIPE_DB.items():
            candidates.extend([{**r, "cuisine": cuis} for r in recipes])

    if keyword:
        kw = keyword.lower()
        candidates = [
            r for r in candidates
            if kw in r["name"] or kw in r["taste"]
            or any(kw in ing for ing in r.get("ingredients", []))
        ]

    if not candidates:
        return f"未找到匹配的菜谱。cuisine={cuisine}, keyword={keyword}"

    lines = [f"--- {cuisine or '全部菜系'} 菜谱 ---"]
    for i, r in enumerate(candidates[:8], 1):
        cu_tag = f"[{r.get('cuisine', '')}] " if "cuisine" in r else ""
        lines.append(f"{i}. {cu_tag}{r['name']} | {r['time']}分钟 | {r['method']} | 口味:{r['taste']}")
    return "\n".join(lines)


def get_recipe_detail(recipe_name: str) -> str:
    """获取某道菜的做法"""
    steps_db = {
        "白切鸡": "1. 鸡洗净，水开浸煮15分钟，关火焖10分钟\n2. 捞出过冰水，斩件\n3. 姜葱切末淋热油，加酱油做蘸料",
        "清蒸鲈鱼": "1. 鲈鱼洗净划刀，铺姜片葱段\n2. 水开蒸8分钟，倒掉汁水\n3. 淋蒸鱼豉油，铺葱丝，淋热油",
        "麻婆豆腐": "1. 豆腐切块焯水\n2. 炒牛肉末，加豆瓣酱出红油\n3. 加水和豆腐煮5分钟，勾芡撒花椒粉",
        "辣椒炒肉": "1. 猪肉切片，青椒切块\n2. 热油爆香蒜，下肉片煸出油\n3. 加青椒大火翻炒2分钟，调味出锅",
    }
    for name, steps in steps_db.items():
        if recipe_name in name:
            for cuisine, recipes in RECIPE_DB.items():
                for r in recipes:
                    if r["name"] == name:
                        return f"【{r['name']}】{r['time']}分钟 | {r['method']} | {r['taste']}\n\n做法：\n{steps}"
    return f"未找到「{recipe_name}」做法（数据库中暂无此菜的详细步骤）"


TOOLS = [
    {"type": "function", "function": {"name": "search_recipes", "description": "搜索菜谱。cuisine: 粤菜/川菜/湘菜。keyword: 口味或食材关键词", "parameters": {"type": "object", "properties": {"cuisine": {"type": "string", "description": "菜系"}, "keyword": {"type": "string", "description": "关键词"}}, "required": []}}},
    {"type": "function", "function": {"name": "get_recipe_detail", "description": "获取某道菜的详细做法", "parameters": {"type": "object", "properties": {"recipe_name": {"type": "string", "description": "菜名"}}, "required": ["recipe_name"]}}},
]

TOOL_MAP = {"search_recipes": search_recipes, "get_recipe_detail": get_recipe_detail}


# ╔══════════════════════════════════════════════════════════════╗
# ║  前面全部不变。变化从下面三行开始。                         ║
# ╚══════════════════════════════════════════════════════════════╝

SYSTEM_PROMPT = """你是菜谱推荐助手。

工具：
- search_recipes(cuisine, keyword): 搜索菜谱
- get_recipe_detail(recipe_name): 获取做法

规则：
- 用户说"第一道""刚才那个"时，从对话历史里找上下文
- 用户提到之前聊过的菜，用 get_recipe_detail 获取做法
- 用户换菜系时，先搜新菜系，再和之前的做对比"""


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


def tool_node(state: AgentState) -> dict:
    last = state["messages"][-1]
    tcs = getattr(last, "tool_calls", None) or []
    tms = []
    for tc in tcs:
        name = tc.get("name") or tc.get("function", {}).get("name", "")
        raw = tc.get("args") or tc.get("function", {}).get("arguments", "{}")
        args = raw if isinstance(raw, dict) else json.loads(raw)
        print(f"  [Tool] {name}({args})")
        func = TOOL_MAP.get(name)
        result = func(**args) if func else f"Unknown: {name}"
        print(f"  [Result] {result[:120]}")
        tms.append(ToolMessage(content=result, tool_call_id=tc["id"]))
    return {"messages": tms}


def should_continue(state: AgentState) -> Literal["tool_node", END]:
    tcs = getattr(state["messages"][-1], "tool_calls", None) or []
    return "tool_node" if tcs else END


graph.add_node("agent", agent_node)
graph.add_node("tool_node", tool_node)
graph.set_entry_point("agent")
graph.add_conditional_edges("agent", should_continue, {"tool_node": "tool_node", END: END})
graph.add_edge("tool_node", "agent")


# ╔══════════════════════════════════════════════════════════════╗
# ║  ★ 唯一的变化：创建记忆 + 编译时传进去                      ║
# ╚══════════════════════════════════════════════════════════════╝

memory = MemorySaver()                         # 1. 创建记忆
app = graph.compile(checkpointer=memory)       # 2. 编译时传入（之前是 graph.compile()）


# ================================================================
# 交互式运行
# ================================================================
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 60)
    print("对话记忆版 Agent（跨轮记忆）")
    print("试试连续对话：")
    print("  你: 推荐几道粤菜")
    print("  你: 第一道怎么做？      ← Agent 能记住！")
    print("  你: 换川菜试试          ← Agent 记得之前聊过粤菜")
    print("=" * 60)

    # 同一个 thread_id，所有对话共享记忆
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

        # 3. invoke 时传入同一个 config（thread_id），记忆就生效了
        result = app.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config,   # ← 传 config
        )

        print(f"\n[Agent]\n{result['final_answer']}")
