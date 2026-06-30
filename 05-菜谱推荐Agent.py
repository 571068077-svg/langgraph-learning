"""
================================================================
 05 - 菜谱推荐 Agent（循环式）

 场景：用户说"推荐夏天适合的粤菜，不要油炸，30 分钟内能做完"
       Agent 自动多轮查 + 筛选，不够就放宽条件

 图结构：Agentic Loop（和 03/04 完全一样的骨架）
================================================================
"""
import json, sys

from typing import TypedDict, Literal, Annotated
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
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


# ╔══════════════════════════════════════════════════════════════╗
# ║  工具层：菜谱查询                                          ║
# ╚══════════════════════════════════════════════════════════════╝

# 模拟菜谱数据库
RECIPE_DB = {
    "粤菜": [
        {"name": "白切鸡", "time": 40, "method": "煮", "taste": "清淡", "difficulty": 2, "ingredients": ["鸡", "姜", "葱"]},
        {"name": "清蒸鲈鱼", "time": 25, "method": "蒸", "taste": "清淡", "difficulty": 2, "ingredients": ["鲈鱼", "姜", "葱", "酱油"]},
        {"name": "干炒牛河", "time": 15, "method": "炒", "taste": "咸香", "difficulty": 3, "ingredients": ["河粉", "牛肉", "豆芽"]},
        {"name": "白灼虾", "time": 10, "method": "煮", "taste": "清淡", "difficulty": 1, "ingredients": ["虾", "姜"]},
        {"name": "煲仔饭", "time": 35, "method": "煲", "taste": "咸香", "difficulty": 3, "ingredients": ["米", "腊肠", "鸡肉", "香菇"]},
        {"name": "蒜蓉炒菜心", "time": 8, "method": "炒", "taste": "清淡", "difficulty": 1, "ingredients": ["菜心", "蒜"]},
        {"name": "豉汁蒸排骨", "time": 30, "method": "蒸", "taste": "咸香", "difficulty": 2, "ingredients": ["排骨", "豆豉", "蒜"]},
        {"name": "虾饺", "time": 45, "method": "蒸", "taste": "清淡", "difficulty": 4, "ingredients": ["虾仁", "澄面", "竹笋"]},
        {"name": "蜜汁叉烧", "time": 60, "method": "烤", "taste": "甜", "difficulty": 4, "ingredients": ["猪肉", "蜂蜜", "叉烧酱"]},
        {"name": "凉瓜炒蛋", "time": 12, "method": "炒", "taste": "清淡", "difficulty": 1, "ingredients": ["苦瓜", "鸡蛋"]},
        {"name": "冬瓜盅", "time": 50, "method": "炖", "taste": "清淡", "difficulty": 4, "ingredients": ["冬瓜", "虾仁", "鸡肉", "香菇"]},
        {"name": "咸鱼茄子煲", "time": 25, "method": "煲", "taste": "咸香", "difficulty": 2, "ingredients": ["茄子", "咸鱼", "猪肉末"]},
    ],
    "川菜": [
        {"name": "麻婆豆腐", "time": 15, "method": "炒", "taste": "麻辣", "difficulty": 2, "ingredients": ["豆腐", "牛肉末", "豆瓣酱"]},
        {"name": "宫保鸡丁", "time": 20, "method": "炒", "taste": "麻辣", "difficulty": 2, "ingredients": ["鸡肉", "花生", "干辣椒"]},
        {"name": "回锅肉", "time": 25, "method": "炒", "taste": "麻辣", "difficulty": 2, "ingredients": ["五花肉", "蒜苗", "豆瓣酱"]},
        {"name": "水煮鱼", "time": 35, "method": "煮", "taste": "麻辣", "difficulty": 3, "ingredients": ["鱼片", "豆芽", "花椒"]},
        {"name": "鱼香肉丝", "time": 20, "method": "炒", "taste": "酸甜微辣", "difficulty": 3, "ingredients": ["猪肉", "木耳", "胡萝卜"]},
        {"name": "夫妻肺片", "time": 40, "method": "拌", "taste": "麻辣", "difficulty": 3, "ingredients": ["牛肉", "牛肚", "红油"]},
    ],
    "湘菜": [
        {"name": "剁椒鱼头", "time": 35, "method": "蒸", "taste": "辣", "difficulty": 3, "ingredients": ["鱼头", "剁椒", "蒜"]},
        {"name": "辣椒炒肉", "time": 15, "method": "炒", "taste": "辣", "difficulty": 1, "ingredients": ["猪肉", "青椒"]},
        {"name": "小炒黄牛肉", "time": 20, "method": "炒", "taste": "辣", "difficulty": 2, "ingredients": ["牛肉", "辣椒", "蒜"]},
        {"name": "蒜蓉空心菜", "time": 8, "method": "炒", "taste": "清淡", "difficulty": 1, "ingredients": ["空心菜", "蒜"]},
        {"name": "酸豆角炒肉末", "time": 12, "method": "炒", "taste": "酸辣", "difficulty": 1, "ingredients": ["酸豆角", "猪肉末", "辣椒"]},
    ],
    "日料": [
        {"name": "味噌汤", "time": 15, "method": "煮", "taste": "鲜", "difficulty": 1, "ingredients": ["味噌", "豆腐", "海带"]},
        {"name": "照烧鸡腿", "time": 25, "method": "煎", "taste": "甜咸", "difficulty": 2, "ingredients": ["鸡腿", "酱油", "味醂"]},
        {"name": "天妇罗", "time": 30, "method": "炸", "taste": "酥脆", "difficulty": 4, "ingredients": ["虾", "蔬菜", "天妇罗粉"]},
        {"name": "牛丼", "time": 20, "method": "煮", "taste": "甜咸", "difficulty": 1, "ingredients": ["肥牛", "洋葱", "米饭"]},
        {"name": "日式冷面", "time": 15, "method": "煮", "taste": "清淡", "difficulty": 1, "ingredients": ["荞麦面", "酱油", "芥末"]},
    ],
}


def search_recipes(cuisine: str = "", keyword: str = "", max_time: int = 999,
                   exclude_method: str = "", min_results: int = 3) -> str:
    """
    搜索菜谱。参数：
    - cuisine: 菜系（粤菜/川菜/湘菜/日料），可选
    - keyword: 关键词（如"夏天""清淡""鸡肉"），可选
    - max_time: 最大烹饪时间（分钟），默认不限
    - exclude_method: 排除的烹饪方式（如"炸""烤"），可选
    - min_results: 最少需要的结果数（用于判断是否要放宽条件），默认 3
    """
    results = []

    # 确定搜索范围
    if cuisine and cuisine in RECIPE_DB:
        candidates = RECIPE_DB[cuisine]
    else:
        candidates = []
        for cuis, recipes in RECIPE_DB.items():
            candidates.extend([{**r, "cuisine": cuis} for r in recipes])

    for r in candidates:
        # 筛选条件
        if max_time < 999 and r["time"] > max_time:
            continue
        if exclude_method and r["method"] == exclude_method:
            continue
        if keyword:
            kw = keyword.lower()
            match = (kw in r.get("cuisine", "") or
                     kw in r["taste"] or
                     kw in r["name"] or
                     any(kw in ing for ing in r["ingredients"]))
            if not match:
                continue
        results.append(r)

    if not results:
        return f"没有找到符合条件的菜谱。cuisine={cuisine}, keyword={keyword}, max_time={max_time}min, exclude={exclude_method}。建议放宽条件。"

    lines = []
    for i, r in enumerate(results[:10], 1):
        cuisine_tag = f"[{r.get('cuisine', cuisine)}] " if "cuisine" in r else ""
        lines.append(
            f"{i}. {cuisine_tag}{r['name']} | {r['time']}分钟 | {r['method']} | "
            f"口味:{r['taste']} | 难度:{'★'*r['difficulty']} | "
            f"食材:{', '.join(r['ingredients'][:4])}"
        )

    summary = f"共找到 {len(results)} 道菜"
    if len(results) > 10:
        summary += f"，以下显示前 10 道"
    if len(results) < min_results:
        summary += f"（结果偏少，建议放宽 max_time 或去掉 exclude_method）"

    return summary + "\n" + "\n".join(lines)


def get_recipe_detail(recipe_name: str) -> str:
    """获取某个菜的具体做法"""
    for cuisine, recipes in RECIPE_DB.items():
        for r in recipes:
            if recipe_name in r["name"]:
                steps = {
                    "白切鸡": "1. 鸡洗净，水开后放入浸煮 15 分钟，关火焖 10 分钟\n2. 捞出过冰水，斩件装盘\n3. 姜葱切末，淋热油，加酱油做蘸料",
                    "清蒸鲈鱼": "1. 鲈鱼洗净划刀，铺姜片葱段\n2. 水开后蒸 8 分钟，倒掉汁水\n3. 淋蒸鱼豉油，铺葱丝，淋热油",
                    "干炒牛河": "1. 牛肉切片腌 10 分钟\n2. 河粉抖散，热锅滑油\n3. 大火炒牛肉至变色，加河粉和豆芽快速翻炒\n4. 加酱油调味，出锅",
                    "白灼虾": "1. 水加姜片烧开\n2. 虾入锅煮 2-3 分钟变红\n3. 捞出蘸酱油汁即可",
                    "蒜蓉炒菜心": "1. 菜心洗净，蒜切末\n2. 热油爆香蒜末\n3. 下菜心大火翻炒 3 分钟，加盐出锅",
                    "麻婆豆腐": "1. 豆腐切块焯水\n2. 炒牛肉末，加豆瓣酱出红油\n3. 加水和豆腐煮 5 分钟，勾芡撒花椒粉",
                    "剁椒鱼头": "1. 鱼头洗净抹盐\n2. 铺剁椒和蒜末\n3. 大火蒸 12 分钟，淋热油",
                    "味噌汤": "1. 水烧开，加豆腐块和海带\n2. 煮 3 分钟，关火\n3. 味噌用汤化开加入，不要煮沸",
                    "牛丼": "1. 洋葱切丝，肥牛解冻\n2. 酱油+味醂+糖调汁\n3. 洋葱炒软，加牛肉和调味汁煮 5 分钟\n4. 盖在热米饭上",
                }
                steps_text = steps.get(r["name"], f"暂无详细步骤，请搜索 {recipe_name} 做法")
                return f"【{r['name']}】\n烹饪时间：{r['time']} 分钟\n难度：{'★'*r['difficulty']}\n食材：{', '.join(r['ingredients'])}\n\n做法：\n{steps_text}"
    return f"未找到「{recipe_name}」的详细做法"


# 工具注册
TOOLS = [
    {"type": "function", "function": {"name": "search_recipes", "description": "搜索菜谱。可按菜系、关键词、最大时间、排除的烹饪方式筛选。返回匹配的菜谱列表。如果结果太少，函数会提示建议放宽条件。", "parameters": {"type": "object", "properties": {"cuisine": {"type": "string", "description": "菜系：粤菜/川菜/湘菜/日料，不确定时留空"}, "keyword": {"type": "string", "description": "关键词，如夏天、清淡、鸡肉、汤等"}, "max_time": {"type": "integer", "description": "最大烹饪时间（分钟），默认不限"}, "exclude_method": {"type": "string", "description": "排除的烹饪方式，如炸、烤、煎"}, "min_results": {"type": "integer", "description": "最少需要的结果数，默认3"}}, "required": []}}},
    {"type": "function", "function": {"name": "get_recipe_detail", "description": "获取某道菜的具体做法步骤", "parameters": {"type": "object", "properties": {"recipe_name": {"type": "string", "description": "菜名"}}, "required": ["recipe_name"]}}},
]

TOOL_MAP = {"search_recipes": search_recipes, "get_recipe_detail": get_recipe_detail}


# ╔══════════════════════════════════════════════════════════════╗
# ║  System Prompt — 多轮筛选行为规则                           ║
# ╚══════════════════════════════════════════════════════════════╝

SYSTEM_PROMPT = """你是一个菜谱推荐助手。你可以使用以下工具：

工具：
- search_recipes(cuisine, keyword, max_time, exclude_method, min_results): 搜索菜谱
- get_recipe_detail(recipe_name): 获取某道菜的具体做法

工作方式：
1. 理解用户的偏好：菜系？口味？时间限制？不喜欢的做法？
2. 调用 search_recipes 查询
3. 如果结果少于 min_results（默认 3），自动放宽条件再查一次
   - 放宽顺序：先去掉 exclude_method → 再增大 max_time → 最后去掉菜系限制
4. 筛选出符合条件的 3-5 道推荐给用户，说明为什么推荐（符合了哪些条件）
5. 如果用户对某道菜感兴趣，用 get_recipe_detail 获取详细做法

筛选时注意：
- 用户说"夏天"→ 优先推荐清淡口味、蒸煮类的
- 用户说"不要油炸"→ 设 exclude_method="炸"
- 用户说"30 分钟内"→ 设 max_time=30
- 结果不够时，告诉用户你放宽了什么条件

最终推荐格式：每道菜一行，包含菜名、时间、口味、难度、简要理由"""


# ================================================================
# 框架层（完全沿用 03/04）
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
    last = state["messages"][-1]
    tcs = getattr(last, "tool_calls", None) or []
    return "tool_node" if tcs else END


graph.add_node("agent", agent_node)
graph.add_node("tool_node", tool_node)
graph.set_entry_point("agent")
graph.add_conditional_edges("agent", should_continue, {"tool_node": "tool_node", END: END})
graph.add_edge("tool_node", "agent")
app = graph.compile()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 60)
    print("菜谱推荐 Agent (循环式)")
    print("试试: 推荐夏天适合的粤菜，不要油炸，最好30分钟内")
    print("     推荐几道川菜，要适合冬天的")
    print("     我想做道清淡的菜，快手的，用虾仁")
    print("=" * 60)

    test_cases = [
        "推荐夏天适合的粤菜，不要油炸，最好 30 分钟内能做好",
        "推荐几道下饭的川菜",
    ]

    for test in test_cases:
        print(f"\n{'='*60}")
        print(f"[用户] {test}")
        print(f"{'='*60}")

        result = app.invoke({
            "messages": [HumanMessage(content=test)],
            "final_answer": "",
        })

        print(f"\n[Agent]\n{result['final_answer']}")
