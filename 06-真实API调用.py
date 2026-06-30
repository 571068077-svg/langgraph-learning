"""
================================================================
 06 - 真实 API 调用（告别 mock 数据）

 核心变化：
 ================================================================
 之前（模拟数据）：                      现在（真实数据源）：
 tools 里写死一个 dict                  tools 里用 httpx 调外部 API
                                        tools 里用 csv 读本地文件

 图结构不变。工具实现方式变了。
 ================================================================

 运行：python 06-真实API调用.py
 试试：
   "讲个程序员笑话"
   "上周五销量最好的是哪个品类"
   "给我讲个笑话，顺便查一下上周的销售概况"

 ⚠ JokeAPI 需要翻墙，如果访问不了会触发降级处理
================================================================
"""
import json, sys, csv, os
from datetime import datetime

# ================================================================
# 框架层（不变量）
# ================================================================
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

# ================================================================
# ★ 核心变化：工具从"读 dict"变成"调 API / 读文件"
# ================================================================

import httpx

# ────────────────────────────────────────────────────────────────
# 工具 1：调外部 HTTP API（JokeAPI）
# ────────────────────────────────────────────────────────────────

def fetch_jokes(category: str = "Programming", count: int = 2) -> str:
    """
    从 JokeAPI 拉取笑话。category: Programming/Misc/Any, count: 1-10

    这是"真实 API 调用"的示范——和之前写死 dict 的区别：
    - 每次返回不同数据
    - 网络可能失败 → 需要错误处理
    - 返回格式不是你能控制的 → 需要解析
    """
    url = f"https://v2.jokeapi.dev/joke/{category}"

    try:
        resp = httpx.get(url, params={"amount": count, "lang": "en"}, timeout=10)
        resp.raise_for_status()  # 非 200 抛异常
        data = resp.json()

        if data.get("error"):
            return f"JokeAPI 错误: {data.get('message', '未知')}"

        jokes = data.get("jokes", [])
        if not jokes:
            return "没找到笑话，换个类型试试？"

        lines = []
        for i, j in enumerate(jokes, 1):
            if j.get("type") == "single":
                lines.append(f"{i}. {j['joke']}")
            else:
                lines.append(f"{i}. Q: {j.get('setup', '?')}\n   A: {j.get('delivery', '?')}")
        return "\n\n".join(lines)

    except httpx.TimeoutException:
        return "⚠️ JokeAPI 请求超时（网络不通或需翻墙），请稍后重试"
    except httpx.HTTPStatusError as e:
        return f"⚠️ JokeAPI 返回错误 {e.response.status_code}"
    except Exception as e:
        return f"⚠️ 调用 JokeAPI 失败: {e}"


# ────────────────────────────────────────────────────────────────
# 工具 2：读本地 CSV 文件（模拟"连接数据库"）
# ────────────────────────────────────────────────────────────────

CSV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sales_data.csv")

def query_sales_from_csv(date: str = "", category: str = "") -> str:
    """
    从本地 CSV 文件查询销售数据。

    真实场景中，这里可能换成：
    - SQL 数据库查询（sqlite3 / psycopg2）
    - Excel 文件读取（openpyxl / pandas）
    - 内部 BI 系统 API 调用

    CSV 只是"本地数据源"的最简单示范。
    """
    if not os.path.exists(CSV_PATH):
        return f"⚠️ 数据文件不存在: {CSV_PATH}"

    try:
        with open(CSV_PATH, "r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        if date:
            rows = [r for r in rows if r["日期"] == date]
        if category:
            rows = [r for r in rows if r["品类"] == category]

        if not rows:
            return f"未找到匹配记录。date={date}, category={category}"

        # 按品类汇总
        summary = {}
        for r in rows:
            cat = r["品类"]
            sales = int(r["销售额"])
            orders = int(r["订单数"])
            if cat not in summary:
                summary[cat] = {"sales": 0, "orders": 0, "days": 0}
            summary[cat]["sales"] += sales
            summary[cat]["orders"] += orders
            summary[cat]["days"] += 1

        total_sales = sum(v["sales"] for v in summary.values())
        lines = []
        for cat, v in sorted(summary.items(), key=lambda x: -x[1]["sales"]):
            avg = v["sales"] / v["days"]
            lines.append(f"  {cat}: 总销售额 {v['sales']} 元, 日均 {avg:.0f} 元, 总订单 {v['orders']} 单")

        return f"共 {len(rows)} 条记录，总销售额 {total_sales} 元。\n按品类汇总：\n" + "\n".join(lines)

    except Exception as e:
        return f"⚠️ 读取数据文件失败: {e}"


# ────────────────────────────────────────────────────────────────
# 工具 3：调 DeepSeek API 做翻译（展示 API 调用模式：请求→解析→返回）
# ────────────────────────────────────────────────────────────────

def translate_text(text: str, target_lang: str = "中文") -> str:
    """
    翻译文本。这也是一种"API 调用"——跟 JokeAPI 不同的地方是：
    它调的是同一个 DeepSeek（用 httpx 直接调，不经过 LangChain），
    展示原生 HTTP 请求怎么写。
    """
    url = "https://api.deepseek.com/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    body = {
        "model": "deepseek-chat",
        "messages": [
            {"role": "system", "content": f"把用户输入翻译成{target_lang}，只返回翻译结果，不要解释。"},
            {"role": "user", "content": text},
        ],
        "temperature": 0.1,
    }

    try:
        resp = httpx.post(url, json=body, headers=headers, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()
    except httpx.TimeoutException:
        return f"⚠️ 翻译请求超时"
    except Exception as e:
        return f"⚠️ 翻译失败: {e}"
    
def get_weather(city: str) -> str:
      """查城市天气（模拟）"""
      # 你不用真的调 API，直接 return 一个模拟字符串
      return f"{city}：晴，25°C，湿度 60%"


# 工具注册
TOOLS = [
    {"type": "function", "function": {"name": "fetch_jokes", "description": "从 JokeAPI 拉取笑话（外部 API）。category: Programming/Misc/Any", "parameters": {"type": "object", "properties": {"category": {"type": "string", "description": "笑话分类"}, "count": {"type": "integer", "description": "数量 1-10，默认2"}}, "required": []}}},
    {"type": "function", "function": {"name": "query_sales_from_csv", "description": "从本地 CSV 数据文件查询销售记录，支持按日期和品类筛选", "parameters": {"type": "object", "properties": {"date": {"type": "string", "description": "日期如 2025-06-20，可选"}, "category": {"type": "string", "description": "品类如 手机配件，可选"}}, "required": []}}},
    {"type": "function", "function": {"name": "translate_text", "description": "翻译文本（调 DeepSeek API 原生请求）", "parameters": {"type": "object", "properties": {"text": {"type": "string", "description": "要翻译的文本"}, "target_lang": {"type": "string", "description": "目标语言，默认中文"}}, "required": ["text"]}}},
    {"type": "function", "function": {"name": "get_weather", "description": "查询城市天气", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "城市名称，如北京、上海、广州"}}, "required": ["city"]}}},
]

TOOL_MAP = {
    "fetch_jokes": fetch_jokes,
    "query_sales_from_csv": query_sales_from_csv
}


# ╔══════════════════════════════════════════════════════════════╗
# ║  System Prompt                                              ║
# ╚══════════════════════════════════════════════════════════════╝

SYSTEM_PROMPT = """你是一个智能助手，可以访问外部 API 和本地数据。

工具：
- fetch_jokes(category, count): 拉取笑话（外部 API）
- query_sales_from_csv(date, category): 查询销售数据（本地 CSV）
- translate_text(text, target_lang): 翻译文本（调 API）
- get_weather(city): 查询城市天气。

规则：
- 按需调用工具，不要强行调用
- 用户可能给复合任务（如"讲笑话+查销售"），按顺序处理
- 工具返回的错误信息直接告诉用户"""


# ================================================================
# 框架层（完全不变）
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
        print(f"  [Result] {result[:150]}")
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
    print("真实 API 调用版 Agent")
    print("工具: 笑话API | 本地CSV查询 | 翻译API | 天气查询")
    print("输入 quit 退出")
    print("=" * 60)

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
            "messages": [HumanMessage(content=user_input)],
            "final_answer": "",
        })

        print(f"\n[Agent]\n{result['final_answer']}")
