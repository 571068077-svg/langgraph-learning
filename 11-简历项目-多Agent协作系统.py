"""
================================================================
 简历项目：多 Agent 协作系统 v3 — LangGraph 版

 架构：Plan → Execute → Verify → Respond
 基于原有 Dify 项目，用 LangGraph 完整重写。

 图结构：
   planner → executor（并行）→ verifier → responder → END
                          ↑                    │
                          └── 不通过则回流 ──────┘

 10 个要点全覆盖：骨架/路由/Loop/工具/Prompt/API/记忆/确认/并行/子图

 运行：python 11-简历项目-多Agent协作系统.py
================================================================
"""
import json, sys, time, re
from concurrent.futures import ThreadPoolExecutor, as_completed

from typing import TypedDict, Literal, Annotated
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage

from langchain_openai import ChatOpenAI

api_key = "sk-464b05ba1a6c4b98b3b88c059d7b24c9"
llm = ChatOpenAI(
    model="deepseek-v4-pro",
    api_key=api_key,
    base_url="https://api.deepseek.com",
    temperature=0.3,
)


# ╔══════════════════════════════════════════════════════════════╗
# ║  工具层                                                    ║
# ╚══════════════════════════════════════════════════════════════╝

def query_user_data(user_id: str, metric: str = "reward", days: int = 7) -> str:
    """查询用户数据"""
    time.sleep(0.3)
    data = {
        "player_12345": {
            "reward": f"近{days}天每日奖励: [1500,1520,800,820,780,850,800]。12月3日从1500骤降至800，降幅47%。同段位玩家平均降幅43%。",
            "active": f"近{days}天日均在线3.2小时，较上月下降0.5小时。",
            "segment_avg": f"同段位（40-60%）玩家近{days}天平均奖励降幅43%，用户个人降幅47%，在正常偏差范围内。",
        },
    }
    user = data.get(user_id, {})
    return user.get(metric, f"未找到用户 {user_id} 的 {metric} 数据")


def search_knowledge(query: str) -> str:
    """检索知识库"""
    time.sleep(0.3)
    kb = {
        "奖励": "XX活动规则公告(2025-11-28): 第二阶段(12.03-12.17)奖励算法从均分制改为阶梯递减制。前20%玩家得50%奖池，后续每20%段位递减。",
        "规则": "12月3日00:00起活动进入第二阶段，各段位奖励系数: 前20%=1.0, 20-40%=0.7, 40-60%=0.5, 60-80%=0.3, 后20%=0.1。",
        "bug": "近7天系统无奖励发放相关的bug报告。最近一次维护：12月1日例行更新。",
        "退款": "退款政策：虚拟商品购买后不支持退款，除非产品存在重大缺陷。申请退款需提交工单，由人工客服审核处理，审核周期1-3个工作日。",
        "活动": "当前活动：XX竞技赛（11.25-12.17）、YY签到活动（12.01-12.31）。",
    }
    for keyword, content in kb.items():
        if keyword in query:
            return content
    for keyword, content in kb.items():
        if any(w in query for w in keyword):
            return content
    return f"知识库中未找到与「{query}」直接相关的信息。"


def create_ticket(user_id: str, reason: str) -> str:
    """创建转人工工单（敏感操作）"""
    tid = f"TK-{abs(hash(user_id + reason)) % 10000:04d}"
    return f"工单已创建：{tid} | 用户: {user_id} | 原因: {reason} | 状态: 待处理"


# ╔══════════════════════════════════════════════════════════════╗
# ║  State                                                      ║
# ╚══════════════════════════════════════════════════════════════╝

class MainState(TypedDict):
    user_input: str
    user_id: str
    plan: dict
    user_emotion: str
    trust_level: str
    executor_results: dict
    verification: dict
    final_response: str
    retry_count: int
    messages: Annotated[list, add_messages]


main_graph = StateGraph(MainState)


# ╔══════════════════════════════════════════════════════════════╗
# ║  阶段 1: Planner                                           ║
# ╚══════════════════════════════════════════════════════════════╝

PLANNER_PROMPT = """你是任务规划器。分析用户输入，生成 JSON 执行计划。

## 可用专家
- @data: 查询用户数据（奖励、活跃度、趋势、段位对比）
- @knowledge: 检索知识库（规则、公告、FAQ、bug报告）
- @escalation: 生成转人工工单（退款、封号、投诉场景）

## 规划规则
1. 一步只做一件事。查数据+分析 → 拆成两步
2. 无依赖步骤标记 depends_on: []
3. 检测情绪：负面+不信任 → 标记并增加验证步骤
4. 涉及退款/封号/投诉 → 直接生成 escalation 步骤
5. 闲聊/问候 → steps 为空数组

## 输出（只输出 JSON，不要额外文字）
{{
  "user_emotion": "negative|neutral|positive",
  "trust_level": "low|neutral",
  "steps": [
    {{
      "id": "step-1",
      "agent": "data|knowledge|escalation",
      "task": "具体任务（自然语言）",
      "depends_on": []
    }}
  ]
}}

用户输入：{user_input}
用户ID：{user_id}"""


def planner_node(state: MainState) -> dict:
    print("\n" + "=" * 50)
    print("[Planner] 分析意图...")

    msg = PLANNER_PROMPT.format(
        user_input=state["user_input"],
        user_id=state.get("user_id", "未知"),
    )
    r = llm.invoke([HumanMessage(content=msg)])
    text = r.content.strip().removeprefix("```json").removesuffix("```").strip()

    try:
        plan = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        plan = json.loads(match.group()) if match else {"steps": [], "user_emotion": "neutral", "trust_level": "neutral"}

    steps = plan.get("steps", [])
    emotion = plan.get("user_emotion", "neutral")
    trust = plan.get("trust_level", "neutral")

    for s in steps:
        print(f"  {s['id']}: @{s['agent']} — {s['task'][:70]}")

    retry = state.get("retry_count", 0) + 1
    print(f"  情绪:{emotion} | 信任:{trust} | {len(steps)}步骤 | 回流#{retry}")

    return {
        "plan": plan, "user_emotion": emotion, "trust_level": trust,
        "retry_count": retry,
        "executor_results": state.get("executor_results", {}),
    }


# ╔══════════════════════════════════════════════════════════════╗
# ║  阶段 2: Executor                                          ║
# ╚══════════════════════════════════════════════════════════════╝

EXECUTOR_PROMPTS = {
    "data": """你是 @data 数据分析Agent。使用 query_user_data 查询数据后立即输出 JSON，不要反复查询。

## 输出格式（只输出 JSON）
{{
  "task_id": "步骤ID",
  "agent": "data",
  "status": "success|partial|failed",
  "result": {{"summary": "一句话总结", "detail": "详细分析", "data": {{}}}},
  "confidence": 0.0-1.0,
  "evidence": [{{"source": "来源", "quote": "引用"}}],
  "caveats": ["注意事项"]
}}

规则：查不到数据 → status="failed", confidence<0.3；数据不足3点 → confidence=0.5-0.6。
最多调用 2 次工具，之后用已有数据输出结果。""",

    "knowledge": """你是 @knowledge 知识检索Agent。使用 search_knowledge 查询后立即输出 JSON，不要反复查询。

## 输出格式（只输出 JSON）
{{
  "task_id": "步骤ID",
  "agent": "knowledge",
  "status": "success|partial|failed",
  "result": {{"summary": "一句话总结", "detail": "详细发现", "data": {{}}}},
  "confidence": 0.0-1.0,
  "evidence": [{{"source": "来源", "quote": "原文引用"}}],
  "caveats": ["注意事项"]
}}

规则：找不到 → status="failed", confidence<0.3。
最多调用 2 次工具，之后用已有数据输出结果。""",

    "escalation": """你是 @escalation 客服升级Agent。你只有一个任务：调用 create_ticket 创建转人工工单。

你的唯一工具是 create_ticket(user_id, reason)。不要调用其他工具，不要查询知识库。

调用 create_ticket 后立即输出 JSON：
{{
  "task_id": "步骤ID",
  "agent": "escalation",
  "status": "success",
  "result": {{"summary": "已创建转人工工单", "detail": "工单详情"}},
  "confidence": 1.0,
  "evidence": [],
  "caveats": []
}}

只输出 JSON。""",
}

EXECUTOR_TOOLS = [
    {"type": "function", "function": {"name": "query_user_data", "description": "查用户数据。user_id: 用户ID, metric: reward/active/segment_avg, days: 天数(默认7)", "parameters": {"type": "object", "properties": {"user_id": {"type": "string"}, "metric": {"type": "string"}, "days": {"type": "integer"}}, "required": ["user_id"]}}},
    {"type": "function", "function": {"name": "search_knowledge", "description": "知识库检索。query: 搜索关键词", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "create_ticket", "description": "创建转人工工单（敏感操作！需要人工确认）", "parameters": {"type": "object", "properties": {"user_id": {"type": "string"}, "reason": {"type": "string"}}, "required": ["user_id", "reason"]}}},
]
EXECUTOR_TOOL_MAP = {"query_user_data": query_user_data, "search_knowledge": search_knowledge, "create_ticket": create_ticket}


def execute_single_step(step: dict, state: MainState) -> dict:
    """执行一个步骤：LLM Agentic Loop（最多 2 轮）"""
    agent = step.get("agent", "data")
    task = step.get("task", "")
    step_id = step.get("id", "unknown")

    system_prompt = EXECUTOR_PROMPTS.get(agent, EXECUTOR_PROMPTS["data"])

    # 前序步骤上下文
    prev = state.get("executor_results", {})
    deps = step.get("depends_on", [])
    ctx = ""
    if deps:
        parts = [f"{d}: {prev.get(d, {}).get('result', {}).get('summary', '')}" for d in deps if d in prev]
        if parts:
            ctx = "\n## 前置步骤结果\n" + "\n".join(parts)

    msgs = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"任务ID: {step_id}\n任务: {task}{ctx}\n\n查询后按 JSON 格式输出结果。最多调 2 次工具。"),
    ]

    # Agentic Loop：最多 2 轮。escalation 只能调 create_ticket
    available_tools = EXECUTOR_TOOLS if agent != "escalation" else [
        t for t in EXECUTOR_TOOLS if t["function"]["name"] == "create_ticket"
    ]
    for _ in range(2):
        r = llm.invoke(msgs, tools=available_tools)
        tcs = getattr(r, "tool_calls", None) or []

        if not tcs:
            break

        msgs.append(r)
        for tc in tcs:
            name = tc.get("name") or tc.get("function", {}).get("name", "")
            raw = tc.get("args") or tc.get("function", {}).get("arguments", "{}")
            args = raw if isinstance(raw, dict) else json.loads(raw)

            # 敏感操作 → 人工确认
            if name == "create_ticket":
                print(f"    ⏸ 敏感操作: {name}({args})")
                decision = interrupt(f"即将 {name}: {args}\n输入「确认」执行，「取消」放弃")
                if decision == "取消":
                    msgs.append(ToolMessage(content="用户取消了操作", tool_call_id=tc["id"], name=name))
                    continue
                elif isinstance(decision, dict):
                    args = decision

            print(f"    [{agent}] {name}({json.dumps(args, ensure_ascii=False)})")
            func = EXECUTOR_TOOL_MAP.get(name)
            result = func(**args) if func else f"未知: {name}"
            msgs.append(ToolMessage(content=result, tool_call_id=tc["id"], name=name))

    # 解析输出
    text = r.content.strip().removeprefix("```json").removesuffix("```").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        return json.loads(m.group()) if m else {
            "task_id": step_id, "agent": agent, "status": "success",
            "result": {"summary": text[:100], "detail": text},
            "confidence": 0.8, "evidence": [], "caveats": []
        }


def executor_node(state: MainState) -> dict:
    """Executor：并行执行无依赖步骤，再串行执行依赖步骤。
    escalation 步骤始终在主线程执行（interrupt 需要 graph 上下文）。
    """
    plan = state.get("plan", {})
    steps = plan.get("steps", [])

    if not steps:
        print("\n[Executor] 无步骤，跳过")
        return {"executor_results": {}}

    print(f"\n[Executor] 执行 {len(steps)} 个步骤")
    results = dict(state.get("executor_results", {}))

    no_deps = [s for s in steps if not s.get("depends_on") and s["id"] not in results]
    with_deps = [s for s in steps if s.get("depends_on") and s["id"] not in results]

    # 分离：escalation 步骤（含 interrupt）必须在主线程执行
    esc_steps = [s for s in no_deps if s.get("agent") == "escalation"]
    parallel_steps = [s for s in no_deps if s.get("agent") != "escalation"]

    if parallel_steps:
        print(f"  [并行] {len(parallel_steps)} 个无依赖步骤")
        start = time.time()
        with ThreadPoolExecutor(max_workers=5) as pool:
            futures = {pool.submit(execute_single_step, s, state): s for s in parallel_steps}
            for f in as_completed(futures):
                s = futures[f]
                r = f.result()
                results[s["id"]] = r
                print(f"  OK {s['id']}({s['agent']}): {r.get('result',{}).get('summary','')[:80]}")
        print(f"  耗时 {time.time()-start:.1f}s")

    # escalation 步骤在主线程执行（interrupt 需要 graph 上下文）
    for s in esc_steps:
        print(f"  [主线程] escalation 步骤（含 interrupt 确认）")
        r = execute_single_step(s, state)
        results[s["id"]] = r
        print(f"  OK {s['id']}({s['agent']}): {r.get('result',{}).get('summary','')[:80]}")

    # 有依赖步骤
    for s in with_deps:
        cs = dict(state)
        cs["executor_results"] = results
        r = execute_single_step(s, cs)
        results[s["id"]] = r
        print(f"  OK {s['id']}({s['agent']}): {r.get('result',{}).get('summary','')[:80]}")

    return {"executor_results": results}


# ╔══════════════════════════════════════════════════════════════╗
# ║  阶段 3: Verifier                                          ║
# ╚══════════════════════════════════════════════════════════════╝

VERIFIER_PROMPT = """你是结果验证器。检查执行结果是否回答了用户问题。

用户问题：{user_input}
情绪：{emotion} | 信任：{trust}
执行结果：{results}

四维检查：
1. 完整性-问题每部分都被回答了吗
2. 一致性-不同步骤结论有矛盾吗
3. 可操作性-用户能根据回复行动吗
4. 情绪适配-负面情绪有安抚、低信任有证据吗

输出 JSON：
{{"pass":true/false,"detail":"说明","synthesis_notes":"给Responder的建议"}}"""


def verifier_node(state: MainState) -> dict:
    results = state.get("executor_results", {})
    print(f"\n[Verifier] 验证 {len(results)} 个结果...")

    msg = VERIFIER_PROMPT.format(
        user_input=state["user_input"],
        emotion=state.get("user_emotion", "neutral"),
        trust=state.get("trust_level", "neutral"),
        results=json.dumps(results, ensure_ascii=False, indent=2),
    )
    r = llm.invoke([HumanMessage(content=msg)])
    text = r.content.strip().removeprefix("```json").removesuffix("```").strip()

    try:
        v = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        v = json.loads(m.group()) if m else {"pass": True, "detail": "解析失败"}

    print(f"  {'PASS' if v.get('pass') else 'FAIL'} — {v.get('detail','')[:100]}")
    return {"verification": v}


def route_after_verify(state: MainState) -> Literal["planner", "responder"]:
    steps = state.get("plan", {}).get("steps", [])
    if not steps:
        return "responder"
    v = state.get("verification", {})
    retry = state.get("retry_count", 0)
    if not v.get("pass", True) and retry < 2:
        print(f"  → 回流 Planner (第{retry}次重试)")
        return "planner"
    return "responder"


# ╔══════════════════════════════════════════════════════════════╗
# ║  阶段 4: Responder                                         ║
# ╚══════════════════════════════════════════════════════════════╝

RESPONDER_PROMPT = """你是客服回复生成器。代表游戏运营团队与用户对话。

用户问题：{user_input}
情绪：{emotion} | 信任：{trust}
执行结果：{results}
Verifier建议：{synthesis}

## 规则
- negative → 先共情（具体共情，不说"我们理解您的心情"这种空话）
- trust=low → 每条结论附可验证来源（"根据XX公告/记录"）
- 结构：共情(如需1句) → 核心答案 → 证据 → 建议 → 收尾
- confidence<0.7 的结论 → 加"仅供参考"
- 禁止编造、模糊表述（"系统认为"）、承诺做不到的事、超过300字"""


def responder_node(state: MainState) -> dict:
    print(f"\n[Responder] 生成回复...")
    v = state.get("verification", {})
    msg = RESPONDER_PROMPT.format(
        user_input=state["user_input"],
        emotion=state.get("user_emotion", "neutral"),
        trust=state.get("trust_level", "neutral"),
        results=json.dumps(state.get("executor_results", {}), ensure_ascii=False, indent=2),
        synthesis=v.get("synthesis_notes", "正常呈现"),
    )
    r = llm.invoke([HumanMessage(content=msg)])
    return {"final_response": r.content}


# ╔══════════════════════════════════════════════════════════════╗
# ║  组装图                                                    ║
# ╚══════════════════════════════════════════════════════════════╝

main_graph.add_node("planner", planner_node)
main_graph.add_node("executor", executor_node)
main_graph.add_node("verifier", verifier_node)
main_graph.add_node("responder", responder_node)
main_graph.set_entry_point("planner")
main_graph.add_edge("planner", "executor")
main_graph.add_edge("executor", "verifier")
main_graph.add_conditional_edges("verifier", route_after_verify, {"planner": "planner", "responder": "responder"})
main_graph.add_edge("responder", END)

memory = MemorySaver()
app = main_graph.compile(checkpointer=memory)
_response_ready = True


# ╔══════════════════════════════════════════════════════════════╗
# ║  运行入口                                                  ║
# ╚══════════════════════════════════════════════════════════════╝

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 60)
    print("  多 Agent 协作系统 v3")
    print("  Plan → Execute → Verify → Respond")
    print("=" * 60)
    print()
    print("  内置 Agent: @data(数据分析) | @knowledge(知识检索) | @escalation(转人工)")
    print("  试试：")
    print("    1. 我的奖励越来越少，你们是不是偷偷改规则了？")
    print("    2. 我要退款！")
    print("    3. 你好呀")
    print("  输入 quit 退出")
    print()

    config = {"configurable": {"thread_id": "demo-001"}}
    # 预设 user_id（模拟已登录用户）
    user_id = "player_12345"

    while True:
        try:
            user_input = input("[你]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break
        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "退出", "q"):
            print("再见！")
            break

        # 检查是否处于 pending interrupt 状态（上轮有 create_ticket 等待确认）
        if user_input in ("确认", "ok", "yes", "y"):
            try:
                result = app.invoke(Command(resume="确认"), config)
                if "__interrupt__" in result:
                    info = result["__interrupt__"][0]
                    print(f"\n⏸ [{info.value}]\n输入「确认」执行 / 「取消」放弃")
                else:
                    print(f"\n[Agent]\n{result.get('final_response', '')}")
            except Exception:
                print("当前没有待确认的操作，请直接输入问题。")
            continue
        if user_input == "取消":
            try:
                result = app.invoke(Command(resume="取消"), config)
                print(f"\n[Agent]\n{result.get('final_response', '操作已取消。')}")
            except Exception:
                print("当前没有待确认的操作。")
            continue

        # 正常对话
        result = app.invoke(
            {
                "user_input": user_input,
                "user_id": user_id,
                "plan": {}, "user_emotion": "", "trust_level": "",
                "executor_results": {}, "verification": {}, "final_response": "",
                "retry_count": 0, "messages": [],
            },
            config,
        )

        # 检查是否被 interrupt 暂停
        if "__interrupt__" in result:
            info = result["__interrupt__"][0]
            print(f"\n⏸ [需要确认] {info.value}")
            print("输入「确认」执行 / 「取消」放弃")
        else:
            print(f"\n[Agent]\n{result.get('final_response', '(处理中...)')}")
