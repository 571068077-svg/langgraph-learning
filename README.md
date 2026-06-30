# LangGraph 多 Agent 智能客服系统

基于 LangGraph 框架实现的智能客服多 Agent 协作系统，模拟真实业务场景中的意图识别、工单流转、人工确认等完整流程。

## 技术栈

- **Python 3.13**
- **LangGraph** — 状态图驱动的 Agent 编排框架
- **LangChain Core** — 消息格式与状态管理
- **OpenAI API** — 大语言模型调用

## 项目亮点

| 功能模块 | 说明 |
|---------|------|
| 多 Agent 协作 | Planner / Executor / Responder / Verifier 分工协作 |
| 意图识别与路由 | 自动识别用户意图并分配给对应 Agent 处理 |
| 人工确认机制 | 敏感操作（如退款工单）触发人工审批，支持中断恢复 |
| 对话记忆 | 多轮对话上下文保持，支持情绪与信任度追踪 |
| 并行执行 | 无依赖步骤并行处理，提升响应效率 |
| 子图复用 | 复杂流程拆分为可复用子图模块 |

## 项目结构

- `01-框架vs业务逻辑.py` — LangGraph 核心概念对照
- `02-三Agent协作系统.py` — 基础多 Agent 协作
- `03-Agentic-Loop循环式Agent.py`
- `04-库存采购Agent.py`
- `05-菜谱推荐Agent.py`
- `06-真实API调用.py`
- `07-对话记忆.py`
- `08-人工确认.py` — 人工审批与中断恢复
- `09-并行执行.py`
- `10-子图Subgraph.py`
- `11-简历项目-多Agent协作系统.py` — 完整项目整合
