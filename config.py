"""
共享配置模块 — 从环境变量加载 API Key，不硬编码。

使用方式：
    from config import get_llm
    llm = get_llm()

或手动：
    from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL

环境变量设置（二选一）：
    1. 在项目根目录创建 .env 文件：DEEPSEEK_API_KEY=sk-xxxx
    2. 在终端 export：export DEEPSEEK_API_KEY=sk-xxxx
"""
import os
import json

# ── 加载 .env 文件（如果 python-dotenv 可用）──
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
except ImportError:
    pass  # 不用 dotenv 也行，直接用系统环境变量

# ── API 配置 ──
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")


def get_llm(temperature: float = 0.3):
    """创建 LLM 实例"""
    if not DEEPSEEK_API_KEY:
        raise RuntimeError(
            "未设置 DEEPSEEK_API_KEY。请在 .env 文件中设置或设置环境变量。\n"
            "  echo DEEPSEEK_API_KEY=sk-xxxx > .env"
        )
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=DEEPSEEK_MODEL,
        api_key=DEEPSEEK_API_KEY,
        base_url=DEEPSEEK_BASE_URL,
        temperature=temperature,
    )
