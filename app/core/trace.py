from __future__ import annotations

import os
from typing import Any

from app.config import settings
from app.infra.logger import logger

_initialized = False


def configure_tracing() -> bool:
    """配置 LangSmith 追踪 —— 对标 Java RagTraceContext + AOP。

    仅在 LANGSMITH_API_KEY 存在时启用；否则保持关闭，不影响主链路。
    返回是否启用。
    """
    global _initialized
    if _initialized:
        return bool(os.environ.get("LANGCHAIN_TRACING_V2") == "true")

    enabled = bool(settings.langsmith.langsmith_api_key) and settings.langsmith.langchain_tracing_v2
    if enabled:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = settings.langsmith.langsmith_api_key
        os.environ["LANGCHAIN_PROJECT"] = settings.langsmith.langchain_project
        logger.info(f"LangSmith tracing enabled, project={settings.langsmith.langchain_project}")
    else:
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
        logger.debug("LangSmith tracing disabled (no API key)")
    _initialized = True
    return enabled


def trace_config(thread_id: str | None = None, user_id: str | None = None, **extra: Any) -> dict[str, Any]:
    """构造 LangGraph/LangChain 的 run 配置，附加 LangSmith 元数据与标签。"""
    config: dict[str, Any] = {"configurable": {"thread_id": thread_id or "default"}}
    metadata = {k: v for k, v in {"thread_id": thread_id, "user_id": user_id, **extra}.items() if v is not None}
    if metadata:
        config["metadata"] = metadata
        config["tags"] = [f"thread:{thread_id}"] if thread_id else []
    return config


def tracing_status() -> dict[str, Any]:
    return {
        "enabled": os.environ.get("LANGCHAIN_TRACING_V2") == "true",
        "project": os.environ.get("LANGCHAIN_PROJECT", settings.langsmith.langchain_project),
        "has_api_key": bool(settings.langsmith.langsmith_api_key),
    }
