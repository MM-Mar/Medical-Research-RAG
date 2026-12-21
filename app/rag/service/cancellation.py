from __future__ import annotations
import asyncio
from typing import Any, AsyncIterator

from app.core.framework import get_stream_task_manager
from app.infra.logger import logger


async def with_cancellation(
    task_id: str,
    generator: AsyncIterator[dict[str, str]],
) -> AsyncIterator[dict[str, str]]:
    """包装 SSE 生成器：任务被取消时优雅收尾（发出 cancelled 事件后结束）。"""
    manager = get_stream_task_manager()
    try:
        async for event in generator:
            if manager.is_cancelled(task_id):
                yield {"event": "error", "data": '{"message": "stream cancelled by user", "node": "stream"}'}
                logger.info(f"[stream] task {task_id} cancelled by user")
                return
            yield event
    except asyncio.CancelledError:
        logger.info(f"[stream] task {task_id} cancelled (asyncio)")
        raise
    finally:
        manager.finish(task_id)
