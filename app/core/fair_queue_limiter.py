from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from app.infra.logger import logger

_LUA_DIR = Path(__file__).resolve().parent / "lua"


def _load_lua(name: str) -> str:
    try:
        return (_LUA_DIR / name).read_text(encoding="utf-8")
    except Exception as e:  # pragma: no cover
        logger.warning(f"加载 Lua 脚本失败: {name}: {e}")
        return ""


class TicketState:
    PENDING = "pending"
    GRANTED = "granted"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"


@dataclass
class Ticket:
    """排队凭证（对齐 Java FairDistributedRateLimiter.Ticket）。

    状态机：PENDING → GRANTED / TIMED_OUT / CANCELLED，只允许转换一次，
    保证 on_acquired / on_timeout 最多触发一次。
    """

    request_id: str
    deadline: float
    state: str = TicketState.PENDING
    permit_id: str | None = None
    task: asyncio.Task | None = None
    on_acquired: Callable[[], Awaitable[Any]] | None = None
    on_timeout: Callable[[], Awaitable[Any]] | None = None
    _done: asyncio.Event = field(default_factory=asyncio.Event)

    def is_pending(self) -> bool:
        return self.state == TicketState.PENDING

    async def cancel(self) -> None:
        if self.state == TicketState.PENDING:
            self.state = TicketState.CANCELLED
            self._done.set()

    def mark_granted(self, permit_id: str) -> bool:
        if self.state != TicketState.PENDING:
            return False
        self.permit_id = permit_id
        self.state = TicketState.GRANTED
        self._done.set()
        return True

    def mark_timeout(self) -> bool:
        if self.state != TicketState.PENDING:
            return False
        self.state = TicketState.TIMED_OUT
        self._done.set()
        return True

    async def wait(self, timeout: float | None = None) -> str:
        try:
            await asyncio.wait_for(self._done.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            pass
        return self.state


@dataclass
class AcquireRequest:
    max_wait_ms: int
    on_acquired: Callable[[], Awaitable[Any]] | None = None
    on_timeout: Callable[[], Awaitable[Any]] | None = None


class FairQueueLimiter:
    """分布式公平排队限流器（Python 版，对齐 Java FairDistributedRateLimiter）。

    数据结构（前缀 = name）：
      {name}:semaphore   ZSET   member=permitId, score=过期时间戳ms（带租约信号量）
      {name}:queue       ZSET   member=requestId, score=入队序号（全局自增，FIFO）
      {name}:queue:seq   STRING INCR 全局自增序号（不受时钟漂移影响）
      {name}:queue:notify      Pub/Sub channel（许可变化广播）
      {name}:entry:{id}  STRING TTL=maxWait+5s（存活标记，防崩溃留僵尸）

    出队原子性由 Lua 保证（queue_claim_atomic.lua）：检查存活队头窗口 + 清僵尸 + ZREM 自己。
    Redis 不可用时降级为进程内 asyncio 信号量 + 排队（不阻断主链路）。
    """

    ENTRY_TTL_BUFFER_MS = 5000
    SLACK = 16

    def __init__(
        self,
        name: str = "rag:queue",
        redis: Any | None = None,
        max_concurrent: int = 50,
        max_wait_seconds: int = 20,
        lease_seconds: int = 600,
        poll_interval_ms: int = 200,
    ) -> None:
        self.name = name
        self._redis = redis
        self.max_concurrent = max_concurrent
        self.max_wait_ms = max_wait_seconds * 1000
        self.lease_ms = lease_seconds * 1000
        self.poll_interval_s = max(0.05, poll_interval_ms / 1000.0)

        self.semaphore_key = f"{name}:semaphore"
        self.queue_key = f"{name}:queue"
        self.queue_seq_key = f"{name}:queue:seq"
        self.notify_topic = f"{name}:queue:notify"
        self.entry_prefix = f"{name}:entry:"

        self._claim_lua = _load_lua("queue_claim_atomic.lua")
        self._acquire_lua = _load_lua("permit_acquire_atomic.lua")
        self._release_lua = _load_lua("permit_release.lua")

        # 进程内降级：Redis 不可用时用 asyncio.Semaphore 充当许可
        self._local_sem: asyncio.Semaphore | None = None
        self._local_lock = asyncio.Lock()
        self._notifier_task: asyncio.Task | None = None
        self._listening = False
        self._tickets: dict[str, Ticket] = {}

    # ---------- Redis 惰性获取 ----------

    def _get_redis(self):
        if self._redis is not None:
            return self._redis
        try:
            from app.infra.redis_client import get_redis

            r = get_redis()
            return r if r.available else None
        except Exception:
            return None

    async def _get_async_redis(self):
        """返回 redis.asyncio 客户端；不可用时返回 None。"""
        if self._redis is not None:
            if hasattr(self._redis, "eval") and hasattr(self._redis, "publish"):
                return self._redis
            return None
        try:
            from app.infra.redis_client import get_async_redis

            return await get_async_redis()
        except Exception:
            return None

    # ---------- 入口 ----------

    async def acquire(self, req: AcquireRequest) -> Ticket:
        """非阻塞入队并尝试拿许可，返回 Ticket；调用方 await ticket.wait() 等结果。"""
        ticket = Ticket(
            request_id=uuid.uuid4().hex,
            deadline=time.time() + req.max_wait_ms / 1000.0,
            on_acquired=req.on_acquired,
            on_timeout=req.on_timeout,
        )
        self._tickets[ticket.request_id] = ticket
        r = await self._get_async_redis()
        if r is None:
            # Redis 不可用：进程内信号量兜底（≤ max_concurrent 个并发）
            await self._local_acquire(ticket)
            return ticket

        try:
            # ① 先写存活标记（必须先于 ZADD，否则并发 claim 把刚入队的当僵尸删掉）
            entry_ttl = max(1, req.max_wait_ms) + self.ENTRY_TTL_BUFFER_MS
            await r.set(f"{self.entry_prefix}{ticket.request_id}", "1", px=entry_ttl)
            # ② 全局自增序号入队（与时钟无关，严格先到先得）
            seq = await r.incr(self.queue_seq_key)
            await r.zadd(self.queue_key, {ticket.request_id: seq})
            # ③ 立即尝试一次，不用等轮询
            if await self.try_acquire_if_ready(ticket, r):
                return ticket
            # ④ 没拿到：起轮询 + 注册 Pub/Sub 唤醒
            ticket.task = asyncio.create_task(self._poll_loop(ticket, r))
            self._ensure_notifier(r)
        except Exception as e:
            logger.warning(f"FairQueueLimiter Redis 失败，降级本地信号量: {e}")
            await self._local_acquire(ticket)
        return ticket

    async def _local_acquire(self, ticket: Ticket) -> None:
        if self._local_sem is None:
            self._local_sem = asyncio.Semaphore(self.max_concurrent)
        try:
            await asyncio.wait_for(self._local_sem.acquire(), timeout=self.max_wait_ms / 1000.0)
            ticket.mark_granted("local")
        except asyncio.TimeoutError:
            ticket.mark_timeout()

    # ---------- 抢许可核心 ----------

    async def try_acquire_if_ready(self, ticket: Ticket, r: Any) -> bool:
        if not ticket.is_pending():
            return False
        try:
            avail = self.max_concurrent - await r.zcount(
                self.semaphore_key, time.time() * 1000, "+inf"
            )
            if avail <= 0:
                return False
            # Lua claim：检查自己是否在存活队头窗口内 + 清僵尸 + ZREM 自己
            result = await r.eval(
                self._claim_lua,
                1,
                self.queue_key,
                ticket.request_id,
                str(avail),
                self.entry_prefix,
            )
            if not result or int(result[0]) != 1:
                return False
            claimed_score = int(result[1]) if len(result) > 1 else None
            # 尝试获取带租约许可
            permit_id = await self._try_acquire_permit(r)
            if permit_id is None:
                # 队头但许可刚好被抢走：按原 score 重入队，保留位次
                if claimed_score is not None:
                    await r.set(
                        f"{self.entry_prefix}{ticket.request_id}",
                        "1",
                        px=max(1, int((ticket.deadline - time.time()) * 1000)) + self.ENTRY_TTL_BUFFER_MS,
                    )
                    await r.zadd(self.queue_key, {ticket.request_id: claimed_score})
                    await r.publish(self.notify_topic, "permit_changed")
                return False
            if not ticket.is_pending():
                # claim 与 acquire 之间被取消/超时：释放许可
                await self._release_permit(r, permit_id)
                await r.publish(self.notify_topic, "permit_changed")
                return False
            await r.publish(self.notify_topic, "permit_changed")
            return ticket.mark_granted(permit_id)
        except Exception as e:
            logger.debug(f"try_acquire_if_ready 失败: {e}")
            return False

    async def _try_acquire_permit(self, r: Any) -> str | None:
        permit_id = uuid.uuid4().hex
        now_ms = int(time.time() * 1000)
        try:
            ok = await r.eval(
                self._acquire_lua,
                1,
                self.semaphore_key,
                permit_id,
                str(now_ms),
                str(self.lease_ms),
                str(self.max_concurrent),
            )
            return permit_id if int(ok or 0) == 1 else None
        except Exception as e:
            logger.debug(f"获取许可失败: {e}")
            return None

    async def _release_permit(self, r: Any, permit_id: str) -> None:
        try:
            await r.eval(self._release_lua, 1, self.semaphore_key, permit_id)
        except Exception as e:
            logger.debug(f"释放许可失败（可能已过期）: {e}")

    # ---------- 轮询 / 超时 / 取消 ----------

    async def _poll_loop(self, ticket: Ticket, r: Any) -> None:
        try:
            while ticket.is_pending():
                if time.time() > ticket.deadline:
                    await self._timeout(ticket, r)
                    return
                await asyncio.sleep(self.poll_interval_s)
                if not ticket.is_pending():
                    return
                await self.try_acquire_if_ready(ticket, r)
        except asyncio.CancelledError:
            return
        except Exception as e:
            logger.debug(f"poll loop 结束: {e}")

    async def _timeout(self, ticket: Ticket, r: Any) -> None:
        if not ticket.mark_timeout():
            return
        await self._cleanup(ticket, r)
        if ticket.on_timeout is not None:
            try:
                await ticket.on_timeout()
            except Exception as e:
                logger.warning(f"on_timeout 回调失败: {e}")

    async def cancel(self, ticket: Ticket) -> None:
        """外部取消（SSE 断开 / 连接关闭）：幂等释放队列资源。"""
        if ticket.state == TicketState.GRANTED:
            # permit 已由持有者负责释放，这里只清队列
            return
        was_pending = ticket.is_pending()
        await ticket.cancel()
        if was_pending:
            r = await self._get_async_redis()
            if r is not None:
                await self._cleanup(ticket, r)

    async def release(self, ticket: Ticket) -> None:
        """业务执行完毕释放许可（必须在 finally 中调用）。"""
        self._tickets.pop(ticket.request_id, None)
        if ticket.permit_id is None:
            return
        if ticket.permit_id == "local":
            if self._local_sem is not None:
                self._local_sem.release()
            ticket.permit_id = None
            return
        r = await self._get_async_redis()
        permit_id = ticket.permit_id
        ticket.permit_id = None
        if r is not None:
            await self._release_permit(r, permit_id)
            try:
                await r.publish(self.notify_topic, "permit_changed")
            except Exception:
                pass

    async def _cleanup(self, ticket: Ticket, r: Any) -> None:
        """幂等清理：移队、删标记、取消轮询。"""
        if ticket.task is not None and not ticket.task.done():
            ticket.task.cancel()
        try:
            await r.zrem(self.queue_key, ticket.request_id)
            await r.delete(f"{self.entry_prefix}{ticket.request_id}")
        except Exception as e:
            logger.debug(f"清理队列资源失败: {e}")

    # ---------- Pub/Sub 唤醒 ----------

    def _ensure_notifier(self, r: Any) -> None:
        if self._listening:
            return
        self._listening = True
        try:
            self._notifier_task = asyncio.create_task(self._notify_loop(r))
        except Exception:
            self._listening = False

    async def _notify_loop(self, r: Any) -> None:
        try:
            pubsub = r.pubsub()
            await pubsub.subscribe(self.notify_topic)
            while self._listening:
                msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
                if msg is None:
                    await asyncio.sleep(0.1)
                    continue
                # 许可变化：唤醒本轮等待者各试一次（轮询仍兜底）
                for ticket in list(self._tickets.values()):
                    if ticket.is_pending():
                        await self.try_acquire_if_ready(ticket, r)
        except asyncio.CancelledError:
            return
        except Exception as e:
            logger.debug(f"Pub/Sub 监听结束: {e}")
        finally:
            self._listening = False

    # ---------- 观测 ----------

    async def status(self) -> dict[str, Any]:
        r = await self._get_async_redis()
        if r is None:
            return {"redis": False, "max_concurrent": self.max_concurrent}
        try:
            now_ms = time.time() * 1000
            in_use = await r.zcount(self.semaphore_key, now_ms, "+inf")
            queued = await r.zcard(self.queue_key)
            return {
                "redis": True,
                "max_concurrent": self.max_concurrent,
                "in_use": int(in_use),
                "available": max(0, self.max_concurrent - int(in_use)),
                "queued": int(queued),
            }
        except Exception as e:
            return {"redis": False, "error": str(e)}


# ---------------------------------------------------------------------------
# 单例工厂 + SSE 入口封装（对标 ChatQueueLimiter）
# ---------------------------------------------------------------------------


_limiter: FairQueueLimiter | None = None


def get_fair_queue_limiter() -> FairQueueLimiter:
    global _limiter
    if _limiter is None:
        from app.config import settings

        rl = settings.rate_limit
        _limiter = FairQueueLimiter(
            redis=None,
            max_concurrent=rl.queue_max_concurrent,
            max_wait_seconds=rl.queue_max_wait_seconds,
            lease_seconds=rl.queue_lease_seconds,
            poll_interval_ms=rl.queue_poll_interval_ms,
        )
    return _limiter


def reset_fair_queue_limiter() -> None:
    global _limiter
    _limiter = None
