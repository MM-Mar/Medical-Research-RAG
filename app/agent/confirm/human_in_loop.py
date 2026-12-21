from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ConfirmRequest:
    """人在回路确认请求 —— 对标 Java AgentConfirm。"""

    confirm_id: str
    action: str
    description: str
    payload: dict[str, Any] = field(default_factory=dict)
    status: str = "pending"  # pending / approved / denied


class HumanInLoop:
    """人在回路确认管理 —— 对标 Java AgentConfirmDenialMiddleware 的确认语义。"""

    DENIAL_EXPLANATION = (
        "用户在确认卡片上点了取消，这次操作没有执行。这不是权限不足，也不是系统故障。"
        "请如实告诉用户操作已取消；等用户确认后再重新发起。"
    )

    def __init__(self) -> None:
        self._requests: dict[str, ConfirmRequest] = {}

    def request_confirmation(
        self, action: str, description: str, payload: dict[str, Any] | None = None
    ) -> ConfirmRequest:
        import uuid

        req = ConfirmRequest(
            confirm_id=uuid.uuid4().hex,
            action=action,
            description=description,
            payload=payload or {},
        )
        self._requests[req.confirm_id] = req
        return req

    def approve(self, confirm_id: str) -> ConfirmRequest | None:
        req = self._requests.get(confirm_id)
        if req is not None:
            req.status = "approved"
        return req

    def deny(self, confirm_id: str) -> ConfirmRequest | None:
        req = self._requests.get(confirm_id)
        if req is not None:
            req.status = "denied"
        return req

    def get(self, confirm_id: str) -> ConfirmRequest | None:
        return self._requests.get(confirm_id)

    def pending(self) -> list[ConfirmRequest]:
        return [r for r in self._requests.values() if r.status == "pending"]

    @classmethod
    def denial_message(cls) -> str:
        return cls.DENIAL_EXPLANATION


_hil: HumanInLoop | None = None


def get_human_in_loop() -> HumanInLoop:
    global _hil
    if _hil is None:
        _hil = HumanInLoop()
    return _hil
