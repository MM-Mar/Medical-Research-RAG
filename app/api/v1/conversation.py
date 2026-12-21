from __future__ import annotations
from datetime import datetime
from uuid import uuid4
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_db_session
from app.api.schemas import ConversationCreateRequest, ConversationOut, MessageOut
from app.system.models import ChatMessageDB, ChatSession

router = APIRouter(prefix="/conversations", tags=["conversations"])


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt else None


@router.post("", response_model=ConversationOut)
def create_conversation(
    req: ConversationCreateRequest, db: Session = Depends(get_db_session)
) -> ConversationOut:
    session = ChatSession(
        session_id=uuid4().hex,
        title=req.title or "新会话",
        user_id=req.user_id,
    )
    db.add(session)
    db.commit()
    db.refresh(session)
    return ConversationOut(
        session_id=session.session_id,
        title=session.title,
        user_id=session.user_id,
        created_at=_iso(session.created_at),
        updated_at=_iso(session.updated_at),
    )


@router.get("", response_model=list[ConversationOut])
def list_conversations(
    user_id: str | None = None, db: Session = Depends(get_db_session)
) -> list[ConversationOut]:
    stmt = select(ChatSession).order_by(ChatSession.updated_at.desc())
    if user_id:
        stmt = stmt.where(ChatSession.user_id == user_id)
    rows = db.execute(stmt).scalars().all()
    return [
        ConversationOut(
            session_id=r.session_id,
            title=r.title,
            user_id=r.user_id,
            created_at=_iso(r.created_at),
            updated_at=_iso(r.updated_at),
        )
        for r in rows
    ]


@router.get("/{session_id}/messages", response_model=list[MessageOut])
def list_messages(session_id: str, db: Session = Depends(get_db_session)) -> list[MessageOut]:
    session = db.execute(
        select(ChatSession).where(ChatSession.session_id == session_id)
    ).scalar_one_or_none()
    if session is None:
        raise HTTPException(status_code=404, detail="conversation not found")
    rows = db.execute(
        select(ChatMessageDB)
        .where(ChatMessageDB.session_id == session_id)
        .order_by(ChatMessageDB.created_at.asc(), ChatMessageDB.id.asc())
    ).scalars().all()
    return [
        MessageOut(
            id=r.id,
            role=r.role,
            content=r.content,
            guard_decision=r.guard_decision,
            citations=r.citations,
            created_at=_iso(r.created_at),
        )
        for r in rows
    ]


@router.delete("/{session_id}")
def delete_conversation(session_id: str, db: Session = Depends(get_db_session)) -> dict:
    session = db.execute(
        select(ChatSession).where(ChatSession.session_id == session_id)
    ).scalar_one_or_none()
    if session is None:
        raise HTTPException(status_code=404, detail="conversation not found")
    db.execute(
        ChatMessageDB.__table__.delete().where(ChatMessageDB.session_id == session_id)
    )
    db.delete(session)
    db.commit()
    return {"deleted": session_id}
