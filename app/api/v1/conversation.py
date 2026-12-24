from __future__ import annotations
from uuid import uuid4
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.api.deps import get_db_session
from app.api.schemas import ConversationCreateRequest, ConversationOut, MessageOut
from app.system.dao import ConversationDAO, MessageDAO

router = APIRouter(prefix="/conversations", tags=["conversations"])


def _iso(dt):
    return dt.isoformat() if dt else None


@router.post("", response_model=ConversationOut)
def create_conversation(
    req: ConversationCreateRequest, db: Session = Depends(get_db_session)
) -> ConversationOut:
    session = ConversationDAO(db).create_session(
        session_id=uuid4().hex, title=req.title, user_id=req.user_id
    )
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
    rows = ConversationDAO(db).list_by_user(user_id)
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
    conv = ConversationDAO(db).get_by_session_id(session_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="conversation not found")
    rows = MessageDAO(db).list_by_session(session_id)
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


@router.patch("/{session_id}")
def rename_conversation(session_id: str, req: dict, db: Session = Depends(get_db_session)) -> dict:
    conv = ConversationDAO(db).get_by_session_id(session_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="conversation not found")
    title = str(req.get("title") or "").strip()
    if not title:
        raise HTTPException(status_code=400, detail="title required")
    conv.title = title[:256]
    db.commit()
    return {"session_id": session_id, "title": conv.title}


@router.delete("/{session_id}")
def delete_conversation(session_id: str, db: Session = Depends(get_db_session)) -> dict:
    conv = ConversationDAO(db).get_by_session_id(session_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="conversation not found")
    MessageDAO(db).delete_by_session(session_id)
    ConversationDAO(db).delete(conv)
    return {"deleted": session_id}
