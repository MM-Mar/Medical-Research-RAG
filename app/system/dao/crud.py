from __future__ import annotations
from datetime import datetime
from uuid import uuid4
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.system.dao.base import BaseDAO
from app.system.models import User


class UserDAO(BaseDAO[User]):
    model = User

    def get_by_username(self, username: str) -> User | None:
        return self.db.execute(select(User).where(User.username == username)).scalar_one_or_none()

    def get_by_user_id(self, user_id: str) -> User | None:
        return self.db.execute(select(User).where(User.user_id == user_id)).scalar_one_or_none()

    def create_user(self, username: str, password_hash: str, roles: list[str] | None = None) -> User:
        user = User(
            user_id=uuid4().hex,
            username=username,
            password_hash=password_hash,
            roles=roles or ["user"],
        )
        return self.create(user)


class ConversationDAO(BaseDAO):
    from app.system.models import ChatSession as _Model

    model = _Model

    def get_by_session_id(self, session_id: str):
        return self.db.execute(
            select(self.model).where(self.model.session_id == session_id)
        ).scalar_one_or_none()

    def create_session(self, session_id: str | None = None, title: str | None = None, user_id: str | None = None):
        session = self.model(
            session_id=session_id or uuid4().hex,
            title=title or "新会话",
            user_id=user_id,
        )
        return self.create(session)

    def list_by_user(self, user_id: str | None = None, limit: int = 100):
        stmt = select(self.model).order_by(self.model.updated_at.desc()).limit(limit)
        if user_id:
            stmt = stmt.where(self.model.user_id == user_id)
        return list(self.db.execute(stmt).scalars().all())

    def touch(self, session) -> None:
        session.updated_at = datetime.utcnow()
        self.db.commit()


class MessageDAO(BaseDAO):
    from app.system.models import ChatMessageDB as _Model

    model = _Model

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        guard_decision: str | None = None,
        citations: list | None = None,
        model_name: str | None = None,
    ):
        msg = self.model(
            session_id=session_id,
            role=role,
            content=content,
            guard_decision=guard_decision,
            citations=citations,
            model_name=model_name,
        )
        return self.create(msg)

    def list_by_session(self, session_id: str):
        return list(
            self.db.execute(
                select(self.model)
                .where(self.model.session_id == session_id)
                .order_by(self.model.created_at.asc(), self.model.id.asc())
            )
            .scalars()
            .all()
        )

    def delete_by_session(self, session_id: str) -> int:
        result = self.db.execute(
            self.model.__table__.delete().where(self.model.session_id == session_id)
        )
        self.db.commit()
        return result.rowcount or 0


class EvaluationDAO(BaseDAO):
    from app.system.models import EvaluationRecord as _Model

    model = _Model

    def list_recent(self, limit: int = 50):
        return list(
            self.db.execute(
                select(self.model).order_by(self.model.created_at.desc()).limit(limit)
            )
            .scalars()
            .all()
        )


class VectorIndexStatusDAO(BaseDAO):
    from app.system.models import VectorIndexStatus as _Model

    model = _Model

    def get_by_collection(self, collection_name: str):
        return self.db.execute(
            select(self.model).where(self.model.collection_name == collection_name)
        ).scalar_one_or_none()

    def upsert_status(self, collection_name: str, document_count: int, chunk_count: int):
        row = self.get_by_collection(collection_name)
        if row is None:
            row = self.model(collection_name=collection_name)
            self.db.add(row)
        row.document_count = document_count
        row.chunk_count = chunk_count
        row.last_indexed_at = datetime.utcnow()
        self.db.commit()
        self.db.refresh(row)
        return row
