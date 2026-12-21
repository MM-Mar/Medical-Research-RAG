from __future__ import annotations
from typing import Generic, TypeVar
from sqlalchemy import select
from sqlalchemy.orm import Session

T = TypeVar("T")


class BaseDAO(Generic[T]):
    """通用 CRUD 基础 DAO —— 对标 Java MyBatis-Plus BaseMapper。"""

    model: type[T] = object  # type: ignore[assignment]

    def __init__(self, db: Session) -> None:
        self.db = db

    def create(self, obj: T) -> T:
        self.db.add(obj)
        self.db.commit()
        self.db.refresh(obj)
        return obj

    def get(self, pk: int) -> T | None:
        return self.db.get(self.model, pk)

    def list_all(self, limit: int = 100, offset: int = 0) -> list[T]:
        stmt = select(self.model).limit(limit).offset(offset)
        return list(self.db.execute(stmt).scalars().all())

    def delete(self, obj: T) -> None:
        self.db.delete(obj)
        self.db.commit()
