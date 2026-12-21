from __future__ import annotations
import uuid
from uuid import uuid4

import pytest

from app.infra.db import ensure_tables, get_session_factory
from app.system.dao import (
    ConversationDAO,
    MessageDAO,
    UserDAO,
    VectorIndexStatusDAO,
)
from app.system.models import User


@pytest.fixture()
def db():
    ensure_tables()
    SessionLocal = get_session_factory()
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def test_user_dao(db):
    dao = UserDAO(db)
    username = f"dao_{uuid.uuid4().hex[:8]}"
    user = dao.create_user(username, "hash", roles=["researcher"])
    assert dao.get_by_username(username).user_id == user.user_id
    assert dao.get_by_user_id(user.user_id).username == username


def test_conversation_and_message_dao(db):
    conv_dao = ConversationDAO(db)
    msg_dao = MessageDAO(db)
    conv = conv_dao.create_session(title="dao-test", user_id="u-dao")
    assert conv_dao.get_by_session_id(conv.session_id) is not None

    msg_dao.add_message(conv.session_id, "user", "你好", guard_decision="pass")
    msg_dao.add_message(conv.session_id, "assistant", "回复", citations=[{"index": 1}])
    msgs = msg_dao.list_by_session(conv.session_id)
    assert [m.role for m in msgs] == ["user", "assistant"]

    deleted = msg_dao.delete_by_session(conv.session_id)
    assert deleted == 2
    conv_dao.delete(conv)
    assert conv_dao.get_by_session_id(conv.session_id) is None


def test_vector_index_status_dao(db):
    dao = VectorIndexStatusDAO(db)
    name = f"coll_{uuid4().hex[:8]}"
    row = dao.upsert_status(name, 5, 12)
    assert row.chunk_count == 12
    row2 = dao.upsert_status(name, 6, 14)
    assert row2.document_count == 6
