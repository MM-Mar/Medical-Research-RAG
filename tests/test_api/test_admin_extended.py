from __future__ import annotations
import json

import pytest

from tests.test_api.fakes import FakeRagService, parse_sse


@pytest.fixture()
def fake_rag(monkeypatch):
    from app.api import deps

    svc = FakeRagService(answer="基于证据的测试答案 [1]", guard=None)
    monkeypatch.setattr(deps, "_rag_service", svc)
    return svc


@pytest.fixture()
def admin_headers(client):
    """注册用户并把 DB 中角色改为 admin，返回 Authorization 头。"""
    from uuid import uuid4

    from app.infra.db import ensure_tables, get_session_factory
    from app.system.auth.jwt import create_access_token
    from app.system.dao import UserDAO

    username = f"admin_{uuid4().hex[:8]}"
    r = client.post("/api/v1/auth/register", json={"username": username, "password": "secret123"})
    assert r.status_code == 200
    user_id = r.json()["user_id"]
    ensure_tables()
    db = get_session_factory()()
    try:
        user = UserDAO(db).get_by_user_id(user_id)
        user.roles = ["admin"]
        db.commit()
    finally:
        db.close()
    token = create_access_token(user_id, ["admin"])
    return {"Authorization": f"Bearer {token}"}


def test_admin_term_crud_roundtrip(client, admin_headers, tmp_path, monkeypatch):
    """术语表增删改查 + 持久化 + normalizer 重载。"""
    import app.api.v1.admin as admin_mod

    terms_file = tmp_path / "terms.json"
    terms_file.write_text(
        json.dumps([{"alias": "PD", "standard": "帕金森", "entity_type": "Disease"}], ensure_ascii=False),
        encoding="utf-8",
    )
    monkeypatch.setattr(admin_mod, "_terms_path", lambda: terms_file)

    # 未带管理员 Token 不能写
    r = client.post("/api/v1/admin/query-terms", json={"alias": "X", "standard": "Y"})
    assert r.status_code == 401

    r = client.post(
        "/api/v1/admin/query-terms",
        json={"alias": "突触核蛋白病", "standard": "帕金森", "entity_type": "disease"},
        headers=admin_headers,
    )
    assert r.status_code == 200
    assert r.json()["term"]["entity_type"] == "Disease"
    assert r.json()["total"] == 2

    # 重复别名 409
    r = client.post(
        "/api/v1/admin/query-terms",
        json={"alias": "pd", "standard": "帕金森"},
        headers=admin_headers,
    )
    assert r.status_code == 409

    # 列表 + 关键字过滤
    r = client.get("/api/v1/admin/query-terms", params={"keyword": "突触"})
    assert r.json()["total"] == 1

    # 更新
    r = client.put(
        "/api/v1/admin/query-terms/1",
        json={"alias": "突触核蛋白病", "standard": "帕金森病", "entity_type": "Disease"},
        headers=admin_headers,
    )
    assert r.status_code == 200 and r.json()["term"]["standard"] == "帕金森病"

    # 越界 404
    r = client.put("/api/v1/admin/query-terms/99", json={"alias": "a", "standard": "b"}, headers=admin_headers)
    assert r.status_code == 404

    # 删除
    r = client.delete("/api/v1/admin/query-terms/1", headers=admin_headers)
    assert r.status_code == 200 and r.json()["total"] == 1
    saved = json.loads(terms_file.read_text(encoding="utf-8"))
    assert [t["alias"] for t in saved] == ["PD"]


def test_admin_term_reload_endpoint(client, admin_headers, tmp_path, monkeypatch):
    import app.api.v1.admin as admin_mod

    terms_file = tmp_path / "terms.json"
    terms_file.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(admin_mod, "_terms_path", lambda: terms_file)
    r = client.post("/api/v1/admin/query-terms/reload", headers=admin_headers)
    assert r.status_code == 200 and r.json()["reloaded"] is True


def test_admin_trace_detail(client, admin_headers):
    from app.agent.trace.execution_trace import get_trace_store
    from app.rag.service import trace_hooks

    get_trace_store().clear()
    trace = trace_hooks.record_rag_trace("帕金森症状", {"answer": "a", "citations": []}, thread_id="t1")
    r = client.get(f"/api/v1/admin/traces/{trace['run_id']}")
    assert r.status_code == 200
    assert r.json()["run_id"] == trace["run_id"]
    assert "spans" in r.json()

    r = client.get("/api/v1/admin/traces/not-exists")
    assert r.status_code == 404


def test_admin_knowledge_documents_list_and_delete(client, admin_headers, tmp_path, monkeypatch):
    import app.api.v1.admin as admin_mod
    import app.infra.vectorstore as vs_mod

    docs_dir = tmp_path / "data" / "documents"
    docs_dir.mkdir(parents=True)
    (docs_dir / "pd_note.md").write_text("帕金森病笔记", encoding="utf-8")

    monkeypatch.chdir(tmp_path)

    class _Coll:
        def __init__(self):
            self.deleted = None
            self._rows = [
                ("pd_note_0", {"doc_name": "pd_note"}),
                ("pd_note_1", {"doc_name": "pd_note"}),
                ("other_0", {"doc_name": "other"}),
            ]

        def get(self, include=None):
            # 模拟真实 Chroma：delete 后 get 不再返回已删条目
            return {
                "ids": [cid for cid, _ in self._rows],
                "metadatas": [meta for _, meta in self._rows],
            }

        def delete(self, ids):
            self.deleted = ids
            deleted = set(ids or [])
            self._rows = [(cid, meta) for cid, meta in self._rows if cid not in deleted]

    class _VS:
        def __init__(self):
            self.coll = _Coll()

        def get_or_create_collection(self):
            return self.coll

    vs = _VS()
    monkeypatch.setattr(vs_mod, "get_vectorstore", lambda: vs)

    r = client.get("/api/v1/admin/knowledge/documents")
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 1
    assert body["documents"][0]["chunks"] == 2

    # 路径穿越被拒绝
    r = client.delete("/api/v1/admin/knowledge/documents/..%2Fsecret.txt", headers=admin_headers)
    assert r.status_code in (400, 404, 405)

    r = client.delete("/api/v1/admin/knowledge/documents/pd_note.md", headers=admin_headers)
    assert r.status_code == 200
    assert r.json()["file_removed"] is True
    assert vs.coll.deleted == ["pd_note_0", "pd_note_1"]

    r = client.delete("/api/v1/admin/knowledge/documents/pd_note.md", headers=admin_headers)
    assert r.status_code == 404


def test_ingestion_pipelines_and_tasks(client):
    r = client.post("/api/v1/ingestion/pipelines", json={"name": "custom-pipe", "nodes": ["parser", "chunker"]})
    assert r.status_code == 200
    pid = r.json()["pipeline_id"]
    r = client.get("/api/v1/ingestion/pipelines")
    assert any(p["pipeline_id"] == pid for p in r.json())

    r = client.get("/api/v1/ingestion/tasks")
    assert r.status_code == 200 and "tasks" in r.json()

    r = client.delete(f"/api/v1/ingestion/pipelines/{pid}")
    assert r.status_code == 200
    r = client.delete("/api/v1/ingestion/pipelines/default")
    assert r.status_code == 404


def test_ingestion_upload_creates_task(client, monkeypatch, tmp_path):
    import app.api.v1.ingestion as ing_mod

    monkeypatch.setattr(ing_mod, "UPLOAD_DIR", tmp_path)
    import app.rag.ingestion.pipeline_service as ps

    captured = {}

    class _Svc:
        def create_task(self, sources):
            captured["sources"] = sources
            return {"task_id": "t1", "status": "running", "result": None}

    monkeypatch.setattr(ing_mod, "get_ingestion_service", lambda: _Svc())

    r = client.post(
        "/api/v1/ingestion/upload",
        files={"file": ("pd.md", b"# Parkinson", "text/markdown")},
    )
    assert r.status_code == 200
    assert r.json()["file"] == "pd.md"
    assert captured["sources"][0].doc_type == "markdown"
    assert (tmp_path / "pd.md").exists()

    r = client.post("/api/v1/ingestion/upload", files={"file": ("evil.exe", b"x", "application/octet-stream")})
    assert r.status_code == 400


def test_eval_reports_endpoint(client):
    r = client.get("/api/v1/eval/reports")
    assert r.status_code == 200
    body = r.json()
    assert "report" in body and "retrieval" in body["report"]


def test_conversation_rename(client):
    r = client.post("/api/v1/conversations", json={"title": "旧标题"})
    sid = r.json()["session_id"]
    r = client.patch(f"/api/v1/conversations/{sid}", json={"title": "新标题"})
    assert r.status_code == 200 and r.json()["title"] == "新标题"
    r = client.patch(f"/api/v1/conversations/{sid}", json={"title": "  "})
    assert r.status_code == 400
    r = client.patch("/api/v1/conversations/nope", json={"title": "x"})
    assert r.status_code == 404


def test_persist_turn_creates_conversation_and_messages(client):
    from uuid import uuid4

    from app.api.deps import persist_turn

    thread_id = f"thread-persist-{uuid4().hex[:8]}"
    persist_turn(thread_id, "u1", "PD 有什么症状", "帕金森以运动症状为主", guard_decision="pass", citations=[{"index": 1}])
    r = client.get("/api/v1/conversations", params={"user_id": "u1"})
    assert any(c["session_id"] == thread_id for c in r.json())
    r = client.get(f"/api/v1/conversations/{thread_id}/messages")
    rows = r.json()
    assert [m["role"] for m in rows] == ["user", "assistant"]
    assert rows[1]["guard_decision"] == "pass"
    # 第二轮不重复建会话
    persist_turn(thread_id, "u1", "再问一个", "答案2")
    r = client.get(f"/api/v1/conversations/{thread_id}/messages")
    assert len(r.json()) == 4


def test_auth_me_has_is_admin(client):
    from uuid import uuid4

    from app.system.auth.jwt import create_access_token

    r = client.post("/api/v1/auth/register", json={"username": f"u_{uuid4().hex[:6]}", "password": "secret123"})
    uid = r.json()["user_id"]
    token = create_access_token(uid, ["user"])
    r = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200
    assert r.json()["is_admin"] is False
