from __future__ import annotations


def test_conversation_crud(client):
    r = client.post("/api/v1/conversations", json={"title": "测试会话", "user_id": "u1"})
    assert r.status_code == 200
    sid = r.json()["session_id"]
    assert r.json()["title"] == "测试会话"

    r = client.get("/api/v1/conversations", params={"user_id": "u1"})
    assert r.status_code == 200
    assert any(c["session_id"] == sid for c in r.json())

    r = client.get(f"/api/v1/conversations/{sid}/messages")
    assert r.status_code == 200
    assert r.json() == []

    r = client.delete(f"/api/v1/conversations/{sid}")
    assert r.status_code == 200

    r = client.get(f"/api/v1/conversations/{sid}/messages")
    assert r.status_code == 404


def test_conversation_not_found(client):
    r = client.delete("/api/v1/conversations/nonexistent-id")
    assert r.status_code == 404


def test_tools_list(client):
    r = client.get("/api/v1/tools")
    assert r.status_code == 200
    names = [t["name"] for t in r.json()]
    assert "query_medical_knowledge" in names
    assert "get_medical_term_aliases" in names


def test_tool_call_not_found(client):
    r = client.post("/api/v1/tools/no_such_tool/call", json={"args": {}})
    assert r.status_code == 404


def test_tool_call_alias(client):
    r = client.post(
        "/api/v1/tools/get_medical_term_aliases/call", json={"args": {"term": "PD"}}
    )
    assert r.status_code == 200
    assert "帕金森" in r.json()["output"]


def test_admin_endpoints(client):
    r = client.get("/api/v1/admin/agent-profiles")
    assert r.status_code == 200 and r.json()["profiles"]
    r = client.get("/api/v1/admin/query-terms")
    assert r.status_code == 200 and r.json()["total"] > 0
    r = client.get("/api/v1/admin/file-storage")
    assert r.status_code == 200
    r = client.get("/api/v1/admin/traces")
    assert r.status_code == 200


def test_mcp_info(client):
    r = client.get("/api/v1/mcp/info")
    assert r.status_code == 200
    body = r.json()
    assert body["name"] == "MedicalResearchRAG"
    assert "query_medical_knowledge" in body["tools"]
