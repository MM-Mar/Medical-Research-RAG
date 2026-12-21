from __future__ import annotations


def test_register_login_me(client):
    import uuid

    username = f"user_{uuid.uuid4().hex[:8]}"
    r = client.post("/api/v1/auth/register", json={"username": username, "password": "secret1"})
    assert r.status_code == 200
    token = r.json()["access_token"]

    r = client.post("/api/v1/auth/login", json={"username": username, "password": "secret1"})
    assert r.status_code == 200
    assert r.json()["access_token"]

    r = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200
    assert r.json()["username"] == username


def test_register_duplicate(client):
    import uuid

    username = f"dup_{uuid.uuid4().hex[:8]}"
    r1 = client.post("/api/v1/auth/register", json={"username": username, "password": "secret1"})
    assert r1.status_code == 200
    r2 = client.post("/api/v1/auth/register", json={"username": username, "password": "secret1"})
    assert r2.status_code == 409


def test_login_wrong_password(client):
    r = client.post("/api/v1/auth/login", json={"username": "nobody", "password": "wrong"})
    assert r.status_code == 401


def test_me_requires_token(client):
    r = client.get("/api/v1/auth/me")
    assert r.status_code == 401
