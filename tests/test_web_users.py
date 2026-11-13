import json

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.web import app as web_app
from app.web_auth import create_session


def install_settings(tmp_path, monkeypatch):
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(
        json.dumps(
            {
                "admins": ["demo-admin", "demo-reader"],
                "users": {
                    "demo-admin": {"groups": ["engineering"]},
                    "demo-reader": {"groups": []},
                    "bob": {"groups": ["finance"]},
                },
                "knowledge_bases": {"default": {"group": "public"}},
            }
        ),
        encoding="utf-8",
    )
    auth_path = tmp_path / "auth.json"
    auth_path.write_text(
        json.dumps({"secret": "test-secret", "users": {"demo-admin": {"password_hash": "h"}}}),
        encoding="utf-8",
    )
    settings = Settings(
        _env_file=None, access_policy_file=policy_path, web_auth_file=auth_path
    )
    monkeypatch.setattr("app.web.get_settings", lambda: settings)
    return settings


def auth_headers(user_id: str, secret: str = "test-secret") -> dict:
    return {"Cookie": f"rag_session={create_session(user_id, secret)}"}


def test_users_list_requires_admin(tmp_path, monkeypatch) -> None:
    install_settings(tmp_path, monkeypatch)

    client = TestClient(web_app)
    response = client.get("/api/users", headers=auth_headers("demo-admin"))
    assert response.status_code == 200
    names = {user["username"] for user in response.json()["users"]}
    assert names == {"demo-admin", "demo-reader", "bob"}

    response = client.get("/api/users", headers=auth_headers("bob"))
    assert response.status_code == 403
    assert response.json() == {"error": "需要管理员权限"}


def test_users_create_via_endpoint(tmp_path, monkeypatch) -> None:
    settings = install_settings(tmp_path, monkeypatch)

    client = TestClient(web_app)
    response = client.post(
        "/api/users",
        headers=auth_headers("demo-admin"),
        json={"username": "carol", "password": "secret123", "groups": ["finance"], "is_admin": False},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["username"] == "carol"
    assert body["groups"] == ["finance"]

    policy = json.loads(settings.access_policy_file.read_text(encoding="utf-8"))
    auth = json.loads(settings.web_auth_file.read_text(encoding="utf-8"))
    assert "carol" in policy["users"]
    assert "carol" in auth["users"]

    # 非管理员创建被拒
    response = client.post(
        "/api/users",
        headers=auth_headers("bob"),
        json={"username": "dave", "password": "secret123", "groups": []},
    )
    assert response.status_code == 403


def test_users_update_via_endpoint(tmp_path, monkeypatch) -> None:
    settings = install_settings(tmp_path, monkeypatch)

    client = TestClient(web_app)
    client.post(
        "/api/users",
        headers=auth_headers("demo-admin"),
        json={"username": "carol", "password": "secret123", "groups": ["finance"]},
    )

    response = client.post(
        "/api/users/carol",
        headers=auth_headers("demo-admin"),
        json={"groups": ["engineering"], "is_admin": True, "password": "newpass1"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["is_admin"] is True
    assert body["groups"] == ["engineering"]

    policy = json.loads(settings.access_policy_file.read_text(encoding="utf-8"))
    assert policy["users"]["carol"]["groups"] == ["engineering"]
    assert "carol" in policy["admins"]


def test_users_delete_via_endpoint(tmp_path, monkeypatch) -> None:
    settings = install_settings(tmp_path, monkeypatch)
    client = TestClient(web_app)
    client.post(
        "/api/users",
        headers=auth_headers("demo-admin"),
        json={"username": "carol", "password": "secret123", "groups": []},
    )

    response = client.delete("/api/users/carol", headers=auth_headers("demo-admin"))
    assert response.status_code == 200
    assert response.json() == {"deleted": "carol"}

    policy = json.loads(settings.access_policy_file.read_text(encoding="utf-8"))
    auth = json.loads(settings.web_auth_file.read_text(encoding="utf-8"))
    assert "carol" not in policy["users"]
    assert "carol" not in auth["users"]


def test_users_delete_self_rejected(tmp_path, monkeypatch) -> None:
    install_settings(tmp_path, monkeypatch)
    client = TestClient(web_app)

    response = client.delete("/api/users/demo-admin", headers=auth_headers("demo-admin"))

    assert response.status_code == 400
