import json

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.web import app as web_app, _login_failures
from app.web_auth import create_session


def auth_headers(user_id: str, secret: str = "test-secret") -> dict:
    return {"Cookie": f"rag_session={create_session(user_id, secret)}"}


def test_me_returns_policy_identity_and_admin_state(tmp_path, monkeypatch) -> None:
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(
        json.dumps(
            {
                "admins": ["alice"],
                "users": {
                    "alice": {"groups": ["engineering"]},
                    "bob": {"groups": ["finance"]},
                },
            }
        ),
        encoding="utf-8",
    )
    auth_path = tmp_path / "auth.json"
    auth_path.write_text('{"secret": "test-secret"}', encoding="utf-8")
    monkeypatch.setattr(
        "app.web.get_settings",
        lambda: Settings(
            _env_file=None, access_policy_file=policy_path, web_auth_file=auth_path
        ),
    )
    client = TestClient(web_app)
    response = client.get("/api/me", headers=auth_headers("bob"))

    assert response.status_code == 200
    assert response.json() == {
        "user": "bob",
        "users": [{"id": "bob", "groups": ["finance", "public"]}],
        "is_admin": False,
    }


def test_me_rejects_user_missing_from_policy(tmp_path, monkeypatch) -> None:
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(
        '{"users": {"alice": {"groups": ["engineering"]}}}', encoding="utf-8"
    )
    auth_path = tmp_path / "auth.json"
    auth_path.write_text('{"secret": "test-secret"}', encoding="utf-8")
    monkeypatch.setattr(
        "app.web.get_settings",
        lambda: Settings(
            _env_file=None, access_policy_file=policy_path, web_auth_file=auth_path
        ),
    )
    client = TestClient(web_app)
    response = client.get("/api/me", headers=auth_headers("carol"))

    assert response.status_code == 401


def test_login_locks_after_repeated_failures(tmp_path, monkeypatch) -> None:
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(
        '{"users": {"locked": {"groups": ["public"]}}}', encoding="utf-8"
    )
    auth_path = tmp_path / "auth.json"
    auth_path.write_text(
        '{"users": {"locked": {"password_hash": "encoded"}}}', encoding="utf-8"
    )
    monkeypatch.setattr(
        "app.web.get_settings",
        lambda: Settings(
            _env_file=None, access_policy_file=policy_path, web_auth_file=auth_path
        ),
    )
    monkeypatch.setattr(
        "app.web.load_auth_config", lambda path: {"users": {"locked": {"password_hash": "encoded"}}}
    )
    monkeypatch.setattr("app.web.verify_password", lambda password, encoded: False)

    client = TestClient(web_app)
    _login_failures.clear()
    for _ in range(8):
        response = client.post(
            "/api/login", json={"username": "locked", "password": "wrong"}
        )
        assert response.status_code == 401

    response = client.post(
        "/api/login", json={"username": "locked", "password": "wrong"}
    )
    assert response.status_code == 429
    assert "尝试次数过多" in response.json()["error"]
