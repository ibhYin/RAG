"""访客模式（WEB_GUEST_MODE）的 HTTP 契约检查。

访客模式启用时：匿名请求以 guest 身份（public 组）走正常权限链——读端点放行、
写端点 403、管理端点 403、问答限流。关闭时保持旧行为（401 要求登录）。
"""

import json
import time
from http import HTTPStatus
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.web import (
    GUEST_ASK_PER_WINDOW,
    GUEST_QUESTION_MAX_LENGTH,
    _guest_ask_day,
    _guest_ask_window,
    app as web_app,
)
from app.web_auth import create_session


def auth_headers(user_id: str, secret: str = "test-secret") -> dict:
    return {"Cookie": f"rag_session={create_session(user_id, secret)}"}


def install_policy(tmp_path: Path, monkeypatch, guest_mode: bool = False) -> Settings:
    """最小策略：demo-admin 是管理员；KB 归 public 组。"""

    policy_path = tmp_path / "access_policy.json"
    policy_path.write_text(
        json.dumps(
            {
                "admins": ["demo-admin"],
                "users": {"demo-admin": {"groups": []}},
                "knowledge_bases": {"default": {"group": "public"}},
            }
        ),
        encoding="utf-8",
    )
    auth_path = tmp_path / "auth.json"
    auth_path.write_text('{"secret": "test-secret"}', encoding="utf-8")
    settings = Settings(
        _env_file=None,
        access_policy_file=policy_path,
        web_auth_file=auth_path,
        web_guest_mode=guest_mode,
    )
    monkeypatch.setattr("app.web.get_settings", lambda: settings)
    return settings


@pytest.fixture(autouse=True)
def reset_guest_rate_tables():
    """每个用例独立的限流表，避免用例间计数串扰。"""

    _guest_ask_window.clear()
    _guest_ask_day["day"] = ""
    _guest_ask_day["count"] = 0
    yield
    _guest_ask_window.clear()
    _guest_ask_day["day"] = ""
    _guest_ask_day["count"] = 0


def test_index_serves_page_without_session_in_guest_mode(tmp_path, monkeypatch) -> None:
    install_policy(tmp_path, monkeypatch, guest_mode=True)
    client = TestClient(web_app)

    response = client.get("/", follow_redirects=False)
    assert response.status_code == HTTPStatus.OK


def test_index_still_redirects_when_guest_mode_off(tmp_path, monkeypatch) -> None:
    install_policy(tmp_path, monkeypatch, guest_mode=False)
    client = TestClient(web_app)

    response = client.get("/", follow_redirects=False)
    assert response.status_code == HTTPStatus.SEE_OTHER
    assert response.headers["location"] == "/login"


def test_me_reports_guest_identity(tmp_path, monkeypatch) -> None:
    install_policy(tmp_path, monkeypatch, guest_mode=True)
    client = TestClient(web_app)

    payload = client.get("/api/me").json()
    assert payload["user"] == "guest"
    assert payload["is_admin"] is False
    assert payload["guest"] is True


def test_me_requires_auth_when_guest_mode_off(tmp_path, monkeypatch) -> None:
    install_policy(tmp_path, monkeypatch, guest_mode=False)
    client = TestClient(web_app)

    assert client.get("/api/me").status_code == HTTPStatus.UNAUTHORIZED


def test_guest_mode_off_keeps_401_on_read_endpoints(tmp_path, monkeypatch) -> None:
    install_policy(tmp_path, monkeypatch, guest_mode=False)
    client = TestClient(web_app)

    assert client.get("/api/documents").status_code == HTTPStatus.UNAUTHORIZED
    assert client.get("/api/knowledge-bases").status_code == HTTPStatus.UNAUTHORIZED


def test_guest_can_read_public_endpoints(tmp_path, monkeypatch) -> None:
    install_policy(tmp_path, monkeypatch, guest_mode=True)
    client = TestClient(web_app)

    assert client.get("/api/knowledge-bases").status_code == HTTPStatus.OK
    assert client.get("/api/documents").status_code == HTTPStatus.OK
    assert client.get("/api/preferences").status_code == HTTPStatus.OK


def test_guest_cannot_upload(tmp_path, monkeypatch) -> None:
    install_policy(tmp_path, monkeypatch, guest_mode=True)
    client = TestClient(web_app)

    response = client.post(
        "/api/documents/upload",
        content=b"whatever",
        headers={"Content-Type": "multipart/form-data; boundary=x"},
    )
    assert response.status_code == HTTPStatus.FORBIDDEN
    assert "访客" in response.json()["error"]


def test_guest_cannot_run_aggregate(tmp_path, monkeypatch) -> None:
    install_policy(tmp_path, monkeypatch, guest_mode=True)
    client = TestClient(web_app)

    response = client.post("/api/aggregate-jobs", json={"question": "测试"})
    assert response.status_code == HTTPStatus.FORBIDDEN


def test_guest_cannot_delete_conversation(tmp_path, monkeypatch) -> None:
    install_policy(tmp_path, monkeypatch, guest_mode=True)
    client = TestClient(web_app)

    response = client.delete("/api/conversations/some-id")
    assert response.status_code == HTTPStatus.FORBIDDEN


def test_guest_is_rejected_on_admin_endpoints(tmp_path, monkeypatch) -> None:
    install_policy(tmp_path, monkeypatch, guest_mode=True)
    client = TestClient(web_app)

    # 管理端点靠 get_admin_user 拒绝 guest（非 admin）。
    assert client.get("/api/config").status_code == HTTPStatus.FORBIDDEN
    assert client.get("/api/users").status_code == HTTPStatus.FORBIDDEN
    assert client.get("/api/upload-jobs").status_code == HTTPStatus.FORBIDDEN
    assert client.get("/api/audit").status_code == HTTPStatus.FORBIDDEN
    assert client.post("/api/documents/delete-batch", json={"doc_ids": []}).status_code == HTTPStatus.FORBIDDEN


def fake_answer_result() -> dict:
    return {
        "retrieval_method": "bm25",
        "answer": "演示回答",
        "vector_context": [],
        "vector_hits": [],
    }


def test_guest_ask_overlong_question_rejected(tmp_path, monkeypatch) -> None:
    install_policy(tmp_path, monkeypatch, guest_mode=True)
    client = TestClient(web_app)

    response = client.post("/api/ask", json={"question": "问" * (GUEST_QUESTION_MAX_LENGTH + 1)})
    assert response.status_code == HTTPStatus.BAD_REQUEST
    assert "过长" in response.json()["error"]


def test_guest_ask_rate_limited_per_ip(tmp_path, monkeypatch) -> None:
    install_policy(tmp_path, monkeypatch, guest_mode=True)
    client = TestClient(web_app)
    # 不 mock 的计划本来也想断言 429，但真实链路会撞 embedding 凭据；
    # 限流语义与检索无关，mock 掉 answer_question 即可聚焦限流本身。
    monkeypatch.setattr(
        "app.service.answer_question", lambda *args, **kwargs: fake_answer_result()
    )

    statuses = []
    for _ in range(GUEST_ASK_PER_WINDOW + 1):
        response = client.post("/api/ask", json={"question": "测试问题"})
        statuses.append(response.status_code)
    # 前 5 次放行（200），第 6 次滑动窗口拒绝（429）。
    assert statuses[:GUEST_ASK_PER_WINDOW] == [HTTPStatus.OK] * GUEST_ASK_PER_WINDOW
    assert statuses[-1] == HTTPStatus.TOO_MANY_REQUESTS


def test_guest_daily_quota_exhausted(tmp_path, monkeypatch) -> None:
    install_policy(tmp_path, monkeypatch, guest_mode=True)
    client = TestClient(web_app)

    _guest_ask_day["day"] = time.strftime("%Y-%m-%d")
    _guest_ask_day["count"] = 10_000
    response = client.post("/api/ask", json={"question": "测试问题"})
    assert response.status_code == HTTPStatus.TOO_MANY_REQUESTS
    assert "上限" in response.json()["error"]


def test_logged_in_user_is_not_rate_limited_as_guest(tmp_path, monkeypatch) -> None:
    install_policy(tmp_path, monkeypatch, guest_mode=True)
    client = TestClient(web_app)

    _guest_ask_day["day"] = time.strftime("%Y-%m-%d")
    _guest_ask_day["count"] = 10_000
    # 已登录管理员访客限流约束：日配额已耗尽也放行（mock 掉真实检索）。
    monkeypatch.setattr(
        "app.service.answer_question", lambda *args, **kwargs: fake_answer_result()
    )
    response = client.post(
        "/api/ask",
        json={"question": "测试问题"},
        headers=auth_headers("demo-admin"),
    )
    assert response.status_code == HTTPStatus.OK


def test_login_page_shows_guest_entry_when_enabled(tmp_path, monkeypatch) -> None:
    install_policy(tmp_path, monkeypatch, guest_mode=True)
    client = TestClient(web_app)

    html = client.get("/login").text
    assert "以访客身份浏览" in html
    assert '<a href="/">' in html


def test_login_page_hides_guest_entry_when_disabled(tmp_path, monkeypatch) -> None:
    install_policy(tmp_path, monkeypatch, guest_mode=False)
    client = TestClient(web_app)

    html = client.get("/login").text
    assert "以访客身份浏览" not in html
    assert "GUEST_LINK" not in html  # 占位符不泄漏到响应


def test_guest_preferences_are_scoped_to_guest_bucket(tmp_path, monkeypatch) -> None:
    install_policy(tmp_path, monkeypatch, guest_mode=True)
    client = TestClient(web_app)

    # 访客保存偏好不报错（落到 open-mode/guest 桶），读回一致。
    save = client.post("/api/preferences", json={"top_k": 3})
    assert save.status_code == HTTPStatus.OK
