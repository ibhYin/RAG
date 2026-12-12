"""FastAPI 迁移后的 HTTP 契约检查：错误形状、安全头、重定向、页面路由。

旧标准库实现的 `_send_json`/`_send_security_headers` 行为在这里以真实 HTTP 语义钉住：
前端 `requestJson` 依赖 `{"error": ...}` 形状与精确状态码，这些测试防止迁移回归。
"""

import json
from http import HTTPStatus
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.web import ARCHITECTURE_PAGE, app as web_app
from app.web_auth import create_session


def auth_headers(user_id: str, secret: str = "test-secret") -> dict:
    return {"Cookie": f"rag_session={create_session(user_id, secret)}"}


def install_policy(tmp_path: Path, monkeypatch) -> Settings:
    """最小策略：demo-admin 是管理员，需要登录。"""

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
        _env_file=None, access_policy_file=policy_path, web_auth_file=auth_path
    )
    monkeypatch.setattr("app.web.get_settings", lambda: settings)
    return settings


def test_unknown_route_returns_json_error_shape() -> None:
    client = TestClient(web_app)
    response = client.get("/api/definitely-not-a-route")

    assert response.status_code == HTTPStatus.NOT_FOUND
    assert "error" in response.json()


def test_api_responses_carry_security_headers_and_no_store() -> None:
    client = TestClient(web_app)
    response = client.get("/api/status")

    assert response.headers["content-security-policy"] == "default-src 'self'; base-uri 'none'"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["cache-control"] == "no-store"


def test_static_responses_are_no_cache() -> None:
    client = TestClient(web_app)
    response = client.get("/static/js/core.js")

    assert response.status_code == HTTPStatus.OK
    assert response.headers["cache-control"] == "no-cache"
    for asset in ("favicon.svg", "landscape.svg"):
        image = client.get(f"/static/{asset}")
        assert image.status_code == HTTPStatus.OK
        assert image.headers["content-type"] == "image/svg+xml"


def test_index_redirects_to_login_when_policy_requires_it(tmp_path, monkeypatch) -> None:
    install_policy(tmp_path, monkeypatch)
    client = TestClient(web_app)

    response = client.get("/", follow_redirects=False)

    assert response.status_code == HTTPStatus.SEE_OTHER
    assert response.headers["location"] == "/login"

    # 带有效会话则直接出页面
    response = client.get("/", headers=auth_headers("demo-admin"), follow_redirects=False)
    assert response.status_code == HTTPStatus.OK


def test_logout_redirect_clears_session() -> None:
    client = TestClient(web_app)
    response = client.get("/logout", follow_redirects=False)

    assert response.status_code == HTTPStatus.SEE_OTHER
    assert response.headers["location"] == "/login"
    assert "Max-Age=0" in response.headers["set-cookie"]
    assert response.headers["clear-site-data"] == '"cookies", "storage"'


def test_architecture_page_requires_admin(tmp_path, monkeypatch) -> None:
    settings = install_policy(tmp_path, monkeypatch)
    client = TestClient(web_app)

    # 无会话 → 401；普通用户（无策略身份）→ 403 语义由 admin 依赖给出
    response = client.get("/architecture")
    assert response.status_code == HTTPStatus.UNAUTHORIZED

    # 管理员 + 文件缺失 → 404 与生成提示
    missing = settings.model_copy()
    monkeypatch.setattr("app.web.ARCHITECTURE_PAGE", tmp_path / "absent.html")
    response = client.get("/architecture", headers=auth_headers("demo-admin"))
    assert response.status_code == HTTPStatus.NOT_FOUND
    assert "build_architecture_page" in response.json()["error"]

    # 管理员 + 文件存在 → 200，且 CSP 单独放宽并带 X-Frame-Options
    page = tmp_path / "arch.html"
    page.write_text("<html><body>arch</body></html>", encoding="utf-8")
    monkeypatch.setattr("app.web.ARCHITECTURE_PAGE", page)
    response = client.get("/architecture", headers=auth_headers("demo-admin"))
    assert response.status_code == HTTPStatus.OK
    assert "unsafe-inline" in response.headers["content-security-policy"]
    assert response.headers["x-frame-options"] == "DENY"


def test_lifespan_runs_recovery_and_closes_vector_stores(tmp_path, monkeypatch) -> None:
    """uvicorn 生命周期：启动抢文件锁并恢复任务，停机关闭向量库连接。"""

    settings = Settings(_env_file=None, data_dir=tmp_path, chroma_persist_dir=tmp_path / "chroma")
    monkeypatch.setattr("app.web.get_settings", lambda: settings)

    calls = []
    monkeypatch.setattr("app.indexes.recover_migration", lambda *a: calls.append("recover"))
    monkeypatch.setattr(
        "app.uploads.get_upload_store",
        lambda: type(
            "Store",
            (),
            {
                "_jobs": {},
                "_executor": type("Ex", (), {"shutdown": staticmethod(lambda wait=True: calls.append("executor"))})(),
                "recover": lambda self: calls.append("uploads"),
            },
        )(),
    )

    class Lock:
        def __enter__(self):
            calls.append("lock-in")
            return self

        def __exit__(self, *args):
            calls.append("lock-out")

    monkeypatch.setattr(
        "rag.vector_store.index_directory_lock",
        lambda root, exclusive=False: Lock(),
    )
    monkeypatch.setattr(
        "app.service.knowledge_base_lock",
        type(
            "KBLock",
            (),
            {"write": staticmethod(lambda: Lock())},
        )(),
    )
    monkeypatch.setattr(
        "rag.vector_store.close_all_vector_stores",
        lambda: calls.append("closed"),
    )

    from app.web import _lifespan
    import asyncio

    async def run():
        async with _lifespan(web_app):
            calls.append("serving")

    asyncio.run(run())

    assert calls[:3] == ["lock-in", "recover", "uploads"]
    assert "serving" in calls
    # 停机顺序：先停上传线程池，再在写锁下关向量库，最后释放文件锁。
    assert calls.index("executor") < calls.index("closed")
    assert calls[-1] == "lock-out"


def test_directory_sync_preview_queue_cleanup_and_missing_file(tmp_path, monkeypatch):
    from app.uploads import UploadJobStore
    from rag.index_fingerprint import fingerprint_path

    settings = install_policy(tmp_path, monkeypatch)
    settings.data_dir = tmp_path / "raw"
    settings.data_dir.mkdir()
    settings.chroma_persist_dir = tmp_path / "index"
    source = settings.data_dir / "note.txt"
    source.write_text("knowledge base " * 200)
    (settings.data_dir / "link.txt").symlink_to(settings.access_policy_file)
    rows = {}

    class Store:
        def get(self, where, include):
            assert {"knowledge_base_id": settings.knowledge_base_id} in where.get("$and", [where])
            return {"ids": list(rows), "metadatas": list(rows.values())}

        def add_documents(self, documents, ids):
            rows.update(zip(ids, (d.metadata for d in documents)))

        def delete(self, ids):
            for key in ids:
                del rows[key]

    queue = UploadJobStore(settings, tmp_path / "jobs.json")
    monkeypatch.setattr("app.uploads.get_upload_store", lambda: queue)
    monkeypatch.setattr("app.service.index_management_store", lambda settings: Store())
    monkeypatch.setattr("rag.vector_store.get_vector_store", lambda *a, **kw: Store())
    monkeypatch.setattr("app.service.rebuild_bm25_index", lambda *a: None)
    monkeypatch.setattr("app.audit.record", lambda *a, **kw: None)
    monkeypatch.setattr(queue._executor, "submit", lambda fn, *args: fn(*args))
    client = TestClient(web_app)
    url = "/api/index-sync"
    assert client.post(url, json={"action": "preview"}).status_code in (401, 403)

    def post(action="preview", **kwargs):
        return client.post(url, headers=auth_headers("demo-admin"), json={"action": action, **kwargs})

    def check(status):
        response = post()
        assert response.status_code == 200, response.text
        plan = response.json()
        assert [x["status"] for x in plan["items"]] == [status]
        return plan["plan_id"]

    def sync(plan):
        response = post("sync", plan_id=plan)
        assert response.status_code == 202 and response.json()["status"] == "completed", response.text

    sync(check("new"))
    assert len(rows) > 1
    check("unchanged")
    source.write_text("short")
    old = check("changed")
    source.write_text("shorter")
    assert post("sync", plan_id=old).status_code == 409
    sync(check("changed"))
    assert len(rows) == 1
    meta = next(iter(rows.values()))
    rows["leftover"] = meta
    fingerprint_path(settings.chroma_persist_dir).unlink()
    sync(check("stale"))
    assert len(rows) == 1
    check("unchanged")
    source.unlink()
    missing = check("missing")
    assert post("sync", plan_id=missing).status_code == 409 and rows
    source.write_text("restored")
    assert post("remove", plan_id=missing, doc_id=meta["doc_id"]).status_code == 409 and rows
    source.unlink()
    assert post("remove", plan_id=check("missing"), doc_id=meta["doc_id"]).json()["deleted"] == 1
    assert not rows
    assert json.loads(fingerprint_path(settings.chroma_persist_dir).read_text()) == {}
    source.write_text("shorter")
    check("new")
