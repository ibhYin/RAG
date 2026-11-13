import json

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.preferences import read_preferences, save_preferences
from app.web import app as web_app


def test_preferences_defaults_and_account_persistence(tmp_path, monkeypatch):
    path = tmp_path / "preferences.json"
    monkeypatch.setenv("USER_PREFERENCES_FILE", str(path))
    settings = Settings(_env_file=None)
    assert read_preferences("alice", settings)["rerank_enabled"] is False
    saved = save_preferences("alice", {"rerank_enabled": True, "rerank_pool_size": 70,
                             "rerank_score_threshold": .2}, settings)
    assert read_preferences("alice", settings) == saved
    assert read_preferences("bob", settings)["rerank_pool_size"] == 50
    assert "api_key" not in path.read_text()
    assert path.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("updates", [{"owner": "bob"}, {"rerank_api_key": "bad"},
    {"rerank_enabled": "true"}, {"rerank_pool_size": True}, {"rerank_pool_size": 501},
    {"rerank_score_filter_enabled": True}, {"rerank_score_threshold": float("nan")},
    {"rerank_score_threshold": 1.1}])
def test_preferences_reject_invalid_updates(updates):
    with pytest.raises(ValueError):
        save_preferences("alice", updates, Settings(_env_file=None))


def test_failed_preference_write_preserves_existing_data(tmp_path, monkeypatch):
    path = tmp_path / "preferences.json"
    monkeypatch.setenv("USER_PREFERENCES_FILE", str(path))
    settings = Settings(_env_file=None)
    save_preferences("alice", {"rerank_enabled": True}, settings)
    before = path.read_bytes()
    monkeypatch.setattr("app.preferences.os.replace", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        save_preferences("bob", {"rerank_pool_size": 80}, settings)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_corrupt_preferences_are_not_overwritten(tmp_path, monkeypatch):
    path = tmp_path / "preferences.json"
    monkeypatch.setenv("USER_PREFERENCES_FILE", str(path))
    path.write_text("broken")
    with pytest.raises(ValueError):
        save_preferences("alice", {}, Settings(_env_file=None))
    assert path.read_text() == "broken"


def test_rerank_config_validation_and_secret_view(monkeypatch):
    from app.config import endpoint_credentials, rerank_base_url, rerank_endpoint_url, runtime_config_view
    from app.web import _read_config_updates
    settings = Settings(_env_file=None, rerank_api_key="fake-private-secret")
    monkeypatch.setattr("app.config.get_settings", lambda: settings)
    view = runtime_config_view()
    assert view["rerank_api_key_set"] is True
    assert "fake-private-secret" not in json.dumps(view)
    assert _read_config_updates({"rerank_api_key": ""}) == {}
    assert _read_config_updates({"rerank_enabled": False}) == {"rerank_enabled": "false"}
    assert endpoint_credentials("rerank") == (settings.rerank_url, "fake-private-secret")
    assert rerank_base_url("https://api.siliconflow.cn/v1/rerank") == "https://api.siliconflow.cn/v1"
    assert rerank_base_url("https://api.siliconflow.cn/v1/") == "https://api.siliconflow.cn/v1"
    assert rerank_endpoint_url("https://api.siliconflow.cn/v1") == "https://api.siliconflow.cn/v1/rerank"
    with pytest.raises(ValueError):
        Settings(_env_file=None, rerank_score_filter_enabled=True)
    with pytest.raises(ValueError):
        Settings(_env_file=None, rerank_url="https://user:secret@example.test/rerank")


def test_rerank_test_endpoint_returns_diagnostic_without_candidates(monkeypatch):
    settings = Settings(_env_file=None, rerank_api_key="fake-private-secret")
    monkeypatch.setattr("app.web.get_settings", lambda: settings)
    monkeypatch.setattr("rag.reranker.rerank_hits", lambda *args: ([], {
        "status": "degraded", "reason": "fallback", "error_message": "timeout",
        "candidates": [{"text": "must not leave the server"}],
    }))
    client = TestClient(web_app)
    response = client.post("/api/rerank/test")
    body = response.json()
    assert body["status"] == "degraded" and "candidates" not in body


def test_rerank_model_catalog_accepts_base_url_and_filters_models(monkeypatch):
    settings = Settings(_env_file=None)
    captured = {}
    monkeypatch.setattr("app.web.get_settings", lambda: settings)
    def list_models(base_url, api_key):
        captured.update(base_url=base_url, api_key=api_key)
        return {"scope": "cloud", "models": [
            {"id": "BAAI/bge-reranker-v2-m3"}, {"id": "Qwen/Qwen3-Embedding-8B"},
        ], "error": ""}
    monkeypatch.setattr("app.model_catalog.list_models", list_models)
    client = TestClient(web_app)
    response = client.post("/api/models", json={"target": "rerank", "base_url": "https://api.siliconflow.cn/v1", "api_key": "fake"})
    body = response.json()
    assert captured == {"base_url": "https://api.siliconflow.cn/v1", "api_key": "fake"}
    assert [model["id"] for model in body["models"]] == ["BAAI/bge-reranker-v2-m3"]


def test_preferences_api_scopes_by_authenticated_identity(monkeypatch):
    from app.access import UserContext
    settings = Settings(_env_file=None)
    monkeypatch.setattr("app.web.get_settings", lambda: settings)
    client = TestClient(web_app)
    client.headers["X-Test-User"] = "alice"
    monkeypatch.setattr(
        "app.web._current_user",
        lambda request, settings=None: UserContext("alice", frozenset({"public"})),
    )
    response = client.post("/api/preferences", json={"rerank_pool_size": 90})
    assert response.json()["rerank_pool_size"] == 90
    monkeypatch.setattr(
        "app.web._current_user",
        lambda request, settings=None: UserContext("bob", frozenset({"public"})),
    )
    response = client.get("/api/preferences")
    assert response.json()["rerank_pool_size"] == 50


def test_answer_request_uses_saved_preferences_and_per_request_overrides(monkeypatch):
    from types import SimpleNamespace
    from app.access import UserContext
    settings = Settings(_env_file=None)
    save_preferences("alice", {"rerank_enabled": True, "rerank_pool_size": 70}, settings)
    monkeypatch.setattr("app.web.get_settings", lambda: settings)
    captured = {}
    def create(*args, **kwargs):
        captured.update(kwargs)
        return {"id": "mock"}
    monkeypatch.setattr("app.answer_jobs.get_answer_store", lambda: SimpleNamespace(create=create))
    monkeypatch.setattr(
        "app.web._current_user",
        lambda request, settings=None: UserContext("alice", frozenset({"public"})),
    )
    client = TestClient(web_app)
    payload = {"question": "mock question"}
    response = client.post("/api/answer-jobs", json=payload)
    assert response.status_code == 202
    assert captured["rerank_options"]["rerank_enabled"] is True
    assert captured["rerank_options"]["rerank_pool_size"] == 70
    response = client.post("/api/answer-jobs", json={**payload, "rerank_enabled": False})
    assert response.status_code == 202
    assert captured["rerank_options"]["rerank_enabled"] is False
    assert read_preferences("alice", settings)["rerank_enabled"] is True
    assert settings.rerank_enabled is False
