from http import HTTPStatus

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.web import (
    RequestError,
    _index_model_info,
    _read_bool,
    _read_config_updates,
    _read_request_model,
    _serve_static,
    _status_payload,
)
from app.access import UserContext


def test_read_bool_does_not_treat_strings_as_true() -> None:
    with pytest.raises(RequestError) as error:
        _read_bool({"rebuild": "false"}, "rebuild")

    assert error.value.status == HTTPStatus.BAD_REQUEST


def test_json_body_rejects_non_object_payload() -> None:
    from app.web import app

    client = TestClient(app)

    response = client.post("/api/login", json=["not", "an", "object"])

    assert response.status_code == HTTPStatus.BAD_REQUEST
    assert response.json() == {"error": "JSON body must be an object"}


def test_json_body_rejects_missing_or_wrong_content_type() -> None:
    from app.web import app

    client = TestClient(app)
    for headers in ({}, {"Content-Type": "text/plain"}):
        response = client.post("/api/login", content=b"{}", headers=headers)

        assert response.status_code == HTTPStatus.UNSUPPORTED_MEDIA_TYPE
        assert response.json() == {"error": "Expected application/json"}


def test_json_body_rejects_oversized_body(monkeypatch) -> None:
    from app.web import app

    monkeypatch.setattr(
        "app.web.get_settings",
        lambda: Settings(max_request_bytes=4),
    )
    client = TestClient(app)

    response = client.post("/api/login", json={"question": "too large"})

    assert response.status_code == HTTPStatus.REQUEST_ENTITY_TOO_LARGE
    assert response.json() == {"error": "Request body is too large"}


def test_unhandled_error_details_are_hidden(monkeypatch) -> None:
    from types import SimpleNamespace

    from app.web import app

    settings = Settings(_env_file=None)
    monkeypatch.setattr("app.web.get_settings", lambda: settings)
    monkeypatch.setattr(
        "app.service.answer_question",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("secret detail")),
    )
    client = TestClient(app, raise_server_exceptions=False)

    response = client.post("/api/ask", json={"question": "test"})

    assert response.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
    assert response.json() == {"error": "Internal server error"}


def test_static_path_traversal_is_not_served(tmp_path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("secret", encoding="utf-8")

    with pytest.raises(RequestError) as error:
        _serve_static(secret, "text/plain")

    assert error.value.status == HTTPStatus.NOT_FOUND


def test_status_lists_every_supported_document(tmp_path, monkeypatch) -> None:
    for name in ("book.pdf", "notes.md", "plain.txt", "ignored.csv"):
        (tmp_path / name).touch()
    settings = Settings(data_dir=tmp_path, chroma_persist_dir=tmp_path / "chroma")
    monkeypatch.setattr("app.web.get_settings", lambda: settings)

    status = _status_payload()

    assert {path.rsplit("/", 1)[-1] for path in status["supported_files"]} == {
        "book.pdf",
        "notes.md",
        "plain.txt",
    }


def test_read_config_updates_rejects_non_url_base() -> None:
    with pytest.raises(RequestError) as error:
        _read_config_updates({"openai_base_url": "ftp://gateway"})

    assert error.value.status == HTTPStatus.BAD_REQUEST


def test_read_config_updates_keeps_empty_base_url_but_drops_empty_keys() -> None:
    updates = _read_config_updates(
        {
            "openai_base_url": "https://gateway.example/v1",
            "embedding_base_url": "",
            "openai_api_key": "",
            "embedding_api_key": "sk-embed",
        }
    )

    assert updates == {
        "openai_base_url": "https://gateway.example/v1",
        "embedding_base_url": "",
        "embedding_api_key": "sk-embed",
    }


def test_read_config_updates_accepts_model_names() -> None:
    updates = _read_config_updates(
        {"llm_model": "glm-4.5", "embedding_model": "bge-m3:q8_0", "openai_base_url": ""}
    )

    assert updates == {
        "llm_model": "glm-4.5",
        "embedding_model": "bge-m3:q8_0",
        "openai_base_url": "",
    }


def test_read_config_updates_rejects_model_name_with_spaces() -> None:
    with pytest.raises(RequestError) as error:
        _read_config_updates({"llm_model": "glm 4.5"})

    assert error.value.status == HTTPStatus.BAD_REQUEST


def test_read_config_updates_drops_blank_model_name() -> None:
    assert _read_config_updates({"llm_model": "   "}) == {}


def test_index_model_info_flags_a_mismatch(tmp_path) -> None:
    from rag.index_manifest import write_index_manifest

    chroma = tmp_path / "chroma"
    write_index_manifest(chroma, "bge-small-zh:q8_0")
    settings = Settings(
        _env_file=None,
        chroma_persist_dir=chroma,
        embedding_model="bge-m3:q8_0",
    )

    assert _index_model_info(settings) == {
        "index_embedding_model": "bge-small-zh:q8_0",
        "embedding_model_mismatch": True,
    }


def test_index_model_info_is_quiet_without_a_manifest(tmp_path) -> None:
    settings = Settings(
        _env_file=None,
        chroma_persist_dir=tmp_path / "chroma",
        embedding_model="bge-m3:q8_0",
    )

    assert _index_model_info(settings) == {
        "index_embedding_model": "",
        "embedding_model_mismatch": False,
    }


def test_index_model_info_is_quiet_when_models_match(tmp_path) -> None:
    from rag.index_manifest import write_index_manifest

    chroma = tmp_path / "chroma"
    write_index_manifest(chroma, "bge-small-zh:q8_0")
    settings = Settings(
        _env_file=None,
        chroma_persist_dir=chroma,
        embedding_model="bge-small-zh:q8_0",
    )

    assert _index_model_info(settings) == {
        "index_embedding_model": "bge-small-zh:q8_0",
        "embedding_model_mismatch": False,
    }


def test_read_config_updates_accepts_mineru_token_and_version() -> None:
    updates = _read_config_updates(
        {"mineru_api_token": "  secret-token  ", "mineru_model_version": "pipeline"}
    )

    assert updates == {
        "mineru_api_token": "secret-token",
        "mineru_model_version": "pipeline",
    }


def test_read_config_updates_drops_blank_mineru_token() -> None:
    assert _read_config_updates({"mineru_api_token": "   "}) == {}


def test_read_config_updates_rejects_unknown_mineru_version() -> None:
    with pytest.raises(RequestError) as error:
        _read_config_updates({"mineru_model_version": "turbo"})

    assert error.value.status == HTTPStatus.BAD_REQUEST


def test_read_config_updates_rejects_removed_structurize_provider() -> None:
    # markitdown 已移除，structurize_provider 不再是可配置字段：任何值都应被拒。
    with pytest.raises(RequestError) as error:
        _read_config_updates({"structurize_provider": "mineru"})

    assert error.value.status == HTTPStatus.BAD_REQUEST


@pytest.fixture
def conversation_store(tmp_path, monkeypatch):
    from app import conversations

    monkeypatch.setenv("CONVERSATIONS_FILE", str(tmp_path / "conversations.json"))
    monkeypatch.setattr(conversations, "_store", None)
    yield conversations.get_conversation_store()
    monkeypatch.setattr(conversations, "_store", None)


def _user(user_id: str):
    return UserContext(user_id, frozenset({"public"}))


def make_client(monkeypatch, settings=None, user=None):
    """TestClient with Settings/identity patched at the module boundary."""

    from app.web import app

    monkeypatch.setattr("app.web.get_settings", lambda: settings or Settings(_env_file=None))
    if user is not Ellipsis:
        monkeypatch.setattr("app.web._current_user", lambda request, settings=None: user)
    return TestClient(app)


def test_conversation_list_only_returns_the_callers_own(conversation_store, monkeypatch) -> None:
    conversation_store.create("alice")
    conversation_store.create("bob")

    client = make_client(monkeypatch, user=_user("bob"))
    response = client.get("/api/conversations")

    assert response.status_code == HTTPStatus.OK
    body = response.json()
    assert [c["title"] for c in body["conversations"]] == ["新对话"]
    assert len(body["conversations"]) == 1


def test_reading_another_users_conversation_is_forbidden(conversation_store, monkeypatch) -> None:
    alice = conversation_store.create("alice")

    client = make_client(monkeypatch, user=_user("bob"))
    response = client.get(f"/api/conversations/{alice['id']}")

    assert response.status_code == HTTPStatus.FORBIDDEN


def test_reading_an_unknown_conversation_is_404(conversation_store, monkeypatch) -> None:
    client = make_client(monkeypatch, user=_user("alice"))

    response = client.get("/api/conversations/does-not-exist")

    assert response.status_code == HTTPStatus.NOT_FOUND


def test_deleting_another_users_conversation_is_forbidden(conversation_store, monkeypatch) -> None:
    alice = conversation_store.create("alice")

    client = make_client(monkeypatch, user=_user("bob"))
    response = client.delete(f"/api/conversations/{alice['id']}")

    assert response.status_code == HTTPStatus.FORBIDDEN


def test_creating_an_answer_job_for_another_users_conversation_is_forbidden(
    conversation_store, monkeypatch
) -> None:
    from types import SimpleNamespace

    alice = conversation_store.create("alice")
    monkeypatch.setattr(
        "app.answer_jobs.get_answer_store",
        lambda: SimpleNamespace(create=lambda *a, **k: pytest.fail("归属校验失败时不应创建任务")),
    )

    client = make_client(monkeypatch, user=_user("bob"))
    response = client.post(
        "/api/answer-jobs", json={"question": "试探", "conversation_id": alice["id"]}
    )

    assert response.status_code == HTTPStatus.FORBIDDEN


def test_creating_an_answer_job_with_a_bad_conversation_id_type_is_rejected(
    conversation_store, monkeypatch
) -> None:
    client = make_client(monkeypatch, user=_user("alice"))
    response = client.post(
        "/api/answer-jobs", json={"question": "q", "conversation_id": 42}
    )

    assert response.status_code == HTTPStatus.BAD_REQUEST
    assert response.json() == {"error": "conversation_id must be a string"}


@pytest.mark.parametrize("value", [None, "", "bad model", 42, "x" * 129])
def test_request_model_rejects_invalid_input(value, monkeypatch):
    monkeypatch.setattr("app.web.get_settings", lambda: Settings(_env_file=None))
    with pytest.raises(RequestError) as error:
        _read_request_model({"llm_model": value}, None)
    assert error.value.status == HTTPStatus.BAD_REQUEST


def test_request_model_preserves_existing_selection_permission(monkeypatch):
    monkeypatch.setattr("app.web.get_settings", lambda: Settings(_env_file=None, llm_model="default"))

    def deny(request):
        raise RequestError(HTTPStatus.FORBIDDEN, "admin required")

    monkeypatch.setattr("app.web._require_admin", deny)
    assert _read_request_model({}, None) is None
    assert _read_request_model({"llm_model": "default"}, None) == "default"
    with pytest.raises(RequestError) as error:
        _read_request_model({"llm_model": "other"}, None)
    assert error.value.status == HTTPStatus.FORBIDDEN


@pytest.mark.parametrize("kind", ["ask", "answer", "aggregate"])
def test_request_model_reaches_each_execution_path_without_global_write(monkeypatch, kind):
    from types import SimpleNamespace

    settings = Settings(_env_file=None, llm_model="default")
    observed = {}

    def create(*args, **kwargs):
        observed.update(kwargs)
        return {"id": "fake"}

    def answer(question, run_settings, **kwargs):
        observed["llm_model"] = run_settings.llm_model
        assert run_settings is not settings
        return {"answer": "mock", "retrieval_method": "vector"}

    monkeypatch.setattr("app.web.get_settings", lambda: settings)
    monkeypatch.setattr("app.answer_jobs.get_answer_store", lambda: SimpleNamespace(create=create))
    monkeypatch.setattr("app.aggregate_jobs.get_aggregate_store", lambda: SimpleNamespace(create=create))
    monkeypatch.setattr("app.service.answer_question", answer)

    client = make_client(monkeypatch, settings=settings, user=_user("alice"))
    response = client.post(
        {"ask": "/api/ask", "answer": "/api/answer-jobs", "aggregate": "/api/aggregate-jobs"}[kind],
        json={"question": "mock", "llm_model": "conversation-model"},
    )

    assert response.status_code in (200, 202)
    assert observed["llm_model"] == "conversation-model"
    assert settings.llm_model == "default"
