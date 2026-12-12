"""评估端点的行为：权限、参数校验、以及「取不到的 id 要报出来」。

端点都不返回召回正文（只有 run 返回 id），所以这里主要盯住参数与写入侧。
"""

import json
import tempfile
from http import HTTPStatus
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.eval_store import read_questions
from app.web import RequestError, _read_k_list, _string_list, app as web_app
from app.web_auth import create_session


@pytest.fixture
def policy_file(tmp_path: Path) -> Path:
    path = tmp_path / "access_policy.json"
    path.write_text(
        json.dumps(
            {
                "admins": ["alice"],
                "users": {"alice": {"groups": []}, "bob": {"groups": []}},
                "knowledge_bases": {"default": {"group": "public"}},
                "documents": {},
            }
        ),
        encoding="utf-8",
    )
    return path


def make_client(*, user_id="alice", monkeypatch=None, settings=None) -> TestClient:
    """真实会话 cookie：web_auth_file 指向临时文件，secret 固定 test-secret。"""

    if user_id is not None:
        auth_path = Path(tempfile.gettempdir()) / f"rag-test-auth-{user_id}.json"
        auth_path.write_text('{"secret": "test-secret"}', encoding="utf-8")
        if settings is not None:
            settings = settings.model_copy(update={"web_auth_file": auth_path})
        else:
            settings = Settings(
                _env_file=None, web_auth_file=auth_path
            )
    if monkeypatch is not None:
        monkeypatch.setattr(
            "app.web.get_settings",
            lambda: settings or Settings(_env_file=None),
        )
    client = TestClient(web_app)
    if user_id is not None:
        client.headers["Cookie"] = f"rag_session={create_session(user_id, 'test-secret')}"
    return client


# --- 解析辅助 ---------------------------------------------------------------


def test_read_k_list_defaults_and_sorts() -> None:
    assert _read_k_list(None) == [1, 3, 5]
    assert _read_k_list([5, 1, 3, 3]) == [1, 3, 5]


@pytest.mark.parametrize("bad", ["abc", [0], [-1], [1.5], [True], {"k": 1}, []])
def test_read_k_list_rejects_junk(bad) -> None:
    """非法 K 要报 400，不能悄悄退回默认——两次跑批 cutoff 不同，快照对比就没意义了。"""

    if bad == []:
        # 空列表退回默认值，不算非法
        assert _read_k_list(bad) == [1, 3, 5]
        return
    with pytest.raises(RequestError) as error:
        _read_k_list(bad)
    assert error.value.status == HTTPStatus.BAD_REQUEST


def test_string_list_ignores_non_lists_and_blanks() -> None:
    assert _string_list(None) == []
    assert _string_list("not-a-list") == []
    assert _string_list(["a", "  ", "b"]) == ["a", "b"]


# --- 权限 -------------------------------------------------------------------


@pytest.mark.parametrize(
    "action", ["import", "label", "retrieve", "run"]
)
def test_eval_actions_require_admin(
    action: str, policy_file: Path, monkeypatch
) -> None:
    monkeypatch.setenv("ACCESS_POLICY_FILE", str(policy_file))
    client = make_client(user_id="bob", monkeypatch=monkeypatch)

    response = client.post(f"/api/eval/{action}", json={})

    assert response.status_code == HTTPStatus.FORBIDDEN


def test_unknown_eval_action_is_not_found() -> None:
    client = make_client(user_id=None, monkeypatch=None)

    response = client.post("/api/eval/nope", json={})

    assert response.status_code == HTTPStatus.NOT_FOUND


# --- 标注 -------------------------------------------------------------------


def resolved(*chunk_ids: str) -> dict[str, dict]:
    return {
        chunk_id: {
            "chunk_id": chunk_id,
            "text": f"{chunk_id} 正文",
            "doc_id": chunk_id.split("#")[0],
            "section_path": "",
            "page": None,
        }
        for chunk_id in chunk_ids
    }


def test_label_saves_and_reports_unresolved_ids(monkeypatch, policy_file) -> None:
    """取不到的 id 必须回给前端——否则标注静悄悄地少一块，没人会发现。"""

    monkeypatch.setenv("ACCESS_POLICY_FILE", str(policy_file))
    monkeypatch.setattr(
        "app.service.resolve_chunks",
        lambda settings, ids: resolved("good#chunk_001"),
    )
    client = make_client(user_id="alice", monkeypatch=monkeypatch)

    response = client.post(
        "/api/eval/label",
        json={
            "question": "问题",
            "relevant_chunk_ids": ["good#chunk_001", "typo#chunk_999"],
        },
    )

    body = response.json()
    assert body["relevant_chunk_ids"] == ["good#chunk_001"]
    assert body["unresolved"] == ["typo#chunk_999"]
    assert read_questions()[0]["relevant_chunk_ids"] == ["good#chunk_001"]


def test_label_requires_a_question(monkeypatch, policy_file) -> None:
    monkeypatch.setenv("ACCESS_POLICY_FILE", str(policy_file))
    client = make_client(user_id="alice", monkeypatch=monkeypatch)

    response = client.post("/api/eval/label", json={"relevant_chunk_ids": ["a#chunk_001"]})

    assert response.status_code == HTTPStatus.BAD_REQUEST


# --- 检索 -------------------------------------------------------------------


def test_retrieve_forwards_the_retrieval_params(monkeypatch, policy_file) -> None:
    captured: dict = {}

    def fake_retrieve(question, settings, **kwargs):
        captured.update(question=question, **kwargs)
        return []

    monkeypatch.setenv("ACCESS_POLICY_FILE", str(policy_file))
    monkeypatch.setattr("app.service.retrieve_question", fake_retrieve)
    client = make_client(user_id="alice", monkeypatch=monkeypatch)

    response = client.post(
        "/api/eval/retrieve",
        json={
            "question": "问题",
            "retrieval_method": "bm25",
            "top_k": 7,
            "candidate_pool": 50,
            "similarity_threshold": 0.5,
        },
    )

    assert captured["question"] == "问题"
    assert captured["retrieval_method"] == "bm25"
    assert captured["top_k"] == 7
    assert captured["candidate_pool"] == 50
    assert captured["similarity_threshold"] == 0.5
    assert response.json() == {"hits": []}


def test_retrieve_rejects_an_unknown_method(monkeypatch, policy_file) -> None:
    monkeypatch.setenv("ACCESS_POLICY_FILE", str(policy_file))
    client = make_client(user_id="alice", monkeypatch=monkeypatch)

    response = client.post(
        "/api/eval/retrieve", json={"question": "问题", "retrieval_method": "semantic"}
    )

    assert response.status_code == HTTPStatus.BAD_REQUEST


# --- 跑批 -------------------------------------------------------------------


def test_run_omits_hit_text_and_passes_ks(monkeypatch, policy_file) -> None:
    """跑批响应不带 hit 正文——几十道题的正文字段会让响应白白变大。"""

    captured: dict = {}

    def fake_run(settings, questions, **kwargs):
        captured.update(questions=questions, **kwargs)
        return {
            "rows": [
                {
                    "id": "q1",
                    "question": "问题",
                    "retrieved": ["a#chunk_001"],
                    "relevant": ["a#chunk_001"],
                    "stale": [],
                    "elapsed": 0.1234,
                    "hits": [{"chunk_id": "a#chunk_001", "text": "很长的正文" * 50}],
                }
            ],
            "summary": {"precision@1": 1.0, "mrr": 1.0},
            "labelled": 1,
            "total": 1,
            "stale_total": 0,
        }

    monkeypatch.setenv("ACCESS_POLICY_FILE", str(policy_file))
    monkeypatch.setattr("app.eval_runner.run_batch", fake_run)
    monkeypatch.setattr("app.service.anchor_eval_labels", lambda settings, questions: questions)
    client = make_client(user_id="alice", monkeypatch=monkeypatch)

    response = client.post("/api/eval/run", json={"ks": [1, 3]})

    assert captured["ks"] == [1, 3]
    body = response.json()
    assert body["labelled"] == 1
    assert body["questions"][0]["retrieved"] == ["a#chunk_001"]
    assert body["questions"][0]["elapsed_ms"] == 123.4
    assert "hits" not in body["questions"][0]
    assert "很长的正文" not in json.dumps(body, ensure_ascii=False)


def test_run_uses_the_default_ks_when_absent(monkeypatch, policy_file) -> None:
    captured: dict = {}

    def fake_run(settings, questions, **kwargs):
        captured.update(kwargs)
        return {"rows": [], "summary": {}, "labelled": 0, "total": 0, "stale_total": 0}

    monkeypatch.setenv("ACCESS_POLICY_FILE", str(policy_file))
    monkeypatch.setattr("app.eval_runner.run_batch", fake_run)
    monkeypatch.setattr("app.service.anchor_eval_labels", lambda settings, questions: questions)
    client = make_client(user_id="alice", monkeypatch=monkeypatch)

    response = client.post("/api/eval/run", json={})

    assert response.status_code == 200
    assert captured["ks"] == [1, 3, 5]


def test_eval_batch_surfaces_degraded_parallel_recall(monkeypatch) -> None:
    from app.eval_runner import run_batch

    def retrieve(*args, **kwargs):
        kwargs["progress"]("vector_search", "degraded", {
            "recall_detail": {
                "status": "degraded", "succeeded_paths": ["bm25"], "failed_paths": ["vector"],
            },
        })
        return []

    monkeypatch.setattr("app.service.retrieve_question", retrieve)
    result = run_batch(
        Settings(_env_file=None),
        [{"id": "q1", "question": "问题", "relevant_chunk_ids": []}],
        ks=[1], method="hybrid",
    )

    assert result["rows"][0]["recall"]["status"] == "degraded"
    assert result["performance"]["recall_degraded"] == 1
