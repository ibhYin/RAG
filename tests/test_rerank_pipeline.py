from contextlib import contextmanager

import pytest
from unittest.mock import AsyncMock

from app.config import Settings
from app.service import answer_question, retrieve_question
from tests.test_reranker import Response


@pytest.mark.parametrize("method", ["vector", "bm25", "hybrid"])
def test_shared_pipeline_expands_candidates_reranks_outside_lock_and_uses_standalone_query(monkeypatch, method):
    held = []
    queries = []
    @contextmanager
    def read(wait=True):
        held.append(True)
        try:
            yield
        finally:
            held.pop()
    async def recall(*args, company=None):
        assert held
        question, settings, actual_method, limit = args[:4]
        assert limit == 50 and actual_method == method
        queries.append(question)
        hits = [{"chunk_id": f"doc#chunk_{i}", "rank": i + 1, "text": f"candidate-{i}",
                 "title": "doc", "doc_id": "doc", "source": "doc.md", "retrieval_method": method} for i in range(limit)]
        args[-1]("vector_search", "completed", vector_hits=hits, matches=len(hits))
        return hits
    def post(*a, **kwargs):
        assert not held, "remote reranking must never hold the knowledge-base read lock"
        assert kwargs["json"]["query"] == "改写后的独立问题"
        return Response({"results": [{"index": i, "relevance_score": i / 100} for i in range(50)]})
    monkeypatch.setattr("app.service.knowledge_base_lock.read", read)
    monkeypatch.setattr("app.service._access_context", lambda *a: (None, None))
    monkeypatch.setattr("app.service._retrieve_locked", recall)
    monkeypatch.setattr("httpx.AsyncClient.post", AsyncMock(side_effect=post))
    monkeypatch.setattr("chains.answer_chain.aplan_query", AsyncMock(return_value=(None, "改写后的独立问题", None)))
    monkeypatch.setattr("chains.answer_chain.generate_answer", lambda **kw: "mock answer")
    settings = Settings(_env_file=None, retrieval_method=method, rerank_enabled=True, rerank_api_key="fake")
    answer = answer_question("详细解释这个概念", settings, history=[{"question": "previous", "answer": "context"}])
    hits = retrieve_question("改写后的独立问题", settings)
    assert hits == answer["vector_hits"]
    assert len(hits) == 20 and hits[0]["chunk_id"] == "doc#chunk_49"
    assert queries == ["改写后的独立问题"] * 2


def test_aggregate_explicitly_disables_rerank(monkeypatch):
    from app.aggregate import run_aggregate
    def retrieve(question, settings, **kwargs):
        assert settings.rerank_enabled is False
        return []
    monkeypatch.setattr("app.aggregate.retrieve_question", retrieve)
    run_aggregate("theme", Settings(_env_file=None, rerank_enabled=True), sample_size=200, top_categories=3)


@pytest.mark.parametrize("status,reason,message", [
    ("skipped", "no_hits", "未检索到相关资料"),
    ("completed", "score_filter_empty", "没有达到相关性阈值"),
])
def test_no_evidence_skips_answer_generation(monkeypatch, status, reason, message):
    monkeypatch.setattr("chains.answer_chain.arewrite_query", AsyncMock(return_value="改写查询"))
    monkeypatch.setattr("app.service._access_context", lambda *a: (None, None))
    monkeypatch.setattr("app.service._retrieve_ranked", AsyncMock(return_value=([], {"status": status})))
    monkeypatch.setattr("chains.answer_chain.generate_answer", lambda **kw: pytest.fail("no evidence, no generation"))
    settings = Settings(_env_file=None, rerank_enabled=True, rerank_score_filter_enabled=True, rerank_score_threshold=.9)
    events = []
    result = answer_question("解释注意力机制", settings, progress=lambda *event: events.append(event))
    assert result["vector_hits"] == result["vector_context"] == []
    assert message in result["answer"]
    assert events[-1] == ("answer", "skipped", {"reason": reason})


@pytest.mark.parametrize("method,success_at", [("bm25", 2), ("vector", 3), ("hybrid", 3)])
def test_retry_uses_rewritten_query_and_only_relaxes_active_filter(monkeypatch, method, success_at):
    monkeypatch.setattr("app.service._access_context", lambda *a: (None, None))
    monkeypatch.setattr("app.service.list_companies", lambda settings: [])
    rewrite = AsyncMock(return_value="改写查询")
    monkeypatch.setattr("chains.answer_chain.arewrite_query", rewrite)
    monkeypatch.setattr("chains.answer_chain.generate_answer", lambda **kw: kw["question"])
    calls = []
    async def retrieve(query, config, mode, limit, threshold, *args, **kwargs):
        calls.append((query, threshold, config.rerank_score_threshold))
        hits = [{"rank": 1, "chunk_id": "doc#1", "doc_id": "doc", "title": "资料",
                 "source": "doc.md", "text": "证据"}] if len(calls) == success_at else []
        return hits, {"status": "completed" if mode == "hybrid" else "skipped"}
    monkeypatch.setattr("app.service._retrieve_ranked", retrieve)
    settings = Settings(_env_file=None, retrieval_method=method, similarity_threshold=.35,
                        rerank_enabled=method == "hybrid", rerank_score_filter_enabled=method == "hybrid",
                        rerank_score_threshold=.9)
    result = answer_question("原始问题", settings)
    assert result["answer"] == "原始问题"
    rewrite.assert_awaited_once()
    assert calls[:2] == [("原始问题", .35, .9), ("改写查询", .35, .9)]
    assert len(calls) == success_at
    if success_at == 3:
        expected = (.25, .9) if method == "vector" else (.35, .8)
        assert calls[-1] == ("改写查询", *expected)
    assert settings.rerank_score_threshold == .9


def test_rewrite_timeout_relaxes_original_vector_query(monkeypatch):
    monkeypatch.setattr("app.service._access_context", lambda *a: (None, None))
    monkeypatch.setattr("app.service.list_companies", lambda settings: [])
    monkeypatch.setattr("chains.answer_chain.arewrite_query", AsyncMock(side_effect=TimeoutError))
    retrieve = AsyncMock(return_value=([], {"status": "skipped"}))
    monkeypatch.setattr("app.service._retrieve_ranked", retrieve)
    monkeypatch.setattr("chains.answer_chain.generate_answer", lambda **kw: pytest.fail("no evidence"))
    result = answer_question("原始问题", Settings(_env_file=None), retrieval_method="vector",
                             similarity_threshold=.05)
    assert [(call.args[0], call.args[4]) for call in retrieve.await_args_list] == [
        ("原始问题", .05), ("原始问题", 0),
    ]
    assert "未检索到相关资料" in result["answer"]


pytestmark = pytest.mark.usefixtures("offline_query_plan")
