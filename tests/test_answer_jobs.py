import asyncio
from asyncio import Event

import pytest
from unittest.mock import AsyncMock

from app.answer_jobs import AnswerJobStore
from app.config import Settings


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.anyio
async def test_answer_job_exposes_stage_progress_and_vector_hits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    finished = Event()

    async def fake_answer(question, settings, progress, **kwargs):
        progress("encode", "running", {"model": "embedding"})
        progress(
            "encode",
            "completed",
            {
                "model": "embedding",
                "dimensions": 2,
                "duration_ms": 4,
                "vector_preview": [0.1, 0.2],
            },
        )
        hits = [
            {
                "rank": 1,
                "distance": 0.25,
                "text": "原始切片文本",
                "chunk_id": "doc#chunk_001",
                "doc_id": "doc",
                "title": "文档",
                "source": "doc.md",
                "page": None,
                "page_label": "",
                "section_path": "",
            }
        ]
        progress("vector_search", "running", {"top_k": 4})
        progress(
            "vector_search",
            "completed",
            {
                "top_k": 4,
                "matches": 1,
                "duration_ms": 2,
                "vector_hits": hits,
            },
        )
        progress("answer", "running", {"model": "llm"})
        progress("answer", "completed", {"model": "llm", "duration_ms": 8})
        finished.set()
        return {
            "answer": "答案",
            "vector_hits": hits,
        }

    monkeypatch.setattr("app.service.answer_question_async", fake_answer)
    store = AnswerJobStore(Settings(_env_file=None, max_concurrent_answers=1))

    created = store.create("测试问题")
    await asyncio.wait_for(store.drain(), 2)
    assert finished.is_set()
    result = store.get(created["id"])

    assert result["status"] == "completed"
    assert result["answer"] == "答案"
    assert result["vector_hits"][0]["text"] == "原始切片文本"
    assert result["stages"]["encode"]["detail"]["dimensions"] == 2
    assert result["stages"]["vector_search"]["detail"]["matches"] == 1
    assert "vector_hits" not in result["stages"]["vector_search"]["detail"]


@pytest.mark.anyio
async def test_answer_job_persists_light_retrieval_summary(monkeypatch, tmp_path) -> None:
    from app.conversations import ConversationStore

    finished = Event()

    async def fake_answer(question, settings, progress, **kwargs):
        progress("vector_search", "completed", {
            "retrieval_method": "hybrid",
            "matches": 1,
            "vector_candidates": 2,
            "bm25_candidates": 1,
            "union_candidates": 3,
            "recall_detail": {"status": "degraded", "parallel": True,
                              "failed_paths": ["vector"], "succeeded_paths": ["bm25"]},
            "retrieval_trace": {"candidates": [{"chunk_id": "x"}]},
            "vector_hits": [{"chunk_id": "x", "text": "正文"}],
        })
        finished.set()
        return {"answer": "答案", "vector_hits": [{"chunk_id": "x"}]}

    conversations = ConversationStore(tmp_path / "conversations.json")
    conversation = conversations.create("open-mode")
    monkeypatch.setattr("app.service.answer_question_async", fake_answer)
    monkeypatch.setattr(
        "app.conversations.get_conversation_store", lambda: conversations
    )
    store = AnswerJobStore(Settings(_env_file=None, max_concurrent_answers=1))

    store.create("测试问题", conversation_id=conversation["id"])
    await store.drain()

    assert finished.is_set()
    turn = conversations.get(conversation["id"], "open-mode")["turns"][0]
    assert turn["retrieval"]["union_candidates"] == 3
    assert turn["retrieval"]["bm25_candidates"] == 1
    assert turn["retrieval"]["recall_detail"]["status"] == "degraded"
    assert turn["retrieval"]["task_id"]
    assert "retrieval_trace" not in turn["retrieval"]
    assert "vector_hits" not in turn["retrieval"]
    assert turn["retrieval"]["llm_model"] == store._settings.llm_model


@pytest.mark.anyio
@pytest.mark.parametrize("kind", ["answer", "aggregate"])
async def test_queued_jobs_freeze_model_and_credentials_without_changing_defaults(monkeypatch, kind):
    from app.aggregate_jobs import AggregateJobStore

    settings = Settings(_env_file=None, llm_model="default-before", openai_api_key="fake-before")
    store = AnswerJobStore(settings) if kind == "answer" else AggregateJobStore(settings)
    queued = []
    seen = []
    if kind == "aggregate":
        monkeypatch.setattr(store._executor, "submit", lambda fn, *args: queued.append((fn, args)))

    def fake_run(question, run_settings, **kwargs):
        seen.append((run_settings.llm_model, run_settings.openai_api_key))
        return {"answer": "mock", "vector_hits": []}

    async def fake_async_run(*args, **kwargs):
        return fake_run(*args, **kwargs)

    monkeypatch.setattr("app.service.answer_question_async", fake_async_run)
    monkeypatch.setattr("app.aggregate.run_aggregate", fake_run)
    extra = () if kind == "answer" else ({"sample_size": 10},)
    default_job = store.create("default question", *extra)
    selected_job = store.create("selected question", *extra, llm_model="conversation-model")
    assert settings.llm_model == "default-before"
    assert selected_job["llm_model"] == "conversation-model"
    settings.llm_model = "default-after"
    settings.openai_api_key = "fake-after"
    for fn, args in queued:
        fn(*args)
    if kind == "answer":
        await store.drain()
    else:
        store._executor.shutdown(wait=True)

    assert seen == [("default-before", "fake-before"), ("conversation-model", "fake-before")]
    assert store.get_for_user(default_job["id"])["status"] == "completed"
    assert store.get_for_user(selected_job["id"])["status"] == "completed"
    assert "openai_api_key" not in selected_job


@pytest.mark.anyio
async def test_answer_job_streams_partial_answer_into_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    finished = Event()
    mid = Event()
    proceed = Event()

    async def fake_answer(question, settings, progress, **kwargs):
        on_token = kwargs.get("on_token")
        on_token("你")
        on_token("好")
        on_token("世界")
        progress("answer", "running", {"model": "llm"})
        mid.set()
        await proceed.wait()
        progress("answer", "completed", {"model": "llm", "duration_ms": 8})
        finished.set()
        return {"answer": "你好世界", "vector_hits": []}

    monkeypatch.setattr("app.service.answer_question_async", fake_answer)
    store = AnswerJobStore(Settings(_env_file=None, max_concurrent_answers=1))
    created = store.create("测试问题")

    # 生成中途：部分答案已可被轮询看到。
    await asyncio.wait_for(mid.wait(), 2)
    mid_state = store.get(created["id"])
    assert mid_state["answer_streaming"] is True
    assert mid_state["answer"] == "你好世界"

    proceed.set()
    await asyncio.wait_for(store.drain(), 2)
    assert finished.is_set()
    final = store.get(created["id"])
    assert final["status"] == "completed"
    assert final["answer"] == "你好世界"
    assert final["answer_streaming"] is False


@pytest.mark.anyio
async def test_query_planning_waits_while_single_model_stream_is_busy(monkeypatch):
    from threading import get_ident
    from langchain_core.messages import AIMessageChunk
    from langchain_core.runnables import RunnableGenerator
    from app.answer_jobs import AnswerQueueFull

    loop = asyncio.get_running_loop()
    loop_thread = get_ident()
    first_chunk = Event()
    second_retrieved = Event()
    release = Event()
    streams = []

    def retrieve(question, *args, **kwargs):
        assert get_ident() != loop_thread
        if question == "第二问":
            loop.call_soon_threadsafe(second_retrieved.set)
        return [{"rank": 1, "chunk_id": "doc#1", "doc_id": "doc", "title": "示例",
                 "source": "doc.md", "text": "模拟证据"}]

    async def stream(inputs):
        assert get_ident() == loop_thread
        streams.append(len(streams) + 1)
        yield AIMessageChunk(content="开始")
        first_chunk.set()
        await release.wait()
        yield AIMessageChunk(content="结束")

    monkeypatch.setattr("app.service.list_companies", lambda settings: [])
    monkeypatch.setattr("app.service.search_bm25", retrieve)
    monkeypatch.setattr("chains.answer_chain.get_chat_model", lambda *args: RunnableGenerator(stream))
    store = AnswerJobStore(Settings(
        _env_file=None, retrieval_method="bm25", max_concurrent_answers=1, max_concurrent_retrievals=1, max_answer_jobs=2,
    ))
    first = store.create("第一问")
    try:
        await asyncio.wait_for(first_chunk.wait(), 5)
        second = store.create("第二问")
        await asyncio.sleep(0)
        assert not second_retrieved.is_set()
        assert store.get(first["id"])["answer"] == "开始"
        assert store.get(second["id"])["stages"]["answer"]["status"] == "pending"
        assert streams == [1]
        with pytest.raises(AnswerQueueFull):
            store.create("第三问")
    finally:
        release.set()
        await asyncio.wait_for(store.drain(), 5)
    assert second_retrieved.is_set()
    assert streams == [1, 2]
    assert store.get(second["id"])["answer"] == "开始结束"


@pytest.mark.anyio
async def test_web_job_waits_for_shared_model_capacity(monkeypatch):
    from threading import BoundedSemaphore
    from app import service

    attempted = Event()

    class Shared(BoundedSemaphore):
        def acquire(self, blocking=True, timeout=None):
            if not blocking:
                attempted.set()
            return super().acquire(blocking, timeout)

    shared = Shared(1)
    monkeypatch.setattr(service, "answer_limiter", shared)
    monkeypatch.setattr(service, "list_companies", lambda settings: [])
    hits = [{"rank": 1, "chunk_id": "doc#1", "doc_id": "doc", "title": "示例",
                 "source": "doc.md", "text": "模拟证据"}]
    monkeypatch.setattr(service, "_retrieve_ranked", AsyncMock(return_value=(hits, {"status": "skipped"})))

    async def generate(**kwargs):
        assert not shared.acquire(blocking=False)
        return "完成"

    monkeypatch.setattr("chains.answer_chain.agenerate_answer", generate)
    store = AnswerJobStore(Settings(_env_file=None))
    with shared:
        job = store.create("等待模型")

        await asyncio.wait_for(attempted.wait(), 3)
        assert store.get(job["id"])["stages"]["vector_search"]["status"] == "pending"
        assert store.get(job["id"])["stages"]["answer"]["status"] == "pending"
    await asyncio.wait_for(store.drain(), 3)
    assert store.get(job["id"])["answer"] == "完成"
    assert shared.acquire(blocking=False)
    shared.release()


@pytest.mark.anyio
async def test_answer_events_coalesce_tokens_and_resume(monkeypatch):
    release = Event()
    callbacks = {}

    async def fake_answer(question, settings, **kwargs):
        callbacks.update(kwargs)
        await release.wait()
        return {"answer": "最终答案"}

    monkeypatch.setattr("app.service.answer_question_async", fake_answer)
    store = AnswerJobStore(Settings(_env_file=None))
    job_id = store.create("问题")["id"]
    stream = store.watch(job_id, None)
    assert await anext(stream) == store.get(job_id)
    assert (await asyncio.wait_for(anext(stream), 2))["status"] == "running"
    await asyncio.to_thread(callbacks["progress"], "encode", "completed", {})
    assert (await asyncio.wait_for(anext(stream), 2))["stages"]["encode"]["status"] == "completed"
    callbacks["on_token"]("一")
    callbacks["on_token"]("\n二")
    assert await asyncio.wait_for(anext(stream), 2) == {"delta": "一\n二"}
    await stream.aclose()
    resumed = store.watch(job_id, None)
    assert (await anext(resumed))["answer"] == "一\n二"
    release.set()
    await store.drain()
    assert await asyncio.wait_for(anext(resumed), 2) == store.get(job_id)
    with pytest.raises(StopAsyncIteration):
        await anext(resumed)


@pytest.mark.anyio
async def test_answer_sse_auth_and_terminal_failure(monkeypatch):
    import json
    import httpx
    from app.access import UserContext
    from app.web import app, get_current_user

    async def fail(*args, **kwargs):
        raise ValueError("模型\n失败")

    monkeypatch.setattr("app.service.answer_question_async", fail)
    store = AnswerJobStore(Settings(_env_file=None))
    monkeypatch.setattr("app.answer_jobs.get_answer_store", lambda: store)
    owner = UserContext("alice", frozenset())
    job_id = store.create("问题", user=owner)["id"]
    await store.drain()
    url = f"/api/answer-jobs/{job_id}/events"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        monkeypatch.setitem(app.dependency_overrides, get_current_user, lambda: UserContext("bob", frozenset()))
        assert (await client.get(url)).status_code == 403
        assert (await client.get("/api/answer-jobs/missing/events")).status_code == 404
        monkeypatch.setitem(app.dependency_overrides, get_current_user, lambda: owner)
        response = await client.get(url)
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.text.startswith("data: ") and response.text.endswith("\n\n")
        job = json.loads(response.text.removeprefix("data: "))
        assert job["status"] == "failed" and job["error"] == "模型\n失败"
        assert "user" not in job and "_changed" not in job


def test_async_embedding_and_rerank_leave_single_worker_available(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import get_ident

    import httpx
    from langchain_core.documents import Document

    async def run():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        main = get_ident()
        calls = []

        class Embeddings:
            async def aembed_query(self, question):
                assert asyncio.get_running_loop() is loop
                assert await asyncio.to_thread(get_ident) != main
                calls.append("embed")
                return [1.0]

        class Store:
            def similarity_search_by_vector_with_relevance_scores(self, embedding, k):
                assert get_ident() != main
                return [(Document(page_content=str(i), metadata={"chunk_id": str(i)}), 0.1)
                        for i in range(2)]

        async def post(client, url, **kwargs):
            assert asyncio.get_running_loop() is loop
            assert await asyncio.to_thread(get_ident) != main
            calls.append("rerank")
            return httpx.Response(200, json={"results": [
                {"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.2},
            ]})

        monkeypatch.setattr("app.service.list_companies", lambda settings: [])
        monkeypatch.setattr("app.service.get_embeddings", lambda *args: Embeddings())
        monkeypatch.setattr("app.service.get_vector_store", lambda *args: Store())
        monkeypatch.setattr("app.service.search_bm25", lambda *args, **kwargs: [])
        monkeypatch.setattr(httpx.AsyncClient, "post", post)
        monkeypatch.setattr("chains.answer_chain.agenerate_answer", AsyncMock(return_value="完成"))
        store = AnswerJobStore(Settings(_env_file=None, rerank_enabled=True, rerank_api_key="fake"))
        for method in ("vector", "hybrid"):
            job = store.create("介绍产品特点", retrieval_method=method)
            await asyncio.wait_for(store.drain(), 5)
            result = store.get(job["id"])
            assert result["status"] == "completed", result["error"]
            assert result["vector_hits"][0]["chunk_id"] == "1"
        assert calls == ["embed", "rerank"] * 2

    asyncio.run(run())


pytestmark = pytest.mark.usefixtures("offline_query_plan")
