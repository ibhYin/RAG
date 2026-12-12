"""answer_question 的自查询接入：自动判断公司、空结果回退、失败降级。"""

from unittest.mock import AsyncMock

from app.config import Settings
from app.service import answer_question


def _wire(monkeypatch, filtered_hits, unfiltered_hits, company="金达威", companies=("金达威", "华润微"),
          extract_error=None, generate_error=None):
    """模拟模型与检索：记录每次检索收到的 company，按是否过滤返回不同命中。"""
    calls = {"companies": [], "extract_questions": [], "answers": [], "stages": []}

    class Embeddings:
        def embed_query(self, question):
            return [1.0, 0.0]

    class Store:
        def similarity_search_by_vector_with_relevance_scores(self, embedding, k, filter=None):
            company_filter = (filter or {}).get("company")
            calls["companies"].append(company_filter)
            return filtered_hits if company_filter else unfiltered_hits

    def extract(question, known, **kwargs):
        calls["extract_questions"].append(question)
        if extract_error is not None:
            raise extract_error
        return company if known else ""

    def generate(**kwargs):
        calls["answers"].append(kwargs)
        if generate_error is not None:
            raise generate_error
        return "模拟答案"

    monkeypatch.setattr("app.service.get_embeddings", lambda *a, **kw: Embeddings())
    monkeypatch.setattr("app.service.get_vector_store", lambda *a, **kw: Store())
    monkeypatch.setattr("app.service.search_bm25", lambda *a, **kw: [])
    monkeypatch.setattr("app.service.list_companies", lambda settings: list(companies))
    monkeypatch.setattr("chains.answer_chain.extract_company_filter", extract)
    monkeypatch.setattr("chains.answer_chain.generate_answer", generate)
    return calls


def _hit(chunk_id, company):
    return (
        __import__("langchain_core.documents", fromlist=["Document"]).Document(
            page_content="正文", metadata={"chunk_id": chunk_id, "company": company},
        ),
        0.1,
    )


def _run(question, monkeypatch, history=None, **kwargs):
    calls = _wire(monkeypatch, **kwargs)
    stages = []
    result = answer_question(
        question, Settings(_env_file=None), retrieval_method="vector", history=history,
        progress=lambda stage, status, detail: stages.append((stage, status, detail)),
    )
    return result, stages, calls


def test_answer_filters_by_detected_company(monkeypatch):
    result, stages, calls = _run(
        "金达威2021年研发投入是多少？", monkeypatch,
        filtered_hits=[_hit("jdw#chunk_001", "金达威")],
        unfiltered_hits=[_hit("hrw#chunk_001", "华润微")],
    )

    assert [hit["chunk_id"] for hit in result["vector_hits"]] == ["jdw#chunk_001"]
    assert calls["companies"] == ["金达威"]
    completed = [detail for stage, status, detail in stages
                 if stage == "self_query" and status == "completed"]
    assert completed and completed[-1]["company"] == "金达威"
    assert "fallback" not in completed[-1]


def test_answer_falls_back_to_all_documents_when_filter_is_empty(monkeypatch):
    result, stages, calls = _run(
        "金达威2021年研发投入是多少？", monkeypatch,
        filtered_hits=[], unfiltered_hits=[_hit("hrw#chunk_001", "华润微")],
    )

    # 先带条件检索一次，为空后再放开条件检索一次
    assert calls["companies"] == ["金达威", None]
    assert [hit["chunk_id"] for hit in result["vector_hits"]] == ["hrw#chunk_001"]
    completed = [detail for stage, status, detail in stages
                 if stage == "self_query" and status == "completed"]
    assert completed[-1]["company"] == "金达威"
    assert completed[-1]["fallback"] == "unfiltered"
    assert result["answer"].startswith("未找到「金达威」的相关内容，以下回答基于全部文档。")
    assert "模拟答案" in result["answer"]


def test_answer_without_company_keeps_current_behaviour(monkeypatch):
    result, stages, calls = _run(
        "研发投入是怎么计算的？", monkeypatch, company="",
        filtered_hits=[], unfiltered_hits=[_hit("hrw#chunk_001", "华润微")],
    )

    assert calls["companies"] == [None]
    assert [hit["chunk_id"] for hit in result["vector_hits"]] == ["hrw#chunk_001"]
    assert ("self_query", "skipped") in [(s, st) for s, st, _ in stages]
    assert not result["answer"].startswith("未找到")


def test_answer_extract_failure_degrades_and_still_answers(monkeypatch):
    result, stages, _ = _run(
        "金达威2021年研发投入是多少？", monkeypatch,
        filtered_hits=[], unfiltered_hits=[_hit("hrw#chunk_001", "华润微")],
        extract_error=RuntimeError("模型服务不可用"),
    )

    assert [hit["chunk_id"] for hit in result["vector_hits"]] == ["hrw#chunk_001"]
    # 先「进行中」再「降级」；只断言该阶段的最终状态
    final_status = [st for s, st, _ in stages if s == "self_query"][-1]
    assert final_status == "degraded"


def test_answer_skips_extraction_when_index_has_no_companies(monkeypatch):
    def must_not_call(*args, **kwargs):
        raise AssertionError("没有公司清单时不应调用模型")

    monkeypatch.setattr("chains.answer_chain.extract_company_filter", must_not_call)
    calls = _wire(monkeypatch, filtered_hits=[], unfiltered_hits=[_hit("a#1", "")], companies=())
    monkeypatch.setattr("chains.answer_chain.extract_company_filter", must_not_call)
    stages = []

    result = answer_question(
        "任意问题", Settings(_env_file=None), retrieval_method="vector",
        progress=lambda stage, status, detail: stages.append((stage, status, detail)),
    )

    assert calls["companies"] == [None]
    skipped = [detail for stage, status, detail in stages
                if stage == "self_query" and status == "skipped"]
    assert skipped and skipped[-1]["reason"] == "no_companies"


def test_answer_uses_standalone_question_for_extraction(monkeypatch):
    monkeypatch.setattr(
        "chains.answer_chain.condense_question", lambda *a, **kw: "金达威2021年研发投入是多少元？",
    )
    _, _, calls = _run(
        "它2021年研发投入是多少？", monkeypatch,
        filtered_hits=[_hit("jdw#chunk_001", "金达威")],
        unfiltered_hits=[], history=[{"question": "金达威是做什么的", "answer": "辅酶"}],
    )

    assert calls["extract_questions"] == ["金达威2021年研发投入是多少元？"]
    assert calls["companies"] == ["金达威"]


def test_system_question_marks_self_query_skipped(monkeypatch):
    stages = []

    answer_question(
        "当前运行版本是什么？", Settings(_env_file=None), retrieval_method="vector",
        progress=lambda stage, status, detail: stages.append((stage, status, detail)),
    )

    assert ("self_query", "skipped") in [(s, st) for s, st, _ in stages]


def test_answer_job_streams_fallback_notice_before_generation(monkeypatch):
    """通过任务接口提问时，回退说明要先于模型输出出现在答案流里。"""
    import asyncio

    from app.answer_jobs import AnswerJobStore

    class SlowModel:
        def __init__(self):
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def generate(self, **kwargs):
            self.started.set()
            await self.release.wait()
            return "模型答案"

    slow = SlowModel()

    class Embeddings:
        def embed_query(self, question):
            return [1.0, 0.0]

    class Store:
        def similarity_search_by_vector_with_relevance_scores(self, embedding, k, filter=None):
            return [] if (filter or {}).get("company") else [_hit("hrw#chunk_001", "华润微")]

    import app.answer_jobs as jobs_module

    monkeypatch.setattr("app.service.get_embeddings", lambda *a, **kw: Embeddings())
    monkeypatch.setattr("app.service.get_vector_store", lambda *a, **kw: Store())
    monkeypatch.setattr("app.service.search_bm25", lambda *a, **kw: [])
    monkeypatch.setattr("app.service.list_companies", lambda settings: ["金达威"])

    async def company(*args, **kwargs):
        return "金达威"

    monkeypatch.setattr("chains.answer_chain.aextract_company_filter", company)
    monkeypatch.setattr("chains.answer_chain.agenerate_answer", slow.generate)

    settings = Settings(_env_file=None, max_concurrent_answers=1)
    store = AnswerJobStore(settings)
    monkeypatch.setattr(jobs_module, "_answer_store", store)

    async def run():
        job = store.create("金达威研发投入是多少？", retrieval_method="vector")

        await asyncio.wait_for(slow.started.wait(), 5)
        snapshot = store.get(job["id"])

        assert snapshot["stages"]["answer"]["status"] == "running"
        assert snapshot["answer"].startswith("未找到「金达威」的相关内容，以下回答基于全部文档。")
        assert snapshot["stages"]["self_query"]["detail"]["fallback"] == "unfiltered"

        slow.release.set()
        await asyncio.wait_for(store.drain(), 5)
        finished = store.get(job["id"])
        assert finished["status"] == "completed", finished["error"]
        assert finished["answer"].count("未找到「金达威」") == 1
        assert finished["answer"].endswith("模型答案")

    asyncio.run(run())


def test_answer_reports_degraded_when_model_call_really_fails(monkeypatch):
    """链条函数真实抛出（超时/服务错误）时，页面要显示提取失败而不是未提到公司。"""
    from langchain_core.runnables import RunnableLambda

    seen = []

    class Embeddings:
        def embed_query(self, question):
            return [1.0, 0.0]

    class Store:
        def similarity_search_by_vector_with_relevance_scores(self, embedding, k, filter=None):
            seen.append((filter or {}).get("company"))
            return [_hit("hrw#chunk_001", "华润微")]

    def failing_get(*args, **kwargs):
        return RunnableLambda(lambda inputs: (_ for _ in ()).throw(TimeoutError("timed out")))

    # 保留真实的 extract_company_filter，只替换模型与检索，让异常从链条里真实抛出。
    monkeypatch.setattr("chains.answer_chain.get_chat_model", failing_get)
    monkeypatch.setattr("chains.answer_chain.SELF_QUERY_PROMPT", RunnableLambda(lambda inputs: inputs))
    monkeypatch.setattr("app.service.get_embeddings", lambda *a, **kw: Embeddings())
    monkeypatch.setattr("app.service.get_vector_store", lambda *a, **kw: Store())
    monkeypatch.setattr("app.service.search_bm25", lambda *a, **kw: [])
    monkeypatch.setattr("app.service.list_companies", lambda settings: ["金达威"])
    monkeypatch.setattr("chains.answer_chain.generate_answer", lambda **kw: "答案")
    stages = []

    result = answer_question(
        "金达威研发投入是多少？", Settings(_env_file=None), retrieval_method="vector",
        progress=lambda stage, status, detail: stages.append((stage, status, detail)),
    )

    assert result["answer"] == "答案"
    assert seen == [None], "模型失败后应按无过滤检索"
    self_query = [(st, d) for s, st, d in stages if s == "self_query"]
    assert self_query[-1][0] == "degraded"
    assert self_query[-1][1]["error_message"] == "TimeoutError"


def test_no_fallback_when_company_recall_is_empty_only_because_of_threshold(monkeypatch):
    """该公司召回了切片、只是相似度低于阈值：不应换成全库检索并声称「未找到」。"""
    seen = []

    class Store:
        def similarity_search_by_vector_with_relevance_scores(self, embedding, k, filter=None):
            seen.append((filter or {}).get("company"))
            return [(_hit("jdw#chunk_001", "金达威")[0], 1.2)]  # 相似度约 0.15，低于 0.35

    class Embeddings:
        def embed_query(self, question):
            return [1.0, 0.0]

    monkeypatch.setattr("app.service.get_embeddings", lambda *a, **kw: Embeddings())
    monkeypatch.setattr("app.service.get_vector_store", lambda *a, **kw: Store())
    monkeypatch.setattr("app.service.list_companies", lambda settings: ["金达威"])
    monkeypatch.setattr("chains.answer_chain.extract_company_filter", lambda *a, **kw: "金达威")
    monkeypatch.setattr("chains.answer_chain.generate_answer", lambda **kw: "答案")

    result = answer_question(
        "金达威研发投入是多少？", Settings(_env_file=None), retrieval_method="vector", top_k=5,
    )

    assert seen == ["金达威"], "不应再发起一次无过滤检索"
    assert result["vector_hits"] == []
    assert not result["answer"].startswith("未找到")


def test_fallback_with_rerank_enabled_skips_rerank_without_candidates(monkeypatch):
    """开启重排时发生回退：两次检索都走真实重排函数，空候选那一次不会请求接口。"""
    seen = []
    posts = []

    class Store:
        def similarity_search_by_vector_with_relevance_scores(self, embedding, k, filter=None):
            seen.append((filter or {}).get("company"))
            return [] if (filter or {}).get("company") else [(_hit("hrw#chunk_001", "华润微")[0], 0.1)]

    class Embeddings:
        def embed_query(self, question):
            return [1.0, 0.0]

    class Response:
        status_code = 200

        def json(self):
            return {"results": [{"index": 0, "relevance_score": 0.9}]}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr("app.service.get_embeddings", lambda *a, **kw: Embeddings())
    monkeypatch.setattr("app.service.get_vector_store", lambda *a, **kw: Store())
    monkeypatch.setattr("app.service.list_companies", lambda settings: ["金达威"])
    monkeypatch.setattr("chains.answer_chain.extract_company_filter", lambda *a, **kw: "金达威")
    monkeypatch.setattr("chains.answer_chain.generate_answer", lambda **kw: "答案")
    monkeypatch.setattr("httpx.AsyncClient.post", AsyncMock(side_effect=lambda *a, **kw: posts.append(a) or Response()))
    stages = []

    result = answer_question(
        "金达威研发投入是多少？",
        Settings(_env_file=None, rerank_enabled=True, rerank_api_key="x", retrieval_method="vector"),
        progress=lambda stage, status, detail: stages.append((stage, status, detail)),
    )

    rerank_status = [(st, d.get("reason")) for s, st, d in stages if s == "rerank"]
    assert rerank_status == [
        ("skipped", "no_candidates"),   # 带公司条件：没有候选，不请求接口
        ("running", None),             # 回退：有候选，先显示进行中
        ("skipped", "single_candidate"),  # 只有一条候选，按既有规则跳过
    ]
    assert posts == []
    assert seen == ["金达威", None]
    assert result["answer"].startswith("未找到「金达威」")
    assert [hit["chunk_id"] for hit in result["vector_hits"]] == ["hrw#chunk_001"]
