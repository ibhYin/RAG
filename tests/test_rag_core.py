from unittest.mock import AsyncMock
import pytest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from langchain_core.documents import Document

from app.config import Settings
from app.service import answer_question, get_indexed_document, ingest_knowledge_base
from rag.retriever import build_vector_hits
from rag.splitter import split_documents
from rag.vector_store import build_vector_id, delete_documents, ingest_documents


def test_split_documents_adds_stable_chunk_metadata() -> None:
    documents = [
        Document(
            page_content="第一段介绍数据安全委员会负责统筹管理。\n\n第二段介绍管理要求。",
            metadata={"source": "data/raw/policy.md"},
        )
    ]

    chunks = split_documents(documents, chunk_size=30, chunk_overlap=0)

    assert chunks[0].metadata["doc_id"].startswith("policy_")
    assert chunks[0].metadata["chunk_id"].endswith("#chunk_001")
    assert chunks[0].metadata["title"] == "policy"
    assert chunks[0].metadata["start_char"] == 0
    assert chunks[0].metadata["end_char"] == len(chunks[0].page_content)


def test_split_documents_keeps_markdown_section_path() -> None:
    documents = [
        Document(
            page_content="## 数据安全职责\n\n数据安全委员会负责统筹管理。",
            metadata={"source": "data/raw/policy.md"},
        )
    ]

    chunks = split_documents(documents, chunk_size=80, chunk_overlap=0)

    assert chunks[0].metadata["section_path"] == "数据安全职责"


def test_ingest_service_passes_shared_settings(tmp_path: Path, monkeypatch) -> None:
    source_dir = tmp_path / "raw"
    source_dir.mkdir()
    document = Document(page_content="source", metadata={"source": "note.md"})
    chunk = Document(page_content="chunk", metadata={"chunk_id": "note#chunk_001"})
    captured = {}

    def fake_build_vector_index(**kwargs):
        captured.update(kwargs)
        return [document], [chunk]

    monkeypatch.setattr("app.service.build_vector_index", fake_build_vector_index)
    settings = Settings(
        _env_file=None,
        data_dir=source_dir,
        chroma_persist_dir=tmp_path / "chroma",
        openai_base_url="https://example.test/v1",
        embedding_api_key="",
        embedding_base_url="http://127.0.0.1:11434/v1",
    )

    result = ingest_knowledge_base(settings)

    assert (result.documents, result.chunks) == (1, 1)
    assert captured["openai_base_url"] == "https://example.test/v1"
    assert captured["embedding_api_key"] == ""
    assert captured["embedding_base_url"] == "http://127.0.0.1:11434/v1"


def test_answer_question_allows_concurrent_reads(monkeypatch) -> None:
    barrier = Barrier(2, timeout=2)

    class FakeEmbeddings:
        def embed_query(self, question):
            barrier.wait()
            return [0.1, 0.2]

    class FakeVectorStore:
        def similarity_search_by_vector_with_relevance_scores(self, embedding, k):
            return [(Document(page_content="模拟证据", metadata={"chunk_id": "a#1"}), 0.1)]

    monkeypatch.setattr("app.service.get_embeddings", lambda *args: FakeEmbeddings())
    monkeypatch.setattr("app.service.get_vector_store", lambda *args: FakeVectorStore())
    monkeypatch.setattr("chains.answer_chain.generate_answer", lambda **kwargs: kwargs["question"])

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(
                answer_question, f"问题 {index}", Settings(_env_file=None),
                retrieval_method="vector",
            )
            for index in range(2)
        ]
        answers = [future.result() for future in futures]

    assert [answer["answer"] for answer in answers] == ["问题 0", "问题 1"]


def test_answer_uses_dedicated_embedding_endpoint(monkeypatch) -> None:
    captured = {}

    class FakeEmbeddings:
        def embed_query(self, question):
            return [0.1, 0.2]

    class FakeVectorStore:
        def similarity_search_by_vector_with_relevance_scores(self, embedding, k):
            return [(Document(page_content="模拟证据", metadata={"chunk_id": "a#1"}), 0.1)]

    monkeypatch.setattr(
        "app.service.get_embeddings",
        lambda model, api_key, base_url: captured.update(
            embedding_model=model,
            embedding_api_key=api_key,
            embedding_base_url=base_url,
        )
        or FakeEmbeddings(),
    )
    monkeypatch.setattr(
        "app.service.get_vector_store",
        lambda persist_dir, model, api_key, base_url: captured.update(
            persist_dir=persist_dir,
            model=model,
            api_key=api_key,
            base_url=base_url,
        )
        or FakeVectorStore(),
    )
    monkeypatch.setattr("chains.answer_chain.generate_answer", lambda **kwargs: "answer")
    settings = Settings(
        _env_file=None,
        chroma_persist_dir=Path("chroma-test"),
        embedding_model="bge-m3:q8_0",
        embedding_api_key="ollama",
        embedding_base_url="http://127.0.0.1:11434/v1",
    )

    result = answer_question("测试问题", settings, retrieval_method="vector")

    assert result["answer"] == "answer"
    assert captured == {
        "persist_dir": Path("chroma-test"),
        "model": "bge-m3:q8_0",
        "api_key": "ollama",
        "base_url": "http://127.0.0.1:11434/v1",
        "embedding_model": "bge-m3:q8_0",
        "embedding_api_key": "ollama",
        "embedding_base_url": "http://127.0.0.1:11434/v1",
    }


def test_vector_ingest_uses_stable_chunk_ids(tmp_path: Path, monkeypatch) -> None:
    captured = {}

    class FakeVectorStore:
        def add_documents(self, documents, ids):
            captured["ids"] = ids

    monkeypatch.setattr(
        "rag.vector_store.get_vector_store",
        lambda *args, **kwargs: FakeVectorStore(),
    )
    documents = [
        Document(page_content="chunk", metadata={"chunk_id": "doc#chunk_001"})
    ]

    ingest_documents(documents, tmp_path, "embedding-model")

    assert captured["ids"] == ["doc#chunk_001"]


def test_vector_id_is_stable_without_chunk_metadata() -> None:
    document = Document(
        page_content="same content",
        metadata={"source": "book.pdf", "page": 3},
    )

    assert build_vector_id(document) == build_vector_id(document)
    assert build_vector_id(document).startswith("document_")


def test_vector_hits_keep_original_text_and_metadata() -> None:
    document = Document(
        page_content="原始切片文本",
        metadata={
            "chunk_id": "doc#chunk_001",
            "doc_id": "doc",
            "title": "文档",
            "source": "doc.pdf",
            "page": 2,
            "page_label": "3",
            "section_path": "第一章",
        },
    )

    hits = build_vector_hits([(document, 0.125)])

    assert hits[0]["text"] == "原始切片文本"
    assert hits[0]["chunk_id"] == "doc#chunk_001"
    assert hits[0]["distance"] == 0.125


def test_rebuild_deletes_stale_vectors_after_upsert(tmp_path: Path, monkeypatch) -> None:
    calls = []

    class FakeVectorStore:
        def get(self, include):
            return {"ids": ["old-random-id", "doc#chunk_001"]}

        def add_documents(self, documents, ids):
            calls.append(("add", ids))

        def delete(self, ids):
            calls.append(("delete", ids))

    monkeypatch.setattr(
        "rag.vector_store.get_vector_store",
        lambda *args, **kwargs: FakeVectorStore(),
    )

    ingest_documents(
        [Document(page_content="chunk", metadata={"chunk_id": "doc#chunk_001"})],
        tmp_path,
        "embedding-model",
        rebuild=True,
    )

    assert calls == [
        ("add", ["doc#chunk_001"]),
        ("delete", ["old-random-id"]),
    ]


def test_delete_documents_scopes_by_knowledge_base(tmp_path: Path, monkeypatch) -> None:
    calls = []

    class FakeVectorStore:
        def get(self, where, include):
            calls.append(("get", where))
            return {"ids": ["doc#chunk_002", "doc#chunk_001"]}

        def delete(self, ids):
            calls.append(("delete", ids))

    monkeypatch.setattr(
        "rag.vector_store.get_vector_store",
        lambda *args, **kwargs: FakeVectorStore(),
    )

    deleted = delete_documents(
        ["doc"], tmp_path, "embedding-model", knowledge_base_id="kb1"
    )

    assert deleted == 2
    assert calls == [
        ("get", {"$and": [{"doc_id": {"$in": ["doc"]}}, {"knowledge_base_id": "kb1"}]}),
        ("delete", ["doc#chunk_001", "doc#chunk_002"]),
    ]


def test_get_indexed_document_orders_and_paginates(tmp_path: Path, monkeypatch) -> None:
    class FakeVectorStore:
        def get(self, where, include):
            assert where["$and"][0] == {"doc_id": "doc"}
            return {
                "documents": ["second", "first", "third"],
                "metadatas": [
                    {"chunk_id": "doc#chunk_002", "start_char": 10, "end_char": 20},
                    {"chunk_id": "doc#chunk_001", "start_char": 0, "end_char": 10},
                    {"chunk_id": "doc#chunk_010", "start_char": 20, "end_char": 30},
                ],
            }

    monkeypatch.setattr(
        "app.service.get_vector_store",
        lambda *args, **kwargs: FakeVectorStore(),
    )
    settings = Settings(_env_file=None, chroma_persist_dir=tmp_path)

    first_page = get_indexed_document(settings, "doc", limit=2)

    assert first_page["chunk_count"] == 3
    assert [chunk["chunk_id"] for chunk in first_page["chunks"]] == [
        "doc#chunk_001",
        "doc#chunk_002",
    ]
    assert first_page["chunks"][0]["text"] == "first"
    assert first_page["chunks"][0]["end_char"] == 10

    second_page = get_indexed_document(settings, "doc", offset=2, limit=2)

    assert [chunk["chunk_id"] for chunk in second_page["chunks"]] == ["doc#chunk_010"]


def test_get_indexed_document_centres_on_a_focused_chunk(
    tmp_path: Path, monkeypatch
) -> None:
    chunk_ids = [f"doc#chunk_{index:03d}" for index in range(1, 9)]
    order = list(reversed(chunk_ids))

    class FakeVectorStore:
        def get(self, where, include):
            return {
                "documents": [f"text-{cid.rsplit('_', 1)[-1]}" for cid in order],
                "metadatas": [
                    {"chunk_id": cid, "start_char": 0, "end_char": 10} for cid in order
                ],
            }

    monkeypatch.setattr(
        "app.service.get_vector_store",
        lambda *args, **kwargs: FakeVectorStore(),
    )
    settings = Settings(_env_file=None, chroma_persist_dir=tmp_path)

    page = get_indexed_document(settings, "doc", limit=3, focus_chunk_id="doc#chunk_008")

    assert page["offset"] == 5
    assert [chunk["chunk_id"] for chunk in page["chunks"]] == [
        "doc#chunk_006",
        "doc#chunk_007",
        "doc#chunk_008",
    ]
    assert page["chunks"][-1]["text"] == "text-008"


def test_get_indexed_document_ignores_an_unknown_focus_chunk(
    tmp_path: Path, monkeypatch
) -> None:
    class FakeVectorStore:
        def get(self, where, include):
            return {
                "documents": ["first", "second"],
                "metadatas": [
                    {"chunk_id": "doc#chunk_001", "start_char": 0, "end_char": 5},
                    {"chunk_id": "doc#chunk_002", "start_char": 5, "end_char": 10},
                ],
            }

    monkeypatch.setattr(
        "app.service.get_vector_store",
        lambda *args, **kwargs: FakeVectorStore(),
    )
    settings = Settings(_env_file=None, chroma_persist_dir=tmp_path)

    page = get_indexed_document(settings, "doc", limit=1, focus_chunk_id="doc#chunk_999")

    assert page["offset"] == 0
    assert [chunk["chunk_id"] for chunk in page["chunks"]] == ["doc#chunk_001"]


def _fake_retrieval(monkeypatch, embedded: list, answered: dict):
    """Wire answer_question to fakes; records what got embedded and answered."""

    class FakeEmbeddings:
        def embed_query(self, question):
            embedded.append(question)
            return [0.1, 0.2]

    class FakeVectorStore:
        def similarity_search_by_vector_with_relevance_scores(self, embedding, k):
            return [(Document(page_content="模拟证据", metadata={"chunk_id": "a#1"}), 0.1)]

    monkeypatch.setattr("app.service.get_embeddings", lambda *args: FakeEmbeddings())
    monkeypatch.setattr("app.service.get_vector_store", lambda *args: FakeVectorStore())

    def fake_generate(**kwargs):
        answered.update(kwargs)
        return "答案"

    monkeypatch.setattr("chains.answer_chain.generate_answer", fake_generate)


def test_history_rewrites_the_retrieval_query_but_not_the_answered_question(
    monkeypatch,
) -> None:
    embedded: list[str] = []
    answered: dict = {}
    stages: list[tuple[str, str]] = []
    _fake_retrieval(monkeypatch, embedded, answered)
    monkeypatch.setattr(
        "chains.answer_chain.aplan_query",
        AsyncMock(return_value=(None, "改写后的独立问题", None)),
    )

    result = answer_question(
        "它的优势是什么？",
        Settings(_env_file=None),
        progress=lambda stage, status, detail: stages.append((stage, status)),
        retrieval_method="vector",
        history=[{"question": "什么是 RAG？", "answer": "RAG 是……"}],
    )

    # 检索用改写后的问题，答题仍用原句 + 历史。
    assert embedded == ["改写后的独立问题"]
    assert answered["question"] == "它的优势是什么？"
    assert answered["history"] == [{"question": "什么是 RAG？", "answer": "RAG 是……"}]
    assert result["question"] == "它的优势是什么？"
    assert ("condense", "completed") in stages


def test_no_history_preserves_standalone_question(monkeypatch) -> None:
    embedded: list[str] = []
    answered: dict = {}
    stages: list[tuple[str, str]] = []
    _fake_retrieval(monkeypatch, embedded, answered)
    answer_question(
        "开放问答为什么要先检索？",
        Settings(_env_file=None),
        progress=lambda stage, status, detail: stages.append((stage, status)),
        retrieval_method="vector",
    )

    assert ("condense", "completed") in stages
    assert embedded == ["开放问答为什么要先检索？"]
    assert answered["history"] is None


STRUCTURED_MARKDOWN = """# 论文标题

## 1 引言

引言正文，讲了一些背景。

## 2 方法

### 2.1 负采样

负采样是这样做的：用噪声对比估计替代全量 softmax。

### 2.2 下采样

下采样是那样做的：按频率丢弃高频词。
"""


def test_structured_document_splits_on_the_heading_hierarchy() -> None:
    document = Document(
        page_content=STRUCTURED_MARKDOWN,
        metadata={"source": "paper.pdf", "structured_by": "mineru"},
    )

    chunks = split_documents([document], chunk_size=200, chunk_overlap=0)

    by_path = {chunk.metadata["section_path"]: chunk.page_content for chunk in chunks}
    assert "论文标题 > 1 引言" in by_path
    assert "论文标题 > 2 方法 > 2.1 负采样" in by_path
    assert "论文标题 > 2 方法 > 2.2 下采样" in by_path


def test_a_structured_chunk_never_straddles_two_sections() -> None:
    document = Document(
        page_content=STRUCTURED_MARKDOWN,
        metadata={"source": "paper.pdf", "structured_by": "mineru"},
    )

    chunks = split_documents([document], chunk_size=200, chunk_overlap=0)
    negative = next(
        chunk
        for chunk in chunks
        if chunk.metadata["section_path"].endswith("2.1 负采样")
    )

    assert "负采样是这样做的" in negative.page_content
    # 下一节的正文不能混进来 —— 这正是按固定长度切分做不到的。
    assert "下采样是那样做的" not in negative.page_content


def test_structured_offsets_are_absolute_positions_in_the_source() -> None:
    document = Document(
        page_content=STRUCTURED_MARKDOWN,
        metadata={"source": "paper.pdf", "structured_by": "mineru"},
    )

    chunks = split_documents([document], chunk_size=120, chunk_overlap=20)

    assert len(chunks) > 1
    for chunk in chunks:
        start = chunk.metadata["start_char"]
        end = chunk.metadata["end_char"]
        # 「连续阅读」视图靠这个偏移裁重叠，必须能精确切回原切片。
        assert STRUCTURED_MARKDOWN[start:end] == chunk.page_content


def test_unstructured_documents_still_split_by_size() -> None:
    document = Document(
        page_content="段落一。段落二。段落三。" * 40,
        metadata={"source": "notes.txt"},
    )

    chunks = split_documents([document], chunk_size=100, chunk_overlap=0)

    assert len(chunks) > 1
    assert chunks[0].metadata["start_char"] == 0
    assert chunks[0].metadata["end_char"] == len(chunks[0].page_content)


def test_a_section_path_drops_the_heading_that_repeats_the_document_title() -> None:
    # 标题行与文档标题一致（MinerU 输出的 h1 就是这么来的）。
    document = Document(
        page_content="# paper\n\n## 方法\n\n正文。\n",
        metadata={"source": "paper.pdf", "structured_by": "mineru"},
    )

    chunks = split_documents([document], chunk_size=200, chunk_overlap=0)

    paths = [chunk.metadata["section_path"] for chunk in chunks]
    # 重复的那一级被去掉，路径从真正有信息量的层级开始 —— 证据卡片是右截断的。
    assert "方法" in paths
    assert all(not path.startswith("paper") for path in paths)


def test_a_section_path_keeps_a_root_that_is_not_the_document_title() -> None:
    document = Document(
        page_content="# 另一本书\n\n## 第 1 章\n\n正文。\n",
        metadata={"source": "book.pdf", "structured_by": "mineru"},
    )

    chunks = split_documents([document], chunk_size=200, chunk_overlap=0)

    assert "另一本书 > 第 1 章" in [chunk.metadata["section_path"] for chunk in chunks]


def test_system_question_short_circuits_retrieval_and_answer(monkeypatch) -> None:
    """系统问题（支持什么格式等）不走向量检索和答案生成，直接由系统状态回答。"""

    embedded: list[str] = []
    answered: dict = {}
    stages: list[tuple[str, str]] = []
    _fake_retrieval(monkeypatch, embedded, answered)
    monkeypatch.setattr(
        "chains.answer_chain.aplan_query",
        AsyncMock(return_value=("formats", "", None)),
    )

    result = answer_question(
        "支持mp4格式的文档入库吗？",
        Settings(_env_file=None),
        progress=lambda stage, status, detail: stages.append((stage, status)),
        retrieval_method="vector",
    )

    assert result["retrieval_method"] == "system"
    assert "mp4" in result["answer"]
    assert embedded == []  # 没有编码/检索
    assert answered == {}  # 没有调用 LLM 生成
    assert ("system", "completed") in stages
    for stage in ("encode", "vector_search", "answer"):
        assert (stage, "skipped") in stages


def test_split_documents_drops_repeated_page_headers() -> None:
    """MinerU 把每页页眉标成一级标题；不能让它变成一条独立切片占满 top-k。"""

    header = "# 甲股份有限公司 2021 年年度报告全文"
    body = "。公司本期实现营业收入 123 亿元，同比增长 8%。" * 6
    text = "\n\n".join([header, body, header, body + "第二页正文。", header, body + "第三页正文。"])

    chunks = split_documents(
        [Document(page_content=text, metadata={"source": "data/raw/a.pdf"})],
        chunk_size=400,
        chunk_overlap=0,
    )

    assert chunks
    assert all(len(c.page_content.strip()) >= 40 for c in chunks)
    bodies = [c.page_content.strip() for c in chunks]
    assert len(bodies) == len(set(bodies))


def test_split_documents_keeps_short_single_chunk_document() -> None:
    """单切片的小文档（示例、测试夹具）不能被当成页眉删掉。"""

    chunks = split_documents(
        [Document(page_content="机密内容", metadata={"source": "data/raw/secret.md"})],
        chunk_size=100,
        chunk_overlap=0,
    )

    assert [c.page_content for c in chunks] == ["机密内容"]


def test_cached_query_embeddings_reuses_vectors_and_survives_restart(tmp_path: Path) -> None:
    """评估重跑必须拿到同一批查询向量，否则指标会被嵌入服务的抖动淹没。"""

    from rag.vector_store import CachedQueryEmbeddings

    calls = []

    class FakeInner:
        model = "fake-embed"

        def embed_query(self, text):
            calls.append(text)
            return [float(len(text)), 0.5, 0.25]

        def __getattr__(self, name):
            raise AssertionError(f"不该访问 {name}")

    cache_file = tmp_path / "query-cache.json"
    first = CachedQueryEmbeddings(FakeInner(), cache_file)

    assert first.embed_query("你好") == [2.0, 0.5, 0.25]
    assert first.embed_query("你好") == [2.0, 0.5, 0.25]
    assert calls == ["你好"], "同一段文本第二次必须走缓存"

    # 换一个进程/实例仍应命中磁盘缓存，且不碰内层模型。
    second = CachedQueryEmbeddings(FakeInner(), cache_file)
    assert second.embed_query("你好") == [2.0, 0.5, 0.25]
    assert calls == ["你好"], "重启后也必须命中缓存"

    import asyncio

    class AsyncInner(FakeInner):
        async def aembed_query(self, text):
            return [3.0]

    async_cache = CachedQueryEmbeddings(AsyncInner(), cache_file)
    assert asyncio.run(async_cache.aembed_query("你好")) == [2.0, 0.5, 0.25]
    assert asyncio.run(async_cache.aembed_query("新问题")) == [3.0]
    assert CachedQueryEmbeddings(FakeInner(), cache_file).embed_query("新问题") == [3.0]

    # 换模型要重新取向量：同一文本在不同模型下不可复用。
    class OtherModel(FakeInner):
        model = "another-embed"

    third = CachedQueryEmbeddings(OtherModel(), cache_file)
    third.embed_query("你好")
    assert calls == ["你好", "你好"]


pytestmark = pytest.mark.usefixtures("offline_query_plan")
