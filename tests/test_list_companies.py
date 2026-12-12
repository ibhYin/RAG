"""list_companies: 自查询用的公司名清单来自索引元数据。"""

from pathlib import Path

import pytest

from app.config import Settings
from app.service import list_companies


class FakeVectorStore:
    def __init__(self, metadatas):
        self._metadatas = metadatas

    def get(self, **kwargs):
        return {"ids": [str(i) for i in range(len(self._metadatas))],
                "metadatas": list(self._metadatas)}


class _Client:
    """只读元数据通道的最小替身：只暴露 get_collection。"""

    def __init__(self, store):
        self._store = store

    def get_collection(self, name, embedding_function=None):
        return self._store

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _client(store):
    return _Client(store)


def test_list_companies_dedupes_and_sorts(monkeypatch, tmp_path: Path) -> None:
    import app.service as service_module

    metadatas = [
        {"company": "金达威"},
        {"company": "华润微"},
        {"company": "金达威"},
        {"company": ""},
        {},
    ]
    monkeypatch.setattr("rag.vector_store.metadata_client", lambda directory: _client(FakeVectorStore(metadatas)))
    settings = Settings(_env_file=None, chroma_persist_dir=tmp_path)

    assert list_companies(settings) == ["华润微", "金达威"]


def test_list_companies_empty_index(monkeypatch, tmp_path: Path) -> None:
    import app.service as service_module

    monkeypatch.setattr("rag.vector_store.metadata_client", lambda directory: _client(FakeVectorStore([])))
    settings = Settings(_env_file=None, chroma_persist_dir=tmp_path)

    assert list_companies(settings) == []


def test_list_companies_reads_metadata_once_per_directory(monkeypatch, tmp_path: Path) -> None:
    import app.service as service_module

    reads = []

    class CountingStore:
        def get(self, **kwargs):
            reads.append(kwargs)
            return {"ids": ["0"], "metadatas": [{"company": "金达威"}]}

    monkeypatch.setattr("rag.vector_store.metadata_client", lambda directory: _client(CountingStore()))
    settings = Settings(_env_file=None, chroma_persist_dir=tmp_path / "a")

    assert list_companies(settings) == ["金达威"]
    assert list_companies(settings) == ["金达威"]

    assert len(reads) == 1


def test_list_companies_cache_is_per_directory(monkeypatch, tmp_path: Path) -> None:
    import app.service as service_module

    class Store:
        def __init__(self):
            self.companies = [{"company": "金达威"}]

        def get(self, **kwargs):
            return {"ids": ["0"], "metadatas": list(self.companies)}

    store = Store()
    monkeypatch.setattr("rag.vector_store.metadata_client", lambda directory: _client(store))
    first = Settings(_env_file=None, chroma_persist_dir=tmp_path / "a")
    second = Settings(_env_file=None, chroma_persist_dir=tmp_path / "b")

    assert list_companies(first) == ["金达威"]
    store.companies = [{"company": "华润微"}]
    # 另一个目录（例如重建后的新索引）不能读到旧清单
    assert list_companies(second) == ["华润微"]
    # 同一目录在写入之后，清单要跟着变
    service_module.invalidate_company_cache(first.chroma_persist_dir)
    store.companies = [{"company": "金达威"}, {"company": "三诺生物"}]
    assert list_companies(first) == ["三诺生物", "金达威"]


def test_answer_degrades_when_company_list_cannot_be_read(monkeypatch, tmp_path: Path) -> None:
    """读不到公司清单（如最小替身、索引异常）时照常回答，不做筛选。"""
    from langchain_core.documents import Document

    from app.service import answer_question

    seen = []

    class Embeddings:
        def embed_query(self, question):
            return [1.0, 0.0]

    class Store:
        def similarity_search_by_vector_with_relevance_scores(self, embedding, k, filter=None):
            seen.append(filter)
            return [(Document(page_content="正文", metadata={"chunk_id": "a#1"}), 0.1)]

    # 只读元数据通道打不开（索引文件损坏等）：检索路径照常返回结果。
    def broken_client(directory):
        raise OSError("database is locked")

    monkeypatch.setattr("rag.vector_store.metadata_client", broken_client)
    monkeypatch.setattr("app.service.get_embeddings", lambda *args: Embeddings())
    monkeypatch.setattr("app.service.get_vector_store", lambda *args, **kwargs: Store())
    monkeypatch.setattr("app.service.search_bm25", lambda *a, **kw: [])
    async def plan(question, companies, *args, **kwargs):
        assert companies == []
        return None, question, None

    monkeypatch.setattr("chains.answer_chain.aplan_query", plan)
    monkeypatch.setattr("chains.answer_chain.generate_answer", lambda **kw: "答案")
    stages = []

    result = answer_question(
        "任意问题", Settings(_env_file=None, chroma_persist_dir=tmp_path / "chroma"),
        retrieval_method="vector", top_k=5,
        progress=lambda stage, status, detail: stages.append((stage, status, detail)),
    )

    assert result["answer"] == "答案"
    assert seen == [None]
    final = [st for s, st, _ in stages if s == "self_query"][-1]
    assert final == "degraded"
