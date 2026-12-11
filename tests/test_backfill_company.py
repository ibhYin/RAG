"""补写 company 字段：离线维护命令，只改元数据、不动向量。"""

import chromadb
import pytest
from langchain_core.documents import Document

from app.config import Settings
from app.service import list_companies
from rag.splitter import split_documents
from rag.vector_store import COLLECTION_NAME
from app import service as service_module


@pytest.fixture
def index(tmp_path, monkeypatch):
    """临时索引：两份年报式标题文档 + 一份普通标题文档，使用确定性向量。"""
    persist = tmp_path / "chroma"
    client = chromadb.PersistentClient(path=str(persist))
    collection = client.create_collection(COLLECTION_NAME, embedding_function=None)
    counter = iter(range(10000))

    def add(source, texts):
        chunks = split_documents(
            [Document(page_content=text, metadata={"source": source}) for text in texts],
            chunk_size=200, chunk_overlap=0,
        )
        for chunk in chunks:
            number = next(counter)
            chunk.metadata.pop("company", None)  # 模拟补写前的存量切片
        collection.add(
            ids=[chunk.metadata["chunk_id"] for chunk in chunks],
            documents=[chunk.page_content for chunk in chunks],
            metadatas=[dict(chunk.metadata) for chunk in chunks],
            embeddings=[[float((next(counter) % 7)), 1.0] for _ in chunks],
        )
        return [chunk.metadata["chunk_id"] for chunk in chunks]

    jdw = add("data/raw/002626_2019_金达威.pdf", ["金达威营业收入增长", "金达威研发投入增加"])
    other = add("data/raw/688396_2020_华润微.pdf", ["华润微营业收入增长"])
    plain = add("data/raw/handbook.md", ["员工手册第一条"])
    client.close()
    monkeypatch.setattr(service_module, "invalidate_company_cache", lambda *a, **kw: service_module._company_cache.clear())
    return persist, Settings(_env_file=None, chroma_persist_dir=persist), jdw, other, plain


def _read(persist, ids):
    client = chromadb.PersistentClient(path=str(persist))
    try:
        collection = client.get_collection(COLLECTION_NAME, embedding_function=None)
        return collection.get(ids=ids, include=["metadatas", "embeddings", "documents"])
    finally:
        client.close()


def test_backfill_company_marks_only_titled_documents(index):
    persist, settings, jdw, other, plain = index
    before = _read(persist, jdw + other + plain)

    result = service_module.backfill_company(settings, apply=True)

    assert result["documents"] == 2
    assert result["chunks"] == len(jdw) + len(other)
    after = _read(persist, jdw + other + plain)
    by_id = {i: m for i, m in zip(after["ids"], after["metadatas"])}
    assert {by_id[i]["company"] for i in jdw} == {"金达威"}
    assert {by_id[i]["company"] for i in other} == {"华润微"}
    # 标题不符合「代码_年份_公司」的文档不写 company
    assert all("company" not in by_id[i] for i in plain)
    # 向量与正文原样保留
    assert [[float(v) for v in row] for row in after["embeddings"]] == [
        [float(v) for v in row] for row in before["embeddings"]
    ]
    assert after["documents"] == before["documents"]
    assert list_companies(settings) == ["华润微", "金达威"]


def test_backfill_company_preview_changes_nothing(index):
    persist, settings, jdw, other, plain = index
    before = _read(persist, jdw + other + plain)

    result = service_module.backfill_company(settings, apply=False)

    assert result["documents"] == 2
    after = _read(persist, jdw + other + plain)
    assert after["metadatas"] == before["metadatas"]
    assert list_companies(settings) == []


def test_backfill_company_is_idempotent(index):
    persist, settings, *_ = index

    first = service_module.backfill_company(settings, apply=True)
    second = service_module.backfill_company(settings, apply=True)

    assert first["chunks"] == second["chunks"] > 0
    assert list_companies(settings) == ["华润微", "金达威"]


def test_apply_backfill_requires_backfill_flag():
    from typer.testing import CliRunner

    from app.main import app

    result = CliRunner().invoke(app, ["maintain-indexes", "--apply-backfill"])

    assert result.exit_code != 0
