"""Fingerprint-based skip in directory ingestion; temp data and fake services only."""
from pathlib import Path

from langchain_core.documents import Document

from rag.indexer import build_vector_index
from rag.vector_store import ingest_documents


def test_ingest_keeps_retained_doc_ids_when_rebuilding(tmp_path, monkeypatch):
    calls = []

    class FakeVectorStore:
        def get(self, **kwargs):
            all_ids = ["kept#chunk_001", "stale#chunk_001", "fresh#chunk_001"]
            where = kwargs.get("where") or {}
            if "doc_id" not in where:
                # 过期清扫查询：返回库内全部切片。
                return {"ids": all_ids}
            # 留存文档查询：按 doc_id 前缀过滤。
            doc_ids = where["doc_id"]["$in"]
            return {
                "ids": [
                    chunk_id for chunk_id in all_ids
                    if chunk_id.split("#")[0] in doc_ids
                ]
            }

        def add_documents(self, documents, ids):
            calls.append(("add", ids))

        def delete(self, ids):
            calls.append(("delete", ids))

    monkeypatch.setattr(
        "rag.vector_store.get_vector_store",
        lambda *args, **kwargs: FakeVectorStore(),
    )

    ingest_documents(
        [Document(page_content="c", metadata={"chunk_id": "fresh#chunk_001"})],
        tmp_path,
        "embedding-model",
        rebuild=True,
        retained_doc_ids={"kept"},
    )

    assert calls == [
        ("add", ["fresh#chunk_001"]),
        # stale 被删；kept 属于被指纹跳过的文件，必须保留。
        ("delete", ["stale#chunk_001"]),
    ]


def test_ingest_without_retained_ids_deletes_all_stale(tmp_path, monkeypatch):
    calls = []

    class FakeVectorStore:
        def get(self, **kwargs):
            return {"ids": ["old#chunk_001", "fresh#chunk_001"]}

        def add_documents(self, documents, ids):
            calls.append(("add", ids))

        def delete(self, ids):
            calls.append(("delete", ids))

    monkeypatch.setattr(
        "rag.vector_store.get_vector_store",
        lambda *args, **kwargs: FakeVectorStore(),
    )

    ingest_documents(
        [Document(page_content="c", metadata={"chunk_id": "fresh#chunk_001"})],
        tmp_path,
        "embedding-model",
        rebuild=True,
    )

    assert calls == [
        ("add", ["fresh#chunk_001"]),
        ("delete", ["old#chunk_001"]),
    ]


def test_build_vector_index_skips_unchanged_files(tmp_path, monkeypatch):
    data_dir = tmp_path / "raw"
    data_dir.mkdir()
    old_text = "A full original document about finance. " * 10
    (data_dir / "unchanged.txt").write_text(old_text, encoding="utf-8")
    changed_text = "Newly revised document about finance. " * 10
    (data_dir / "changed.txt").write_text(changed_text, encoding="utf-8")

    loaded = []
    chunks_by_source = {
        "unchanged.txt": [Document(page_content=old_text, metadata={"source": "unchanged.txt"})],
        "changed.txt": [
            Document(page_content=changed_text, metadata={"chunk_id": "changed#chunk_001"})
        ],
    }

    def fake_load_documents(data_dir, skip_paths=None, **kwargs):
        for path in sorted(Path(data_dir).rglob("*.txt")):
            if str(path) in (skip_paths or set()):
                continue
            loaded.append(path.name)
        return [
            Document(page_content=path.read_text(encoding="utf-8"), metadata={"source": str(path)})
            for path in sorted(Path(data_dir).rglob("*.txt"))
            if str(path) not in (skip_paths or set())
        ]

    def fake_split_documents(documents, **kwargs):
        out = []
        for document in documents:
            out.extend(chunks_by_source[Path(document.metadata["source"]).name])
        return out

    class FakeVectorStore:
        def add_documents(self, documents, ids):
            pass

    monkeypatch.setattr("rag.indexer.load_documents", fake_load_documents)
    monkeypatch.setattr("rag.indexer.split_documents", fake_split_documents)
    monkeypatch.setattr("rag.indexer.ingest_documents", lambda **kwargs: FakeVectorStore())
    monkeypatch.setattr("rag.markdown_cache.write_documents", lambda *args, **kwargs: None)

    # 第一遍：无指纹，全部加载，并把指纹写进索引目录。
    build_vector_index(
        data_dir=data_dir,
        persist_dir=tmp_path / "chroma",
        embedding_model="test-model",
        rebuild=False,
    )
    assert sorted(loaded) == ["changed.txt", "unchanged.txt"]

    # 模拟用户修改 changed.txt；unchanged.txt 保持原样。
    revised_text = "Revised document with new numbers. " * 10
    (data_dir / "changed.txt").write_text(revised_text, encoding="utf-8")
    chunks_by_source["changed.txt"] = [
        Document(page_content=revised_text, metadata={"chunk_id": "changed#chunk_001"})
    ]

    # 第二遍：unchanged.txt 内容+参数都没变，必须被跳过；changed.txt 重新处理。
    loaded.clear()
    documents, chunks = build_vector_index(
        data_dir=data_dir,
        persist_dir=tmp_path / "chroma",
        embedding_model="test-model",
        rebuild=False,
    )

    assert loaded == ["changed.txt"]
    assert [c.metadata["chunk_id"] for c in chunks] == ["changed#chunk_001"]
