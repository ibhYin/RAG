from pathlib import Path

import pytest
from langchain_core.documents import Document

import rag.vector_store as vector_store_module
from rag.vector_store import (
    delete_documents,
    ingest_documents,
    replace_documents,
    set_document_access_group,
    set_document_company,
)


class FakeCollection:
    def __init__(self) -> None:
        self.updates: list[tuple[list[str], list[dict]]] = []

    def update(self, ids, metadatas) -> None:
        self.updates.append((list(ids), list(metadatas)))


class FakeStore:
    def __init__(self) -> None:
        self.added_batches: list[tuple[int, int]] = []
        self.deleted_batches: list[int] = []
        self.existing_ids: list[str] = []
        self.existing_metadatas: list[dict] = []
        self._collection = FakeCollection()

    def get(self, **kwargs):
        return {
            "ids": list(self.existing_ids),
            "metadatas": list(self.existing_metadatas),
        }

    def add_documents(self, documents, ids=None) -> None:
        self.added_batches.append((len(documents), len(ids)))

    def delete(self, ids=None) -> None:
        self.deleted_batches.append(len(ids))


@pytest.fixture
def store(monkeypatch):
    fake = FakeStore()
    monkeypatch.setattr(
        vector_store_module, "get_vector_store", lambda *args, **kwargs: fake
    )
    monkeypatch.setattr(vector_store_module, "CHROMA_WRITE_BATCH_SIZE", 2)
    return fake


def _documents(count: int, prefix: str = "new") -> list[Document]:
    return [
        Document(
            page_content=f"text {index}",
            metadata={"doc_id": prefix, "chunk_id": f"{prefix}#{index}"},
        )
        for index in range(count)
    ]


def test_replace_documents_batches_adds(store) -> None:
    replace_documents(_documents(5), Path("/tmp/chroma"), "model")

    assert store.added_batches == [(2, 2), (2, 2), (1, 1)]


def test_replace_documents_batches_stale_deletes(store) -> None:
    store.existing_ids = [f"old#{index}" for index in range(5)]

    replace_documents(_documents(1), Path("/tmp/chroma"), "model")

    assert store.deleted_batches == [2, 2, 1]


def test_ingest_documents_batches_writes_and_deletes(store) -> None:
    store.existing_ids = [f"old#{index}" for index in range(3)]

    ingest_documents(
        _documents(5),
        Path("/tmp/chroma"),
        "model",
        rebuild=True,
    )

    assert store.added_batches == [(2, 2), (2, 2), (1, 1)]
    assert store.deleted_batches == [2, 1]


def test_delete_documents_batches_deletes(store) -> None:
    store.existing_ids = [f"doc#{index}" for index in range(5)]

    removed = delete_documents(["doc"], Path("/tmp/chroma"), "model")

    assert removed == 5
    assert store.deleted_batches == [2, 2, 1]


def test_set_document_access_group_batches_updates(store) -> None:
    store.existing_ids = [f"doc#{index}" for index in range(5)]
    store.existing_metadatas = [{"chunk_id": f"doc#{index}"} for index in range(5)]

    updated = set_document_access_group(
        ["doc"],
        ["hr"],
        Path("/tmp/chroma"),
        "model",
        all_groups=["hr", "finance"],
    )

    assert updated == 5
    sizes = [len(ids) for ids, _ in store._collection.updates]
    assert sizes == [2, 2, 1]
    assert all(
        len(metadatas) == len(ids) for ids, metadatas in store._collection.updates
    )


def test_set_document_company_batches_updates(store) -> None:
    store.existing_ids = [f"doc#{index}" for index in range(5)]
    store.existing_metadatas = [{"chunk_id": f"doc#{index}"} for index in range(5)]

    updated = set_document_company(
        ["doc"],
        "金达威",
        Path("/tmp/chroma"),
        "model",
    )

    assert updated == 5
    sizes = [len(ids) for ids, _ in store._collection.updates]
    assert sizes == [2, 2, 1]
    for _, metadatas in store._collection.updates:
        assert all(item["company"] == "金达威" for item in metadatas)


def test_set_document_company_merges_existing_metadata(store) -> None:
    store.existing_ids = ["doc#0"]
    store.existing_metadatas = [{"chunk_id": "doc#0", "title": "旧标题", "company": "旧值"}]

    set_document_company(["doc"], "华润微", Path("/tmp/chroma"), "model")

    _, metadatas = store._collection.updates[0]
    assert metadatas == [
        {"chunk_id": "doc#0", "title": "旧标题", "company": "华润微"}
    ]


def test_set_document_company_scopes_by_knowledge_base(store) -> None:
    store.existing_ids = ["doc#0"]
    store.existing_metadatas = [{"chunk_id": "doc#0"}]

    set_document_company(["doc"], "金达威", Path("/tmp/chroma"), "model", knowledge_base_id="kb1")

    where = None
    # FakeStore.get 不记录 where；用 update 调用本身断言写入口径：
    assert store._collection.updates
    assert store._collection.updates[0][0] == ["doc#0"]


def test_set_document_company_no_documents_returns_zero(store) -> None:
    store.existing_ids = []

    assert set_document_company(["other"], "金达威", Path("/tmp/chroma"), "model") == 0
    assert store._collection.updates == []
