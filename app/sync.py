"""Admin preview for the configured source directory. No parsing services or embeddings."""

import hashlib
from pathlib import Path

from rag import markdown_cache
from rag.constants import SUPPORTED_SUFFIXES
from rag.index_fingerprint import file_fingerprint, fingerprint_params, load_fingerprints
from rag.splitter import build_doc_id, split_documents


def params_for(settings, structurize):
    return fingerprint_params(
        settings.chunk_size, settings.chunk_overlap, settings.knowledge_base_id,
        structurize, "mineru", settings.mineru_model_version, settings.ocr_model,
        settings.embedding_max_input_bytes, settings.ocr_max_pages,
    )


def missing_source(root: Path, source: Path) -> bool:
    if not root.is_dir() or not source.is_relative_to(root) or ".." in source.parts:
        return False
    if source.is_symlink() or not source.resolve().is_relative_to(root.resolve()):
        return False
    try:
        source.stat()
    except FileNotFoundError:
        return True
    return False


def preview(settings, structurize=False):
    from app.service import index_management_store, knowledge_base_lock

    root = settings.data_dir
    if not root.is_dir():
        raise ValueError("源目录不可用，请检查挂载状态")
    params = params_for(settings, structurize)
    with knowledge_base_lock.read(wait=False):
        records = load_fingerprints(settings.chroma_persist_dir)
        result = index_management_store(settings).get(
            where={"knowledge_base_id": settings.knowledge_base_id}, include=["metadatas"]
        )
    indexed = {}
    for meta in result.get("metadatas") or []:
        source = (meta or {}).get("source")
        if source and meta.get("doc_id") == build_doc_id(source):
            indexed[source] = indexed.get(source, 0) + 1

    items, pending = [], {}
    plan = hashlib.sha256(str((root.resolve(), settings.chroma_persist_dir.resolve(),
                               settings.embedding_model, params)).encode())
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in SUPPORTED_SUFFIXES or not path.is_file():
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
            continue
        source = str(path)
        digest = file_fingerprint(path, params)
        actual = indexed.pop(source, 0)
        record = records.get(source, {})
        expected = record.get("chunks")
        if type(expected) is not int or expected <= 0:
            expected = None
        if actual and expected is None:
            # Legacy indexes have no count. Cached parser output gives a hint only.
            docs = markdown_cache.read_documents(settings.chroma_persist_dir, build_doc_id(source))
            if docs:
                expected = len(split_documents(
                    docs, settings.chunk_size, settings.chunk_overlap,
                    settings.knowledge_base_id, max_input_bytes=settings.embedding_max_input_bytes,
                ))
        if not actual:
            status = "new"
        elif expected and actual > expected:
            status = "stale"
        elif not expected or record.get("chunks") != expected:
            status = "unverified"
        elif record.get("content_sha256") != digest or actual != expected:
            status = "changed"
        else:
            status = "unchanged"
        name = str(path.relative_to(root))
        items.append(dict(name=name, status=status, chunks=actual, expected=expected))
        if status != "unchanged":
            pending[source] = digest
        plan.update(repr((source, digest, actual, status)).encode())

    for source, count in sorted(indexed.items()):
        path = Path(source)
        if missing_source(root, path):
            items.append(dict(name=str(path.relative_to(root)), status="missing",
                              doc_id=build_doc_id(source), chunks=count))
            plan.update(repr((source, count)).encode())
    return dict(directory=str(root), items=items, plan_id=plan.hexdigest(), pending=pending)
