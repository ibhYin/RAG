"""Content fingerprints that let directory ingestion skip unchanged files.

`build_vector_index` re-loads and re-embeds every file in the data directory on
each run, even when nothing changed. The expensive step is embedding, so this
module records a per-file digest (plus the split/index parameters that affect
chunk output) in the index directory. On the next run, files whose digest and
parameters both match are skipped entirely.

The fingerprint binds params, not just file contents: changing chunk_size or
the structurize provider changes what chunks the file would produce, so a
content-only match must NOT count as unchanged.

`ingest_documents(rebuild=True)` deletes everything in the collection that is
not in the current write batch — skipped files would be wiped by that. Callers
therefore pass the retained doc_ids so stale deletion is narrowed to documents
that actually disappeared from the directory (see rag/indexer.py).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


FINGERPRINTS_NAME = "fingerprints.json"


def fingerprint_path(persist_dir: Path) -> Path:
    return Path(persist_dir) / FINGERPRINTS_NAME


def fingerprint_params(chunk_size, chunk_overlap, knowledge_base_id, structurize,
                       structurize_provider, mineru_model_version, ocr_model,
                       embedding_max_input_bytes, ocr_max_pages) -> dict:
    return {
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "knowledge_base_id": knowledge_base_id,
        "structurize": structurize,
        "structurize_provider": structurize_provider,
        "mineru_model_version": mineru_model_version,
        "embedding_max_input_bytes": embedding_max_input_bytes,
        "ocr_max_pages": ocr_max_pages,
        "ocr_model": ocr_model,
    }


def file_fingerprint(path: Path, params: dict) -> str:
    """Digest of the file contents plus the params that shape its chunks.

    Length-prefix each param key/value so ("ab", "c") and ("a", "bc") cannot
    collide, mirroring rag/markdown_cache.py's cache_key.
    """

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    for key in sorted(params):
        for part in (key, str(params[key])):
            encoded = part.encode("utf-8")
            digest.update(len(encoded).to_bytes(4, "big"))
            digest.update(encoded)
    return digest.hexdigest()


def load_fingerprints(persist_dir: Path) -> dict[str, dict]:
    """Stored fingerprint records, or {} when absent/corrupt.

    A corrupt file must not fail ingestion; an empty record set just means the
    next run re-embeds everything and rewrites the file.
    """

    try:
        payload = json.loads(fingerprint_path(persist_dir).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    return {
        str(key): value
        for key, value in payload.items()
        if isinstance(value, dict)
    }


def write_fingerprints(persist_dir: Path, records: dict[str, dict]) -> None:
    """Atomically replace the fingerprint file; failure is non-fatal."""

    target = fingerprint_path(persist_dir)
    temporary = target.with_name(target.name + ".tmp")
    try:
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        temporary.write_text(
            json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.replace(temporary, target)
    except OSError:
        # ponytail: fingerprints are an optimization; losing them only costs
        # one full re-embed on the next run.
        pass


def read_fingerprint_params(persist_dir: Path) -> dict:
    """The params dict shared by all records (records store one copy)."""

    records = load_fingerprints(persist_dir)
    for record in records.values():
        params = record.get("params")
        if isinstance(params, dict):
            return params
    return {}


def unchanged_paths(
    current_digests: dict[str, str],
    stored: dict[str, dict],
    params: dict,
) -> set[str]:
    """File paths whose stored fingerprint matches content AND params.

    `current_digests` maps absolute file path -> content sha256 for the files
    present in the data directory this run. Only paths present there can be
    retained; everything else is treated as changed or removed.
    """

    return {
        path
        for path, digest in current_digests.items()
        if digest == str(stored.get(path, {}).get("content_sha256", ""))
        and stored.get(path, {}).get("params") == params
    }
