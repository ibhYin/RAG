"""compress 阶段的服务层检查：压缩只进 prompt，失败回退原文。"""

import pytest
from unittest.mock import AsyncMock

from app.config import Settings
from app.service import answer_question


def _hits() -> list[dict[str, object]]:
    return [
        {
            "chunk_id": "doc#chunk_1", "rank": 1, "doc_id": "doc",
            "title": "doc", "source": "doc.md", "retrieval_method": "vector",
            "text": "营收原文一" * 10,
        },
        {
            "chunk_id": "doc#chunk_2", "rank": 2, "doc_id": "doc",
            "title": "doc", "source": "doc.md", "retrieval_method": "vector",
            "text": "利润原文二" * 10,
        },
    ]


def _patch_retrieval(monkeypatch, hits):
    monkeypatch.setattr("app.service._access_context", lambda *a: (None, None))
    monkeypatch.setattr(
        "app.service._retrieve_ranked", AsyncMock(return_value=(hits, {"status": "completed"}))
    )


def _settings(**overrides) -> Settings:
    return Settings(_env_file=None, retrieval_method="vector", **overrides)


def test_compress_enabled_uses_compressed_text_only_in_prompt(monkeypatch):
    hits = _hits()
    _patch_retrieval(monkeypatch, hits)
    captured: dict[str, object] = {}

    def fake_compress(texts, *, model_dir, target_rate):
        assert str(model_dir) == "models/stub" and target_rate == 0.6
        assert len(texts) == 2
        return ["压缩一", "压缩二"], {
            "model": "stub", "target_rate": target_rate, "chunks": 2,
            "unchanged_chunks": 0, "input_tokens": 100, "kept_tokens": 60,
        }

    def fake_generate(**kwargs):
        captured.update(kwargs)
        return "mock answer"

    monkeypatch.setattr("rag.compressor.compress_chunk_texts", fake_compress)
    monkeypatch.setattr("chains.answer_chain.generate_answer", fake_generate)

    events: list[tuple[str, str]] = []
    result = answer_question(
        "公司营收表现如何", _settings(compress_context_enabled=True, compress_model_dir="models/stub"),
        progress=lambda stage, status, detail: events.append((stage, status)),
    )

    # prompt 里是压缩后的正文 + 完整元数据；vector_hits 保持原文。
    assert captured["vector_context"][0].startswith("[Source Chunk 1]")
    assert "text: 压缩一" in captured["vector_context"][0]
    assert "chunk_id: doc#chunk_1" in captured["vector_context"][0]
    assert result["vector_hits"][0]["text"] == "营收原文一" * 10
    assert ("compress", "running") in events and ("compress", "completed") in events


def test_compress_failure_falls_back_to_original_text(monkeypatch):
    hits = _hits()
    _patch_retrieval(monkeypatch, hits)
    captured: dict[str, object] = {}

    def broken_compress(*args, **kwargs):
        raise RuntimeError("model exploded")

    def fake_generate(**kwargs):
        captured.update(kwargs)
        return "mock answer"

    monkeypatch.setattr("rag.compressor.compress_chunk_texts", broken_compress)
    monkeypatch.setattr("chains.answer_chain.generate_answer", fake_generate)

    events: list[tuple[str, str, dict[str, object]]] = []
    result = answer_question(
        "公司营收表现如何", _settings(compress_context_enabled=True, compress_model_dir="models/stub"),
        progress=lambda stage, status, detail: events.append((stage, status, detail)),
    )

    # 压缩挂掉不能导致答不出：prompt 与 hits 都用原文，阶段标记 degraded。
    assert captured["vector_context"][0].endswith("text: " + "营收原文一" * 10)
    assert result["vector_hits"][1]["text"] == "利润原文二" * 10
    degraded = [item for item in events if item[0] == "compress"]
    assert degraded[-1][1] == "degraded"
    assert degraded[-1][2]["error_message"] == "RuntimeError"


def test_compress_disabled_reports_skipped(monkeypatch):
    hits = _hits()
    _patch_retrieval(monkeypatch, hits)
    captured: dict[str, object] = {}

    def unexpected_compress(*args, **kwargs):
        pytest.fail("compression must not run when disabled")

    def fake_generate(**kwargs):
        captured.update(kwargs)
        return "mock answer"

    monkeypatch.setattr("rag.compressor.compress_chunk_texts", unexpected_compress)
    monkeypatch.setattr("chains.answer_chain.generate_answer", fake_generate)

    events: list[tuple[str, str, dict[str, object]]] = []
    answer_question(
        "公司营收表现如何", _settings(),
        progress=lambda stage, status, detail: events.append((stage, status, detail)),
    )

    skipped = [item for item in events if item[0] == "compress"]
    assert skipped and skipped[-1][1] == "skipped"
    assert skipped[-1][2]["reason"] == "disabled"
    assert captured["vector_context"][0].endswith("text: " + "营收原文一" * 10)


pytestmark = pytest.mark.usefixtures("offline_query_plan")
