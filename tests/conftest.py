import os

import pytest

# Never read a developer's real runtime overrides during collection; tests that
# exercise persistence point this at tmp_path themselves.
os.environ.setdefault("CHROMA_PERSIST_DIR", os.devnull)
os.environ.setdefault("RUNTIME_CONFIG_FILE", os.devnull)
# Same for the audit trail: tests must not append to the developer's log.
os.environ.setdefault("VECTOR_AUDIT_LOG", os.devnull)
# And the conversation store, so a test run never touches the real file.
os.environ.setdefault("CONVERSATIONS_FILE", os.devnull)
# And the markdown cache, so tests never read or write the real one.
os.environ.setdefault("MARKDOWN_CACHE_DIR", os.devnull)
# And the retrieval evaluation set — a test must never append to real labels.
os.environ.setdefault("RETRIEVAL_EVAL_FILE", os.devnull)
os.environ.setdefault("USER_PREFERENCES_FILE", os.devnull)


@pytest.fixture(autouse=True)
def disable_default_access_policy(monkeypatch, tmp_path):
    """Point Settings at a missing policy so ACL tests opt in explicitly."""
    monkeypatch.setenv("CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("ACCESS_POLICY_FILE", str(tmp_path / "no-policy.json"))
    monkeypatch.setenv("RUNTIME_CONFIG_FILE", str(tmp_path / "runtime_config.json"))
    monkeypatch.setenv("VECTOR_AUDIT_LOG", str(tmp_path / "vector_audit.jsonl"))
    monkeypatch.setenv("CONVERSATIONS_FILE", str(tmp_path / "conversations.json"))
    monkeypatch.setenv("MARKDOWN_CACHE_DIR", str(tmp_path / "markdown-cache"))
    monkeypatch.setenv("RETRIEVAL_EVAL_FILE", str(tmp_path / "retrieval_eval.jsonl"))
    monkeypatch.setenv("USER_PREFERENCES_FILE", str(tmp_path / "preferences.json"))
    monkeypatch.setattr("rag.vector_store.INDEX_ROOT", tmp_path / "indexes")


@pytest.fixture
def offline_query_plan(monkeypatch):
    """Keep retrieval and streaming tests independent of the intent model."""
    async def plan(question, *args, **kwargs):
        return None, question, None

    monkeypatch.setattr("chains.answer_chain.aplan_query", plan)
