import asyncio
import json
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from chains.answer_chain import aplan_query


@pytest.mark.parametrize("company,expected", [("金达威", "金达威"), ("清单外公司", None), (None, None)])
def test_plan_uses_history_and_validates_company_in_one_call(monkeypatch, company, expected):
    prompts = []

    async def respond(prompt):
        prompts.append(prompt.to_string())
        return AIMessage(content=json.dumps({
            "intent": "knowledge_search", "query": "金达威有哪些产品？", "company": company,
        }))

    get_model = Mock(return_value=RunnableLambda(respond))
    monkeypatch.setattr("chains.answer_chain.get_chat_model", get_model)
    history = [{"question": "介绍金达威", "answer": "辅酶"}]
    result = asyncio.run(aplan_query("它有哪些产品？", ["金达威"], history, "m", "k", "u"))
    assert result == (None, "金达威有哪些产品？", expected)
    get_model.assert_called_once_with("m", "k", "u", request_timeout=15, max_retries=0)
    assert len(prompts) == 1
    assert all(text in prompts[0] for text in ("介绍金达威", "辅酶", "它有哪些产品？"))


@pytest.mark.parametrize("intent", ["formats", "models", "version", "kb"])
def test_system_intent_without_company_or_search(monkeypatch, intent):
    reply = json.dumps({"intent": intent, "query": "", "company": None})
    monkeypatch.setattr("chains.answer_chain.get_chat_model",
                        lambda *a, **kw: RunnableLambda(lambda _: AIMessage(content=reply)))
    assert asyncio.run(aplan_query("问题", [], None, "m")) == (intent, "问题", None)


@pytest.mark.parametrize("reply", ["not JSON", "{}", '["kb"]',
    '{"intent":"knowledge_search","query":"改写","company":123}',
    '{"intent":"other","query":"","company":null}',
    '{"intent":"kb","query":"产品","company":null}',
    '{"intent":"knowledge_search","query":"","company":null}'])
def test_invalid_plan_falls_back_to_original_search(monkeypatch, reply):
    from unittest.mock import AsyncMock
    from app.config import Settings
    from app.service import answer_question

    monkeypatch.setattr("chains.answer_chain.get_chat_model",
                        lambda *a, **kw: RunnableLambda(lambda _: AIMessage(content=reply)))
    monkeypatch.setattr("chains.answer_chain.arewrite_query", AsyncMock(return_value="原问题"))
    retrieve = AsyncMock(return_value=([], {"status": "skipped"}))
    monkeypatch.setattr("app.service._retrieve_ranked", retrieve)
    answer_question("原问题", Settings(_env_file=None))
    assert retrieve.await_args.args[0] == "原问题"
    assert retrieve.await_args.kwargs["company"] is None


def test_get_chat_model_accepts_timeout_and_retries_with_defaults(monkeypatch):
    from chains import models

    captured = {}

    class FakeChat:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(models, "ChatOpenAI", FakeChat)

    models.get_chat_model("m", "k", "u")
    assert (captured["request_timeout"], captured["max_retries"]) == (60, 2)

    models.get_chat_model("m", "k", "u", request_timeout=15, max_retries=0)
    assert (captured["request_timeout"], captured["max_retries"]) == (15, 0)
