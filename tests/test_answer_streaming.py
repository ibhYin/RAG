from langchain_core.messages import AIMessageChunk
from langchain_core.runnables import RunnableGenerator

from chains import answer_chain
from chains.answer_chain import generate_answer


def _fake_model(monkeypatch, chunks):
    def gen(inputs):
        for piece in chunks:
            yield AIMessageChunk(content=piece)

    monkeypatch.setattr(
        answer_chain,
        "get_chat_model",
        lambda *args, **kwargs: RunnableGenerator(gen),
    )


def test_generate_answer_streams_tokens(monkeypatch) -> None:
    received: list[str] = []
    _fake_model(monkeypatch, ["你好", "，", "世界"])

    text = generate_answer("问题", [], "model", on_token=received.append)

    assert text == "你好，世界"
    assert received == ["你好", "，", "世界"]


def test_generate_answer_without_on_token_returns_full_text(monkeypatch) -> None:
    _fake_model(monkeypatch, ["你好", "世界"])

    text = generate_answer("问题", [], "model")

    assert text == "你好世界"


def test_generate_answer_skips_empty_chunks(monkeypatch) -> None:
    received: list[str] = []
    _fake_model(monkeypatch, ["你好", "", "世界"])

    text = generate_answer("问题", [], "model", on_token=received.append)

    assert text == "你好世界"
    assert received == ["你好", "世界"]


def test_async_rewrite_and_company_filter(monkeypatch):
    import asyncio
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    replies = iter(["独立问题", "清单外公司", "甲公司"])

    async def respond(prompt):
        return AIMessage(content=next(replies))

    monkeypatch.setattr(answer_chain, "get_chat_model", lambda *a, **kw: RunnableLambda(respond))

    async def run():
        history = [{"question": "上一问", "answer": "上一答"}]
        question = await answer_chain.acondense_question(history, "追问", "fake")
        assert question == "独立问题"
        assert await answer_chain.aextract_company_filter(question, ["甲公司"], "fake") == ""
        assert await answer_chain.aextract_company_filter(question, ["甲公司"], "fake") == "甲公司"

    asyncio.run(run())
