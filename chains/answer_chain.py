import asyncio
import json
from pathlib import Path
import sys
from collections.abc import Callable

# 允许直接执行本文件时仍然能从项目根目录导入 chains 包。
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage, HumanMessage

from chains.prompts import ANSWER_PROMPT, QUERY_PROMPT
from chains.models import get_chat_model


# 历史窗口本身已由调用方限制轮数，这里再限制每轮长度，避免长答案把 prompt 撑爆。
MAX_ANSWER_CHARS_IN_HISTORY = 2000
MAX_ANSWER_CHARS_IN_CONDENSE = 500


def _history_messages(history: list[dict] | None) -> list:
    """Prior turns as real chat messages, oldest first."""

    messages: list = []
    for turn in history or []:
        question = str(turn.get("question") or "").strip()
        answer = str(turn.get("answer") or "").strip()
        if question:
            messages.append(HumanMessage(content=question))
        if answer:
            messages.append(AIMessage(content=answer[:MAX_ANSWER_CHARS_IN_HISTORY]))
    return messages


def _history_text(history: list[dict] | None) -> str:
    """Prior turns as plain text, for the condense prompt."""

    lines: list[str] = []
    for turn in history or []:
        question = str(turn.get("question") or "").strip()
        if not question:
            continue
        answer = str(turn.get("answer") or "").strip()
        lines.append(f"用户：{question}")
        if answer:
            lines.append(f"助手：{answer[:MAX_ANSWER_CHARS_IN_CONDENSE]}")
    return "\n".join(lines) or "（无）"


async def aplan_query(
    question: str, companies: list[str], history: list[dict] | None,
    model_name: str, openai_api_key: str = "", openai_base_url: str = "",
) -> tuple[str | None, str, str | None]:
    """Return the system intent (None for retrieval), standalone query and allowed company."""
    llm = await asyncio.to_thread(
        get_chat_model, model_name, openai_api_key, openai_base_url, request_timeout=15, max_retries=0,
    )
    response = await (QUERY_PROMPT | llm).ainvoke({
        "history": _history_text(history), "companies": json.dumps(companies, ensure_ascii=False),
        "question": question,
    })
    plan = json.loads(response.text)
    if not isinstance(plan, dict) or plan.keys() != {"intent", "query", "company"}:
        raise ValueError("Invalid query plan")
    intent, query, company = plan["intent"], plan["query"], plan["company"]
    if intent in ("formats", "models", "version", "kb") and query == "" and company is None:
        return intent, question, None
    if intent != "knowledge_search" or not isinstance(query, str) or not query.strip():
        raise ValueError("Invalid retrieval intent or query")
    if company is not None and not isinstance(company, str):
        raise ValueError("Invalid company")
    return None, query.strip(), company if company in companies else None


async def arewrite_query(question: str, model_name: str, openai_api_key: str, openai_base_url: str) -> str:
    llm = await asyncio.to_thread(
        get_chat_model, model_name, openai_api_key, openai_base_url, request_timeout=15, max_retries=0,
    )
    response = await llm.ainvoke([
        ("system", "知识库检索未命中。请改用同义词或文档中常见的专业术语重写查询，"
                   "保留原意、实体、时间、数字和限制条件。只输出一条检索式，不回答问题。"),
        ("human", question),
    ])
    return (response.text or "").strip() or question


def _generate_answer_request(
    question: str,
    vector_context: list[str],
    model_name: str,
    openai_api_key: str = "",
    openai_base_url: str = "",
    history: list[dict] | None = None,
):
    llm = get_chat_model(model_name, openai_api_key, openai_base_url)

    # 将回答 Prompt 和聊天模型串成 LangChain Runnable。
    chain = ANSWER_PROMPT | llm

    # 把检索到的上下文和历史注入 Prompt；没有上下文时显式传入“无”。
    inputs = {
        "question": question,
        "vector_context": "\n\n".join(vector_context) or "无",
        "history": _history_messages(history),
    }

    return chain, inputs


def generate_answer(
    question: str,
    vector_context: list[str],
    model_name: str,
    openai_api_key: str = "",
    openai_base_url: str = "",
    history: list[dict] | None = None,
    on_token: Callable[[str], None] | None = None,
) -> str:
    """根据向量检索上下文生成最终中文回答。

    ``on_token`` 提供时走流式生成：每个内容块会回调一次；返回仍是完整文本，
    与旧行为一致（不传 on_token 时等价于一次 invoke）。
    """

    chain, inputs = _generate_answer_request(
        question, vector_context, model_name, openai_api_key, openai_base_url, history
    )
    if on_token is None:
        return chain.invoke(inputs).text

    parts: list[str] = []
    for chunk in chain.stream(inputs):
        text = getattr(chunk, "content", "") or ""
        if not text:
            continue
        parts.append(text)
        on_token(text)
    return "".join(parts)


async def agenerate_answer(
    question: str,
    vector_context: list[str],
    model_name: str,
    openai_api_key: str = "",
    openai_base_url: str = "",
    history: list[dict] | None = None,
    on_token: Callable[[str], None] | None = None,
) -> str:
    chain, inputs = await asyncio.to_thread(
        _generate_answer_request, question, vector_context, model_name, openai_api_key, openai_base_url, history
    )
    if on_token is None:
        return (await chain.ainvoke(inputs)).text

    parts: list[str] = []
    async for chunk in chain.astream(inputs):
        text = getattr(chunk, "content", "") or ""
        if not text:
            continue
        parts.append(text)
        on_token(text)
    return "".join(parts)
