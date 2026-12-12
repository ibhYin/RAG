import asyncio
from pathlib import Path
import sys
from collections.abc import Callable

# 允许直接执行本文件时仍然能从项目根目录导入 chains 包。
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage, HumanMessage

from chains.prompts import ANSWER_PROMPT, CONDENSE_PROMPT, SELF_QUERY_PROMPT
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


def _condense_question_request(
    history: list[dict] | None,
    question: str,
    model_name: str,
    openai_api_key: str = "",
    openai_base_url: str = "",
):
    llm = get_chat_model(model_name, openai_api_key, openai_base_url)
    chain = CONDENSE_PROMPT | llm
    return chain, {"history": _history_text(history), "question": question}


def condense_question(
    history: list[dict] | None,
    question: str,
    model_name: str,
    openai_api_key: str = "",
    openai_base_url: str = "",
) -> str:
    """Rewrite a follow-up into a standalone retrieval query.

    Falls back to the original question when the model returns nothing, so a
    flaky rewrite degrades to today's behaviour instead of breaking retrieval.
    """

    chain, inputs = _condense_question_request(
        history, question, model_name, openai_api_key, openai_base_url
    )
    response = chain.invoke(inputs)
    condensed = (response.text or "").strip()
    return condensed or question


async def acondense_question(
    history: list[dict] | None,
    question: str,
    model_name: str,
    openai_api_key: str = "",
    openai_base_url: str = "",
) -> str:
    chain, inputs = await asyncio.to_thread(
        _condense_question_request, history, question, model_name, openai_api_key, openai_base_url
    )
    response = await chain.ainvoke(inputs)
    condensed = (response.text or "").strip()
    return condensed or question


def _extract_company_filter_request(
    question: str,
    companies: list[str],
    model_name: str,
    openai_api_key: str = "",
    openai_base_url: str = "",
):
    # ponytail: 15 秒、不重试是固定值；需要时可做成配置项。
    llm = get_chat_model(
        model_name, openai_api_key, openai_base_url,
        request_timeout=15, max_retries=0,
    )
    chain = SELF_QUERY_PROMPT | llm
    return chain, {"companies": "、".join(companies), "question": question}


def extract_company_filter(
    question: str,
    companies: list[str],
    model_name: str,
    openai_api_key: str = "",
    openai_base_url: str = "",
) -> str:
    """判断问题针对清单中哪家公司，返回该公司名；其余情况一律返回空串。

    模型输出只在与 `companies`（索引内公司名，来自 `list_companies`）完全一致时
    才被采纳——清单是唯一事实来源，模型说错就当没提取。

    调用失败会**抛出**，由调用方（`app.service._resolve_company`）标记 degraded
    并降级为不过滤；在这里吞掉异常会让超时看起来像「问题没提到公司」。
    这次调用是可选增强，所以超时更短、不重试，不让它拖慢每一次提问。
    """

    if not companies:
        return ""
    chain, inputs = _extract_company_filter_request(
        question, companies, model_name, openai_api_key, openai_base_url
    )
    response = chain.invoke(inputs)
    answer = (response.text or "").strip()
    return answer if answer in companies else ""


async def aextract_company_filter(
    question: str,
    companies: list[str],
    model_name: str,
    openai_api_key: str = "",
    openai_base_url: str = "",
) -> str:
    if not companies:
        return ""
    chain, inputs = await asyncio.to_thread(
        _extract_company_filter_request, question, companies, model_name, openai_api_key, openai_base_url
    )
    response = await chain.ainvoke(inputs)
    answer = (response.text or "").strip()
    return answer if answer in companies else ""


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
