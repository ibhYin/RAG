"""extract_company_filter: 模型判断问题提到的公司，返回值必须落在白名单内。"""

import pytest
from langchain_core.runnables import RunnableLambda

from chains.answer_chain import extract_company_filter


class _FakeResponse:
    def __init__(self, text: str):
        self.text = text


def _patch_model(monkeypatch, text=None, error=None):
    calls = {}

    def invoke(inputs):
        calls["inputs"] = inputs
        if error is not None:
            raise error
        return _FakeResponse(text)

    # RunnableLambda 让 fake 满足 Runnable 协议，`prompt | fake` 才能组合。
    # SELF_QUERY_PROMPT 换成 RunnableLambda 透传：invoke 输入原样到达 fake，
    # 断言到的就是 answer_chain 真正传给模型的字典。
    monkeypatch.setattr(
        "chains.answer_chain.get_chat_model",
        lambda *args, **kwargs: RunnableLambda(invoke),
    )
    monkeypatch.setattr(
        "chains.answer_chain.SELF_QUERY_PROMPT",
        RunnableLambda(lambda inputs: inputs),
    )
    return calls


def test_maps_to_known_company(monkeypatch):
    _patch_model(monkeypatch, text="金达威")

    result = extract_company_filter(
        "金达威2021年研发投入金额是多少元？",
        ["华润微", "金达威"],
        model_name="m",
    )

    assert result == "金达威"


def test_rejects_company_outside_whitelist(monkeypatch):
    _patch_model(monkeypatch, text="阿里巴巴")

    result = extract_company_filter(
        "阿里巴巴的财报里写了什么？",
        ["华润微", "金达威"],
        model_name="m",
    )

    assert result == ""


def test_blank_and_negative_answers_return_empty(monkeypatch):
    for answer in ("", "  ", "无", "未提及", "不知道"):
        _patch_model(monkeypatch, text=answer)
        assert extract_company_filter("研发投入怎么算？", ["金达威"], model_name="m") == ""


def test_empty_whitelist_short_circuits_without_model(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("不应调用模型")

    monkeypatch.setattr("chains.answer_chain.get_chat_model", boom)

    assert extract_company_filter("金达威营收", [], model_name="m") == ""


def test_prompt_receives_whitelist_and_question(monkeypatch):
    calls = _patch_model(monkeypatch, text="金达威")

    extract_company_filter(
        "金达威2021年研发投入金额是多少元？",
        ["华润微", "金达威"],
        model_name="m",
    )

    assert "金达威" in calls["inputs"]["companies"]
    assert calls["inputs"]["question"] == "金达威2021年研发投入金额是多少元？"


def test_model_failure_propagates_so_caller_can_report_degraded(monkeypatch):
    """调用失败必须抛出：由调用方标记 degraded，不能伪装成「未提到公司」。"""
    _patch_model(monkeypatch, error=RuntimeError("provider down"))

    with pytest.raises(RuntimeError, match="provider down"):
        extract_company_filter("金达威营收", ["金达威"], model_name="m")


def test_extraction_call_uses_short_timeout_and_no_retries(monkeypatch):
    """条件提取是可选增强：超时要短、不重试，避免拖慢每一次提问。"""
    captured = {}

    def fake_get(model_name, api_key="", base_url="", **kwargs):
        captured.update(kwargs)
        return RunnableLambda(lambda inputs: _FakeResponse("无"))

    monkeypatch.setattr("chains.answer_chain.get_chat_model", fake_get)
    monkeypatch.setattr("chains.answer_chain.SELF_QUERY_PROMPT", RunnableLambda(lambda inputs: inputs))

    extract_company_filter("任意问题", ["金达威"], model_name="m", openai_api_key="k", openai_base_url="u")

    assert captured == {"request_timeout": 15, "max_retries": 0}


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
