"""Tests for company metadata extraction at split time."""

from rag.splitter import (
    ensure_document_metadata,
    extract_company,
    split_documents,
)
from langchain_core.documents import Document


def test_extract_company_from_title():
    # 全部 16 份语料标题为「代码_年份_公司」格式
    assert extract_company("002626_2019_金达威") == "金达威"
    assert extract_company("688396_2020_华润微") == "华润微"
    assert extract_company("300298_2022_三诺生物") == "三诺生物"


def test_extract_company_rejects_bad_titles():
    assert extract_company("handbook") == ""
    assert extract_company("") == ""
    assert extract_company("2、LLM+API调用") == ""
    # 数字段保护：三段中末段为纯数字时不算公司名
    assert extract_company("002626_2019_2020") == ""
    # 公司名段为纯数字/空也不算
    assert extract_company("002626_2019_") == ""


def test_ensure_document_metadata_writes_company():
    documents = [Document(page_content="正文", metadata={"source": "data/raw/002626_2019_金达威.pdf"})]
    ensure_document_metadata(documents)
    assert documents[0].metadata["company"] == "金达威"


def test_ensure_document_metadata_company_empty_for_unstructured_title():
    documents = [Document(page_content="正文", metadata={"source": "data/raw/handbook.md"})]
    ensure_document_metadata(documents)
    assert documents[0].metadata.get("company", "") == ""


def test_split_documents_keeps_company_on_chunks():
    documents = [Document(page_content="正文内容较长，需要保证切分后元数据保留。", metadata={"source": "data/raw/002626_2019_金达威.pdf"})]
    chunks = split_documents(documents, chunk_size=50, chunk_overlap=0)
    assert chunks
    assert all(chunk.metadata.get("company") == "金达威" for chunk in chunks)


def test_ensure_document_metadata_does_not_overwrite_existing_company():
    documents = [Document(page_content="正文", metadata={"source": "data/raw/002626_2019_金达威.pdf", "company": "已有值"})]
    ensure_document_metadata(documents)
    assert documents[0].metadata["company"] == "已有值"


def test_extract_company_requires_a_stock_code_like_prefix():
    # 首段不是 6 位股票代码时不当作公司：避免把普通文档名误当成公司名
    assert extract_company("2023_2024_年度报告") == ""
    assert extract_company("1_1900_X") == ""
    assert extract_company("第1_2019_金达威") == ""
