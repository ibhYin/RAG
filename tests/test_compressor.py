"""压缩核心的纯逻辑检查：不加载真实模型，全部用替身。

覆盖三块：文本重构（_reconstruct）、单条压缩（_compress_one）、
批量入口（compress_chunk_texts，模型与打分均被替身替换）。
"""

import pytest

from rag import compressor


# --- _reconstruct：按保留 token 的字符区间拼回文本 -------------------------

def test_reconstruct_chinese_adjacent_chars_fuse_without_space():
    # 中文按单字切 token，丢弃标点后两侧汉字直接拼接（中文不需要空格）。
    text = "净利润1.8亿元，同比增长"
    offsets = [(i, i + 1) for i in range(len(text))]
    keep = [i != 8 for i in range(len(text))]  # 只丢「，」（第 8 个字符）
    assert compressor._reconstruct(text, offsets, keep) == "净利润1.8亿元同比增长"


def test_reconstruct_english_word_drop_keeps_separator_space():
    # 英文丢一个词后，两侧词元之间要有一个空格，不能粘成 Revenue18。
    text = "Revenue grew 18"
    offsets = [(0, 7), (8, 12), (13, 15)]
    keep = [True, False, True]
    assert compressor._reconstruct(text, offsets, keep) == "Revenue 18"


def test_reconstruct_preserves_paragraph_newline_between_kept_spans():
    # 两个保留片段之间的纯空白 gap 含换行：保留一个换行而不是空格。
    text = "营收12亿\n\n利润1亿"
    offsets = [(0, 5), (7, 11)]
    keep = [True, True]
    assert compressor._reconstruct(text, offsets, keep) == "营收12亿\n利润1亿"


def test_reconstruct_strips_leading_and_trailing_dropped_tokens():
    text = "。营收12亿"
    offsets = [(0, 1), (1, 6)]
    keep = [False, True]
    assert compressor._reconstruct(text, offsets, keep) == "营收12亿"


# --- _compress_one：保留比例语义与兜底 -------------------------------------

def _char_offsets(text: str) -> list[tuple[int, int]]:
    return [(i, i + 1) for i in range(len(text))]


@pytest.fixture()
def tiny_min_tokens(monkeypatch):
    """放宽短文本兜底阈值，让小样例也能走到压缩分支。"""
    monkeypatch.setattr(compressor, "MIN_COMPRESS_TOKENS", 4)


def test_compress_one_keeps_top_rate_tokens(tiny_min_tokens):
    text = "营业收入12"  # 6 个有效 token
    probs = [0.9, 0.5, 0.3, 0.1, 0.7, 0.4]
    compressed, total, kept = compressor._compress_one(
        text, probs, _char_offsets(text), 0.5
    )
    assert (total, kept) == (6, 3)
    # 得分最高的三个字符是 营(0.9)、1(0.7)、业(0.5)，按原文顺序拼接。
    assert compressed == "营业1"


def test_compress_one_short_text_unchanged():
    text = "营收12亿"  # 4 个 token，低于默认 MIN_COMPRESS_TOKENS=24
    probs = [0.1, 0.2, 0.3, 0.4]
    compressed, total, kept = compressor._compress_one(
        text, probs, _char_offsets(text), 0.5
    )
    assert compressed == text and (total, kept) == (4, 4)


def test_compress_one_ignores_special_token_positions(tiny_min_tokens):
    # 特殊 token（[CLS]/[SEP]）的 offset 是 (0,0)，既不参与计数也不参与重构。
    text = "营收12亿"
    probs = [0.0, 0.9, 0.5, 0.3, 0.1, 0.7, 0.0]
    offsets = [(0, 0)] + _char_offsets(text) + [(0, 0)]
    compressed, total, kept = compressor._compress_one(text, probs, offsets, 0.5)
    assert (total, kept) == (5, 3)
    # 保留得分最高的 营(0.9)、亿(0.7)、收(0.5)；1、2 被压掉。
    assert compressed == "营收亿"


def test_compress_one_rate_clamped():
    text = "一二三四五六七八九十" * 3  # 30 个 token
    probs = [0.5] * 30
    _, total, kept = compressor._compress_one(text, probs, _char_offsets(text), 0.99)
    assert kept < total  # 超范围比例被夹回上限，不会变成不压缩


def test_compress_one_all_dropped_falls_back_to_original(tiny_min_tokens):
    # 极端兜底：纯空白文本重构结果为空时宁可不压缩。
    text = "      "
    probs = [0.5] * 6
    compressed, total, kept = compressor._compress_one(
        text, probs, _char_offsets(text), 0.5
    )
    assert compressed == text and kept == total


# --- compress_chunk_texts：批量入口（模型/打分用替身） ----------------------

class StubTokenizer:
    """按单字切分的假分词器，字符级 offset 与真实 mBERT 中文行为一致。"""

    cls_token_id = 101
    sep_token_id = 102

    def __init__(self, vocab: dict[str, int]):
        self._vocab = vocab
        self._inverse = {index: char for char, index in vocab.items()}

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=True,
                 truncation=False, verbose=False):
        return {
            "input_ids": [self._vocab[char] for char in text],
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }


def _install_stub(monkeypatch, vocab, prob_of_char):
    """替身：_load 返回假分词器；_score_windows 按字符返回固定保留概率。"""
    tokenizer = StubTokenizer(vocab)

    def fake_score(tokenizer_arg, model, keep_id, window_inputs):
        scored = []
        for window in window_inputs:
            inner = window[1:-1]  # 去掉 [CLS]/[SEP]
            scored.append([prob_of_char(tokenizer._inverse[token]) for token in inner])
        return scored

    monkeypatch.setattr(compressor, "_load", lambda model_dir: (tokenizer, object(), 1))
    monkeypatch.setattr(compressor, "_score_windows", fake_score)


def test_compress_chunk_texts_compresses_and_reports_detail(monkeypatch, tiny_min_tokens):
    vocab = {char: index + 5 for index, char in enumerate("营收12亿，利润30万")}
    # 数字高分、汉字中分、标点低分（贴近真实模型在财报语料上的表现）。
    def prob_of_char(char: str) -> float:
        if char.isdigit():
            return 0.99
        if char in "，":
            return 0.05
        return 0.6
    _install_stub(monkeypatch, vocab, prob_of_char)

    texts = ["营收12亿，利润30万"]
    results, detail = compressor.compress_chunk_texts(
        texts, model_dir="models/stub", target_rate=0.5,
    )
    # 11 token 保留 6 个：4 个数字 + 按稳定排序最先出现的两个高分字（营、收）。
    assert results[0] == "营收1230"
    assert detail["chunks"] == 1 and detail["unchanged_chunks"] == 0
    assert detail["input_tokens"] == 11 and detail["kept_tokens"] == 6
    assert detail["model"] == "stub"


def test_compress_chunk_texts_empty_input(monkeypatch):
    results, detail = compressor.compress_chunk_texts(
        [], model_dir="models/stub", target_rate=0.5,
    )
    assert results == []
    assert detail["chunks"] == 0 and detail["input_tokens"] == 0


def test_compress_chunk_texts_keeps_hits_alignment(monkeypatch):
    # 多条输入的输出必须与输入一一对齐，短文本（不压缩）也不能错位。
    vocab = {char: index + 5 for index, char in enumerate("abcdefghij")}
    _install_stub(monkeypatch, vocab, lambda char: 0.5)

    results, detail = compressor.compress_chunk_texts(
        ["abcde", "fghij"], model_dir="models/stub", target_rate=0.6,
    )
    assert len(results) == 2
    assert all(len(text) == 5 for text in results)
    assert detail["chunks"] == 2 and detail["input_tokens"] == 10


# --- 配置校验 ---------------------------------------------------------------

def test_settings_rejects_rate_out_of_range():
    from pydantic import ValidationError
    from app.config import Settings

    with pytest.raises(ValidationError):
        Settings(_env_file=None, compress_target_rate=0.95)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, compress_target_rate=0.05)
