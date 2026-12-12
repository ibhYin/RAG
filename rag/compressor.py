"""LLMLingua-2 上下文压缩：生成前对召回 chunk 正文做 token 级瘦身。

模型是本地的 LLMLingua-2 mBERT token 分类器（transformers 加载，无外部服务），
对每个 token 输出「保留」概率；压缩 = 每条文本保留得分最高的前 target_rate
比例 token，按原文字符区间拼回。只处理正文，chunk_id 等元数据由调用方保留，
引用定位不受影响。

失败语义由调用方（`app.service`）兜底：这里抛出的任何异常都会被捕获并
回退为原文，压缩是增强，不是问答的前置条件。
"""

from __future__ import annotations

import math
import os
import re
import threading
from pathlib import Path

# 短文本压缩收益低且有损：少于这个 token 数直接原样返回。
MIN_COMPRESS_TOKENS = 24
# 保留比例的防御性边界：压太狠中文单字会碎，压太轻没有意义。
MIN_RATE, MAX_RATE = 0.1, 0.9
# BERT 位置编码上限 512，扣除 [CLS]/[SEP] 后单窗口最多 510 个 token；
# 超长 chunk（默认切片 800 字的中文 ≈ 800 token）切成多窗口分别打分。
WINDOW_TOKENS = 510

# 英数字边界判定只看 ASCII：中文汉字之间不需要补空格。
_ASCII_LETTER = re.compile(r"[A-Za-z]")

# ponytail: torch/transformers 只在本模块用到，且代价很重（~2s import +
# ~700MB 权重）。压缩默认关闭，因此延迟到首次真正启用时才 import，平时
# 不拖慢 Web 启动；上限是要支持多窗口时换更大模型，缓存键里已含目录。
_lock = threading.Lock()
_loaded: dict[str, tuple] = {}


def _load(model_dir: str | Path) -> tuple:
    """按目录缓存 (tokenizer, model, keep_id)；首次调用才 import 重依赖。"""

    key = str(Path(model_dir))
    with _lock:
        cached = _loaded.get(key)
        if cached is not None:
            return cached
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        # 2 核服务器防线程过度订阅；开发机 4 线程足够（推理单批毫秒级）。
        torch.set_num_threads(min(4, os.cpu_count() or 2))
        tokenizer = AutoTokenizer.from_pretrained(key)
        model = AutoModelForTokenClassification.from_pretrained(key)
        model.eval()
        # LLMLingua-2 的标签约定是 1=保留（true）；按名字找，找不到用约定值。
        id2label = getattr(model.config, "id2label", None) or {}
        keep_id = next(
            (
                int(index)
                for index, label in id2label.items()
                if str(label).lower() in {"true", "keep", "1"}
            ),
            1,
        )
        _loaded[key] = (tokenizer, model, keep_id)
        return _loaded[key]


def _score_windows(tokenizer, model, keep_id: int, window_inputs: list[list[int]]) -> list[list[float]]:
    """批量给压缩窗口打分；窗口首尾是 [CLS]/[SEP]，返回中间 token 的保留概率。"""

    import torch

    if not window_inputs:
        return []
    length = max(len(ids) for ids in window_inputs)
    input_ids = torch.zeros((len(window_inputs), length), dtype=torch.long)
    attention = torch.zeros((len(window_inputs), length), dtype=torch.long)
    for row, ids in enumerate(window_inputs):
        input_ids[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        attention[row, : len(ids)] = 1
    with torch.inference_mode():
        logits = model(input_ids=input_ids, attention_mask=attention).logits
    probs = torch.softmax(logits, dim=-1)[..., keep_id]
    # ponytail: 一次 forward 最多几十个窗口（top_k=20 × 2 窗口），不再分批；
    # 窗口数远超上限时再加分批循环。
    return [probs[row, 1 : len(ids) - 1].tolist() for row, ids in enumerate(window_inputs)]


def _is_letter(value: str) -> bool:
    return bool(value) and bool(_ASCII_LETTER.match(value))


def _reconstruct(text: str, offsets: list[tuple[int, int]], keep: list[bool]) -> str:
    """按保留 token 的字符区间拼回文本。

    - 被丢弃 token 留下的纯空白 gap 收敛成一个空格；含换行的 gap 保留换行
      （markdown 段落结构比连续空格重要）。
    - gap 里有被丢弃的字符（标点/词）：两侧至少有一侧是 ASCII 字母时补一个
      空格，防止英文单词粘连（Revenue+grew）；其余情况直接拼接——中文单字
      之间不需要空格，数字之间补空格反而会伪造数字分隔。
    - ponytail: 数字内部的标点若被丢弃会改变数值边界（5.6 → 56）；实测
      数字与小数点保留概率 ≈0.99，正常压缩率下不会触发。升级路径是在
      打分后强制保留夹在数字之间的标点。
    """

    pieces: list[str] = []
    last_end = 0
    for (start, end), keep_token in zip(offsets, keep):
        if not keep_token or start >= end:
            continue
        if start > last_end:
            gap = text[last_end:start]
            if gap.strip():
                if pieces and (_is_letter(pieces[-1][-1]) or _is_letter(text[start])):
                    pieces.append(" ")
            elif "\n" in gap:
                pieces.append("\n")
            else:
                pieces.append(" ")
        pieces.append(text[start:end])
        last_end = end
    return "".join(pieces).strip()


def _compress_one(
    text: str,
    probs: list[float],
    offsets: list[tuple[int, int]],
    target_rate: float,
) -> tuple[str, int, int]:
    """单条文本压缩；返回 (压缩文本, 有效 token 数, 保留 token 数)。

    有效 token 指带非空字符区间的 token（特殊 token 的 offset 是 (0,0)）。
    """

    valid = [
        (prob, span)
        for prob, span in zip(probs, offsets)
        if span[0] < span[1]
    ]
    total = len(valid)
    if total < MIN_COMPRESS_TOKENS:
        return text, total, total
    rate = min(MAX_RATE, max(MIN_RATE, target_rate))
    # 保留数量向上取整：宁可少压一点，也不超过目标压缩率。
    keep_count = max(1, math.ceil(total * rate))
    ranked = sorted(range(total), key=lambda index: valid[index][0], reverse=True)
    flags = [False] * total
    for index in ranked[:keep_count]:
        flags[index] = True
    compressed = _reconstruct(text, [span for _, span in valid], flags)
    if not compressed.strip():
        # 全部压掉的兜底：宁可不压缩，也不给生成模型空证据。
        return text, total, total
    return compressed, total, sum(flags)


def compress_chunk_texts(
    texts: list[str],
    *,
    model_dir: str | Path,
    target_rate: float,
) -> tuple[list[str], dict[str, object]]:
    """对一批 chunk 正文压缩；返回与输入对齐的压缩文本列表和统计明细。

    明细字段：model（目录名）、target_rate、chunks、unchanged_chunks、
    input_tokens、kept_tokens——直接进 compress 阶段的 task detail。
    模型目录不存在等参数问题直接抛出，由调用方决定降级。
    """

    if not texts:
        return [], {"chunks": 0, "unchanged_chunks": 0, "input_tokens": 0, "kept_tokens": 0}
    tokenizer, model, keep_id = _load(model_dir)
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id

    # 每条文本一次性编码（不截断），再按窗口切 id；窗口化让超过 BERT 512
    # 位置上限的长 chunk 也能全文参与压缩。
    tokenized = []
    for text in texts:
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
            # 整段编码长度会超过模型 512 上限，但送进模型的是切好的窗口，
            # 这里显式关掉 tokenizer 的超长告警避免刷日志。
            verbose=False,
        )
        tokenized.append((encoded["input_ids"], encoded["offset_mapping"]))

    window_inputs: list[list[int]] = []
    window_map: list[tuple[int, int, int]] = []  # (文本序号, token 起点, token 终点)
    for index, (ids, _) in enumerate(tokenized):
        for start in range(0, len(ids), WINDOW_TOKENS):
            window = ids[start : start + WINDOW_TOKENS]
            window_inputs.append([cls_id, *window, sep_id])
            window_map.append((index, start, start + len(window)))

    window_probs = _score_windows(tokenizer, model, keep_id, window_inputs)

    text_probs: list[list[float]] = [[] for _ in texts]
    text_offsets: list[list[tuple[int, int]]] = [[] for _ in texts]
    for (index, start, end), probs in zip(window_map, window_probs):
        text_probs[index].extend(probs)
        text_offsets[index].extend(tokenized[index][1][start:end])

    results: list[str] = []
    input_total = kept_total = unchanged = 0
    for text, probs, offsets in zip(texts, text_probs, text_offsets):
        compressed, total, kept = _compress_one(text, probs, offsets, target_rate)
        results.append(compressed)
        input_total += total
        kept_total += kept
        if compressed == text:
            unchanged += 1
    detail: dict[str, object] = {
        "model": Path(model_dir).name,
        "target_rate": target_rate,
        "chunks": len(texts),
        "unchanged_chunks": unchanged,
        "input_tokens": input_total,
        "kept_tokens": kept_total,
    }
    return results, detail
