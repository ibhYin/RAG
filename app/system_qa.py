"""系统问答专用通道。

关于系统本身的问题（支持什么格式、当前接入什么模型、运行版本、知识库里有哪些
内容）的答案在系统实时状态里，不在知识库文档里——走向量检索会答错或答「无法
确定」。这里由问答链识别意图后，从实时状态拼答案。
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from rag.constants import MEDIA_SUFFIXES, SUPPORTED_SUFFIXES

# 运行中的代码版本：部署目录里有 DEPLOYED_COMMIT 就优先用它，否则取 git 短哈希。
# 进程启动时算一次并缓存——它标的是「这个进程跑的是哪版代码」。
def _code_version() -> str:
    try:
        marker = Path("DEPLOYED_COMMIT")
        if marker.is_file():
            text = marker.read_text(encoding="utf-8").strip()
            if text:
                return text
    except OSError:
        pass
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unknown"


CODE_VERSION = _code_version()

# --- 答案拼装 ----------------------------------------------------------------

_DOC_SUFFIXES = sorted(SUPPORTED_SUFFIXES - MEDIA_SUFFIXES)
_VIDEO_SUFFIXES = sorted(
    suffix for suffix in MEDIA_SUFFIXES if suffix in {".mp4", ".mkv", ".mov", ".webm", ".avi"}
)
_AUDIO_SUFFIXES = sorted(MEDIA_SUFFIXES - set(_VIDEO_SUFFIXES))


def _fmt_suffixes(suffixes: list[str]) -> str:
    return "、".join(suffix.lstrip(".") for suffix in suffixes)


def _asr_description(settings: Any) -> str:
    if settings.audio_transcribe_provider == "aliyun":
        if settings.aliyun_appkey and settings.aliyun_oss_bucket:
            return (
                f"阿里云录音文件识别（region {settings.aliyun_region or 'cn-shanghai'}，"
                f"bucket {settings.aliyun_oss_bucket}）"
            )
        return "阿里云录音文件识别（未配置完整）"
    if settings.audio_transcribe_model:
        return f"OpenAI 兼容 audio/transcriptions（{settings.audio_transcribe_model}）"
    return "未配置"


def answer_system_intent(
    intent: str, settings: Any, user: Any = None
) -> str | None:
    """从实时系统状态拼答案；未知 intent 返回 None。"""

    if intent == "formats":
        return (
            "支持入库的文件格式：\n"
            f"- 文档：{_fmt_suffixes(_DOC_SUFFIXES)}\n"
            f"- 视频：{_fmt_suffixes(_VIDEO_SUFFIXES)}（自动提取语音转写）\n"
            f"- 音频：{_fmt_suffixes(_AUDIO_SUFFIXES)}（自动转写语音）"
        )

    if intent == "models":
        return (
            "当前接入的模型：\n"
            f"- 对话模型（LLM）：{settings.llm_model}（{settings.openai_base_url or '默认端点'}）\n"
            f"- 向量模型（Embedding）：{settings.embedding_model}"
            f"（{settings.embedding_base_url or '默认端点'}）\n"
            f"- 语音转写：{_asr_description(settings)}"
        )

    if intent == "version":
        return f"当前运行版本：{CODE_VERSION}"

    if intent == "kb":
        from app.access import load_access_policy
        from app.service import list_indexed_documents

        policy = load_access_policy(settings.access_policy_file)
        is_admin = policy is not None and user is not None and policy.is_admin(user)
        documents = list_indexed_documents(settings, user=user, admin=is_admin)
        if not documents:
            return "知识库里目前还没有入库任何文档。"
        lines = "\n".join(
            f"- {doc.get('title') or doc.get('doc_id')}（{doc.get('chunk_count', 0)} 切片）"
            for doc in documents
        )
        suffix = (
            "\n（以上是你有权限查看的文档）"
            if policy is not None and not is_admin
            else ""
        )
        return f"知识库里共有 {len(documents)} 篇文档：\n{lines}{suffix}"

    return None
