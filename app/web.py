from __future__ import annotations

import json
import logging
import re
import time
from contextlib import asynccontextmanager
from functools import partial
from http import HTTPStatus
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs

from anyio import from_thread
from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.access import (
    PUBLIC_GROUP,
    UserContext,
    known_groups,
    load_access_policy,
)
from app.web_auth import (
    DEFAULT_SESSION_TTL,
    create_session,
    load_auth_config,
    verify_password,
    verify_session,
)
from app.config import get_settings
from app.uploads import parse_multipart
from rag.constants import SUPPORTED_SUFFIXES
from rag import markdown_cache
from rag.index_manifest import read_index_embedding_model


STATIC_DIR = Path(__file__).resolve().parent / "web_static"
# 项目框架图由 docs/build_architecture_page.py 生成，只读挂出来给管理员看。
ARCHITECTURE_PAGE = Path(__file__).resolve().parents[1] / "docs" / "architecture.html"
logger = logging.getLogger(__name__)

# 运行中的代码版本（进程启动时算一次并缓存），前端展示用。
from app.system_qa import CODE_VERSION  # noqa: E402

LOGIN_FAILURE_WINDOW = 15 * 60
LOGIN_FAILURE_LIMIT = 8
_login_failures: dict[str, list[float]] = {}
_login_failures_lock = Lock()

# 访客问答限流：滑动窗口按 IP 计数，另有全局日配额兜底（进程内状态，单 worker 硬约束）。
# ponytail: 常量写死；需要运营可调时再提升为 Settings 字段。
GUEST_ASK_WINDOW = 60
GUEST_ASK_PER_WINDOW = 5
GUEST_ASK_DAILY_LIMIT = 200
GUEST_QUESTION_MAX_LENGTH = 1000
_guest_ask_window: dict[str, list[float]] = {}
_guest_ask_day: dict[str, int] = {"day": "", "count": 0}
_guest_ask_lock = Lock()

GUEST_USER_ID = "guest"


def _reject_guest(user: UserContext | None, action: str) -> None:
    """写操作统一入口：访客模式下 guest 一律 403。

    管理端点靠 get_admin_user 天然拒绝 guest；这里补的是普通用户可用的
    写端点（上传、聚合统计、改偏好之外的写操作）。
    """

    if user is not None and user.user_id == GUEST_USER_ID:
        raise RequestError(HTTPStatus.FORBIDDEN, f"访客不能{action}，请登录后操作")


def _guest_ask_rate_limited(request: Request) -> None:
    """访客问答限流：滑动窗口按 IP + 全局日配额，写法复用登录失败窗口。

    ponytail: 键取 request.client.host——uvicorn 默认只信任 127.0.0.1 代理的
    X-Forwarded-For，nginx 反代架构下即为真实客户端 IP；无代理直连时是直连地址。
    """

    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    today = time.strftime("%Y-%m-%d")
    with _guest_ask_lock:
        # 滑动窗口
        stamps = [s for s in _guest_ask_window.get(client_ip, []) if now - s < GUEST_ASK_WINDOW]
        if len(stamps) >= GUEST_ASK_PER_WINDOW:
            retry_after = max(1, int(GUEST_ASK_WINDOW - (now - stamps[0])))
            raise RequestError(
                HTTPStatus.TOO_MANY_REQUESTS,
                f"提问太频繁，请 {retry_after} 秒后再试",
            )
        # 全局日配额（跨日重置）
        if _guest_ask_day["day"] != today:
            _guest_ask_day["day"] = today
            _guest_ask_day["count"] = 0
        if _guest_ask_day["count"] >= GUEST_ASK_DAILY_LIMIT:
            raise RequestError(HTTPStatus.TOO_MANY_REQUESTS, "今日访客提问已达上限，请明日再试")
        stamps.append(now)
        _guest_ask_window[client_ip] = stamps
        _guest_ask_day["count"] += 1

DEFAULT_KS = (1, 3, 5)


class RequestError(Exception):
    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status


def _actor_name(user: UserContext | None) -> str:
    """Identity recorded in the audit trail and as a conversation owner."""

    from app.conversations import owner_of

    return owner_of(user)


def _string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if str(item).strip()]


def _read_k_list(value: object) -> list[int]:
    """评估用的 K 列表。

    非法值直接报 400，而不是悄悄退回默认——那样两次跑批的 cutoff 不同，快照对比
    就没意义了，而且从输出上看不出来。
    """

    if value is None:
        return list(DEFAULT_KS)
    if not isinstance(value, list):
        raise RequestError(HTTPStatus.BAD_REQUEST, "ks must be a list of integers")
    ks: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            raise RequestError(HTTPStatus.BAD_REQUEST, "ks must be positive integers")
        ks.append(item)
    return sorted(set(ks)) or list(DEFAULT_KS)


MAX_MODEL_NAME_LENGTH = 128
MODEL_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]*$")


def _clean_base_url(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise RequestError(HTTPStatus.BAD_REQUEST, f"{field} must be a string")
    value = value.strip()
    if value and not value.lower().startswith(("http://", "https://")):
        raise RequestError(
            HTTPStatus.BAD_REQUEST,
            f"{field} must start with http:// or https://",
        )
    return value


def _clean_model_name(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise RequestError(HTTPStatus.BAD_REQUEST, f"{field} must be a string")
    value = value.strip()
    if not value:
        return ""
    if len(value) > MAX_MODEL_NAME_LENGTH or not MODEL_NAME_PATTERN.match(value):
        raise RequestError(
            HTTPStatus.BAD_REQUEST,
            f"{field} 只能包含字母、数字和 . _ : / @ + -",
        )
    return value


def _read_bool(payload: dict[str, object], key: str) -> bool:
    value = payload.get(key, False)
    if not isinstance(value, bool):
        raise RequestError(HTTPStatus.BAD_REQUEST, f"{key} must be a boolean")
    return value


def _read_config_updates(payload: dict[str, object]) -> dict[str, str]:
    from app.config import RUNTIME_CONFIG_FIELDS

    # 前端发了后端不认识的字段（通常是前后端版本不一致）：明确报错而不是
    # 静默丢弃——否则用户以为存上了、实际没生效。
    known = set(RUNTIME_CONFIG_FIELDS) | {"clear_mineru_api_token"}
    known.discard("chroma_persist_dir")
    unknown = set(payload) - known
    if unknown:
        raise RequestError(
            HTTPStatus.BAD_REQUEST,
            f"Unknown config field(s): {', '.join(sorted(unknown))}",
        )

    updates: dict[str, str] = {}
    for field in ("chunk_size", "chunk_overlap", "embedding_max_input_bytes", "embedding_batch_size", "rerank_pool_size"):
        if field in payload:
            value = payload[field]
            if isinstance(value, bool) or not isinstance(value, (str, int)) or not str(value).isdigit():
                raise RequestError(HTTPStatus.BAD_REQUEST, f"{field} 必须为整数")
            updates[field] = str(value)
    for field in ("openai_base_url", "embedding_base_url", "rerank_url"):
        if field in payload:
            updates[field] = _clean_base_url(payload[field], field)
    for field in ("openai_api_key", "embedding_api_key", "rerank_api_key"):
        if field not in payload:
            continue
        value = payload[field]
        if not isinstance(value, str):
            raise RequestError(HTTPStatus.BAD_REQUEST, f"{field} must be a string")
        value = value.strip()
        # An empty key means "keep the existing one": the UI never echoes secrets.
        if value:
            updates[field] = value
    for field in ("llm_model", "embedding_model", "rerank_model"):
        if field in payload:
            value = _clean_model_name(payload[field], field)
            if value:
                updates[field] = value
    for field in ("rerank_enabled", "rerank_score_filter_enabled", "compress_context_enabled"):
        if field in payload:
            if not isinstance(payload[field], bool):
                raise RequestError(HTTPStatus.BAD_REQUEST, f"{field} 必须为布尔值")
            updates[field] = str(payload[field]).lower()
    for field in ("rerank_timeout", "rerank_score_threshold", "compress_target_rate"):
        if field in payload:
            value = payload[field]
            if field == "rerank_score_threshold" and value in (None, ""):
                updates[field] = ""
            else:
                try:
                    if isinstance(value, bool):
                        raise ValueError()
                    number = float(value)
                    import math
                    if not math.isfinite(number):
                        raise ValueError()
                except (ValueError, TypeError):
                    raise RequestError(HTTPStatus.BAD_REQUEST, f"{field} 必须为有限数值")
                updates[field] = str(number)
    if "compress_model_dir" in payload:
        value = payload["compress_model_dir"]
        if not isinstance(value, str):
            raise RequestError(HTTPStatus.BAD_REQUEST, "compress_model_dir 必须为字符串")
        value = value.strip()
        if not value:
            raise RequestError(HTTPStatus.BAD_REQUEST, "压缩模型目录不能为空")
        updates["compress_model_dir"] = value
    if "mineru_api_token" in payload:
        value = payload["mineru_api_token"]
        if not isinstance(value, str):
            raise RequestError(
                HTTPStatus.BAD_REQUEST, "mineru_api_token must be a string"
            )
        value = value.strip()
        if value:
            updates["mineru_api_token"] = value
    if payload.get("clear_mineru_api_token") is True:
        # Secrets are never echoed back, so "blank" has to mean "keep";
        # disabling MinerU needs an explicit flag.
        updates["mineru_api_token"] = ""
    if "mineru_model_version" in payload:
        value = payload["mineru_model_version"]
        if value not in ("pipeline", "vlm"):
            raise RequestError(
                HTTPStatus.BAD_REQUEST,
                "mineru_model_version must be pipeline or vlm",
            )
        updates["mineru_model_version"] = str(value)
    if "audio_transcribe_base_url" in payload:
        updates["audio_transcribe_base_url"] = _clean_base_url(
            payload["audio_transcribe_base_url"], "audio_transcribe_base_url"
        )
    if "audio_transcribe_api_key" in payload:
        value = payload["audio_transcribe_api_key"]
        if not isinstance(value, str):
            raise RequestError(
                HTTPStatus.BAD_REQUEST, "audio_transcribe_api_key must be a string"
            )
        value = value.strip()
        if value:
            updates["audio_transcribe_api_key"] = value
    if "audio_transcribe_model" in payload:
        # 模型名会回显，用户清空即为「禁用视频转写」。
        updates["audio_transcribe_model"] = _clean_model_name(
            payload["audio_transcribe_model"], "audio_transcribe_model"
        )
    if "audio_transcribe_provider" in payload:
        value = payload["audio_transcribe_provider"]
        if value not in ("openai", "aliyun"):
            raise RequestError(
                HTTPStatus.BAD_REQUEST,
                "audio_transcribe_provider must be openai or aliyun",
            )
        updates["audio_transcribe_provider"] = str(value)
    for field in ("aliyun_access_key_id", "aliyun_access_key_secret", "aliyun_appkey"):
        if field in payload:
            value = payload[field]
            if not isinstance(value, str):
                raise RequestError(HTTPStatus.BAD_REQUEST, f"{field} must be a string")
            value = value.strip()
            if value:
                updates[field] = value
    if "aliyun_region" in payload:
        value = payload["aliyun_region"]
        if not isinstance(value, str) or not value.strip():
            raise RequestError(
                HTTPStatus.BAD_REQUEST, "aliyun_region must be a string"
            )
        updates["aliyun_region"] = value.strip()
    if "aliyun_oss_bucket" in payload:
        value = payload["aliyun_oss_bucket"]
        if not isinstance(value, str):
            raise RequestError(
                HTTPStatus.BAD_REQUEST, "aliyun_oss_bucket must be a string"
            )
        updates["aliyun_oss_bucket"] = value.strip()
    if "aliyun_oss_endpoint" in payload:
        updates["aliyun_oss_endpoint"] = _clean_base_url(
            payload["aliyun_oss_endpoint"], "aliyun_oss_endpoint"
        )
    if "aliyun_oss_prefix" in payload:
        value = payload["aliyun_oss_prefix"]
        if not isinstance(value, str):
            raise RequestError(
                HTTPStatus.BAD_REQUEST, "aliyun_oss_prefix must be a string"
            )
        updates["aliyun_oss_prefix"] = value.strip()
    for key, value in updates.items():
        if any(word in key for word in ("api_key", "token", "secret", "access_key", "appkey")) and ("•" in value or "***" in value or "已配置" in value):
            raise RequestError(HTTPStatus.BAD_REQUEST, "密钥脱敏占位符不能作为新密钥保存")
    return updates


def _read_retrieval_params(
    payload: dict[str, object],
) -> dict[str, object]:
    retrieval_method = payload.get("retrieval_method")
    if "retrieval_method" in payload and retrieval_method not in (
        "vector", "bm25", "hybrid",
    ):
        raise RequestError(
            HTTPStatus.BAD_REQUEST,
            "retrieval_method must be vector, bm25 or hybrid",
        )
    candidate_pool = payload.get("candidate_pool")
    if candidate_pool is not None:
        if isinstance(candidate_pool, bool) or not isinstance(candidate_pool, int):
            raise RequestError(
                HTTPStatus.BAD_REQUEST, "candidate_pool must be an integer"
            )
        if not 20 <= candidate_pool <= 500:
            raise RequestError(
                HTTPStatus.BAD_REQUEST,
                "candidate_pool must be between 20 and 500",
            )
    top_k = payload.get("top_k")
    if top_k is not None:
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise RequestError(HTTPStatus.BAD_REQUEST, "top_k must be an integer")
        if top_k <= 0 or top_k > 100:
            raise RequestError(
                HTTPStatus.BAD_REQUEST, "top_k must be between 1 and 100"
            )
    similarity_threshold = payload.get("similarity_threshold")
    if similarity_threshold is not None:
        if isinstance(similarity_threshold, bool) or not isinstance(
            similarity_threshold, (int, float)
        ):
            raise RequestError(
                HTTPStatus.BAD_REQUEST,
                "similarity_threshold must be a number",
            )
        if not 0.0 <= similarity_threshold <= 1.0:
            raise RequestError(
                HTTPStatus.BAD_REQUEST,
                "similarity_threshold must be between 0 and 1",
            )

    fusion_method = payload.get("fusion_method")
    if fusion_method is not None and fusion_method not in ("rrf", "weighted"):
        raise RequestError(
            HTTPStatus.BAD_REQUEST,
            "fusion_method must be rrf or weighted",
        )
    fusion_k = payload.get("fusion_k")
    if fusion_k is not None:
        if isinstance(fusion_k, bool) or not isinstance(fusion_k, int):
            raise RequestError(
                HTTPStatus.BAD_REQUEST, "fusion_k must be an integer"
            )
        if fusion_k <= 0 or fusion_k > 200:
            raise RequestError(
                HTTPStatus.BAD_REQUEST, "fusion_k must be between 1 and 200"
            )
    fusion_alpha = payload.get("fusion_alpha")
    if fusion_alpha is not None:
        if isinstance(fusion_alpha, bool) or not isinstance(
            fusion_alpha, (int, float)
        ):
            raise RequestError(
                HTTPStatus.BAD_REQUEST,
                "fusion_alpha must be a number",
            )
        if not 0.0 <= fusion_alpha <= 1.0:
            raise RequestError(
                HTTPStatus.BAD_REQUEST,
                "fusion_alpha must be between 0 and 1",
            )

    return {
        "top_k": top_k,
        "similarity_threshold": similarity_threshold,
        "retrieval_method": retrieval_method,
        "candidate_pool": candidate_pool,
        "fusion_method": fusion_method,
        "fusion_k": fusion_k,
        "fusion_alpha": fusion_alpha,
    }


def _read_aggregate_params(payload: dict[str, object]) -> dict[str, object]:
    params = _read_retrieval_params(payload)
    # 聚合用 sample_size 控制召回量，top_k 不参与。
    params.pop("top_k", None)

    sample_size = payload.get("sample_size")
    if sample_size is None:
        sample_size = get_settings().aggregate_sample_size
    else:
        if isinstance(sample_size, bool) or not isinstance(sample_size, int):
            raise RequestError(
                HTTPStatus.BAD_REQUEST, "sample_size must be an integer"
            )
        if not 10 <= sample_size <= 500:
            raise RequestError(
                HTTPStatus.BAD_REQUEST,
                "sample_size must be between 10 and 500",
            )

    top_categories = payload.get("top_categories", 3)
    if isinstance(top_categories, bool) or not isinstance(top_categories, int):
        raise RequestError(
            HTTPStatus.BAD_REQUEST, "top_categories must be an integer"
        )
    if not 1 <= top_categories <= 10:
        raise RequestError(
            HTTPStatus.BAD_REQUEST,
            "top_categories must be between 1 and 10",
        )

    return {
        **params,
        "sample_size": sample_size,
        "top_categories": top_categories,
    }


def _read_query_int(
    params: dict[str, list[str]],
    key: str,
    *,
    default: int,
    minimum: int,
    maximum: int | None = None,
) -> int:
    values = params.get(key)
    if not values or values[0] == "":
        return default
    try:
        value = int(values[0])
    except ValueError as exc:
        raise RequestError(
            HTTPStatus.BAD_REQUEST, f"{key} must be an integer"
        ) from exc
    if value < minimum or (maximum is not None and value > maximum):
        bounds = (
            f"{minimum} and {maximum}" if maximum is not None else f"{minimum}+"
        )
        raise RequestError(
            HTTPStatus.BAD_REQUEST, f"{key} must be between {bounds}"
        )
    return value


def _index_model_info(settings) -> dict[str, object]:
    """Which embedding model built the stored vectors, and whether it still matches."""

    index_model = read_index_embedding_model(settings.chroma_persist_dir)
    return {
        "index_embedding_model": index_model,
        "embedding_model_mismatch": bool(index_model)
        and index_model != settings.embedding_model,
    }


def _status_payload() -> dict[str, object]:
    settings = get_settings()
    supported_files = []
    if settings.data_dir.exists():
        supported_files = [
            str(path)
            for path in sorted(settings.data_dir.rglob("*"))
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
        ]

    return {
        "has_openai_api_key": bool(settings.openai_api_key),
        "data_dir": str(settings.data_dir),
        "chroma_persist_dir": str(settings.chroma_persist_dir),
        "llm_model": settings.llm_model,
        "embedding_model": settings.embedding_model,
        "embedding_base_url": settings.embedding_base_url or settings.openai_base_url,
        "ocr_model": settings.ocr_model,
        "ocr_max_pages": settings.ocr_max_pages,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "retrieval_top_k": settings.retrieval_top_k,
        "retrieval_method": settings.retrieval_method,
        "fusion_method": settings.fusion_method,
        "fusion_k": settings.fusion_k,
        "fusion_alpha": settings.fusion_alpha,
        "candidate_pool_size": settings.candidate_pool_size,
        "similarity_threshold": settings.similarity_threshold,
        "max_upload_bytes": settings.max_upload_bytes,
        "max_upload_files": settings.max_upload_files,
        "max_upload_jobs": settings.max_upload_jobs,
        "openai_base_url": settings.openai_base_url,
        "supported_files": supported_files,
        "chroma_exists": (settings.chroma_persist_dir / "chroma.sqlite3").is_file(),
        "mineru_configured": bool(settings.mineru_api_token),
        "code_version": CODE_VERSION,
        "markdown_cache": markdown_cache.info(),
        **_index_model_info(settings),
    }


# --- 会话与权限（每次请求重读磁盘配置，保留热更新语义） ----------------------


def _session_user_id(request: Request, settings) -> str:
    auth = load_auth_config(Path(settings.web_auth_file))
    secret = str(auth.get("secret", ""))
    token = request.cookies.get("rag_session", "")
    return verify_session(token, secret) if token and secret else ""


def _current_user(request: Request, settings) -> UserContext | None:
    policy = load_access_policy(settings.access_policy_file)
    if policy is None:
        return None
    user_id = _session_user_id(request, settings)
    if not user_id:
        # 访客模式：无有效会话时降级为只读 guest 身份，走同一条权限链
        # （public 组 → 只能看到未指派组的文档/知识库），管理端点因非 admin 被 403。
        if settings.web_guest_mode:
            return UserContext(GUEST_USER_ID, frozenset({PUBLIC_GROUP}))
        raise RequestError(HTTPStatus.UNAUTHORIZED, "Authenticated user is required")
    try:
        return policy.user_context(user_id)
    except PermissionError as exc:
        # 会话有效但用户已被移除：访客模式降级为 guest，避免 401 循环打断演示。
        if settings.web_guest_mode:
            return UserContext(GUEST_USER_ID, frozenset({PUBLIC_GROUP}))
        raise RequestError(HTTPStatus.UNAUTHORIZED, str(exc)) from exc


def _require_admin(request: Request) -> UserContext | None:
    settings = get_settings()
    policy = load_access_policy(settings.access_policy_file)
    user = _current_user(request, settings)
    if policy is not None and (user is None or not policy.is_admin(user)):
        raise RequestError(HTTPStatus.FORBIDDEN, "需要管理员权限")
    return user


def get_current_user(request: Request) -> UserContext | None:
    return _current_user(request, get_settings())


def get_admin_user(request: Request) -> UserContext | None:
    return _require_admin(request)


def _upload_permission(request: Request, settings) -> tuple[UserContext | None, bool]:
    """Admins index directly; everyone else submits to the staging queue."""

    policy = load_access_policy(settings.access_policy_file)
    user = _current_user(request, settings)
    if policy is None:
        return user, True
    return user, user is not None and policy.is_admin(user)


def _read_request_model(payload: dict[str, object], request: Request) -> str | None:
    if "llm_model" not in payload:
        return None
    model = _clean_model_name(payload["llm_model"], "llm_model")
    if not model:
        raise RequestError(HTTPStatus.BAD_REQUEST, "llm_model must not be empty")
    # 会话覆盖沿用现有模型选择权限，不扩大普通用户可用的模型范围。
    if model != get_settings().llm_model:
        _require_admin(request)
    return model


def _request_preferences(payload, user, settings):
    from app.conversations import owner_of
    from app.preferences import RetrievalPreferences, read_preferences
    try:
        saved = read_preferences(owner_of(user), settings)
        overrides = {key: payload[key] for key in RetrievalPreferences.model_fields if key in payload}
        return RetrievalPreferences.model_validate({**saved, **overrides}).model_dump()
    except ValueError as exc:
        raise RequestError(HTTPStatus.BAD_REQUEST, "重排参数无效，请检查候选数与阈值") from exc


# --- 请求体读取（复刻原 _read_json 的精确语义：415/413/400） ----------------


async def read_json(request: Request) -> dict[str, object]:
    content_type = request.headers.get("Content-Type", "")
    media_type = content_type.partition(";")[0].strip().lower()
    if media_type != "application/json":
        raise RequestError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Expected application/json")
    settings = get_settings()
    try:
        content_length = int(request.headers.get("Content-Length", "0"))
    except ValueError as exc:
        raise RequestError(HTTPStatus.BAD_REQUEST, "Invalid Content-Length") from exc
    if content_length < 0:
        raise RequestError(HTTPStatus.BAD_REQUEST, "Invalid Content-Length")
    if content_length > settings.max_request_bytes:
        raise RequestError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Request body is too large")
    if content_length == 0:
        return {}

    raw_body = await request.body()
    if len(raw_body) > settings.max_request_bytes:
        raise RequestError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Request body is too large")
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RequestError(HTTPStatus.BAD_REQUEST, "Invalid JSON body") from exc
    if not isinstance(payload, dict):
        raise RequestError(HTTPStatus.BAD_REQUEST, "JSON body must be an object")
    return payload


def _json(
    payload: dict[str, object],
    status: HTTPStatus | int = HTTPStatus.OK,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    merged = {"Cache-Control": "no-store"}
    if headers:
        merged.update(headers)
    return JSONResponse(payload, status_code=int(status), headers=merged)


DEFAULT_CSP = "default-src 'self'; base-uri 'none'"


def _serve_static(path: Path, content_type: str) -> Response:
    resolved = path.resolve()
    if not resolved.is_file() or STATIC_DIR.resolve() not in resolved.parents:
        raise RequestError(HTTPStatus.NOT_FOUND, "Not found")

    body = resolved.read_bytes()
    # Without this the browser heuristically caches the ES modules, so a
    # code change keeps running the old file until a hard refresh.
    return Response(body, media_type=content_type, headers={"Cache-Control": "no-cache"})


def _content_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".svg":
        return "image/svg+xml"
    if suffix == ".css":
        return "text/css; charset=utf-8"
    if suffix == ".js":
        return "application/javascript; charset=utf-8"
    return "application/octet-stream"


@asynccontextmanager
async def _lifespan(app: FastAPI):
    from app.uploads import get_upload_store
    from app.indexes import recover_migration
    from rag import vector_store

    # A second web process must not recover/clean a live process's task file.
    lock_cm = vector_store.index_directory_lock(
        vector_store.INDEX_ROOT / ".service", exclusive=True
    )
    lock_cm.__enter__()
    uploads = None
    try:
        uploads = get_upload_store()
        recover_migration(get_settings(), uploads._jobs)
        uploads.recover()
        app.state.uploads = uploads
        yield
    finally:
        try:
            from app.answer_jobs import drain_answer_jobs
            await drain_answer_jobs()
            if uploads is not None:
                uploads._executor.shutdown(wait=True)
            from app.service import knowledge_base_lock
            with knowledge_base_lock.write():
                vector_store.close_all_vector_stores()
        finally:
            lock_cm.__exit__(None, None, None)


app = FastAPI(
    openapi_url=None,
    docs_url=None,
    redoc_url=None,
    redirect_slashes=False,
    lifespan=_lifespan,
)


@app.middleware("http")
async def _security_headers_middleware(request: Request, call_next):
    response = await call_next(request)
    headers = response.headers
    # /architecture 会自带放宽版 CSP；其余响应没有该头时补默认值。
    headers.setdefault("Content-Security-Policy", DEFAULT_CSP)
    headers.setdefault("Referrer-Policy", "no-referrer")
    headers.setdefault("X-Content-Type-Options", "nosniff")
    return response


@app.exception_handler(RequestError)
async def _request_error_handler(request: Request, exc: RequestError) -> JSONResponse:
    return _json({"error": str(exc)}, status=exc.status)


@app.exception_handler(StarletteHTTPException)
async def _http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    # 未匹配路由（404）与方法不允许（405）也保持 {"error": ...} 契约。
    return _json({"error": str(exc.detail)}, status=exc.status_code)


@app.exception_handler(RequestValidationError)
async def _validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    return _json({"error": "Invalid request"}, status=HTTPStatus.BAD_REQUEST)


@app.exception_handler(Exception)
async def _unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled Web request error for %s", request.url.path)
    return _json({"error": "Internal server error"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)


# --- 页面与静态文件 ----------------------------------------------------------


@app.get("/", include_in_schema=False)
def index_page(request: Request) -> Response:
    settings = get_settings()
    policy = load_access_policy(settings.access_policy_file)
    # 访客模式下匿名请求直接进工作台（以 guest 身份浏览），不再跳登录页。
    if policy is not None and not settings.web_guest_mode and not _session_user_id(request, settings):
        return RedirectResponse("/login", status_code=HTTPStatus.SEE_OTHER)
    return _serve_static(STATIC_DIR / "index.html", "text/html; charset=utf-8")


GUEST_LOGIN_LINK = (
    '<p class="support-note guest-entry">'
    '<a href="/">先逛逛 · 以访客身份浏览（只读）</a></p>'
)


@app.get("/login", include_in_schema=False)
def login_page() -> Response:
    html = (STATIC_DIR / "login.html").read_text(encoding="utf-8")
    # 访客模式开启时给登出/误入的用户一个回工作台的入口；关闭时登录页原样。
    # ponytail: 单占位符字符串替换，不为此引入模板引擎。
    marker = "<!-- GUEST_LINK -->"
    replacement = GUEST_LOGIN_LINK if get_settings().web_guest_mode else ""
    return Response(
        content=html.replace(marker, replacement),
        media_type="text/html; charset=utf-8",
    )


@app.get("/logout", include_in_schema=False)
def logout_redirect() -> Response:
    expired = "rag_session=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0"
    return RedirectResponse(
        "/login",
        status_code=HTTPStatus.SEE_OTHER,
        headers={
            "Set-Cookie": expired,
            "Clear-Site-Data": '"cookies", "storage"',
            "Cache-Control": "no-store",
        },
    )


@app.get("/architecture", include_in_schema=False)
def architecture_page(user: UserContext | None = Depends(get_admin_user)) -> Response:
    """Serve the generated project-architecture page (admin only).

    The generator writes a self-contained HTML file with inline <script>
    and <style>, so the global CSP would block it. We relax the policy for
    **this one response only** and keep it strict everywhere else.

    That relaxation is safe only because the bytes come from a file on
    disk, generated from this repo's own source by a local script — no
    request data reaches the page. If this route ever starts interpolating
    anything user-controlled, script-src must go back to 'self'.
    """

    if not ARCHITECTURE_PAGE.is_file():
        raise RequestError(
            HTTPStatus.NOT_FOUND,
            "框架图尚未生成，请先运行 python3 docs/build_architecture_page.py",
        )

    body = ARCHITECTURE_PAGE.read_bytes()
    return Response(
        body,
        media_type="text/html; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "Content-Security-Policy": (
                "default-src 'self'; base-uri 'none'; "
                "script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'"
            ),
            "X-Frame-Options": "DENY",
        },
    )


@app.get("/static/{static_path:path}", include_in_schema=False)
def static_file(static_path: str) -> Response:
    return _serve_static(STATIC_DIR / static_path, _content_type(STATIC_DIR / static_path))


# --- 状态与身份 --------------------------------------------------------------


@app.get("/api/status")
def status() -> JSONResponse:
    return _json(_status_payload())


@app.get("/api/system-stats")
def system_stats() -> JSONResponse:
    """极简服务器资源快照（CPU/内存/磁盘/进程/向量服务），供页头状态条轮询。"""

    settings = get_settings()
    from app.system_stats import collect_system_stats

    return _json(
        collect_system_stats(
            settings.embedding_base_url or settings.openai_base_url,
            data_dir=str(settings.data_dir),
        )
    )


@app.get("/api/me")
def me(request: Request) -> JSONResponse:
    """Expose the current session identity and its policy groups."""

    settings = get_settings()
    policy = load_access_policy(settings.access_policy_file)
    if policy is None:
        return _json({"user": None, "users": [], "is_admin": False})

    user_id = _session_user_id(request, settings)
    if not user_id:
        # 访客模式：匿名请求返回 guest 身份（前端据此显示访客态与登录入口）。
        if settings.web_guest_mode:
            return _json({"user": GUEST_USER_ID, "users": [], "is_admin": False, "guest": True})
        raise RequestError(HTTPStatus.UNAUTHORIZED, "Authenticated user is required")
    try:
        user = policy.user_context(user_id)
    except PermissionError as exc:
        if settings.web_guest_mode:
            return _json({"user": GUEST_USER_ID, "users": [], "is_admin": False, "guest": True})
        raise RequestError(HTTPStatus.UNAUTHORIZED, str(exc)) from exc

    # Basic Auth identities are managed by the proxy; do not offer in-app
    # switching between accounts. The frontend only needs the current user.
    return _json(
        {
            "user": user.user_id,
            "users": [{"id": user.user_id, "groups": sorted(user.groups)}],
            "is_admin": policy.is_admin(user),
        }
    )


@app.get("/api/knowledge-bases")
def knowledge_bases(user: UserContext | None = Depends(get_current_user)) -> JSONResponse:
    """当前知识库，以及策略里定义了但本实例不服务的其它知识库。

    **一个实例只服务一个知识库**：`knowledge_base_id` 是进程级设置，检索时拿它
    当 where 过滤条件。所以策略里的其它 kb 只能如实说成「定义了、但本实例不
    服务」——把它们列成「可用知识库」会让人以为切过去就能查到东西。

    需要已认证身份（列表随身份而变）；开放模式下身份为 None 且
    不报错，所以不会 500。
    """

    settings = get_settings()
    current = settings.knowledge_base_id
    policy = load_access_policy(settings.access_policy_file)

    if policy is None:
        return _json(
            {
                "current": current,
                "group": PUBLIC_GROUP,
                "accessible": True,
                "policy_enabled": False,
                "other_knowledge_bases": [],
            }
        )

    group = policy.knowledge_base_group(current)
    return _json(
        {
            "current": current,
            "group": group,
            # 调用者不属于这个库的访问组时，检索会返回空——值得明说，否则
            # 表现出来就是「莫名其妙什么都搜不到」
            "accessible": user is not None and group in user.groups,
            "policy_enabled": True,
            "other_knowledge_bases": sorted(
                kb_id for kb_id in policy.knowledge_bases if kb_id != current
            ),
        }
    )


@app.get("/api/preferences")
def get_preferences(user: UserContext | None = Depends(get_current_user)) -> JSONResponse:
    return _preferences_response(user, update=False)


@app.post("/api/preferences")
def update_preferences(
    payload: dict[str, object] = Depends(read_json),
    user: UserContext | None = Depends(get_current_user),
) -> JSONResponse:
    return _preferences_response(user, update=True, payload=payload)


def _preferences_response(user, update: bool, payload: dict[str, object] | None = None) -> JSONResponse:
    from app.conversations import owner_of
    from app.preferences import read_preferences, save_preferences

    settings = get_settings()
    try:
        preferences = (save_preferences(owner_of(user), payload or {}, settings)
                       if update else read_preferences(owner_of(user), settings))
    except ValueError as exc:
        raise RequestError(HTTPStatus.BAD_REQUEST, "重排偏好无效，请检查开关、候选数和阈值") from exc
    return _json({**preferences, "rerank_model": settings.rerank_model,
                  "rerank_configured": bool(settings.rerank_url and settings.rerank_api_key and settings.rerank_model)})


# --- 配置与模型目录（管理员） ------------------------------------------------


@app.get("/api/config")
def get_config(user: UserContext | None = Depends(get_admin_user)) -> JSONResponse:
    from app.config import runtime_config_view

    settings = get_settings()
    return _json({**runtime_config_view(), **_index_model_info(settings)})


@app.post("/api/config")
def update_config(
    payload: dict[str, object] = Depends(read_json),
    user: UserContext | None = Depends(get_admin_user),
) -> JSONResponse:
    from app.config import runtime_config_view, update_runtime_config

    settings = get_settings()
    payload = dict(payload)
    section = payload.pop("section", None)
    from app.config import CONFIG_SECTIONS
    from app.service import knowledge_base_lock

    if section is not None and (not isinstance(section, str) or section not in CONFIG_SECTIONS):
        raise RequestError(HTTPStatus.BAD_REQUEST, "未知的配置分节")
    allowed = CONFIG_SECTIONS.get(section) if section else set().union(*CONFIG_SECTIONS.values())
    if allowed is None or set(payload) - allowed:
        raise RequestError(HTTPStatus.BAD_REQUEST, "本节包含不允许保存的字段")
    updates = _read_config_updates(payload)
    try:
        with knowledge_base_lock.mutation():
            preserve = "llm" if section == "llm" or {"openai_base_url", "openai_api_key"}.intersection(updates) else section
            update_runtime_config(updates, section=preserve)
    except ValueError as exc:
        raise RequestError(HTTPStatus.BAD_REQUEST, str(exc)) from exc
    except RuntimeError as exc:
        raise RequestError(HTTPStatus.CONFLICT, str(exc)) from exc
    # updated：本次真正写进去的字段名，前端拿它和「这次想改的字段」对比，
    # 有没生效的能当场暴露出来。
    return _json(
        {
            **runtime_config_view(),
            "updated": sorted(updates),
            **_index_model_info(settings),
        }
    )


@app.post("/api/rerank/test")
def rerank_test(user: UserContext | None = Depends(get_admin_user)) -> JSONResponse:
    from rag.reranker import rerank_hits
    settings = get_settings().model_copy(deep=True, update={"rerank_enabled": True, "rerank_score_filter_enabled": False})
    _, detail = rerank_hits("什么是知识库检索？", [
        {"chunk_id": "sample#chunk_1", "rank": 1, "text": "知识库检索从文档中查找与问题相关的内容。"},
        {"chunk_id": "sample#chunk_2", "rank": 2, "text": "今天的天气晴朗。"},
    ], settings, 2)
    detail.pop("candidates", None)
    return _json(detail)


@app.post("/api/models")
def list_models(
    payload: dict[str, object] = Depends(read_json),
    user: UserContext | None = Depends(get_admin_user),
) -> JSONResponse:
    from app.config import endpoint_credentials, rerank_base_url
    from app.model_catalog import list_models

    target = payload.get("target")
    if target not in ("llm", "embedding", "rerank"):
        raise RequestError(
            HTTPStatus.BAD_REQUEST, "target must be llm, embedding or rerank"
        )

    stored_base_url, stored_api_key = endpoint_credentials(target)
    raw_base_url = payload.get("base_url")
    base_url = (
        stored_base_url
        if raw_base_url is None
        else _clean_base_url(raw_base_url, "base_url")
    )
    raw_api_key = payload.get("api_key")
    # An empty key means "use the saved one"; the UI never echoes secrets.
    api_key = (
        raw_api_key.strip()
        if isinstance(raw_api_key, str) and raw_api_key.strip()
        else stored_api_key
    )
    catalog = list_models(rerank_base_url(base_url) if target == "rerank" else base_url, api_key)
    if target == "rerank":
        # ponytail: SiliconFlow names its rerank models explicitly; use typed catalog metadata for other providers.
        catalog["models"] = [model for model in catalog.get("models", []) if "rerank" in model["id"].lower()]
    if catalog.get("error"):
        from app.rebuild import safe_error
        catalog["error"] = safe_error(str(catalog["error"]).replace(api_key, "[REDACTED]") if api_key else catalog["error"], get_settings())
    return _json({"target": target, **catalog})


# --- 问答与任务 --------------------------------------------------------------


@app.post("/api/ask")
def ask(
    request: Request,
    payload: dict[str, object] = Depends(read_json),
    user: UserContext | None = Depends(get_current_user),
) -> JSONResponse:
    from app.service import answer_question

    settings = get_settings()
    question_value = payload.get("question", "")
    if not isinstance(question_value, str):
        raise RequestError(HTTPStatus.BAD_REQUEST, "question must be a string")
    question = question_value.strip()

    if not question:
        raise RequestError(HTTPStatus.BAD_REQUEST, "Question is required")
    # 访客问答有额外的频率与长度约束（公网开放下控制 API 调用费敞口）。
    if user is not None and user.user_id == GUEST_USER_ID:
        _guest_ask_rate_limited(request)
        if len(question) > GUEST_QUESTION_MAX_LENGTH:
            raise RequestError(
                HTTPStatus.BAD_REQUEST,
                f"问题过长（访客上限 {GUEST_QUESTION_MAX_LENGTH} 字）",
            )

    params = _read_retrieval_params(payload)
    model = _read_request_model(payload, request)
    preferences = _request_preferences(payload, user, settings)
    params["top_k"] = preferences["top_k"]
    settings = settings.model_copy(deep=True, update={key: value for key, value in preferences.items() if key.startswith("rerank_")})
    if model is not None:
        settings.llm_model = model
    result = answer_question(
        question,
        settings,
        top_k=params["top_k"],
        similarity_threshold=params["similarity_threshold"],
        retrieval_method=params["retrieval_method"],
        candidate_pool=params["candidate_pool"],
        fusion_method=params["fusion_method"],
        fusion_k=params["fusion_k"],
        fusion_alpha=params["fusion_alpha"],
        user=user,
    )
    return _json(
        {
            "question": question,
            "retrieval_method": result["retrieval_method"],
            "answer": result["answer"],
            "vector_context": result.get("vector_context", []),
            "vector_hits": result.get("vector_hits", []),
        }
    )


@app.post("/api/answer-jobs")
def create_answer_job(
    request: Request,
    payload: dict[str, object] = Depends(read_json),
    user: UserContext | None = Depends(get_current_user),
) -> JSONResponse:
    from app.answer_jobs import AnswerQueueFull, get_answer_store
    from app.conversations import get_conversation_store, owner_of

    settings = get_settings()
    question_value = payload.get("question", "")
    if not isinstance(question_value, str):
        raise RequestError(HTTPStatus.BAD_REQUEST, "question must be a string")
    question = question_value.strip()
    if not question:
        raise RequestError(HTTPStatus.BAD_REQUEST, "Question is required")
    # 与 /api/ask 相同的访客约束（异步任务同样是真实 LLM 调用，一样要限流）。
    if user is not None and user.user_id == GUEST_USER_ID:
        _guest_ask_rate_limited(request)
        if len(question) > GUEST_QUESTION_MAX_LENGTH:
            raise RequestError(
                HTTPStatus.BAD_REQUEST,
                f"问题过长（访客上限 {GUEST_QUESTION_MAX_LENGTH} 字）",
            )

    conversation_id = payload.get("conversation_id")
    if conversation_id is not None:
        if not isinstance(conversation_id, str):
            raise RequestError(
                HTTPStatus.BAD_REQUEST, "conversation_id must be a string"
            )
        conversation_id = conversation_id.strip() or None
    # 不校验的话，A 能传 B 的 id，让 worker 把内容写进 B 的对话。
    if conversation_id and not get_conversation_store().owns(
        conversation_id, owner_of(user)
    ):
        raise RequestError(
            HTTPStatus.FORBIDDEN, "对话不存在或不属于当前用户"
        )

    try:
        params = _read_retrieval_params(payload)
        model = _read_request_model(payload, request)
        preferences = _request_preferences(payload, user, settings)
        params["top_k"] = preferences["top_k"]
        create = partial(
            get_answer_store().create, question_value,
            top_k=params["top_k"],
            similarity_threshold=params["similarity_threshold"],
            retrieval_method=params["retrieval_method"],
            candidate_pool=params["candidate_pool"],
            fusion_method=params["fusion_method"],
            fusion_k=params["fusion_k"],
            fusion_alpha=params["fusion_alpha"],
            user=user,
            conversation_id=conversation_id,
            llm_model=model,
            rerank_options=preferences,
        )
        # 同步路由在 AnyIO 工作线程执行，把任务交回 FastAPI 的事件循环。
        job = from_thread.run_sync(create)
    except AnswerQueueFull as exc:
        raise RequestError(HTTPStatus.TOO_MANY_REQUESTS, str(exc)) from exc
    except ValueError as exc:
        raise RequestError(HTTPStatus.BAD_REQUEST, str(exc)) from exc
    return _json(job, status=HTTPStatus.ACCEPTED)


@app.get("/api/answer-jobs/{job_id}")
@app.get("/api/answer-jobs/{job_id}/events")
async def answer_job(request: Request, job_id: str, user: UserContext | None = Depends(get_current_user)) -> Response:
    from app.answer_jobs import get_answer_store

    store = get_answer_store()
    try:
        if not request.url.path.endswith("/events"):
            return _json(store.get_for_user(job_id, user))
        updates = store.watch(job_id, user)
    except KeyError as exc:
        raise RequestError(HTTPStatus.NOT_FOUND, str(exc)) from exc
    except PermissionError as exc:
        raise RequestError(HTTPStatus.FORBIDDEN, str(exc)) from exc

    async def events():
        async for payload in updates:
            if payload is None:
                yield ": keep-alive\n\n"
            else:
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream", headers={
        "Cache-Control": "no-store", "X-Accel-Buffering": "no",
    })


@app.post("/api/aggregate-jobs")
def create_aggregate_job(
    request: Request,
    payload: dict[str, object] = Depends(read_json),
    user: UserContext | None = Depends(get_current_user),
) -> JSONResponse:
    from app.aggregate_jobs import get_aggregate_store

    _reject_guest(user, "运行聚合统计")
    settings = get_settings()
    question_value = payload.get("question", "")
    if not isinstance(question_value, str):
        raise RequestError(HTTPStatus.BAD_REQUEST, "question must be a string")
    question = question_value.strip()
    if not question:
        raise RequestError(HTTPStatus.BAD_REQUEST, "Question is required")

    params = _read_aggregate_params(payload)
    model = _read_request_model(payload, request)
    try:
        job = get_aggregate_store().create(question, params, user=user, llm_model=model)
    except ValueError as exc:
        raise RequestError(HTTPStatus.BAD_REQUEST, str(exc)) from exc
    return _json(job, status=HTTPStatus.ACCEPTED)


@app.get("/api/aggregate-jobs/{job_id}")
def aggregate_job(job_id: str, user: UserContext | None = Depends(get_current_user)) -> JSONResponse:
    from app.aggregate_jobs import get_aggregate_store

    try:
        job = get_aggregate_store().get_for_user(job_id, user)
    except KeyError as exc:
        raise RequestError(HTTPStatus.NOT_FOUND, str(exc)) from exc
    except PermissionError as exc:
        raise RequestError(HTTPStatus.FORBIDDEN, str(exc)) from exc
    return _json(job)


@app.get("/api/upload-jobs")
def upload_jobs(user: UserContext | None = Depends(get_admin_user)) -> JSONResponse:
    from app.uploads import get_upload_store

    return _json({"jobs": get_upload_store().snapshot()})


@app.post("/api/upload-jobs/{job_id}/cancel")
def upload_job_cancel(job_id: str, user: UserContext | None = Depends(get_admin_user)) -> JSONResponse:
    from app.uploads import get_upload_store

    try:
        job = get_upload_store().request_cancel(job_id)
    except ValueError as exc:
        raise RequestError(HTTPStatus.CONFLICT, str(exc)) from exc
    except KeyError as exc:
        raise RequestError(HTTPStatus.NOT_FOUND, str(exc)) from exc
    return _json(job)


@app.post("/api/upload-jobs/{job_id}/retry")
def upload_job_retry(job_id: str, user: UserContext | None = Depends(get_admin_user)) -> JSONResponse:
    from app.uploads import get_upload_store

    try:
        job = get_upload_store().retry_failed(job_id)
    except KeyError as exc:
        raise RequestError(HTTPStatus.NOT_FOUND, str(exc)) from exc
    except (ValueError, RuntimeError) as exc:
        raise RequestError(HTTPStatus.CONFLICT, str(exc)) from exc
    return _json(job, status=HTTPStatus.ACCEPTED)


# --- 对话 --------------------------------------------------------------------


@app.get("/api/conversations")
def conversations(user: UserContext | None = Depends(get_current_user)) -> JSONResponse:
    from app.conversations import get_conversation_store, owner_of

    return _json({"conversations": get_conversation_store().list_for(owner_of(user))})


@app.post("/api/conversations")
def create_conversation(user: UserContext | None = Depends(get_current_user)) -> JSONResponse:
    from app.conversations import get_conversation_store, owner_of

    conversation = get_conversation_store().create(owner_of(user))
    return _json(conversation, status=HTTPStatus.CREATED)


@app.get("/api/conversations/{conversation_id:path}")
def conversation_detail(
    conversation_id: str, user: UserContext | None = Depends(get_current_user)
) -> JSONResponse:
    from app.conversations import get_conversation_store, owner_of

    conversation_id = conversation_id.strip()
    if not conversation_id:
        raise RequestError(HTTPStatus.BAD_REQUEST, "conversation_id is required")
    try:
        payload = get_conversation_store().get(conversation_id, owner_of(user))
    except KeyError as exc:
        raise RequestError(HTTPStatus.NOT_FOUND, "Conversation not found") from exc
    except PermissionError as exc:
        raise RequestError(HTTPStatus.FORBIDDEN, str(exc)) from exc
    return _json(payload)


@app.delete("/api/conversations/{conversation_id:path}")
def conversation_delete(
    conversation_id: str, user: UserContext | None = Depends(get_current_user)
) -> JSONResponse:
    from app.conversations import get_conversation_store, owner_of

    _reject_guest(user, "删除对话")
    conversation_id = conversation_id.strip()
    if not conversation_id:
        raise RequestError(HTTPStatus.BAD_REQUEST, "conversation_id is required")
    try:
        get_conversation_store().delete(conversation_id, owner_of(user))
    except KeyError as exc:
        raise RequestError(HTTPStatus.NOT_FOUND, "Conversation not found") from exc
    except PermissionError as exc:
        raise RequestError(HTTPStatus.FORBIDDEN, str(exc)) from exc
    return _json({"id": conversation_id, "deleted": True})


# --- 文档 --------------------------------------------------------------------


@app.get("/api/documents")
def documents(user: UserContext | None = Depends(get_current_user)) -> JSONResponse:
    from app.access import known_groups, load_access_policy
    from app.service import list_indexed_documents

    settings = get_settings()
    policy = load_access_policy(settings.access_policy_file)
    is_admin = policy is not None and user is not None and policy.is_admin(user)
    access = {
        "enabled": policy is not None,
        "manageable": is_admin,
        "groups": sorted(known_groups(settings.access_policy_file))
        if policy is not None
        else [],
    }

    if not (settings.chroma_persist_dir / "chroma.sqlite3").is_file():
        return _json({"documents": [], "access": access})
    return _json(
        {
            "documents": list_indexed_documents(settings, user, admin=is_admin),
            "access": access,
        }
    )


@app.get("/api/documents/{doc_id:path}")
def document_detail(doc_id: str, request: Request, user: UserContext | None = Depends(get_current_user)) -> JSONResponse:
    from app.service import get_indexed_document

    settings = get_settings()
    doc_id = doc_id.strip()
    if not doc_id:
        raise RequestError(HTTPStatus.BAD_REQUEST, "doc_id is required")

    params = parse_qs(request.url.query)
    offset = _read_query_int(params, "offset", default=0, minimum=0)
    limit = _read_query_int(
        params, "limit", default=50, minimum=1, maximum=200
    )
    focus_chunk_id = (params.get("focus") or [""])[0].strip()[:200]
    try:
        document = get_indexed_document(
            settings,
            doc_id,
            user,
            offset,
            limit,
            focus_chunk_id or None,
        )
    except KeyError as exc:
        raise RequestError(HTTPStatus.NOT_FOUND, "Document not found") from exc
    except PermissionError as exc:
        raise RequestError(HTTPStatus.UNAUTHORIZED, str(exc)) from exc
    return _json(document)


@app.post("/api/index-sync")
def index_sync(
    payload: dict[str, object] = Depends(read_json),
    user: UserContext | None = Depends(get_admin_user),
) -> JSONResponse:
    from app.rebuild import safe_error
    from app.service import delete_indexed_documents
    from app.sync import preview
    from app.uploads import get_upload_store

    settings = get_settings()
    structurize = _read_bool(payload, "structurize")
    action = payload.get("action")
    try:
        plan = preview(settings, structurize)
        pending = plan.pop("pending")
        if action == "preview":
            return _json(plan)
        if payload.get("plan_id") != plan["plan_id"]:
            raise ValueError("目录或索引已变化，请重新检查更新")
        if action == "remove":
            doc_id = payload.get("doc_id")
            if not any(row["status"] == "missing" and row["doc_id"] == doc_id for row in plan["items"]):
                raise ValueError("请先确认缺失的源文件")
            deleted = delete_indexed_documents(settings, [doc_id], _actor_name(user), missing_only=True)
            return _json({"deleted": deleted})
        if action != "sync" or not pending:
            raise ValueError("没有待同步文件，请重新检查")
        paths = [Path(source) for source in pending]
        job = get_upload_store().create(
            [str(path.relative_to(settings.data_dir)) for path in paths], paths,
            structurize, _actor_name(user), sync_digests=pending,
        )
        return _json(job, status=HTTPStatus.ACCEPTED)
    except (ValueError, RuntimeError, OSError) as exc:
        raise RequestError(HTTPStatus.CONFLICT, safe_error(exc, settings)) from exc


@app.post("/api/documents/delete-batch")
def document_delete_batch(
    payload: dict[str, object] = Depends(read_json),
    user: UserContext | None = Depends(get_admin_user),
) -> JSONResponse:
    from app.service import delete_indexed_documents_batch

    settings = get_settings()
    if payload.get("knowledge_base_id") != settings.knowledge_base_id:
        raise RequestError(HTTPStatus.BAD_REQUEST, "知识库已变化，请刷新后重试")
    try:
        result = delete_indexed_documents_batch(settings, payload.get("doc_ids"), _actor_name(user))
    except ValueError as exc:
        raise RequestError(HTTPStatus.BAD_REQUEST, str(exc)) from exc
    except RuntimeError as exc:
        raise RequestError(HTTPStatus.CONFLICT, str(exc)) from exc
    except Exception as exc:
        from app.rebuild import safe_error
        raise RequestError(HTTPStatus.INTERNAL_SERVER_ERROR, safe_error(exc, get_settings())) from exc
    return _json(result)


@app.post("/api/documents/upload")
async def document_upload(
    request: Request, user: UserContext | None = Depends(get_current_user)
) -> JSONResponse:
    from app import audit
    from app.uploads import get_upload_store

    _reject_guest(user, "上传文档")
    settings = get_settings()
    # 认证/权限失败不算一次文档写入尝试，不写进向量库审计。拿到身份之后发生的
    # 请求解析、入队、暂存错误才是「上传失败」。
    user, is_admin = _upload_permission(request, settings)
    actor = _actor_name(user)
    # 请求体读取在事件循环上完成（异步不阻塞），解析/入队等阻塞工作丢进线程池；
    # 审计阶段状态通过 holder 带回，保持与旧实现完全相同的失败分阶段语义。
    holder: dict = {"filenames": [], "structurize": False, "stage": "request"}
    content_type = request.headers.get("Content-Type", "")

    try:
        try:
            content_length = int(request.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise RequestError(
                HTTPStatus.BAD_REQUEST, "Invalid Content-Length"
            ) from exc
        if content_length <= 0:
            raise RequestError(HTTPStatus.BAD_REQUEST, "Upload body is required")
        if content_length > settings.max_upload_bytes:
            raise RequestError(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                "Upload body is too large",
            )
        body = await request.body()
        if len(body) > settings.max_upload_bytes:
            raise RequestError(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                "Upload body is too large",
            )
        job = await run_in_threadpool(
            _process_upload, holder, content_type, body, settings, user, is_admin, actor
        )
    except RequestError as exc:
        audit.record(
            "ingest.files",
            actor=actor,
            knowledge_base_id=settings.knowledge_base_id,
            files=holder["filenames"],
            structurize=holder["structurize"],
            embedding_model=settings.embedding_model,
            **audit.failure_fields(exc, holder["stage"]),
        )
        raise
    except ValueError as exc:
        audit.record(
            "ingest.files",
            actor=actor,
            knowledge_base_id=settings.knowledge_base_id,
            files=holder["filenames"],
            structurize=holder["structurize"],
            embedding_model=settings.embedding_model,
            **audit.failure_fields(exc, holder["stage"]),
        )
        raise RequestError(HTTPStatus.BAD_REQUEST, str(exc)) from exc
    except RuntimeError as exc:
        audit.record(
            "ingest.files",
            actor=actor,
            knowledge_base_id=settings.knowledge_base_id,
            files=holder["filenames"],
            structurize=holder["structurize"],
            embedding_model=settings.embedding_model,
            **audit.failure_fields(exc, holder["stage"]),
        )
        raise RequestError(HTTPStatus.SERVICE_UNAVAILABLE, str(exc)) from exc
    except Exception as exc:
        # 未预期的磁盘/解析异常仍交给统一异常处理变成 500，但先留下失败审计。
        audit.record(
            "ingest.files",
            actor=actor,
            knowledge_base_id=settings.knowledge_base_id,
            files=holder["filenames"],
            structurize=holder["structurize"],
            embedding_model=settings.embedding_model,
            **audit.failure_fields(exc, holder["stage"]),
        )
        raise

    return _json(job, status=HTTPStatus.ACCEPTED)


def _process_upload(holder, content_type, body, settings, user, is_admin, actor):
    """同步执行 multipart 解析与入队/暂存，阻塞调用与旧实现一致跑在线程池。"""

    from app import audit
    from app.uploads import get_upload_store

    holder["stage"] = "multipart_parse"
    files, fields = parse_multipart(
        content_type,
        body,
        supported_suffixes=SUPPORTED_SUFFIXES,
        max_files=settings.max_upload_files,
    )
    holder["filenames"] = [filename for filename, _ in files]
    holder["structurize"] = fields.get("structurize") == "on"
    if is_admin:
        holder["stage"] = "queue"
        job = get_upload_store().create_uploaded(
            files, settings.data_dir, holder["structurize"], actor
        )
    else:
        # No write access: park it for an admin to approve.
        from app.staging import get_staging_store

        holder["stage"] = "staging"
        job = get_staging_store().add(files, actor, holder["structurize"])
        job["staged"] = True
        audit.record(
            "staging.submitted",
            actor=actor,
            item_id=job["id"],
            files=job["filenames"],
            structurize=holder["structurize"],
        )
    return job


@app.post("/api/documents/{doc_id}/access")
def document_access(
    doc_id: str,
    payload: dict[str, object] = Depends(read_json),
    user: UserContext | None = Depends(get_admin_user),
) -> JSONResponse:
    from app.service import set_document_access

    doc_id = doc_id.strip()
    groups = payload.get("groups")
    if isinstance(groups, list):
        if not all(isinstance(group, str) for group in groups):
            raise RequestError(HTTPStatus.BAD_REQUEST, "groups must be strings")
    elif isinstance(payload.get("group"), str):
        # 兼容旧前端：单组 `{"group": "hr"}`。
        groups = [payload["group"]]
    else:
        raise RequestError(HTTPStatus.BAD_REQUEST, "groups must be a list")
    try:
        updated = set_document_access(
            get_settings(), doc_id, groups, _actor_name(user)
        )
    except KeyError as exc:
        raise RequestError(HTTPStatus.NOT_FOUND, "Document not found") from exc
    except ValueError as exc:
        raise RequestError(HTTPStatus.BAD_REQUEST, str(exc)) from exc
    return _json(
        {
            "doc_id": doc_id,
            "access_groups": sorted(
                {str(group).strip() for group in groups if str(group).strip()}
            ),
            "updated_chunks": updated,
        }
    )


@app.delete("/api/documents/{doc_id:path}")
def document_delete(doc_id: str, user: UserContext | None = Depends(get_admin_user)) -> JSONResponse:
    doc_id = doc_id.strip()
    if not doc_id:
        raise RequestError(HTTPStatus.BAD_REQUEST, "doc_id is required")
    from app.service import delete_indexed_documents_batch

    try:
        result = delete_indexed_documents_batch(get_settings(), [doc_id], _actor_name(user))
    except RuntimeError as exc:
        raise RequestError(HTTPStatus.CONFLICT, str(exc)) from exc
    if result["failed"] or result["error"]:
        raise RequestError(HTTPStatus.CONFLICT, result["error"] or "删除未完成，请刷新文档列表")
    if not result["deleted"]:
        raise RequestError(HTTPStatus.NOT_FOUND, "Document not found")
    return _json({"doc_id": doc_id, "deleted_chunks": result["deleted_chunks"]})


# --- 用户与待审核（管理员） --------------------------------------------------


@app.get("/api/users")
def users_list(user: UserContext | None = Depends(get_admin_user)) -> JSONResponse:
    from app.accounts import list_users

    return _json({"users": list_users(get_settings())})


@app.post("/api/users")
def users_create(
    payload: dict[str, object] = Depends(read_json),
    user: UserContext | None = Depends(get_admin_user),
) -> JSONResponse:
    from app.accounts import create_user

    try:
        created = create_user(
            get_settings(),
            payload.get("username", ""),
            groups=payload.get("groups", []),
            is_admin=bool(payload.get("is_admin", False)),
            password=payload.get("password", ""),
            actor=_actor_name(user),
        )
    except ValueError as exc:
        raise RequestError(HTTPStatus.BAD_REQUEST, str(exc)) from exc
    return _json(created)


@app.post("/api/users/{username:path}")
def users_update(
    username: str,
    payload: dict[str, object] = Depends(read_json),
    user: UserContext | None = Depends(get_admin_user),
) -> JSONResponse:
    from app.accounts import update_user

    try:
        updated = update_user(
            get_settings(),
            username,
            groups=payload.get("groups"),
            is_admin=payload.get("is_admin"),
            password=payload.get("password"),
            clear_password=bool(payload.get("clear_password", False)),
            actor=_actor_name(user),
        )
    except ValueError as exc:
        raise RequestError(HTTPStatus.BAD_REQUEST, str(exc)) from exc
    return _json(updated)


@app.delete("/api/users/{username:path}")
def users_delete(username: str, user: UserContext | None = Depends(get_admin_user)) -> JSONResponse:
    from app.accounts import delete_user

    try:
        delete_user(get_settings(), username, actor=_actor_name(user))
    except ValueError as exc:
        raise RequestError(HTTPStatus.BAD_REQUEST, str(exc)) from exc
    return _json({"deleted": username})


@app.get("/api/staging")
def staging_list(user: UserContext | None = Depends(get_admin_user)) -> JSONResponse:
    from app.staging import get_staging_store

    settings = get_settings()
    policy = load_access_policy(settings.access_policy_file)
    return _json(
        {
            "items": get_staging_store().snapshot(),
            "groups": sorted(known_groups(settings.access_policy_file))
            if policy is not None
            else [],
        }
    )


@app.post("/api/staging/{item_id}/approve")
def staging_approve(
    item_id: str,
    payload: dict[str, object] = Depends(read_json),
    user: UserContext | None = Depends(get_admin_user),
) -> JSONResponse:
    return _staging_decision(item_id, "approve", payload, user)


@app.post("/api/staging/{item_id}/reject")
def staging_reject(
    item_id: str,
    payload: dict[str, object] = Depends(read_json),
    user: UserContext | None = Depends(get_admin_user),
) -> JSONResponse:
    return _staging_decision(item_id, "reject", payload, user)


def _staging_decision(item_id: str, action: str, payload, user) -> JSONResponse:
    from app.service import approve_staged_upload, reject_staged_upload

    item_id = item_id.strip()
    if not item_id:
        raise RequestError(HTTPStatus.BAD_REQUEST, "item_id is required")
    actor = _actor_name(user)
    settings = get_settings()

    try:
        if action == "approve":
            group = payload.get("group", "")
            if not isinstance(group, str):
                raise RequestError(HTTPStatus.BAD_REQUEST, "group must be a string")
            group = group.strip()
            if group and group not in known_groups(settings.access_policy_file):
                raise RequestError(
                    HTTPStatus.BAD_REQUEST, f"未知的访问组：{group}"
                )
            item = approve_staged_upload(settings, item_id, group, actor)
        else:
            reason = payload.get("reason", "")
            item = reject_staged_upload(
                item_id, actor, reason if isinstance(reason, str) else ""
            )
    except KeyError as exc:
        raise RequestError(HTTPStatus.NOT_FOUND, str(exc)) from exc
    except ValueError as exc:
        raise RequestError(HTTPStatus.CONFLICT, str(exc)) from exc
    return _json(item)


# --- 重建（管理员） ----------------------------------------------------------


@app.get("/api/index-rebuild/preview")
def rebuild_preview(request: Request, user: UserContext | None = Depends(get_admin_user)) -> JSONResponse:
    from app.rebuild import prepare, preview

    force = (parse_qs(request.url.query).get("force") or ["0"])[0] == "1"
    try:
        return _json(preview(prepare(get_settings(), force)))
    except (ValueError, RuntimeError) as exc:
        raise RequestError(HTTPStatus.CONFLICT, str(exc)) from exc
    except Exception as exc:
        from app.rebuild import safe_error
        raise RequestError(HTTPStatus.INTERNAL_SERVER_ERROR, safe_error(exc, get_settings())) from exc


@app.post("/api/index-rebuild")
def rebuild(
    payload: dict[str, object] = Depends(read_json),
    user: UserContext | None = Depends(get_admin_user),
) -> JSONResponse:
    from app.uploads import get_upload_store

    force = _read_bool(payload, "force_reparse")
    plan_id = payload.get("plan_id")
    if not isinstance(plan_id, str) or len(plan_id) != 64:
        raise RequestError(HTTPStatus.BAD_REQUEST, "请先预检并确认重建范围")
    try:
        job = get_upload_store().create_rebuild(plan_id, force, _actor_name(user))
    except (ValueError, RuntimeError) as exc:
        raise RequestError(HTTPStatus.CONFLICT, str(exc)) from exc
    except Exception as exc:
        from app.rebuild import safe_error
        raise RequestError(HTTPStatus.INTERNAL_SERVER_ERROR, safe_error(exc, get_settings())) from exc
    return _json(job, status=HTTPStatus.ACCEPTED)


# --- 审计（管理员） ----------------------------------------------------------


@app.get("/api/audit")
def audit_log(request: Request, user: UserContext | None = Depends(get_admin_user)) -> JSONResponse:
    from app.audit import audit_log_path, read_entries

    params = parse_qs(request.url.query)
    limit = _read_query_int(
        params, "limit", default=100, minimum=1, maximum=1000
    )
    return _json(
        {
            "path": str(audit_log_path()),
            "entries": read_entries(limit),
        }
    )


# --- 评估（全部仅管理员）-----------------------------------------------------


@app.get("/api/eval")
def eval_questions(user: UserContext | None = Depends(get_admin_user)) -> JSONResponse:
    """问题集与标注。标注已经重新锚定到当前索引，失效的会标出来。"""

    from app.eval_store import read_questions
    from app.service import anchor_eval_labels

    settings = get_settings()
    questions = read_questions()
    anchored = anchor_eval_labels(settings, questions) if questions else []
    return _json({"questions": anchored, "total": len(anchored)})


@app.post("/api/eval/import")
def eval_import(user: UserContext | None = Depends(get_admin_user)) -> JSONResponse:
    from app.eval_store import import_first_turn_questions, read_questions

    return _json(
        {
            "imported": import_first_turn_questions(),
            "total": len(read_questions()),
        }
    )


@app.post("/api/eval/label")
def eval_label(
    payload: dict[str, object] = Depends(read_json),
    user: UserContext | None = Depends(get_admin_user),
) -> JSONResponse:
    from app.eval_store import fingerprints_for, upsert_question
    from app.service import resolve_chunks

    question = payload.get("question")
    if not isinstance(question, str) or not question.strip():
        raise RequestError(HTTPStatus.BAD_REQUEST, "question is required")

    chunk_ids = _string_list(payload.get("relevant_chunk_ids"))
    doc_ids = _string_list(payload.get("relevant_doc_ids"))
    resolved = resolve_chunks(get_settings(), chunk_ids)
    kept = list(resolved)
    entry = upsert_question(
        question,
        relevant_chunk_ids=kept,
        relevant_doc_ids=doc_ids,
        fingerprints=fingerprints_for(list(resolved.values()), kept),
        note=str(payload.get("note") or ""),
    )
    # 取不到的 id 要回给前端：是拼错了、还是索引重建过导致编号变了，
    # 标注的人得当场知道，而不是让标注静悄悄地少一块。
    return _json(
        {
            "id": entry["id"],
            "relevant_chunk_ids": kept,
            "unresolved": [c for c in chunk_ids if c not in resolved],
        }
    )


@app.post("/api/eval/retrieve")
def eval_retrieve(
    request: Request,
    payload: dict[str, object] = Depends(read_json),
    user: UserContext | None = Depends(get_admin_user),
) -> JSONResponse:
    from app.service import retrieve_question

    question = payload.get("question")
    if not isinstance(question, str) or not question.strip():
        raise RequestError(HTTPStatus.BAD_REQUEST, "question is required")

    params = _read_retrieval_params(payload)
    settings = get_settings()
    options = _request_preferences(payload, user, settings)
    settings = settings.model_copy(update={key: value for key, value in options.items() if key.startswith("rerank_")})
    hits = retrieve_question(
        question,
        settings,
        retrieval_method=params["retrieval_method"],
        top_k=params["top_k"],
        similarity_threshold=params["similarity_threshold"],
        candidate_pool=params["candidate_pool"],
        fusion_method=params["fusion_method"],
        fusion_k=params["fusion_k"],
        fusion_alpha=params["fusion_alpha"],
        user=user,
    )
    return _json({"hits": hits})


@app.post("/api/eval/run")
def eval_run(
    request: Request,
    payload: dict[str, object] = Depends(read_json),
    user: UserContext | None = Depends(get_admin_user),
) -> JSONResponse:
    from app.eval_runner import run_batch
    from app.eval_store import read_questions
    from app.service import anchor_eval_labels

    ks = _read_k_list(payload.get("ks"))
    params = _read_retrieval_params(payload)

    settings = get_settings()
    options = _request_preferences(payload, user, settings)
    settings = settings.model_copy(update={key: value for key, value in options.items() if key.startswith("rerank_")})
    batch = run_batch(
        settings,
        anchor_eval_labels(settings, read_questions()),
        ks=ks,
        method=params["retrieval_method"],
        top_k=params["top_k"],
        threshold=params["similarity_threshold"],
        pool=params["candidate_pool"],
        fusion_method=params["fusion_method"],
        fusion_k=params["fusion_k"],
        fusion_alpha=params["fusion_alpha"],
        user=user,
    )
    # 只回检索结果 id，不回 hit 正文：那些按题去 /api/eval/retrieve 取，
    # 一次跑批塞进几十道题的正文会让响应白白变大。
    return _json(
        {
            "summary": batch["summary"],
            "performance": batch.get("performance") or {},
            "labelled": batch["labelled"],
            "total": batch["total"],
            "stale_total": batch["stale_total"],
            "questions": [
                {
                    "id": row["id"],
                    "question": row["question"],
                    "retrieved": row["retrieved"],
                    "relevant": row["relevant"],
                    "stale": row["stale"],
                    "elapsed_ms": round(row["elapsed"] * 1000, 1),
                    "rerank": row.get("rerank") or {},
                    "recall": row.get("recall") or {},
                }
                for row in batch["rows"]
            ],
        }
    )


# --- 登录与登出 --------------------------------------------------------------


@app.post("/api/login")
def login(
    request: Request, payload: dict[str, object] = Depends(read_json)
) -> JSONResponse:
    settings = get_settings()
    username = payload.get("username", "")
    password = payload.get("password", "")
    if not isinstance(username, str) or not isinstance(password, str):
        raise RequestError(HTTPStatus.BAD_REQUEST, "username and password are required")

    client_ip = request.client.host if request.client else "unknown"
    attempt_key = f"{client_ip}:{username}"
    now = time.monotonic()
    with _login_failures_lock:
        failures = [
            stamp for stamp in _login_failures.get(attempt_key, [])
            if now - stamp < LOGIN_FAILURE_WINDOW
        ]
        _login_failures[attempt_key] = failures
        if len(failures) >= LOGIN_FAILURE_LIMIT:
            retry_after = max(1, int(LOGIN_FAILURE_WINDOW - (now - failures[0])))
            raise RequestError(
                HTTPStatus.TOO_MANY_REQUESTS,
                f"尝试次数过多，请 {retry_after} 秒后再试",
            )

    auth = load_auth_config(Path(settings.web_auth_file))
    users = auth.get("users") if isinstance(auth.get("users"), dict) else {}
    record = users.get(username) if isinstance(users.get(username), dict) else None
    encoded = str(record.get("password_hash", "")) if record else ""
    if not encoded or not verify_password(password, encoded):
        with _login_failures_lock:
            _login_failures.setdefault(attempt_key, []).append(time.monotonic())
        raise RequestError(HTTPStatus.UNAUTHORIZED, "用户名或密码错误")

    policy = load_access_policy(settings.access_policy_file)
    if policy is None or username not in policy.users:
        raise RequestError(HTTPStatus.FORBIDDEN, "该账号未配置网页权限")

    ttl = int(auth.get("session_ttl_seconds", DEFAULT_SESSION_TTL))
    token = create_session(username, str(auth.get("secret", "")), ttl)
    secure = request.headers.get("X-Forwarded-Proto", "").lower() == "https"
    cookie = (
        f"rag_session={token}; Path=/; HttpOnly; SameSite=Lax; "
        f"Max-Age={ttl}" + ("; Secure" if secure else "")
    )
    user = policy.user_context(username)
    with _login_failures_lock:
        _login_failures.pop(attempt_key, None)
    return _json(
        {
            "user": user.user_id,
            "users": [{"id": user.user_id, "groups": sorted(user.groups)}],
            "is_admin": policy.is_admin(user),
        },
        headers={"Set-Cookie": cookie},
    )


@app.post("/api/logout")
def logout() -> JSONResponse:
    expired = "rag_session=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0"
    return _json(
        {"ok": True},
        headers={"Set-Cookie": expired, "Clear-Site-Data": '"cookies", "storage"'},
    )


def run_web_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn

    # 单 worker 是硬约束：上传任务、限流表、运行时配置都是进程内状态。
    uvicorn.run(app, host=host, port=port, access_log=False)
