"""Structured API errors compatible with Sprixen's response shape."""

from __future__ import annotations

from typing import Any

from ..engines.base import EngineError

STATUS_BY_CODE: dict[str, int] = {
    "VALIDATION_FAILED": 400,
    "INVALID_ARGUMENT": 400,
    "CONTENT_BLOCKED": 400,
    "UNAUTHENTICATED": 401,
    "RESOURCE_NOT_FOUND": 404,
    "JOB_IN_PROGRESS": 409,
    "ASSET_IN_USE": 409,
    "ORIGIN_REFUSED": 403,
    "ENGINE_BUSY": 409,
    "CANCELLED": 409,
    "ACTIVE_GENERATION_LIMIT": 429,
    "RATE_LIMITED": 429,
    "QUOTA_EXCEEDED": 429,
    "FEATURE_DISABLED": 501,
    "ENGINE_ERROR": 502,
    "INVALID_OUTPUT": 502,
    "PROVIDER_AUTH": 502,
    "ENGINE_UNAVAILABLE": 503,
    "DEPENDENCY_UNAVAILABLE": 503,
    "MODEL_MISSING": 503,
    "TIMEOUT": 504,
    "DISK_FULL": 507,
    "OOM_GUARD": 507,
    "INTERNAL_ERROR": 500,
}

PHRASES: dict[int, str] = {
    400: "Bad Request",
    401: "Unauthorized",
    403: "Forbidden",
    404: "Not Found",
    409: "Conflict",
    429: "Too Many Requests",
    500: "Internal Server Error",
    501: "Not Implemented",
    502: "Bad Gateway",
    503: "Service Unavailable",
    504: "Gateway Timeout",
    507: "Insufficient Storage",
}


class APIError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        hint: dict[str, Any] | str | None = None,
        status_code: int | None = None,
        retryable: bool = False,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code or STATUS_BY_CODE.get(code, 400)
        self.retryable = retryable
        self.hint: dict[str, Any] = _normalize_hint(hint, retryable)

    def to_body(self) -> dict[str, Any]:
        return {
            "statusCode": self.status_code,
            "message": self.message,
            "error": PHRASES.get(self.status_code, "Error"),
            "code": self.code,
            "hint": self.hint,
            "retryable": self.retryable,
        }


def _normalize_hint(hint: dict[str, Any] | str | None, retryable: bool) -> dict[str, Any]:
    if isinstance(hint, dict):
        out = dict(hint)
        out.setdefault("action", "retry" if retryable else "fix")
        return out
    out: dict[str, Any] = {"action": "retry" if retryable else "fix"}
    if isinstance(hint, str) and hint:
        out["details"] = {"message": hint}
    return out


def api_error_from_engine(exc: EngineError) -> APIError:
    return APIError(
        exc.code,
        exc.message,
        hint=exc.hint or None,
        retryable=exc.retryable,
    )
