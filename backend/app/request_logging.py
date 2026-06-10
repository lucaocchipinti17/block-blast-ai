from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from flask import Flask, g, request

from .extensions import db
from .models import ApiRequestLog, utcnow

SENSITIVE_KEYS = {
    "access_token",
    "activation_key",
    "admin_api_secret",
    "authorization",
    "bearer",
    "hwid",
    "password",
    "secret",
    "token",
    "x-admin-secret",
}


def _is_sensitive_key(key: str) -> bool:
    normalized = key.strip().lower().replace("-", "_")
    return normalized in {k.replace("-", "_") for k in SENSITIVE_KEYS}


def _redact_value(value: Any) -> str:
    if value in (None, ""):
        return ""
    return "[REDACTED]"


def _sanitize_payload(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): _redact_value(raw_value) if _is_sensitive_key(str(key)) else _sanitize_payload(raw_value)
            for key, raw_value in value.items()
        }
    if isinstance(value, list):
        return [_sanitize_payload(item) for item in value]
    return value


def _safe_json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), default=str)


def _truncate(value: str | None, max_len: int) -> str | None:
    if value is None or len(value) <= max_len:
        return value
    return value[: max_len - 15] + "...[truncated]"


def _log_path(app: Flask) -> Path:
    configured = Path(str(app.config["API_LOG_FILE"]))
    if configured.is_absolute():
        return configured
    return Path(app.instance_path).parent / configured


def _build_log_record(status_code: int, error: BaseException | None = None) -> dict[str, Any]:
    started_at = getattr(g, "request_started_at", time.perf_counter())
    duration_ms = int((time.perf_counter() - started_at) * 1000)
    request_json = request.get_json(silent=True) if request.is_json else None
    sanitized_json = _sanitize_payload(request_json) if isinstance(request_json, (dict, list)) else None

    return {
        "request_id": getattr(g, "request_id", str(uuid4())),
        "created_at": utcnow().isoformat(),
        "method": request.method,
        "path": request.path,
        "endpoint": request.endpoint,
        "status_code": status_code,
        "duration_ms": duration_ms,
        "ip_address": request.headers.get("X-Forwarded-For", request.remote_addr),
        "user_agent": _truncate(request.headers.get("User-Agent", ""), 255),
        "query_string": _truncate(request.query_string.decode("utf-8", errors="replace"), 2000),
        "request_json": sanitized_json,
        "error": _truncate(str(error), 2000) if error else None,
    }


def _write_file_log(app: Flask, record: dict[str, Any]) -> None:
    path = _log_path(app)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(_safe_json_dumps(record) + "\n")


def _write_db_log(app: Flask, record: dict[str, Any]) -> None:
    if not app.config.get("API_LOG_TO_DB", True):
        return

    try:
        # Use an independent transaction so request logging can never commit
        # or roll back uncommitted changes from the endpoint itself.
        with db.engine.begin() as conn:
            conn.execute(
                ApiRequestLog.__table__.insert().values(
                    request_id=record["request_id"],
                    method=record["method"],
                    path=record["path"],
                    endpoint=record.get("endpoint"),
                    status_code=record["status_code"],
                    duration_ms=record["duration_ms"],
                    ip_address=record.get("ip_address"),
                    user_agent=record.get("user_agent"),
                    query_string=record.get("query_string"),
                    request_json=_safe_json_dumps(record.get("request_json"))
                    if record.get("request_json") is not None
                    else None,
                    error=record.get("error"),
                )
            )
    except Exception as exc:  # noqa: BLE001
        fallback_record = dict(record)
        fallback_record["db_log_error"] = str(exc)
        _write_file_log(app, fallback_record)


def _log_request(app: Flask, status_code: int, error: BaseException | None = None) -> None:
    record = _build_log_record(status_code=status_code, error=error)
    _write_file_log(app, record)
    _write_db_log(app, record)


def init_request_logging(app: Flask) -> None:
    @app.before_request
    def start_request_log() -> None:
        g.request_id = str(uuid4())
        g.request_started_at = time.perf_counter()

    @app.after_request
    def finish_request_log(response):  # type: ignore[no-untyped-def]
        _log_request(app, response.status_code)
        response.headers["X-Request-ID"] = getattr(g, "request_id", "")
        return response

    @app.teardown_request
    def finish_exception_log(error: BaseException | None) -> None:
        if error is not None:
            _log_request(app, 500, error=error)
