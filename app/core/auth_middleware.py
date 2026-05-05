"""
app/api/middleware/auth_middleware.py
JWT validation middleware.

Runs BEFORE every request EXCEPT:
  - /auth/login
  - /auth/logout
  - /health
  - /docs  /openapi.json  /redoc

On success -> injects request.state.user (TokenPayload) + touches session TTL
On failure -> 401 Unauthorized
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import cast
from uuid import uuid4

from fastapi import Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.core.settings import get_settings
from app.infrastructure.auth.token_provider import (
    TokenExpiredError,
    TokenInvalidError,
    TokenPayload,
)

logger = logging.getLogger(__name__)

_PUBLIC_PATHS = {
    "/auth/login",
    "/auth/logout",
    "/health",
    "/health/deep",
    "/metrics",
    "/docs",
    "/openapi.json",
    "/redoc",
}


def _is_open_auth_environment() -> bool:
    settings = get_settings()
    return settings.environment == "development" or settings.app_env in {"local", "test"}


def _build_dev_token_payload(request: Request) -> TokenPayload:
    request_id = getattr(request.state, "request_id", None) or uuid4().hex
    session_id = request.headers.get("X-Session-ID") or f"dev-session-{request_id}"
    expires_at = int((datetime.now(timezone.utc) + timedelta(hours=12)).timestamp())

    return TokenPayload(
        user_id=request.headers.get("X-User-ID", "dev-user"),
        org_id=request.headers.get("X-Org-ID", "ORG-DEV"),
        emp_id=request.headers.get("X-Emp-ID", "EMPDEV01"),
        email=request.headers.get("X-User-Email", "dev@example.com"),
        full_name=request.headers.get("X-User-Name", "Development User"),
        department=request.headers.get("X-Department", "Engineering"),
        designation=request.headers.get("X-Designation", "Developer"),
        band=request.headers.get("X-Band"),
        role=request.headers.get("X-Role", "employee"),
        status=request.headers.get("X-User-Status", "active"),
        session_id=session_id,
        jti=f"dev-jti-{request_id}",
        exp=expires_at,
    )


def _inject_auth_context(request: Request, payload: TokenPayload) -> None:
    request.state.user = payload
    request.state.auth_context = {
        "user_id": payload.user_id,
        "org_id": payload.org_id,
        "role": payload.role,
        "department": payload.department,
        "band": payload.band,
        "status": payload.status,
        "session_id": payload.session_id,
        "emp_id": payload.emp_id,
    }


class AuthMiddleware(BaseHTTPMiddleware):
    """
    Starlette middleware that validates the Bearer JWT on every
    non-public request and injects the decoded payload into request.state.
    """

    def __init__(self, app, token_provider, auth_service=None):
        super().__init__(app)
        self._tokens = token_provider
        self._auth_service = auth_service

    async def dispatch(self, request: Request, call_next):
        if request.url.path in _PUBLIC_PATHS or request.url.path.startswith("/static"):
            return await call_next(request)

        if request.method == "OPTIONS":
            return await call_next(request)

        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            if _is_open_auth_environment():
                payload = _build_dev_token_payload(request)
                _inject_auth_context(request, payload)
                logger.info(
                    "dev_auth_context_injected",
                    extra={
                        "request_id": getattr(request.state, "request_id", None),
                        "session_id": payload.session_id,
                        "user_id": payload.user_id,
                        "org_id": payload.org_id,
                        "employee_code": payload.emp_id,
                        "path": request.url.path,
                    },
                )
                return await call_next(request)
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "Missing or malformed Authorization header. Expected: Bearer <token>"},
                headers={"WWW-Authenticate": "Bearer"},
            )

        raw_token = auth_header.split(" ", 1)[1]

        try:
            payload = self._tokens.decode_and_validate(raw_token)
        except TokenExpiredError:
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "Token has expired. Please login again."},
                headers={"WWW-Authenticate": "Bearer"},
            )
        except TokenInvalidError:
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "Invalid token."},
                headers={"WWW-Authenticate": "Bearer"},
            )

        _inject_auth_context(request, payload)

        if self._auth_service:
            try:
                await self._auth_service.touch_session(payload.session_id)
            except Exception:
                pass

        logger.debug(
            "auth_ok",
            extra={
                "request_id": getattr(request.state, "request_id", None),
                "user_id": payload.user_id,
                "emp_id": payload.emp_id,
                "org_id": payload.org_id,
                "role": payload.role,
                "session_id": payload.session_id,
                "path": request.url.path,
            },
        )

        return await call_next(request)


async def get_current_user(request: Request) -> TokenPayload:
    """
    FastAPI dependency that returns the authenticated user from request state.
    """
    user = getattr(request.state, "user", None)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return cast(TokenPayload, user)
