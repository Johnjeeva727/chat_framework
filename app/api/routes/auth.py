"""
app/api/routes/auth.py
───────────────────────
FastAPI router: /auth/login  and  /auth/logout

These are the ONLY two public endpoints (no JWT required).
Everything else goes through auth_middleware.py.

Frontend calls:
  POST /auth/login   { "identifier": "<employee-id-or-email>", "password": "<password>" }
  POST /auth/logout  Authorization: Bearer <token>
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, status, Depends, Request
from pydantic import BaseModel, Field

from app.core.dependency_injection import provide_auth_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["auth"])


# ── Request / Response schemas ────────────────────────────────────────────────

class LoginRequest(BaseModel):
    identifier: str = Field(
        ...,
        description="Employee ID or work email",
        examples=["<employee-id>", "<name>@company.com"],
    )
    password: str = Field(..., min_length=1)


class LoginResponse(BaseModel):
    access_token: str
    token_type:   str = "bearer"
    expires_in:   int             # seconds
    session_id:   str
    user:         dict            # safe user object for frontend session storage


class LogoutResponse(BaseModel):
    message: str
    session_id: str


# ── Routes ────────────────────────────────────────────────────────────────────

@router.post(
    "/login",
    response_model=LoginResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticate employee, receive JWT + session_id",
)
async def login(
    body:         LoginRequest,
    request:      Request,
    auth_service=Depends(provide_auth_service),
):
    from app.domain.services.auth_service import AuthenticationError

    try:
        result = await auth_service.login(body.identifier, body.password)
    except AuthenticationError as exc:
        # Always return the same vague message — never reveal whether the user exists
        logger.warning(
            "login_rejected",
            extra={
                "identifier": body.identifier,
                "ip": request.client.host if request.client else "unknown",
            },
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Employee ID / Email or Password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return LoginResponse(
        access_token=result.access_token,
        token_type=result.token_type,
        expires_in=result.expires_in,
        session_id=result.session_id,
        user=result.user,
    )


@router.post(
    "/logout",
    response_model=LogoutResponse,
    status_code=status.HTTP_200_OK,
    summary="Invalidate session — marks DB record inactive, evicts Redis",
)
async def logout(
    request:      Request,
    auth_service=Depends(provide_auth_service),
):
    from app.domain.services.auth_service import SessionNotFoundError
    from app.infrastructure.auth.token_provider import TokenExpiredError, TokenInvalidError

    # Extract session_id from the Bearer token (best-effort — even expired tokens ok for logout)
    session_id: str | None = None

    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        raw_token = auth_header.split(" ", 1)[1]
        try:
            from app.core.dependency_injection import provide_token_provider
            token_provider = provide_token_provider()
            payload = token_provider.decode_and_validate(raw_token)
            session_id = payload.session_id
        except (TokenExpiredError, TokenInvalidError):
            # Still try to log out if frontend sent the session_id in the header
            session_id = request.headers.get("X-Session-Id")

    if not session_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot determine session to invalidate. Send Bearer token or X-Session-Id header.",
        )

    try:
        await auth_service.logout(session_id)
    except SessionNotFoundError:
        # Already logged out — idempotent, return success
        pass

    return LogoutResponse(message="Logged out successfully.", session_id=session_id)
