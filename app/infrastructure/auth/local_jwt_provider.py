"""
infrastructure/auth/local_jwt_provider.py
──────────────────────────────────────────
HS256 JWT provider using a local secret key.
Active when AUTH_PROVIDER=local (default).

To switch to Azure AD:
  1. Set AUTH_PROVIDER=azure_ad in .env
  2. Fill AZURE_TENANT_ID / AZURE_CLIENT_ID
  3. dependency_injection.py auto-selects AzureADProvider
  → Zero changes to this file or any caller.

ENV VARS consumed:
  JWT_SECRET_KEY   : required — random 32+ char string
  JWT_ALGORITHM    : default HS256
  JWT_EXPIRE_HOURS : default 24
"""
from __future__ import annotations

import uuid
import logging
from datetime import datetime, timezone, timedelta

from jose import jwt, JWTError, ExpiredSignatureError

from app.infrastructure.auth.token_provider import (
    TokenProvider,
    TokenPayload,
    TokenExpiredError,
    TokenInvalidError,
)

logger = logging.getLogger(__name__)

_ISSUER   = "enterprise-chatbot"
_AUDIENCE = "enterprise-chatbot-api"


class LocalJWTProvider(TokenProvider):
    """
    Stateless HS256 JWT. Secret key from settings.
    Works identically on local Docker and Azure VM.
    """

    def __init__(self, secret_key: str, expire_hours: int = 24, algorithm: str = "HS256"):
        if not secret_key or len(secret_key) < 32:
            raise ValueError(
                "JWT_SECRET_KEY must be at least 32 characters. "
                "Generate one with: python -c \"import secrets; print(secrets.token_hex(32))\""
            )
        self._secret    = secret_key
        self._algo      = algorithm
        self._expire_h  = expire_hours

    # ── Public API ────────────────────────────────────────────────────────

    def create_access_token(
        self,
        user_id:     str,
        org_id:      str,
        emp_id:      str,
        email:       str,
        full_name:   str,
        department:  str,
        designation: str,
        band:        str | None,
        role:        str,
        status:      str,
        session_id:  str,
    ) -> tuple[str, str]:
        jti = str(uuid.uuid4())
        now = datetime.now(timezone.utc)
        exp = now + timedelta(hours=self._expire_h)

        payload = {
            # Standard JWT claims
            "iss": _ISSUER,
            "aud": _AUDIENCE,
            "sub": user_id,
            "iat": int(now.timestamp()),
            "exp": int(exp.timestamp()),
            "jti": jti,
            # Application claims
            "org_id":       org_id,
            "emp_id":      emp_id,
            "email":       email,
            "full_name":   full_name,
            "department":  department,
            "designation": designation,
            "band":        band,
            "role":        role,
            "status":      status,
            "session_id":  session_id,
        }

        token = jwt.encode(payload, self._secret, algorithm=self._algo)

        logger.debug(
            "token_created",
            extra={"emp_id": emp_id, "session_id": session_id, "jti": jti},
        )
        return token, jti

    def decode_and_validate(self, token: str) -> TokenPayload:
        try:
            payload = jwt.decode(
                token,
                self._secret,
                algorithms=[self._algo],
                issuer=_ISSUER,
                audience=_AUDIENCE,
            )
        except ExpiredSignatureError as exc:
            raise TokenExpiredError("Token has expired") from exc
        except JWTError as exc:
            raise TokenInvalidError(f"Invalid token: {exc}") from exc

        return TokenPayload(
            user_id=     payload["sub"],
            org_id=      payload["org_id"],
            emp_id=      payload["emp_id"],
            email=       payload["email"],
            full_name=   payload["full_name"],
            department=  payload["department"],
            designation= payload["designation"],
            band=        payload.get("band"),
            role=        payload["role"],
            status=      payload["status"],
            session_id=  payload["session_id"],
            jti=         payload["jti"],
            exp=         payload["exp"],
        )

    def get_provider_name(self) -> str:
        return "local_jwt"
