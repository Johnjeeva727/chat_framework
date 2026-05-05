from __future__ import annotations

import base64
import json

from app.infrastructure.auth.base import AuthenticatedUser, BaseAuthProvider


class AzureADAuthProvider(BaseAuthProvider):
    """
    Phase 5 lightweight Azure AD auth provider.

    This does NOT do full signature validation/OBO yet.
    That belongs to later security-focused phases.

    For now:
    - it provides the contract
    - parses claims best-effort
    - keeps downstream code provider-agnostic
    """

    async def authenticate(self, token: str | None = None) -> AuthenticatedUser:
        if not token:
            raise ValueError("Azure AD token is required")

        claims = self._decode_jwt_payload_without_verification(token)
        user_id = claims.get("oid") or claims.get("sub")
        if not user_id:
            raise ValueError("Azure AD token is missing a stable user identifier")

        return AuthenticatedUser(
            user_id=user_id,
            email=claims.get("preferred_username") or claims.get("email"),
            display_name=claims.get("name"),
            roles=claims.get("roles", []),
            tenant_id=claims.get("tid"),
            raw_claims=claims,
        )

    def _decode_jwt_payload_without_verification(self, token: str) -> dict:
        try:
            parts = token.split(".")
            if len(parts) != 3:
                raise ValueError("Invalid JWT format")

            payload = parts[1]
            padding = "=" * (-len(payload) % 4)
            decoded = base64.urlsafe_b64decode(payload + padding)
            return json.loads(decoded.decode("utf-8"))
        except Exception as exc:
            raise ValueError("Unable to decode Azure AD token payload") from exc
