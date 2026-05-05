from __future__ import annotations

from app.infrastructure.auth.base import AuthenticatedUser, BaseAuthProvider


class LocalAuthProvider(BaseAuthProvider):
    """
    Local/dev fallback auth provider.

    Useful while Azure AD / OBO is still under development by later phases.
    """

    async def authenticate(self, token: str | None = None) -> AuthenticatedUser:
        return AuthenticatedUser(
            user_id="local-user",
            email="local@example.com",
            display_name="Local Developer",
            roles=["admin", "developer"],
            tenant_id="local-tenant",
            raw_claims={"mode": "local"},
        )