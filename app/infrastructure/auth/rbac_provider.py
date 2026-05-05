# app/infrastructure/auth/rbac_provider.py placeholder
from __future__ import annotations

from app.infrastructure.auth.base import AuthenticatedUser


class RBACProvider:
    """
    Simple RBAC helper.

    Keep role evaluation separate from authentication so Phase 9
    can evolve auth and RBAC independently.
    """

    def has_role(self, user: AuthenticatedUser, role: str) -> bool:
        return role in user.roles

    def has_any_role(self, user: AuthenticatedUser, roles: list[str]) -> bool:
        return any(role in user.roles for role in roles)

    def require_role(self, user: AuthenticatedUser, role: str) -> None:
        if role not in user.roles:
            raise PermissionError(f"Required role missing: {role}")