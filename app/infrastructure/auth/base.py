from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class AuthenticatedUser:
    user_id: str
    email: str | None = None
    display_name: str | None = None
    roles: list[str] = field(default_factory=list)
    tenant_id: str | None = None
    raw_claims: dict | None = None


class BaseAuthProvider(ABC):
    """
    Provider-agnostic authentication contract.

    Later phases can implement Entra ID / OBO / JWT exchange here
    without changing service consumers.
    """

    @abstractmethod
    async def authenticate(self, token: str | None = None) -> AuthenticatedUser:
        raise NotImplementedError