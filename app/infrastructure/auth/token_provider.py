"""
infrastructure/auth/token_provider.py
──────────────────────────────────────
Abstract base for JWT token operations.

SWAP GUIDE — to switch providers, change AUTH_PROVIDER in .env:
  AUTH_PROVIDER=local      → LocalJWTProvider  (current, HS256 secret key)
  AUTH_PROVIDER=azure_ad   → AzureADProvider   (future, Entra ID RS256)

No other code needs to change. dependency_injection.py reads the env var
and returns the right concrete class.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class TokenPayload:
    """
    Decoded, validated contents of a JWT.
    All fields guaranteed non-None after validation.
    """
    user_id:     str
    org_id:      str
    emp_id:      str
    email:       str
    full_name:   str
    department:  str
    designation: str
    band:        Optional[str]
    role:        str
    status:      str
    session_id:  str
    jti:         str       # JWT ID — used for revocation
    exp:         int       # Unix timestamp


class TokenProvider(ABC):
    """
    Contract every auth backend must satisfy.
    Concrete implementations live alongside this file.
    """

    @abstractmethod
    def create_access_token(
        self,
        user_id:     str,
        org_id:      str,
        emp_id:      str,
        email:       str,
        full_name:   str,
        department:  str,
        designation: str,
        band:        Optional[str],
        role:        str,
        status:      str,
        session_id:  str,
    ) -> tuple[str, str]:
        """
        Create a signed access token.

        Returns
        ───────
        (token_string, jti)
            token_string : the raw JWT to send to the client
            jti          : UUID string — store in user_sessions.jwt_jti
        """

    @abstractmethod
    def decode_and_validate(self, token: str) -> TokenPayload:
        """
        Decode and validate a token.

        Raises
        ──────
        TokenExpiredError   : token past expiry
        TokenInvalidError   : bad signature, malformed, wrong issuer
        """

    @abstractmethod
    def get_provider_name(self) -> str:
        """Human-readable name for logging ('local_jwt', 'azure_ad')."""


class TokenExpiredError(Exception):
    """Raised when a token has passed its expiry time."""


class TokenInvalidError(Exception):
    """Raised when a token fails signature or structure validation."""
