"""
Example external API client stub.
Copy this pattern to integrate your own external services.

Usage:
    client = ExampleClient()
    result = await client.get_data(employee_code="E001")
"""
from __future__ import annotations

import logging

import httpx

from app.core.settings import get_settings

logger = logging.getLogger(__name__)


class ExampleClient:
    def __init__(self):
        get_settings()
        self.base_url = "https://your-api.example.com"

    async def get_data(self, **params) -> dict:
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{self.base_url}/endpoint", params=params)
            response.raise_for_status()
            return response.json()
