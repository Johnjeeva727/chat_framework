"""
Example-only tool that demonstrates how to register a project tool.

Safe to delete or replace in a real project.
"""
from __future__ import annotations

from app.clients.example_document_client import ExampleDocumentClient

_client = ExampleDocumentClient()


async def example_document_lookup(query: str) -> dict:
    document = await _client.get_document(query)
    return {
        "query": query,
        "match": document,
        "_citation": {
            "source_type": "mock_api",
            "api_name": "Example Document Service",
            "api_endpoint": "/documents/lookup",
        },
    }
