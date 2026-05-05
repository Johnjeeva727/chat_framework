"""
Example-only client used to demonstrate a complete orchestration slice.

Safe to delete or replace in a real project.
"""
from __future__ import annotations


class ExampleDocumentClient:
    """
    Tiny in-memory client that mimics a document lookup service.

    A real project would replace this with an HTTP client, DB client,
    or SDK wrapper that returns normalized structured data.
    """

    def __init__(self) -> None:
        self._documents = {
            "handbook": {
                "document_id": "doc-handbook",
                "title": "Employee Handbook",
                "summary": "Covers onboarding, conduct, leave basics, and working norms.",
            },
            "travel": {
                "document_id": "doc-travel",
                "title": "Travel Guide",
                "summary": "Explains trip planning, reimbursement basics, and approval flow.",
            },
            "security": {
                "document_id": "doc-security",
                "title": "Security Playbook",
                "summary": "Lists access expectations, device hygiene, and reporting steps.",
            },
        }

    async def get_document(self, query: str) -> dict:
        normalized = (query or "").strip().lower()
        for key, payload in self._documents.items():
            if key in normalized:
                return payload

        return {
            "document_id": "doc-generic",
            "title": "Project Knowledge Base",
            "summary": "Example match returned by the sample client. Replace this behavior in your project.",
        }
