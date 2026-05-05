"""
Tool bootstrap hook for project-specific registrations.

New projects can replace this file with their own imports and calls to
`tool_registry.register(...)`. The default implementation intentionally
registers nothing so the framework can boot as a clean scaffold.
"""
from __future__ import annotations

import logging

from app.domain.tools.example_document_lookup_tool import example_document_lookup
from app.domain.tools.tool_registry import tool_registry

logger = logging.getLogger(__name__)


def register_tools() -> None:
    """Register project-specific tools with the shared registry."""
    if "example_document_lookup" not in tool_registry.list_tools():
        tool_registry.register("example_document_lookup", example_document_lookup)
    logger.info("tool_registration_complete", extra={"registered_tools": tool_registry.list_tools()})
