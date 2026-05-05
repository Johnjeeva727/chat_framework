from __future__ import annotations

from typing import Any, Dict, Optional


class ResponsePersonalizationService:
    """Builds prompt-safe personalization instructions from request and memory state."""

    def build_profile(
        self,
        *,
        request_profile: Optional[Dict[str, Any]] = None,
        user_memory: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        profile: Dict[str, Any] = {}
        for source in (user_memory or {}, request_profile or {}):
            for key, value in source.items():
                if value in (None, "", [], {}):
                    continue
                profile[key] = value
        return profile

    def build_instruction(self, profile: Optional[Dict[str, Any]]) -> str:
        if not profile:
            return ""

        instructions: list[str] = []
        preferred_language = str(profile.get("preferred_language") or "").strip()
        if preferred_language:
            instructions.append(
                f"Respond in {preferred_language} unless the user explicitly asks for another language."
            )

        preferred_style = str(profile.get("preferred_response_style") or "").strip()
        if preferred_style:
            instructions.append(
                f"Use a {preferred_style} response style while preserving factual accuracy."
            )

        band = str(profile.get("band") or "").strip()
        if band:
            instructions.append(
                f"Adapt the explanation depth to employee band {band} without changing the underlying facts."
            )

        designation = str(profile.get("designation") or "").strip()
        if designation:
            instructions.append(
                f"Keep the explanation useful for a user in the role '{designation}'."
            )

        return "\n".join(instructions)
