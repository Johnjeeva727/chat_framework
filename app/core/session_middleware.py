from __future__ import annotations

import uuid
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request


class SessionMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        # Try getting session_id from header
        session_id = request.headers.get("x-session-id")

        # If not present, generate new
        if not session_id:
            session_id = str(uuid.uuid4())

        # Attach to request state
        request.state.session_id = session_id

        response = await call_next(request)

        # Return session_id in response headers (optional but useful)
        response.headers["x-session-id"] = session_id

        return response