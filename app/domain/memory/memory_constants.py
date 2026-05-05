SESSION_MEMORY_KEY = "session:{session_id}:memory"
# AUDIT-FIX: isolate user memory by authenticated user identifier to prevent cross-session alias bleed.
USER_MEMORY_KEY = "user:{user_id}:memory"
