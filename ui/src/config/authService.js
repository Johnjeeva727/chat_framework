// ============================================================
//  src/config/authService.js
//  Calls the real FastAPI backend.
//  Mock users and mock session generation are REMOVED.
//
//  Backend endpoints:
//    POST /auth/login   → { access_token, session_id, user, expires_in }
//    POST /auth/logout  → { message, session_id }
//    POST /chat         → { response_text, session_id, ... }
//
//  Session stored in sessionStorage (clears on tab close).
//  Token stored separately so it can be attached to every request.
// ============================================================
 
// Base URL:
//   - Local Docker:  http://localhost:8000   (Vite proxy rewrites /api → backend)
//   - VM / prod:     same — NGINX handles it
//   - vite.config.js proxy strips /api prefix so all fetches use /api/...
const API_BASE = "/api";
 
// ── Storage keys ─────────────────────────────────────────────────────────────
const SESSION_KEY = "framework_session";
const TOKEN_KEY   = "framework_token";
 
// ── Login ─────────────────────────────────────────────────────────────────────
/**
 * Authenticate user against the FastAPI backend.
 * Returns { success: true, user, sessionId } on success.
 * Returns { success: false, error } on failure.
 */
export async function loginUser(identifier, password) {
  try {
    const res = await fetch(`${API_BASE}/auth/login`, {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ identifier: identifier.trim(), password }),
    });
 
    const data = await res.json();
 
    if (!res.ok) {
      return {
        success: false,
        error: data.detail ?? "Login failed. Please try again.",
      };
    }
 
    // Backend returns: { access_token, token_type, expires_in, session_id, user }
    const { access_token, session_id, user } = data;
 
    // Persist token (needed for every subsequent API call)
    sessionStorage.setItem(TOKEN_KEY, access_token);
 
    // Persist session data (used by AuthContext + Welcome screen)
    const sessionData = {
      sessionId:   session_id,
      empId:       user.empId,
      email:       user.email,
      fullName:    user.fullName,
      department:  user.department,
      designation: user.designation,
      role:        user.role,
      loginTime:   user.loginTime,
    };
    sessionStorage.setItem(SESSION_KEY, JSON.stringify(sessionData));
 
    console.group("%c🔐 Framework Session Created", "color: #7c3aed; font-weight: bold; font-size: 14px;");
    console.log("%cSession ID  :", "color: #059669; font-weight: bold;", session_id);
    console.log("%cEmp ID      :", "color: #2563eb; font-weight: bold;", user.empId);
    console.log("%cEmail       :", "color: #2563eb; font-weight: bold;", user.email);
    console.log("%cName        :", "color: #374151;", user.fullName);
    console.log("%cDepartment  :", "color: #374151;", user.department);
    console.log("JWT TOKEN:", access_token);
    console.groupEnd();
 
    return { success: true, user: sessionData, sessionId: session_id };
 
  } catch (err) {
    console.error("loginUser network error:", err);
    return { success: false, error: "Network error. Is the backend running?" };
  }
}
 
// ── Logout ────────────────────────────────────────────────────────────────────
/**
 * Call /auth/logout on the backend, then clear local storage.
 */
export async function logoutUser() {
  const token = sessionStorage.getItem(TOKEN_KEY);
  if (token) {
    try {
      await fetch(`${API_BASE}/auth/logout`, {
        method:  "POST",
        headers: {
          "Content-Type":  "application/json",
          "Authorization": `Bearer ${token}`,
        },
      });
    } catch (err) {
      // Best effort — always clear local state even if network fails
      console.warn("Logout API call failed (clearing local session anyway):", err);
    }
  }
  clearSession();
}
 
// ── Chat ──────────────────────────────────────────────────────────────────────
/**
 * Send a message to the chatbot backend.
 * Returns { success: true, response_text, intent, sources, ... }
 * Returns { success: false, error }
 */
export async function sendChatMessage(message) {
  const token   = sessionStorage.getItem(TOKEN_KEY);
  const session = getSession();
 
  if (!token || !session) {
    return { success: false, error: "Not authenticated. Please login again." };
  }
 
  try {
    const res = await fetch(`${API_BASE}/chat`, {
      method:  "POST",
      headers: {
        "Content-Type":  "application/json",
        "Authorization": `Bearer ${token}`,
      },
      body: JSON.stringify({
        message:    message,
        session_id: session.sessionId,
      }),
    });
 
    const data = await res.json();
 
    if (!res.ok) {
      return {
        success: false,
        error: data.detail ?? "Something went wrong. Please try again.",
      };
    }
 
    return { success: true, ...data };
 
  } catch (err) {
    console.error("sendChatMessage network error:", err);
    return { success: false, error: "Network error. Is the backend running?" };
  }
}
 
// ── Session helpers ───────────────────────────────────────────────────────────
export function getSession() {
  const raw = sessionStorage.getItem(SESSION_KEY);
  return raw ? JSON.parse(raw) : null;
}
 
export function getToken() {
  return sessionStorage.getItem(TOKEN_KEY);
}
 
export function clearSession() {
  sessionStorage.removeItem(SESSION_KEY);
  sessionStorage.removeItem(TOKEN_KEY);
}
 
// Legacy alias — AuthContext calls clearSession() on logout
// logoutUser() is the preferred full logout (calls backend too)
export { logoutUser as logout };
 
 
