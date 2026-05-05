// src/context/AuthContext.jsx
// Only change from original: logout() now calls logoutUser() (hits backend)
// instead of just clearSession() (local only).

import { createContext, useContext, useState, useEffect } from "react";
import { getSession, clearSession, logoutUser } from "../config/authService";

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [user, setUser]       = useState(null);
  const [loading, setLoading] = useState(true);

  // Rehydrate session on page reload
  useEffect(() => {
    const session = getSession();
    if (session) setUser(session);
    setLoading(false);
  }, []);

  const login = (sessionData) => {
    setUser(sessionData);
  };

  const logout = async () => {
    // Call backend to invalidate session in DB + Redis, then clear local storage
    await logoutUser();
    setUser(null);
  };

  return (
    <AuthContext.Provider value={{ user, login, logout, loading }}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  return useContext(AuthContext);
}
