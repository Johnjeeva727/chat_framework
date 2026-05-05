export const DB_CONFIG = {
  connectionString: import.meta.env.VITE_DB_CONNECTION_STRING || "",
};

// NOTE: Since this is a frontend-only setup, we simulate DB calls
// via a mock in-memory store matching the SQL schema.
// When you add a real backend, replace authService.js calls with
// actual fetch() calls to your Express/Node server.
