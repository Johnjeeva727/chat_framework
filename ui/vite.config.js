// ui/vite.config.js
// Added: server.proxy — all /api/* requests are forwarded to FastAPI.
// This means in local dev, the frontend runs on :5173 and the backend on :8000,
// and there are zero CORS issues.
// In production (Docker), FastAPI serves the built /ui/dist directly.

import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],

  server: {
    port: 5173,
    proxy: {
      // All /api/* calls → FastAPI backend
      // Works for: local (docker compose up), local (uvicorn directly)
      '/api': {
        target:      'http://localhost:8000',
        changeOrigin: true,
        rewrite:     (path) => path.replace(/^\/api/, ''),
        // /api/auth/login  →  http://localhost:8000/auth/login
        // /api/chat/rag    →  http://localhost:8000/chat/rag
      },
    },
  },

  build: {
    // Output to ui/dist — mounted into Docker container at /app/ui/dist
    outDir: 'dist',
  },
})
