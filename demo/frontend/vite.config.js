import react from '@vitejs/plugin-react'
import { defineConfig, loadEnv } from 'vite'

// https://vite.dev/config/
export default defineConfig(({ mode }) => {
  // The API paths in src/api.js are relative: in dev, forward them to the backend (uvicorn, port 8000 by default)
  const api = loadEnv(mode, '.', 'VITE_').VITE_API_URL || 'http://localhost:8000'
  return {
    plugins: [react()],
    server: {
      proxy: Object.fromEntries(['/predict', '/compare', '/replay', '/suggest', '/health'].map((p) => [p, api])),
    },
  }
})
