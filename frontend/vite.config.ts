import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// Dev server: the SPA on :5173, API calls proxied to FastAPI on :8000 (same origin for the
// browser, so the refresh cookie works). In Docker, Nginx serves the build and proxies /api.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': { target: process.env.API_URL ?? 'http://localhost:8000', changeOrigin: false },
    },
  },
  build: { sourcemap: false, chunkSizeWarningLimit: 600 },
})
