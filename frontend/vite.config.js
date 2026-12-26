import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Dev server: http://localhost:5173  (the FastAPI backend must allow this origin via CORS_ORIGINS)
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, host: true },
  test: {
    environment: 'jsdom',
    globals: true,
    setupFiles: './src/__tests__/setup.js',
  },
})
