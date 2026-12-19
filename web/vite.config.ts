import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

import { portFrom } from "./ports";

// The Python server (`nd serve`) listens on 127.0.0.1:8000. In development the browser talks only
// to this dev server (port 5173), which forwards /api and /ws to Python. The browser therefore
// sees a single origin, so the Python server needs no CORS settings (ADR-015). The browser tests
// serve the built app instead (`vite preview`), on their own pair of ports (ADR-116).
const PYTHON_SERVER = `127.0.0.1:${portFrom("ND_E2E_API_PORT", 8000)}`;

export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
    proxy: {
      "/api": `http://${PYTHON_SERVER}`,
      "/ws": { target: `ws://${PYTHON_SERVER}`, ws: true },
    },
  },
  // Only the browser tests use `vite preview`; its host, strict port and proxy are the server's.
  preview: { port: portFrom("ND_E2E_WEB_PORT", 5174) },
  test: {
    include: ["src/**/*.test.ts"],
  },
});
