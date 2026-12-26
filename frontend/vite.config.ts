import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The backend is a local FastAPI service on 127.0.0.1:8000. In development the
// Vite dev server proxies /api to it so the browser uses a single origin. In
// production the built frontend is served by FastAPI itself from frontend/dist.
export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: false,
      },
    },
  },
  build: {
    outDir: "dist",
    sourcemap: false,
    chunkSizeWarningLimit: 1200,
  },
  test: {
    environment: "node",
    include: ["src/**/*.test.ts"],
  },
});
