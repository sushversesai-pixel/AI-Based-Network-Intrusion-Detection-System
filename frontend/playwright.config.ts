import { defineConfig } from "@playwright/test";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

/**
 * Browser E2E configuration.
 *
 * Each run starts the real backend against an isolated temporary
 * data/models/reports directory (never the project database) and serves the
 * production frontend build from `frontend/dist`. Set NIDS_CHROMIUM_PATH to
 * reuse an existing Chromium build; otherwise Playwright's own browser is used.
 */
const rootDir = path.dirname(fileURLToPath(import.meta.url));
const port = Number(process.env.NIDS_E2E_PORT ?? 8030);
const baseURL = process.env.NIDS_E2E_BASE ?? `http://127.0.0.1:${port}`;

if (!process.env.NIDS_E2E_TMP) {
  process.env.NIDS_E2E_TMP = fs.mkdtempSync(path.join(os.tmpdir(), "nids-e2e-"));
}
const tmpRoot = process.env.NIDS_E2E_TMP;
for (const sub of ["data", "models", "reports"]) {
  fs.mkdirSync(path.join(tmpRoot, sub), { recursive: true });
}

function resolvePython(): string {
  const candidates = [
    process.env.NIDS_PYTHON,
    path.resolve(rootDir, "../.venv/Scripts/python.exe"),
    path.resolve(rootDir, "../.venv/bin/python"),
    path.resolve(rootDir, "../backend/.venv/Scripts/python.exe"),
    path.resolve(rootDir, "../backend/.venv/bin/python"),
  ].filter((p): p is string => Boolean(p));
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) return candidate;
  }
  return process.platform === "win32" ? "python" : "python3";
}

const distIndex = path.resolve(rootDir, "dist/index.html");
if (!fs.existsSync(distIndex)) {
  throw new Error("frontend/dist/index.html is missing. Run `npm run build` before `npm run test:e2e`.");
}

const chromiumPath = process.env.NIDS_CHROMIUM_PATH || undefined;

export default defineConfig({
  testDir: "./e2e",
  testMatch: /.*\.spec\.ts/,
  testIgnore: ["**/fixtures/**"],
  fullyParallel: false,
  workers: 1,
  retries: 0,
  timeout: 90_000,
  expect: { timeout: 12_000 },
  reporter: [["list"]],
  globalTeardown: "./e2e/global-teardown.ts",
  use: {
    baseURL,
    viewport: { width: 1440, height: 900 },
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
    acceptDownloads: true,
    launchOptions: chromiumPath ? { executablePath: chromiumPath } : {},
  },
  webServer: {
    command: `"${resolvePython()}" -m uvicorn app.main:app --host 127.0.0.1 --port ${port}`,
    cwd: path.resolve(rootDir, "../backend"),
    url: `${baseURL}/api/v1/health`,
    reuseExistingServer: false,
    timeout: 120_000,
    env: {
      NIDS_DATA_DIR: path.join(tmpRoot, "data"),
      NIDS_MODELS_DIR: path.join(tmpRoot, "models"),
      NIDS_REPORTS_DIR: path.join(tmpRoot, "reports"),
      NIDS_JWT_SECRET: "e2e-playwright-secret-0123456789abcdef0123456789",
      NIDS_RATE_LIMIT_ENABLED: "false",
    },
  },
});
