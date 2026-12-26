/**
 * Capture high-resolution UI screenshots from a running NIDS Sentinel instance.
 *
 * Usage (from frontend/):
 *   NIDS_SCREENSHOT_BASE=http://127.0.0.1:8000 \
 *   NIDS_DEMO_USER=admin NIDS_DEMO_PASSWORD=... \
 *   NIDS_CHROMIUM_PATH=/path/to/chrome \
 *   npm run screenshots
 *
 * The script only reads pages. The single write action is the demo sign-in.
 * Screenshots are written to ../docs/screenshots.
 */
import { chromium } from "@playwright/test";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const outDir = path.resolve(here, "../../docs/screenshots");
const base = (process.env.NIDS_SCREENSHOT_BASE ?? "http://127.0.0.1:8000").replace(/\/$/, "");
const user = process.env.NIDS_DEMO_USER ?? "admin";
const password = process.env.NIDS_DEMO_PASSWORD;
const executablePath = process.env.NIDS_CHROMIUM_PATH || undefined;

if (!password) {
  console.error("Set NIDS_DEMO_PASSWORD to the password of the demo account.");
  process.exit(1);
}
fs.mkdirSync(outDir, { recursive: true });

const browser = await chromium.launch({ headless: true, executablePath });
const context = await browser.newContext({
  viewport: { width: 1440, height: 900 },
  deviceScaleFactor: 1,
  reducedMotion: "reduce",
  acceptDownloads: false,
});
const page = await context.newPage();
const failures = [];
page.on("console", (msg) => {
  if (msg.type() === "error") failures.push(`console: ${msg.text()}`);
});
page.on("pageerror", (err) => failures.push(`pageerror: ${err.message}`));

const settle = async (ms = 900) => {
  await page.waitForLoadState("networkidle").catch(() => undefined);
  await page.waitForTimeout(ms);
};

const shot = async (name) => {
  const file = path.join(outDir, `${name}.png`);
  await page.screenshot({ path: file });
  console.log(`saved ${path.relative(process.cwd(), file)}`);
};

// 01 - login screen (signed out).
await page.goto(`${base}/`);
await page.locator("#auth-username").waitFor({ timeout: 20_000 });
await settle(400);
await shot("01-login");

// Sign in through the real form.
await page.fill("#auth-username", user);
await page.fill("#auth-password", password);
await page.getByRole("button", { name: "Sign in", exact: true }).click();
await page.locator("main").getByRole("heading", { level: 1, name: "Security operations overview" }).waitFor({ timeout: 20_000 });
await settle(1200);

// 02 - overview dashboard.
await shot("02-overview");

// 03 - traffic monitor, 04 - flow inspector panel.
await page.goto(`${base}/traffic`);
await page.locator("main table tbody tr").first().waitFor({ timeout: 20_000 });
await settle();
await shot("03-traffic");
await page.locator("main table tbody tr").first().click();
const inspector = page.getByRole("dialog", { name: "Flow inspector" });
await inspector.waitFor({ timeout: 10_000 });
await inspector.getByText("Risk score breakdown").waitFor({ timeout: 15_000 });
await settle(400);
await shot("04-flow-inspector");
await inspector.getByRole("button", { name: "Close flow inspector" }).click();

// 05 - alerts list, 06 - alert detail (rows open the detail page on click).
await page.goto(`${base}/alerts`);
const alertRow = page.locator("main table tbody tr").first();
await alertRow.waitFor({ timeout: 20_000 });
await settle();
await shot("05-alerts");
if (await alertRow.count()) {
  await alertRow.click();
  await page.waitForURL(/\/alerts\/ALT-/);
  await settle();
  await shot("06-alert-detail");
}

// 07 - incidents list, 08 - incident detail.
await page.goto(`${base}/incidents`);
await settle();
await shot("07-incidents");
const incidentRow = page.locator("main table tbody tr").first();
if (await incidentRow.count()) {
  await incidentRow.click();
  await page.waitForURL(/\/incidents\/INC-/);
  await settle();
  await shot("08-incident-detail");
} else {
  console.warn("no incident found; skipped 08-incident-detail");
}

// 09 - network topology.
await page.goto(`${base}/topology`);
await settle(1200);
await shot("09-topology");

// 10 - simulation lab (select the newest stored run so results are visible).
await page.goto(`${base}/simulation`);
await settle(1200);
const simRow = page.locator("main table tbody tr").first();
if (await simRow.count()) {
  await simRow.click().catch(() => undefined);
  await settle(900);
}
await shot("10-simulation");

// 11 - model intelligence.
await page.goto(`${base}/models`);
await settle(1500);
const roc = page.getByRole("tab", { name: "ROC" });
if (await roc.count()) {
  await roc.first().click().catch(() => undefined);
  await settle(700);
}
await shot("11-models");

// 12 - dataset manager.
await page.goto(`${base}/datasets`);
await settle(1000);
await shot("12-datasets");

// 13 - reports.
await page.goto(`${base}/reports`);
await settle(1000);
await shot("13-reports");

// 14 - system logs.
await page.goto(`${base}/logs`);
await settle(1000);
await shot("14-logs");

// 15 - settings.
await page.goto(`${base}/settings`);
await settle(1000);
await shot("15-settings");

// 16 - mobile overview.
await page.setViewportSize({ width: 390, height: 844 });
await page.goto(`${base}/`);
await settle(1200);
await shot("16-mobile-overview");

await browser.close();
if (failures.length) {
  console.error("Browser errors seen during capture:\n" + failures.join("\n"));
  process.exit(1);
}
console.log("Screenshots captured with no browser errors.");
