import { test, expect } from "@playwright/test";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { ADMIN, ANALYST, api, signIn, watchPage, horizontalOverflow, pageHeading } from "./helpers";

/**
 * Browser end-to-end tests for NIDS Sentinel.
 *
 * These tests run serially against one isolated backend (temporary data dirs)
 * because they exercise the real first-run onboarding and persistent workflow:
 * setup -> dataset upload -> model training -> simulation -> triage -> reports.
 */
test.describe.configure({ mode: "serial" });

const here = path.dirname(fileURLToPath(import.meta.url));
const FIXTURE = path.join(here, "fixtures", "synthetic-cic-format.csv");

let firstAlertId = "";
let createdIncidentId = "";

const OVERVIEW_HEADING = "Security operations overview";

test("first-run setup creates the administrator account", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { level: 1, name: "Create the administrator account" })).toBeVisible();
  await page.fill("#auth-username", ADMIN.username);
  await page.fill("#auth-fullname", "E2E Administrator");
  await page.fill("#auth-email", "e2e@nids.local");
  await page.fill("#auth-password", ADMIN.password);
  await page.fill("#auth-confirm", ADMIN.password);
  await page.getByRole("button", { name: "Create administrator account" }).click();
  await expect(pageHeading(page, OVERVIEW_HEADING)).toBeVisible();
  await expect(page.getByText("Get started — no traffic analyzed yet")).toBeVisible();
  await expect(page.getByRole("navigation").first().getByRole("link", { name: "Traffic Monitor" })).toBeVisible();
});

test("logout, invalid login is rejected, and login works", async ({ page }) => {
  await signIn(page);
  await page.getByRole("button", { name: "Account menu" }).click();
  await page.getByRole("button", { name: "Sign out" }).click();
  await expect(page.getByRole("heading", { level: 1, name: "Sign in to the SOC console" })).toBeVisible();
  await page.fill("#auth-username", ADMIN.username);
  await page.fill("#auth-password", "WrongPassword123!");
  await page.getByRole("button", { name: "Sign in", exact: true }).click();
  await expect(page.getByText("Invalid username or password.").first()).toBeVisible();
  await page.fill("#auth-password", ADMIN.password);
  await page.getByRole("button", { name: "Sign in", exact: true }).click();
  await expect(pageHeading(page, OVERVIEW_HEADING)).toBeVisible();
});

test("all navigation destinations render without console errors or overflow", async ({ page }) => {
  const errors = watchPage(page);
  await signIn(page);
  const destinations: Array<[string, string]> = [
    ["/", OVERVIEW_HEADING],
    ["/traffic", "Traffic Monitor"],
    ["/alerts", "Threat Detection"],
    ["/incidents", "Incident Center"],
    ["/topology", "Network Topology"],
    ["/simulation", "Simulation Lab"],
    ["/models", "Model Intelligence"],
    ["/datasets", "Dataset Manager"],
    ["/reports", "Reports"],
    ["/logs", "System Logs"],
    ["/settings", "Settings"],
  ];
  for (const [url, heading] of destinations) {
    await page.goto(url);
    await expect(pageHeading(page, heading)).toBeVisible();
    expect(await horizontalOverflow(page), `horizontal overflow on ${url}`).toBeLessThanOrEqual(1);
  }
  // Sidebar link navigation (not only direct URL loads).
  await page.getByRole("navigation").first().getByRole("link", { name: "Traffic Monitor" }).click();
  await expect(pageHeading(page, "Traffic Monitor")).toBeVisible();
  // Empty states before traffic exists.
  await page.goto("/traffic");
  await expect(page.getByText("Generate traffic").first()).toBeVisible();
  await page.goto("/alerts");
  await expect(page.getByText("Alerts appear here after traffic is analyzed").first()).toBeVisible();
  expect(errors).toEqual([]);
});

test("CSV dataset upload validates a CIC-IDS2017-format file", async ({ page }) => {
  await signIn(page);
  await page.goto("/datasets");
  await expect(pageHeading(page, "Dataset Manager")).toBeVisible();
  await page.getByRole("tab", { name: "Upload CSV" }).click();
  await page.locator("#upload-file").setInputFiles(FIXTURE);
  await page.fill("#upload-name", "E2E CIC-format synthetic sample");
  await page.selectOption("#upload-source", "cicids2017");
  await page.getByRole("button", { name: "Upload & validate CSV" }).click();
  await expect(page.getByText(/Dataset “E2E CIC-format synthetic sample” uploaded/)).toBeVisible({ timeout: 20_000 });
  const row = page.locator("tr", { hasText: "E2E CIC-format synthetic sample" }).first();
  await expect(row).toBeVisible();
  const res = await api(page, "GET", "/datasets?page_size=50");
  const dataset = (res.json.items as any[]).find((d) => d.name === "E2E CIC-format synthetic sample");
  expect(dataset).toBeTruthy();
  expect(dataset.source_type).toBe("cicids2017");
  expect(dataset.row_count).toBe(600);
  expect(dataset.feature_count).toBe(23);
  expect(dataset.status).not.toBe("failed");
});

test("model training completes on the uploaded dataset and can be activated", async ({ page }) => {
  await signIn(page);
  await page.goto("/models");
  await expect(pageHeading(page, "Model Intelligence")).toBeVisible();
  const option = page.locator("#train-dataset option", { hasText: "E2E CIC-format synthetic sample" }).first();
  const datasetId = await option.getAttribute("value");
  expect(datasetId).toBeTruthy();
  await page.selectOption("#train-dataset", datasetId as string);
  await page.selectOption("#train-algorithm", "random_forest");
  await page.getByRole("button", { name: "Start training" }).click();
  await expect(page.getByText(/Training queued/i)).toBeVisible();
  await expect
    .poll(async () => (await api(page, "GET", "/training")).json.items?.[0]?.status, { timeout: 60_000 })
    .toBe("completed");
  const activate = page.getByRole("button", { name: "Activate", exact: true }).first();
  await expect(activate).toBeVisible({ timeout: 20_000 });
  await activate.click();
  await expect.poll(async () => (await api(page, "GET", "/models")).json.active?.status).toBe("active");
  const active = (await api(page, "GET", "/models")).json.active;
  expect(active.feature_schema).toBe("1.0");
  expect(active.compatible).toBe(true);
  await expect(page.getByText("is now the active detection model.")).toBeVisible();
});

test("bounded synthetic simulation runs the full pipeline", async ({ page }) => {
  await signIn(page);
  await page.goto("/simulation");
  await expect(pageHeading(page, "Simulation Lab")).toBeVisible();
  await page.fill("#bounded-records", "120");
  await page.fill("#bounded-duration", "120");
  await page.fill("#bounded-rate", "60");
  await page.fill("#bounded-seed", "42");
  await page.selectOption("#bounded-scenario", "mixed");
  await page.getByRole("button", { name: "Run bounded simulation" }).click();
  await expect(page.getByText(/Simulation started/i)).toBeVisible();
  await expect
    .poll(async () => (await api(page, "GET", "/simulation/runs?limit=1")).json.items?.[0]?.status, { timeout: 60_000 })
    .toBe("completed");
  const run = (await api(page, "GET", "/simulation/runs?limit=1")).json.items[0];
  expect(run.flows_processed).toBe(120);
  expect(run.records_generated).toBe(120);
  await expect(page.getByText("GROUND-TRUTH EVALUATION (SYNTHETIC LABELS ONLY)")).toBeVisible({ timeout: 20_000 });
  await expect(page.getByText("Run SIM-").first()).toBeVisible();
  // Real persisted flows now exist.
  const flows = await api(page, "GET", "/traffic?page_size=5");
  expect(flows.json.total).toBe(120);
});

test("dashboard renders measured totals and charts from persisted data", async ({ page }) => {
  const errors = watchPage(page);
  await signIn(page);
  await expect(page.getByText("FLOWS ANALYZED")).toBeVisible();
  await expect(page.getByText("120", { exact: true }).first()).toBeVisible();
  await expect(page.getByText("MALICIOUS FLOWS")).toBeVisible();
  await expect(page.locator(".recharts-surface").first()).toBeVisible();
  await expect(page.getByText("Get started — no traffic analyzed yet")).toHaveCount(0);
  expect(await horizontalOverflow(page)).toBeLessThanOrEqual(1);
  expect(errors).toEqual([]);
});

test("traffic filtering and flow inspection use stored data", async ({ page }) => {
  await signIn(page);
  await page.goto("/traffic");
  await expect(pageHeading(page, "Traffic Monitor")).toBeVisible();
  await expect(page.locator("main table tbody tr").first()).toBeVisible();
  await page.selectOption("#traffic-verdict", "malicious");
  await expect(page).toHaveURL(/verdict=malicious/);
  await expect.poll(async () => page.locator("main table tbody tr").count()).toBeGreaterThan(0);
  await expect(page.locator("main table tbody tr").first()).toContainText("Malicious");
  // The filter is applied server-side: every filtered row is malicious.
  const totalText = await page.locator("main").getByText(/matching/).first().innerText();
  const filteredCount = Number((totalText.match(/(\d+)\s+matching/) ?? [])[1] ?? "0");
  expect(filteredCount).toBeGreaterThan(0);
  expect(filteredCount).toBeLessThan(120);
  // Open the flow inspector side panel from a row.
  await page.locator("main table tbody tr").first().click();
  const inspector = page.getByRole("dialog", { name: "Flow inspector" });
  await expect(inspector).toBeVisible();
  await expect(inspector.getByText("Why this verdict? (deterministic evidence summary)")).toBeVisible();
  await expect(inspector.getByText("Risk score", { exact: true }).first()).toBeVisible();
  await expect(inspector.getByText("Extracted feature vector (23 schema features)")).toBeVisible();
  await expect(inspector.getByText("flow_duration_ms").first()).toBeVisible();
  await expect(inspector.getByText("Risk score breakdown")).toBeVisible();
  await expect(inspector.getByText("Top local feature contributions for the predicted class")).toBeVisible();
  // The stored flow can also be opened on its own page (/flows/:flowId).
  const flowIdMatch = (await inspector.innerText()).match(/FLW-[0-9A-F]+/);
  expect(flowIdMatch, "flow id must be shown in the inspector").toBeTruthy();
  await inspector.getByRole("button", { name: "Close flow inspector" }).click();
  await expect(inspector).toBeHidden();
  await page.goto(`/flows/${flowIdMatch![0]}`);
  await expect(page).toHaveURL(/\/flows\/FLW-/);
  await expect(page.getByText("Why this verdict?").first()).toBeVisible();
  await expect(page.getByText("Extracted feature vector (23 schema features)")).toBeVisible();
});

test("alert inspection shows evidence and alert triage persists a status change", async ({ page }) => {
  await signIn(page);
  await page.goto("/alerts");
  await expect(pageHeading(page, "Threat Detection")).toBeVisible();
  await expect(page.locator("main table tbody tr").first()).toBeVisible();
  await page.selectOption("#alerts-severity", "critical");
  const firstRow = page.locator("main table tbody tr").first();
  await expect(firstRow).toContainText("Critical");
  await firstRow.click();
  await expect(page).toHaveURL(/\/alerts\/ALT-/);
  firstAlertId = page.url().split("/").pop() as string;
  await expect(page.getByText("Why this alert fired")).toBeVisible();
  await expect(page.getByText("Data source", { exact: true }).first()).toBeVisible();
  await expect(page.getByText("Synthetic simulation").first()).toBeVisible();
  await expect(page.getByText("Evidence", { exact: true }).first()).toBeVisible();
  await page.selectOption("#alert-transition", "acknowledged");
  await page.fill("#alert-note", "E2E triage note: reviewed synthetic evidence.");
  await page.getByRole("button", { name: "Move to Acknowledged" }).click();
  await expect(page.getByText(/Alert moved to Acknowledged/)).toBeVisible();
  await expect
    .poll(async () => (await api(page, "GET", `/alerts/${firstAlertId}`)).json.status)
    .toBe("acknowledged");
  await expect(page.getByText("E2E triage note: reviewed synthetic evidence.").first()).toBeVisible();
  // A last-seen time must never be earlier than the first-seen time.
  const alert = (await api(page, "GET", `/alerts/${firstAlertId}`)).json;
  expect(new Date(alert.last_seen_at).getTime()).toBeGreaterThanOrEqual(new Date(alert.created_at).getTime());
});

test("incident can be created from an alert", async ({ page }) => {
  await signIn(page);
  await page.goto(`/alerts/${firstAlertId}`);
  await page.getByRole("button", { name: "Create incident from alert" }).click();
  const dialog = page.getByRole("dialog");
  await expect(dialog).toBeVisible();
  await expect(dialog.locator("#incident-title")).not.toHaveValue("");
  await dialog.getByRole("button", { name: "Create incident", exact: true }).click();
  await expect(page).toHaveURL(/\/incidents\/INC-/);
  createdIncidentId = page.url().split("/").pop() as string;
  await expect(pageHeading(page, /.+/)).toBeVisible();
  await expect(page.getByText(/Linked alerts \(1\)/).first()).toBeVisible();
  await expect(page.getByText(firstAlertId).first()).toBeVisible();
  const inc = await api(page, "GET", `/incidents/${createdIncidentId}`);
  expect(inc.json.incident.status).toBe("open");
  expect(inc.json.incident.alerts.length).toBe(1);
});

test("incident status updates and investigation notes are recorded", async ({ page }) => {
  await signIn(page);
  await page.goto(`/incidents/${createdIncidentId}`);
  await expect(pageHeading(page, /.+/)).toBeVisible();
  await page.getByRole("button", { name: "Move to Investigating" }).click();
  await expect(page.getByText(/Incident moved to Investigating/)).toBeVisible();
  await expect
    .poll(async () => (await api(page, "GET", `/incidents/${createdIncidentId}`)).json.incident.status)
    .toBe("investigating");
  await page.getByRole("button", { name: "Move to Contained" }).click();
  await expect
    .poll(async () => (await api(page, "GET", `/incidents/${createdIncidentId}`)).json.incident.status)
    .toBe("contained");
  await page.getByLabel("Incident note").fill("E2E containment note.");
  await page.getByRole("button", { name: "Add note" }).click();
  await expect(page.getByText(/Note added to the incident timeline/)).toBeVisible();
  await expect(page.getByText("E2E containment note.").first()).toBeVisible();
  const detail = (await api(page, "GET", `/incidents/${createdIncidentId}`)).json.incident;
  expect(detail.status).toBe("contained");
  expect(detail.notes.some((n: any) => String(n.body ?? n.note ?? n.text ?? "").includes("E2E containment note."))).toBe(true);
  const events = detail.timeline ?? detail.events ?? [];
  expect(events.length).toBeGreaterThanOrEqual(2);
});

test("model intelligence page shows active model metrics, compatibility and explanation limits", async ({ page }) => {
  await signIn(page);
  await page.goto("/models");
  await expect(pageHeading(page, "Model Intelligence")).toBeVisible();
  await expect(page.getByText("Active", { exact: true }).first()).toBeVisible();
  await expect(page.getByText("Compatible").first()).toBeVisible();
  await page.getByRole("tab", { name: "Curves & threshold sweep" }).first().click();
  await expect(page.getByText(/ROC curve/i).first()).toBeVisible();
  const models = (await api(page, "GET", "/models")).json;
  const active = models.active;
  expect(active.compatible).toBe(true);
  expect(active.feature_schema).toBe("1.0");
  const detail = (await api(page, "GET", `/models/${active.id}`)).json.model;
  expect(detail.metrics.accuracy).toBeGreaterThan(0);
  expect(detail.metrics.accuracy).toBeLessThanOrEqual(1);
  expect(detail.metrics.f1_macro).toBeGreaterThan(0);
  expect(detail.metrics.sizes).toBeTruthy();
});

test("reports can be generated and downloaded as PDF and CSV", async ({ page }) => {
  await signIn(page);
  await page.goto("/reports");
  await expect(pageHeading(page, "Reports")).toBeVisible();
  await page.getByRole("button", { name: "Generate report" }).click();
  await expect(page.getByText(/Report generated:/)).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText("Latest generated report")).toBeVisible();
  const [pdfDownload] = await Promise.all([
    page.waitForEvent("download"),
    page.getByRole("button", { name: "Download", exact: true }).first().click(),
  ]);
  expect(pdfDownload.suggestedFilename().toLowerCase()).toMatch(/\.pdf$/);
  const pdfPath = await pdfDownload.path();
  expect(fs.statSync(pdfPath as string).size).toBeGreaterThan(1000);

  await page.getByRole("tab", { name: "CSV data export" }).click();
  await page.getByRole("button", { name: "Generate report" }).click();
  await expect(page.getByText(/Report generated:/)).toBeVisible({ timeout: 30_000 });
  await expect.poll(async () => ((await api(page, "GET", "/reports?page_size=10")).json.items as any[]).filter((r) => r.format === "csv").length).toBeGreaterThan(0);
  const [csvDownload] = await Promise.all([
    page.waitForEvent("download"),
    page.locator("main table tbody tr").filter({ hasText: /\.csv|CSV/i }).getByRole("button", { name: "Download" }).first().click(),
  ]);
  expect(csvDownload.suggestedFilename().toLowerCase()).toMatch(/\.csv$/);
  const csvPath = await csvDownload.path();
  expect(fs.statSync(csvPath as string).size).toBeGreaterThan(100);
});

test("settings changes persist and can be restored", async ({ page }) => {
  await signIn(page);
  await page.goto("/settings");
  await expect(pageHeading(page, "Settings")).toBeVisible();
  const input = page.locator("#set-alert-min-risk");
  await expect(input).toBeVisible();
  const original = await input.inputValue();
  const updated = String(Number(original) + 1);
  await input.fill(updated);
  await page.getByRole("button", { name: "Save scoring settings" }).click();
  await expect(page.getByText(/Settings saved:/)).toBeVisible({ timeout: 15_000 });
  await expect.poll(async () => Number((await api(page, "GET", "/settings")).json.settings.alert_min_risk)).toBe(Number(updated));
  await page.reload();
  await expect(page.locator("#set-alert-min-risk")).toHaveValue(updated);
  // Restore the original threshold.
  await page.locator("#set-alert-min-risk").fill(original);
  await page.getByRole("button", { name: "Save scoring settings" }).click();
  await expect.poll(async () => Number((await api(page, "GET", "/settings")).json.settings.alert_min_risk)).toBe(Number(original));
  // Live capture tab is honest about the host environment.
  await page.getByRole("tab", { name: "Live capture" }).click();
  await expect(page.getByText(/Live capture is disabled by default|Passive capture|Npcap/i).first()).toBeVisible();
});

test("live capture panel reports host capability honestly without Npcap", async ({ page }) => {
  await signIn(page);
  await page.goto("/simulation");
  await page.getByRole("tab", { name: "Live capture (passive)" }).click();
  await expect(page.getByText("Capture capability check (live environment probe)")).toBeVisible();
  await expect(page.getByText("Authorized, passive capture only.").first()).toBeVisible();
  const preflight = (await api(page, "GET", "/capture/status")).json.preflight ?? {};
  if (preflight.available) {
    // Host with Npcap: the interface selector (or the disabled-in-settings notice) must be shown.
    await expect(page.locator("#capture-interface").or(page.getByText("Live capture is disabled in Settings.")).first()).toBeVisible();
  } else {
    await expect(page.getByText("Live capture is not available on this host right now.")).toBeVisible();
    await expect(page.getByText("Unavailable").first()).toBeVisible();
    await expect(page.getByText(/Npcap/i).first()).toBeVisible();
  }
});

test("analyst role is read-only and admin-only API actions are rejected", async ({ page }) => {
  await signIn(page);
  const created = await api(page, "POST", "/users", {
    username: ANALYST.username,
    password: ANALYST.password,
    role: "analyst",
    full_name: "E2E Analyst",
  });
  expect([201, 409]).toContain(created.status);
  await page.getByRole("button", { name: "Account menu" }).click();
  await page.getByRole("button", { name: "Sign out" }).click();
  await expect(page.getByRole("heading", { level: 1, name: "Sign in to the SOC console" })).toBeVisible();
  await signIn(page, ANALYST);
  await page.goto("/settings");
  await expect(page.getByText("You are signed in as an analyst. Operational settings are read-only")).toBeVisible();
  await expect(page.getByRole("button", { name: "Save scoring settings" })).toBeDisabled();
  const patch = await api(page, "PATCH", "/settings", { patch: { alert_min_risk: 45 } });
  expect(patch.status).toBe(403);
  const training = await api(page, "POST", "/training", { dataset_id: "DS-ANY", algorithm: "random_forest" });
  expect(training.status).toBe(403);
  const alerts = await api(page, "GET", "/alerts?page_size=1");
  expect(alerts.status).toBe(200);
});

test("unauthenticated routes show login and backend disconnection is handled", async ({ page }) => {
  await page.route("**/api/v1/**", (route) => route.abort());
  await page.goto("/incidents");
  await expect(page.getByRole("heading", { level: 1, name: "Backend unreachable" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Retry connection" })).toBeVisible();
  await page.unroute("**/api/v1/**");
  await page.getByRole("button", { name: "Retry connection" }).click();
  await expect(page.getByRole("heading", { level: 1, name: "Sign in to the SOC console" })).toBeVisible();
  await signIn(page);
  await page.goto("/incidents");
  await expect(pageHeading(page, "Incident Center")).toBeVisible();
});

test("mobile layout has no horizontal overflow and drawer navigation works", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await signIn(page);
  expect(await horizontalOverflow(page)).toBeLessThanOrEqual(1);
  await expect(page.getByRole("button", { name: "Open navigation" })).toBeVisible();
  await page.getByRole("button", { name: "Open navigation" }).click();
  await page.getByRole("navigation").getByRole("link", { name: "Threat Detection" }).click();
  await expect(pageHeading(page, "Threat Detection")).toBeVisible();
  expect(await horizontalOverflow(page)).toBeLessThanOrEqual(1);
  for (const url of ["/traffic", "/simulation", "/models", "/datasets", "/reports", "/settings"]) {
    await page.goto(url);
    await expect(pageHeading(page, /.+/)).toBeVisible();
    expect(await horizontalOverflow(page), `mobile horizontal overflow on ${url}`).toBeLessThanOrEqual(1);
  }
});
