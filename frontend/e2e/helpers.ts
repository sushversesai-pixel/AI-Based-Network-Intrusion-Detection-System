import { expect, type Page } from "@playwright/test";

/** Page-level H1 inside <main> (the top bar also renders an H1 with the current page name). */
export function pageHeading(page: Page, name: string | RegExp) {
  return page.locator("main").getByRole("heading", { level: 1, name });
}

export const ADMIN = { username: "e2e_admin", password: "E2eSentinel2026!" };
export const ANALYST = { username: "e2e_analyst", password: "AnalystE2e2026!" };

export interface ApiResult {
  status: number;
  json: any;
}

/** Call the backend API from the browser context using the stored JWT. */
export async function api(page: Page, method: string, path: string, body?: unknown): Promise<ApiResult> {
  return page.evaluate(
    async ({ method, path, body }) => {
      const token = localStorage.getItem("nids_token");
      const res = await fetch(`/api/v1${path}`, {
        method,
        headers: {
          ...(body !== undefined ? { "Content-Type": "application/json" } : {}),
          ...(token ? { Authorization: `Bearer ${token}` } : {}),
        },
        body: body !== undefined ? JSON.stringify(body) : undefined,
      });
      const text = await res.text();
      let json: any = null;
      try {
        json = text ? JSON.parse(text) : null;
      } catch {
        json = text;
      }
      return { status: res.status, json };
    },
    { method, path, body },
  );
}

/** Sign in through the real login form (or pass through if already signed in). */
export async function signIn(page: Page, user: { username: string; password: string } = ADMIN): Promise<void> {
  await page.goto("/");
  const login = page.locator("#auth-username");
  const overview = pageHeading(page, "Security operations overview");
  await expect(login.or(overview)).toBeVisible();
  if (await login.isVisible()) {
    await page.fill("#auth-username", user.username);
    await page.fill("#auth-password", user.password);
    await page.getByRole("button", { name: "Sign in", exact: true }).click();
  }
  await expect(overview).toBeVisible();
}

/** Collect real browser errors (console errors, page exceptions, failed requests). */
export function watchPage(page: Page): string[] {
  const errors: string[] = [];
  page.on("console", (msg) => {
    if (msg.type() === "error") errors.push(`console: ${msg.text()}`);
  });
  page.on("pageerror", (err) => errors.push(`pageerror: ${err.message}`));
  page.on("requestfailed", (req) => {
    const failure = req.failure()?.errorText ?? "";
    // Aborted fetches are expected when components unmount during navigation.
    if (failure.includes("ERR_ABORTED") || failure.includes("ERR_NETWORK_IO_SUSPENDED")) return;
    errors.push(`requestfailed: ${req.method()} ${req.url()} (${failure})`);
  });
  return errors;
}

/** Measure horizontal document overflow (px). Must be <= 1 for a clean layout. */
export async function horizontalOverflow(page: Page): Promise<number> {
  return page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
}
