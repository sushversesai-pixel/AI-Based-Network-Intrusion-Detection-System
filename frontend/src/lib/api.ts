/** Typed fetch wrapper for the NIDS Sentinel REST API.
 *
 * - Adds the JWT bearer token from localStorage.
 * - Normalises FastAPI error payloads ({detail: string | {message, code, ...}}).
 * - Emits an "unauthorized" event on 401 so the app returns to the login screen.
 * - Downloads are done with fetch + blob so the Authorization header is sent
 *   (plain <a href> links cannot attach the bearer token).
 */
export const API_BASE: string = (import.meta.env.VITE_API_BASE as string | undefined) || "/api/v1";

const TOKEN_KEY = "nids_token";
const TOKEN_EVENT = "nids-auth-changed";

export function getToken(): string | null {
  try {
    return localStorage.getItem(TOKEN_KEY);
  } catch {
    return null;
  }
}

export function setToken(token: string | null): void {
  try {
    if (token) localStorage.setItem(TOKEN_KEY, token);
    else localStorage.removeItem(TOKEN_KEY);
  } catch {
    /* storage unavailable (private mode) - session stays in memory only */
  }
  window.dispatchEvent(new CustomEvent(TOKEN_EVENT));
}

export function onTokenChange(cb: () => void): () => void {
  window.addEventListener(TOKEN_EVENT, cb);
  window.addEventListener("storage", cb);
  return () => {
    window.removeEventListener(TOKEN_EVENT, cb);
    window.removeEventListener("storage", cb);
  };
}

export class ApiError extends Error {
  status: number;
  detail: unknown;
  code: string | null;
  capture: any;
  errors: Array<{ field: string; message: string }>;

  constructor(status: number, message: string, detail?: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.code = null;
    this.capture = null;
    this.errors = [];
  }
}

export function errorMessage(err: unknown): string {
  if (err instanceof ApiError) return err.message;
  if (err instanceof Error) return err.message;
  return String(err ?? "Unknown error");
}

function describeDetail(detail: unknown): string {
  if (typeof detail === "string") return detail;
  if (detail && typeof detail === "object") {
    const d = detail as Record<string, unknown>;
    if (typeof d.message === "string") return d.message;
    if (Array.isArray(d.errors) && d.errors.length) {
      const first = d.errors[0] as Record<string, unknown>;
      return `${String(first.field ?? "request")}: ${String(first.message ?? "invalid")}`;
    }
    if (typeof d.msg === "string") return d.msg;
  }
  if (Array.isArray(detail) && detail.length) {
    // Raw FastAPI validation list (normally already normalised by the backend).
    const first = detail[0] as Record<string, unknown>;
    if (first && typeof first.msg === "string") return first.msg;
  }
  return "";
}

export type QueryValue = string | number | boolean | null | undefined;

export interface RequestOptions {
  method?: "GET" | "POST" | "PATCH" | "DELETE" | "PUT";
  params?: Record<string, QueryValue>;
  /** JSON body. Mutually exclusive with formData. */
  body?: unknown;
  formData?: FormData;
  signal?: AbortSignal;
  /** Skip the automatic unauthorized redirect (used by auth endpoints). */
  anonymous?: boolean;
}

function buildUrl(path: string, params?: Record<string, QueryValue>): string {
  const base = path.startsWith("http") ? path : `${API_BASE}${path.startsWith("/") ? path : `/${path}`}`;
  if (!params) return base;
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v === null || v === undefined || v === "") continue;
    sp.set(k, String(v));
  }
  const s = sp.toString();
  return s ? `${base}${base.includes("?") ? "&" : "?"}${s}` : base;
}

async function parseError(resp: Response): Promise<ApiError> {
  let payload: any = null;
  try {
    const text = await resp.text();
    payload = text ? JSON.parse(text) : null;
  } catch {
    payload = null;
  }
  const detail = payload?.detail ?? payload ?? `HTTP ${resp.status}`;
  let message = describeDetail(detail);
  if (!message) {
    if (resp.status === 401) message = "Authentication required. Sign in again.";
    else if (resp.status === 403) message = "You do not have permission for this action.";
    else if (resp.status === 404) message = "Not found.";
    else if (resp.status === 409) message = "Conflict.";
    else if (resp.status === 413) message = "File is too large.";
    else if (resp.status === 422) message = "Invalid request.";
    else if (resp.status >= 500) message = "The server could not complete the request.";
    else message = `Request failed (HTTP ${resp.status}).`;
  }
  const err = new ApiError(resp.status, message, detail);
  if (detail && typeof detail === "object") {
    const d = detail as Record<string, any>;
    err.code = typeof d.code === "string" ? d.code : null;
    err.capture = d.capture ?? null;
  }
  if (Array.isArray(payload?.errors)) err.errors = payload.errors;
  return err;
}

export async function api<T = any>(path: string, options: RequestOptions = {}): Promise<T> {
  const { method = "GET", params, body, formData, signal, anonymous } = options;
  const headers: Record<string, string> = { Accept: "application/json" };
  const token = getToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  let payload: BodyInit | undefined;
  if (formData) {
    payload = formData;
  } else if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    payload = JSON.stringify(body);
  }
  let resp: Response;
  try {
    resp = await fetch(buildUrl(path, params), { method, headers, body: payload, signal });
  } catch (err) {
    if ((err as Error)?.name === "AbortError") throw err;
    throw new ApiError(0, "Cannot reach the NIDS Sentinel backend. Is it running on http://127.0.0.1:8000 ?");
  }
  if (resp.status === 401 && !anonymous) {
    // Only clear the token when the request actually carried one: a failed
    // login (no token) should not wipe an existing session.
    if (token) setToken(null);
  }
  if (!resp.ok) throw await parseError(resp);
  if (resp.status === 204) return undefined as T;
  const contentType = resp.headers.get("content-type") || "";
  if (contentType.includes("application/json")) return (await resp.json()) as T;
  return (await resp.text()) as unknown as T;
}

// ---------------------------------------------------------------------------
// File helpers
// ---------------------------------------------------------------------------
function filenameFromDisposition(header: string | null, fallback: string): string {
  if (!header) return fallback;
  const star = /filename\*=(?:UTF-8'')?([^;]+)/i.exec(header);
  if (star?.[1]) {
    try {
      return decodeURIComponent(star[1].trim().replace(/^"|"$/g, ""));
    } catch {
      /* fall through */
    }
  }
  const plain = /filename="?([^";]+)"?/i.exec(header);
  return plain?.[1]?.trim() || fallback;
}

/** Fetch a protected file with the bearer token and return it as a Blob. */
export async function apiBlob(path: string, params?: Record<string, QueryValue>): Promise<{ blob: Blob; filename: string; contentType: string }> {
  const headers: Record<string, string> = {};
  const token = getToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  let resp: Response;
  try {
    resp = await fetch(buildUrl(path, params), { headers });
  } catch {
    throw new ApiError(0, "Cannot reach the NIDS Sentinel backend.");
  }
  if (resp.status === 401) {
    if (token) setToken(null);
  }
  if (!resp.ok) throw await parseError(resp);
  const blob = await resp.blob();
  return {
    blob,
    filename: filenameFromDisposition(resp.headers.get("content-disposition"), "download"),
    contentType: resp.headers.get("content-type") || blob.type || "application/octet-stream",
  };
}

/** Save a protected endpoint's response through a temporary anchor element. */
export async function downloadFromApi(path: string, params?: Record<string, QueryValue>, fallbackName = "download"): Promise<void> {
  const { blob, filename } = await apiBlob(path, params);
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename || fallbackName;
  document.body.appendChild(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 4000);
}

export function eventsUrl(token: string): string {
  const base = API_BASE.startsWith("http") ? API_BASE : `${window.location.origin}${API_BASE}`;
  return `${base}/events?token=${encodeURIComponent(token)}`;
}
