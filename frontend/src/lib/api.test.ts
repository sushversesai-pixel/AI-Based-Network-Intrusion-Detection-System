import { describe, expect, it } from "vitest";
import { ApiError, errorMessage } from "./api";

describe("ApiError and errorMessage", () => {
  it("exposes the HTTP status and message", () => {
    const err = new ApiError(401, "Authentication required. Sign in again.");
    expect(err.name).toBe("ApiError");
    expect(err.status).toBe(401);
    expect(err.message).toBe("Authentication required. Sign in again.");
    expect(errorMessage(err)).toBe("Authentication required. Sign in again.");
  });

  it("falls back to Error messages and string conversion", () => {
    expect(errorMessage(new Error("boom"))).toBe("boom");
    expect(errorMessage("plain problem")).toBe("plain problem");
    expect(errorMessage(undefined)).toBe("Unknown error");
  });
});
