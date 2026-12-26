import { describe, expect, it } from "vitest";
import {
  asArray,
  asRecord,
  fmtBytes,
  fmtCell,
  fmtNum,
  fmtRatio,
  fmtTime,
  isNil,
  pct,
  qs,
  riskColor,
  severityColor,
  sourceLabel,
  titleCase,
  verdictTone,
  timeAgo,
} from "./format";

describe("isNil", () => {
  it("treats null, undefined and NaN as missing", () => {
    expect(isNil(null)).toBe(true);
    expect(isNil(undefined)).toBe(true);
    expect(isNil(Number.NaN)).toBe(true);
    expect(isNil(0)).toBe(false);
    expect(isNil("")).toBe(false);
  });
});

describe("number formatting", () => {
  it("formats ratios as percentages and hides missing values", () => {
    expect(fmtRatio(0.9534)).toBe("95.3%");
    expect(fmtRatio(null)).toBe("—");
    expect(fmtRatio(Number.POSITIVE_INFINITY)).toBe("—");
  });

  it("formats bytes across units", () => {
    expect(fmtBytes(512)).toBe("512 B");
    expect(fmtBytes(2048)).toBe("2.0 KB");
    expect(fmtBytes(5 * 1024 * 1024)).toBe("5.00 MB");
    expect(fmtBytes(undefined)).toBe("—");
  });

  it("formats numbers and guards non-finite values", () => {
    expect(fmtNum(1234.5, 1)).toContain("1,234.5");
    expect(fmtNum(Number.NaN)).toBe("—");
  });

  it("computes percentages safely", () => {
    expect(pct(1, 4)).toBe(25);
    expect(pct(3, 0)).toBe(0);
  });
});

describe("time formatting", () => {
  it("formats ISO timestamps and rejects empty input", () => {
    expect(fmtTime(null)).toBe("—");
    expect(fmtTime("2026-01-02T03:04:05Z")).toMatch(/^\d{2}:\d{2}:\d{2}$/);
  });

  it("accepts both ISO strings and epoch milliseconds for timeAgo", () => {
    const now = Date.UTC(2026, 0, 1, 12, 0, 0);
    expect(timeAgo(new Date(now - 10_000).toISOString(), now)).toBe("10s ago");
    expect(timeAgo(now - 10_000, now)).toBe("10s ago");
    expect(timeAgo(null, now)).toBe("—");
    expect(timeAgo(now + 1000, now)).toBe("just now");
  });
});

describe("labels and tones", () => {
  it("title-cases identifiers", () => {
    expect(titleCase("port_scan")).toBe("Port Scan");
    expect(titleCase("suspicious-activity")).toBe("Suspicious Activity");
    expect(titleCase(null)).toBe("");
  });

  it("maps data source keys to readable labels", () => {
    expect(sourceLabel("live_capture")).toBe("Live capture");
    expect(sourceLabel("synthetic_simulation")).toBe("Synthetic simulation");
    expect(sourceLabel("custom_source")).toBe("Custom Source");
    expect(sourceLabel(null)).toBe("—");
  });

  it("returns fallback tones for unknown values", () => {
    expect(verdictTone("malicious")).toContain("rose");
    expect(verdictTone("unknown")).toContain("border-line");
    expect(severityColor("critical")).toBe("#fb7185");
    expect(severityColor("unknown")).toBe("#64748b");
  });
});

describe("riskColor", () => {
  it("follows the default severity bands and accepts custom thresholds", () => {
    expect(riskColor(10)).toBe("#22c55e");
    expect(riskColor(30)).toBe("#38bdf8");
    expect(riskColor(55)).toBe("#f59e0b");
    expect(riskColor(75)).toBe("#fb923c");
    expect(riskColor(90)).toBe("#f43f5e");
    expect(riskColor(30, { low: 20, medium: 25, high: 60, critical: 90 })).toBe("#f59e0b");
  });
});

describe("cell formatting", () => {
  it("renders missing, boolean, object and non-finite values safely", () => {
    expect(fmtCell(null)).toBe("—");
    expect(fmtCell(Number.POSITIVE_INFINITY)).toBe("—");
    expect(fmtCell(true)).toBe("yes");
    expect(fmtCell({ a: 1 })).toBe('{"a":1}');
    expect(fmtCell(2)).toBe("2");
  });
});

describe("shape helpers", () => {
  it("coerces non-objects to empty records and non-arrays to empty arrays", () => {
    expect(asRecord({ a: 1 })).toEqual({ a: 1 });
    expect(asRecord([1, 2])).toEqual({});
    expect(asRecord(null)).toEqual({});
    expect(asArray([1, 2])).toEqual([1, 2]);
    expect(asArray(undefined)).toEqual([]);
  });

  it("builds query strings and skips empty values", () => {
    expect(qs({ a: 1, b: "", c: null, d: undefined, e: false })).toBe("?a=1&e=false");
    expect(qs({})).toBe("");
  });
});
