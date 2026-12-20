import { describe, expect, it } from "vitest";
import { bytes, dayToIso, duration } from "./format";

describe("format", () => {
  it("duration", () => {
    expect(duration(null)).toBe("–");
    expect(duration(7)).toBe("7 min");
    expect(duration(65)).toBe("1 h 05 min");
  });
  it("bytes", () => {
    expect(bytes(512)).toBe("512 B");
    expect(bytes(1536)).toBe("1.5 KB");
    expect(bytes(300 * 1024 * 1024)).toBe("300 MB");
  });
  it("dayToIso", () => {
    expect(dayToIso("20261220")).toBe("2026-12-20");
  });
});
