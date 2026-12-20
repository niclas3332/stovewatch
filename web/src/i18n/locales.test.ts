import { describe, expect, it } from "vitest";
import de from "./locales/de/common.json";
import en from "./locales/en/common.json";

function keys(obj: Record<string, unknown>, prefix = ""): string[] {
  return Object.entries(obj).flatMap(([k, v]) =>
    v && typeof v === "object" ? keys(v as Record<string, unknown>, `${prefix}${k}.`) : [`${prefix}${k}`],
  );
}

describe("locales", () => {
  it("de and en have the same keys", () => {
    expect(keys(de).sort()).toEqual(keys(en).sort());
  });
});
