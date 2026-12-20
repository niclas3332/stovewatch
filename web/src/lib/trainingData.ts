// Helpers of the training data page (GET /api/ml/samples): filters as a query, pictures grouped by element, the
// rows of the virtual list, lamp names as in the setup (L1, L2, ...).
import type { ConfirmItem, MlSample, SetupLamp } from "./api";

export type SampleFilters = {
  element: string; // "" = all
  label: string;
  source: string;
  light: string;
  doubt: boolean; // only pictures the active model's test read wrong
  showExcluded: boolean; // removed pictures too
};

export const NO_FILTERS: SampleFilters = { element: "", label: "", source: "", light: "", doubt: false, showExcluded: false };

/** Query string of GET /api/ml/samples for these filters and one page. */
export function sampleQuery(f: SampleFilters, offset: number, limit: number): string {
  const q = new URLSearchParams();
  if (f.element) q.set("element", f.element);
  if (f.element && f.label) q.set("label", f.label); // a value only means something for one element
  if (f.source) q.set("source", f.source);
  if (f.light) q.set("light", f.light);
  if (f.doubt) q.set("doubt", "true");
  q.set("excluded", f.showExcluded ? "all" : "no");
  q.set("offset", String(offset));
  q.set("limit", String(limit));
  return q.toString();
}

/** Knobs first, then lamps, the oven light, covered knobs; by name inside. */
export function elementRank(element: string): number {
  return element.startsWith("knob:") ? 0 : element.startsWith("lamp:") ? 1 : element === "window" ? 2 : 3;
}

export function sortElements(elements: string[]): string[] {
  return [...elements].sort((a, b) => elementRank(a) - elementRank(b) || a.localeCompare(b, undefined, { numeric: true }));
}

/** Pictures grouped by element (element order), each group newest first as they came. */
export function groupByElement(items: MlSample[]): [string, MlSample[]][] {
  const groups = new Map<string, MlSample[]>();
  for (const s of items) {
    const list = groups.get(s.element);
    if (list) list.push(s);
    else groups.set(s.element, [s]);
  }
  return sortElements([...groups.keys()]).map((e) => [e, groups.get(e)!]);
}

export type Row = { kind: "head"; element: string } | { kind: "cards"; element: string; items: MlSample[] };

/** Rows of the virtual list: a heading per element, then its pictures `perRow` at a time. */
export function buildRows(groups: [string, MlSample[]][], perRow: number): Row[] {
  const n = Math.max(1, perRow);
  const rows: Row[] = [];
  for (const [element, items] of groups) {
    rows.push({ kind: "head", element });
    for (let i = 0; i < items.length; i += n) rows.push({ kind: "cards", element, items: items.slice(i, i + n) });
  }
  return rows;
}

/** Cards per row for a list this wide (px): at least 2 on a phone, cards of about 170 px. */
export function cardsPerRow(width: number): number {
  return Math.max(2, Math.min(8, Math.floor((width + 12) / 182)));
}

/** Lamp name -> "L<n>" as numbered on the setup page (position in the setup's lamp list). */
export function lampShortNames(lamps: SetupLamp[] | undefined): Record<string, number> {
  const out: Record<string, number> = {};
  (lamps ?? []).forEach((l, i) => {
    if (l.name) out[l.name] = i + 1;
  });
  return out;
}

/** Pictures in the counts of the filters: per element the sum, and per element and value. */
export function totals(counts: Record<string, Record<string, number>>): Record<string, number> {
  return Object.fromEntries(Object.entries(counts).map(([e, per]) => [e, Object.values(per).reduce((a, b) => a + b, 0)]));
}

/** Add or remove one id (selection for removing several pictures at once). */
export function toggled(selected: ReadonlySet<number>, id: number): Set<number> {
  const next = new Set(selected);
  if (next.has(id)) next.delete(id);
  else next.add(id);
  return next;
}

/** What the bulk action does with the selected pictures: restore if every one is removed, else remove. */
export function bulkAction(items: MlSample[], selected: ReadonlySet<number>): "remove" | "restore" {
  const picked = items.filter((s) => selected.has(s.id));
  return picked.length > 0 && picked.every((s) => s.excluded) ? "restore" : "remove";
}

/** element -> label of the preview, sent back as "expect" so only what the page showed gets saved. */
export function expectOf(saved: ConfirmItem[]): Record<string, string> {
  return Object.fromEntries(saved.filter((s) => s.label != null).map((s) => [s.element, s.label as string]));
}
