// Small fetch wrapper for the stovewatch API. A 401 means the session is gone: the app shows the login.

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

export const UNAUTHORIZED_EVENT = "stovewatch:unauthorized";

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    credentials: "same-origin",
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });
  if (res.status === 401 && path !== "/api/login") window.dispatchEvent(new Event(UNAUTHORIZED_EVENT));
  if (!res.ok) {
    let message = res.statusText;
    try {
      const body = await res.json();
      message = body.detail ?? body.error ?? message;
    } catch {
      // not JSON
    }
    throw new ApiError(res.status, message);
  }
  return (await res.json()) as T;
}

export type KnobInfo = {
  state?: string;
  level?: string | null;
  angle?: number | null;
  mark_depth?: number | null;
};

export type HobSummary = {
  on: boolean | null;
  since: string | null;
  minutes: number | null;
  held: boolean;
  last_seen: string | null;
  level: string | null;
  levels: Record<string, string | null>;
  level_since: Record<string, string>;
};

export type OvenSummary = {
  on: boolean | null;
  since: string | null;
  minutes: number | null;
  held: boolean;
  last_seen: string | null;
  temp: string | null;
  mode: string | null;
  temp_since: string | null;
  mode_since: string | null;
};

export type Status = {
  time: string;
  mode: string | null;
  camera: string;
  camera_offline: boolean;
  stove_visible: boolean | null;
  person: boolean | null;
  issues: string[];
  fast?: boolean;
  hob: HobSummary;
  oven: OvenSummary;
  knobs?: Record<string, KnobInfo>;
  lamps?: Record<string, { on: boolean | null; peak?: number; contrast?: number }>; // indicator lamps by name
  oven_window?: { lit: boolean | null; brightness?: number; ratio?: number }; // oven light through the glass
};

export type HistoryEvent = {
  time: string;
  event: string;
  knob?: string;
  from?: string;
  to?: string;
  since?: string;
  minutes?: number;
  photo?: string | null; // full frame saved by this check (captures/<day>/<file>)
  doubtful?: boolean; // part of a false detection (light seen, every knob at 0)
  wrong?: boolean; // marked as wrong by the user
  why?: string[]; // on/off: signals behind it ("lamp", "window", "knob:<name>:<level>", "notch:<name>", "lamp_off", ...)
};

export type Session = {
  part: "hob" | "oven";
  start: string | null;
  end: string | null;
  minutes: number | null;
  changes: HistoryEvent[];
  start_photo?: string | null;
  end_photo?: string | null;
  doubtful?: boolean; // false detection: the knobs were read at 0 during the whole session
};

/** Labels for a whole run (history page); fill in every cooking photo of the run. */
/** Corrected values and cookware of one history moment (applies until the next one). */
export type MomentLabel = { fix: Fix; plates: Plates };

/** Picture for a history moment: a cooking photo or a saved full frame. */
export type MomentPicture = { kind: "cooking" | "frame"; day: string; file: string; time: string; person: boolean | null; clear: boolean };

/** The events of one check and how the stove stood afterwards. */
export type HistoryMoment = {
  start: string;
  end: string | null; // next moment that counts
  events: (HistoryEvent & { hidden: boolean })[];
  counts: boolean; // false: every event is hidden (marked wrong / false detection)
  state: {
    hob_on: boolean | null;
    oven_on: boolean | null;
    levels: Record<string, string>; // knob -> level
    oven_temp: string | null;
    oven_mode: string | null;
  };
  label: MomentLabel | null; // own label
  plates: Plates; // cookware in effect (own or carried over)
  picture: MomentPicture | null;
  frame: string | null; // full frame of the check itself
};

export type History = {
  day?: string;
  days: string[];
  sessions?: Session[];
  events?: HistoryEvent[];
  moments?: HistoryMoment[]; // newest first
};

export type CookingDay = { day: string; count: number; labeled: number };

/** Cooking photos of one run (overlapping hob/oven sessions); files oldest first. */
export type CookingSession = {
  start: string;
  end: string | null;
  parts: ("hob" | "oven")[];
  doubtful: boolean;
  files: string[];
};

export type CookingPhoto = {
  file: string;
  time: string;
  mode: string | null;
  hob_on: boolean | null;
  hob_levels: Record<string, string | null>;
  oven_on: boolean | null;
  oven_temp: string | null;
  oven_mode: string | null;
  held: boolean;
  person: boolean | null;
  issues: string[];
  label: string | null;
  plates: Plates;
  fix: Fix;
  from_history?: boolean; // values labelled in the history fill in
};

/** Corrected settings of one photo; missing keys = the detected value is right. */
export type Fix = { levels?: Partial<Record<PlateName, string>>; oven_temp?: string; oven_mode?: string };

/** What stands on a plate and how it looks; both optional. */
export type PlateEntry = { vessel?: string; state?: string };
export type Plates = Partial<Record<PlateName, PlateEntry>>;
export type PlateName = "front_left" | "back_left" | "back_right" | "front_right";

/** Fixed facts about the stove (GET /api/stove). */
export type Stove = {
  plates: Record<string, PlateName>;
  vessels: string[];
  labels: string[];
  settings: { hob?: string[]; oven_temp?: string[]; oven_mode?: string[] }; // possible knob positions
  dials: { hob?: [number, string][]; oven_temp?: [number, string][]; oven_mode?: [number, string][] }; // angle, label
  lamps?: Record<string, { parts: ("hob" | "oven")[]; shows: "on" | "heating" }>; // indicator lamps of the panel
  oven_window?: { shows: "on" | "heating" } | null; // oven light through the glass; null: not watched
};

export type Diagnostics = {
  uptime_s: number;
  check: {
    time?: string;
    mode?: string | null;
    camera?: string;
    camera_offline?: boolean;
    stove_visible?: boolean | null;
    panel_score?: number;
    shift?: [number, number];
    issues?: string[];
    lamps?: Record<string, { on: boolean | null; peak?: number; contrast?: number }>;
    oven_window?: { lit: boolean; brightness: number; ratio: number };
    knobs?: Record<string, KnobInfo>;
    person?: boolean | null;
    fast?: boolean;
    failures?: number;
    error?: string;
  };
  calibration: { layout_shift: [number, number]; knobs: { name: string; kind: string; mark_deg: number | null }[] };
  storage: {
    captures_bytes: number;
    captures_files: number;
    by_kind: Record<string, number>;
    disk_free_bytes: number;
    disk_total_bytes: number;
    measured: string;
  };
};

/** Learning phase (GET /api/learn): knobs, the running run and what the camera sees right now. */
export type LearnKnob = {
  name: string;
  type: "plate" | "temperature" | "mode";
  positions: string[];
  angles: number[]; // current table
  learned: string | null; // time the table was learned, null: from layout.toml
  readable: boolean; // painted line found at calibration
};

export type LearnRun = {
  id: string;
  knob: string;
  positions: string[];
  old: (number | null)[];
  angles: (number | null)[];
  skipped: boolean[];
  index: number;
  started: string;
  done: boolean;
  result: { angles: (number | null)[]; problems: ("missing" | "order" | "close")[] } | null;
};

export type LearnState = {
  knobs: LearnKnob[];
  plates: Record<string, PlateName>;
  run: LearnRun | null;
  live: { time?: string; angle?: number | null; level?: string | null; reason?: string | null };
  hold: { reads: number; needed: number };
};
