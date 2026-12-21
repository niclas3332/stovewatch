// Small fetch wrapper for the stovewatch API. A 401 means the session is gone: the app shows the login.

/** code + params: machine-readable reason (setup page: translated, leads to the step to fix), if the API sent one. */
export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
    public code: string | null = null,
    public params: Record<string, string | number> = {},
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
    let code: string | null = null;
    let params: Record<string, string | number> = {};
    try {
      const body = await res.json();
      message = typeof body.detail === "string" ? body.detail : body.error ?? message;
      if (typeof body.code === "string") code = body.code;
      if (body.params && typeof body.params === "object") params = body.params;
    } catch {
      // not JSON
    }
    throw new ApiError(res.status, message, code, params);
  }
  return (await res.json()) as T;
}

/** What a trained model read in this check (ml.py Reader). reliable: tested in this light and confident. */
export type MlReading = {
  label: string;
  confidence: number;
  reliable: boolean;
  light: string | null;
  fresh?: boolean;
  level?: string;
  angle?: number | null;
  covered?: MlReading;
  tested?: number; // test pictures of the model in this light
  why_not?: "few_tests" | "one_position" | "light_failed" | "low_confidence" | null; // backend: why it does not count
  tested_kinds?: number | null; // different true positions among them (one only: does not count)
  light_ok?: boolean; // tested often enough in this light and right often enough there
  threshold?: number | null; // confidence from which its readings count in this light
};

/** The rules behind the readings (GET /api/status "rules"). */
export type ReadingRules = { line_min_light: number; line_min_depth: number; ml_min_tested: number; ml_target: number };

export type KnobInfo = {
  state?: string;
  level?: string | null;
  angle?: number | null;
  mark_depth?: number | null;
  line_depth?: number | null; // contrast of the line on the knob, also when too weak to count
  present?: boolean | null; // false: not seen as a round knob (covered)
  skin?: number | null;
  person?: boolean; // inside a person's box
  row_covered?: boolean; // another knob of its row is covered: no level
  level_by?: "ml" | "line"; // where the level comes from
  line_level?: string | null; // painted-line reading that was not used (model won, or too dark)
  too_dark?: boolean; // panel too dark for the painted line
  disagree?: boolean; // the model sees another position than the line: neither counts
  overruled?: "light_off"; // read "on", but every light that shows the part on is clearly dark: no level
  covered_by?: "ml";
  ml?: MlReading;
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
  setup_needed?: boolean; // new installation: nothing marked yet, the service waits for the setup page
  time: string;
  mode: string | null;
  camera: string;
  camera_offline: boolean;
  ir_mode?: string | null; // IR cut filter mode of the camera over ONVIF ("OFF" = colour, "AUTO"); null: no ONVIF
  stove_visible: boolean | null;
  person: boolean | null;
  issues: string[];
  fast?: boolean;
  hob: HobSummary;
  oven: OvenSummary;
  knobs?: Record<string, KnobInfo>;
  lamps?: Record<string, { on: boolean | null; peak?: number; contrast?: number; ml?: MlReading }>; // indicator lamps by name
  oven_window?: { lit: boolean | null; brightness?: number; ratio?: number; ml?: MlReading }; // oven light through the glass
  light?: number | null; // mean brightness of the panel (dark < 35 < medium < 65 < bright < 110 < very_bright)
  rules?: ReadingRules;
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
  why?: string[]; // on/off: signals behind it ("lamp", "window", "knob:<name>:<level>", "lamp_off"; "notch:<name>" only in old events, ...)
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

/** Picture for a history moment: a cooking photo or a saved full frame. confirm: the frame of the check that
 * confirmed the change (the picture the decision was made on). */
export type MomentPicture = {
  kind: "cooking" | "frame";
  day: string;
  file: string;
  time: string;
  person: boolean | null;
  clear: boolean;
  confirm?: boolean;
};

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
  values?: "picture" | "history"; // picture: the values were read in this photo; history: the tracker's (may differ)
  tracked?: Pick<CookingPhoto, "hob_on" | "hob_levels" | "oven_on" | "oven_temp" | "oven_mode">;
};

/** Corrected settings of one photo; missing keys = the detected value is right. */
export type Fix = { levels?: Partial<Record<PlateName, string>>; oven_temp?: string; oven_mode?: string };

/** What stands on a plate and how it looks; both optional. */
export type PlateEntry = { vessel?: string; state?: string };
export type Plates = Partial<Record<PlateName, PlateEntry>>;
export type PlateName =
  | "front_left" | "back_left" | "back_right" | "front_right" | "middle" | "front" | "back" | "left" | "right";

/** Fixed facts about the stove (GET /api/stove). */
export type Stove = {
  plates: Record<string, PlateName>;
  knobs: Record<string, { type: KnobType; off: string | null }>; // every knob: what it sets, its off position
  oven_knobs: { oven_temp?: string; oven_mode?: string }; // knob name of each oven setting the stove has
  vessels: string[];
  labels: string[];
  settings: { hob?: string[]; oven_temp?: string[]; oven_mode?: string[] }; // possible knob positions
  dials: { hob?: [number, string][]; oven_temp?: [number, string][]; oven_mode?: [number, string][] }; // angle, label
  lamps?: Record<string, { parts: ("hob" | "oven")[]; shows: "on" | "heating" }>; // indicator lamps of the panel
  oven_window?: { shows: "on" | "heating" } | null; // oven light through the glass; null: not watched
};

/** Optional add-on (GET /api/plugins): text = state, error or the missing setting. */
export type PluginInfo = { name: string; enabled: boolean; ok: boolean; text: string };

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

/** Light during a learning step: picture mode, brightness of the panel (dark < 35 < medium < 65 < bright < 110 <
 * very_bright) and the IR mode of the camera (ONVIF, if set up). */
export type LearnLight = { mode: string; panel: number | null; text: string | null; ir: string | null };
/** Light of a whole run: median brightness, the picture modes and IR modes seen. */
export type RunLight = { panel: number | null; text: string | null; modes: string[]; ir: string[] };

/** Learning phase (GET /api/learn): knobs, the running run and what the camera sees right now. */
export type LearnKnob = {
  name: string;
  type: "plate" | "temperature" | "mode";
  positions: string[];
  angles: number[]; // current table
  learned: string | null; // time of the last applied run, null: table from layout.toml
  runs: { run: string; time: string; light: RunLight | null }[]; // applied runs, the table is their mean
  saved_runs: number; // run folders with pictures (also discarded runs): "view learned data"
  readable: boolean; // painted line found at calibration
};

export type LearnRun = {
  id: string;
  knob: string;
  positions: string[];
  old: (number | null)[];
  angles: (number | null)[];
  skipped: boolean[];
  light: (LearnLight | null)[];
  index: number;
  started: string;
  done: boolean;
  result: {
    angles: (number | null)[]; // new table: mean over all runs incl. this one
    this: (number | null)[]; // this run (skipped: null)
    spread: (number | null)[]; // largest distance of one run from the mean
    runs: number;
    light: RunLight | null;
    problems: ("missing" | "order" | "close")[];
  } | null;
};

/** Everything learned for one knob (GET /api/learn/data?knob=): runs newest first with their crop pictures
 * (GET /api/learn/image/<run>/<step>/<file>). */
export type LearnedStep = {
  index: number;
  label: string;
  angle: number | null; // angle saved in this run (null: skipped or unknown)
  skipped: boolean;
  light: LearnLight | null;
  step: string | null; // folder of the crops
  images: string[];
};
export type LearnedRun = {
  run: string;
  time: string | null;
  applied: boolean | null; // false: discarded; null: older run without run.json
  in_table: boolean; // part of the table in use
  light: RunLight | null;
  fits: boolean; // positions match the knob's positions today
  steps: LearnedStep[];
};
export type LearnedData = { knob: string; positions: string[]; table: (number | null)[]; runs: LearnedRun[] };

export type LearnState = {
  knobs: LearnKnob[];
  plates: Record<string, PlateName>;
  run: LearnRun | null;
  live: { time?: string; angle?: number | null; level?: string | null; reason?: string | null; light?: LearnLight };
  hold: { reads: number; needed: number };
};

/** Setup (GET /api/setup): the stove marked on a still picture. Positions are fractions of the picture
 * (x of the width, y of the height, radius of the width). */
export type Rel = [number, number];
export type RelRect = [number, number, number, number];
export type KnobType = "plate" | "temperature" | "mode";
export type LampShows = "on" | "heating" | "always";
export type SetupKnob = { name: string | null; type: KnobType; positions: string[]; plate: string | null; center: Rel; r: number };
/** r: radius as a fraction of the picture width (missing in drafts from before lamps had a size). */
export type SetupLamp = { name: string | null; pos: Rel; parts: ("hob" | "oven")[]; shows: LampShows; r?: number };
export type StoveSetup = {
  version?: number;
  stove: RelRect | null; // the whole stove (hob with room above, panel, oven); null: not marked yet (new installation)
  panel: RelRect | null; // null: not marked yet
  knobs: SetupKnob[];
  lamps: SetupLamp[];
  oven_window: { rect: RelRect; shows: "on" | "heating" } | null;
};
export type SetupState = {
  setup: StoveSetup;
  setup_id: number | null; // the active setup (null: new installation)
  frame_size: [number, number];
  knobs: Record<string, { learned: boolean; samples: number }>; // knobs with learned data, by name
  learning: boolean; // a learning run is going on: applying waits
  picture: { time: string; size: [number, number]; mode: string } | null;
  choices: { knob_types: KnobType[]; plates: string[]; lamp_shows: LampShows[]; window_shows: string[]; parts: string[] };
  can_apply: boolean;
};
export type SetupPicture = { time: string; size: [number, number]; mode: string };
/** Dry run / apply: which knob keeps its learned data (same spot, same positions) and which is new. */
export type SetupReport = {
  setup: StoveSetup;
  knobs: { name: string; carried: boolean; learned: boolean; samples: number }[];
  dropped: string[];
  reference?: string;
};

/** Test result of a model in one light (or picture mode): reliable = readings there count. */
export type MlBucket = { n: number; kinds?: number; accuracy: number; threshold: number | null; coverage: number; reliable: boolean };
export type MlMetrics = {
  n: number;
  accuracy: number | null;
  pm1: number | null; // right within one position
  optimistic: boolean; // test pictures are near copies of training pictures (one learning run)
  buckets: Record<string, MlBucket>; // dark / medium / bright / very_bright / ir / unknown
  labels?: Record<string, number>;
  classes?: string[];
  reason?: string;
  seconds?: number;
};
/** One element of GET /api/ml: "knob:<name>", "lamp:<name>", "window", "covered:<knob>". */
export type MlElement = {
  element: string;
  in_setup: boolean;
  labels: string[];
  samples: Record<string, number>; // label -> pictures in use
  sources: Record<string, number>; // learn / correction / import -> pictures
  missing: string | null; // why there is not enough to train on (null: enough)
  active: { id: number; created: string; samples: number; metrics: MlMetrics } | null;
  last: { id: number; created: string; samples: number; active: boolean; reason: string | null } | null;
};
export type MlTrainingRun = {
  started: string | null;
  reasons: string[];
  ok?: boolean;
  seconds?: number;
  error?: string;
  reports?: { element: string; skipped?: string; active?: boolean; reason?: string }[];
};
export type MlTraining = {
  due_in_s: number | null; // starts in this many seconds (null: nothing planned)
  reasons: string[];
  running: { started: string; reasons: string[] } | null;
  last: MlTrainingRun | null;
};
export type MlState =
  | { enabled: false }
  | {
      enabled: true;
      backbone: { name: string; ready: boolean };
      loaded: string[]; // elements whose model the watch loop uses
      reader: { embedded: number; reused: number; last_ms: number | null; errors: number; error: string | null };
      training: MlTraining;
      elements: MlElement[];
      limits: { target_accuracy: number; min_bucket_pictures: number; min_samples: number; min_per_class: number };
    };

/** Answer of PUT /api/history/label: training pictures cut from the moment's frame (null: ML off). */
export type LearnedFromFix = { frame: string; added: string[]; skipped: Record<string, string> } | null;

/** Answer of POST /api/ml/confirm and /api/history/confirm ("✓ correct"): training pictures saved with the read
 * value (source "confirmed") and the parts left out with the reason. */
export type ConfirmItem = {
  element: string;
  label: string | null;
  why?: string;
  sample?: number;
  by_model?: boolean; // value from the model, not tested in this light yet: the person checks it by looking
};
export type ConfirmResult = {
  dry_run?: boolean; // only what would be saved
  saved: ConfirmItem[];
  skipped: ConfirmItem[];
  training: MlTraining | null;
  light?: string | null;
  frame?: string | null;
};

/** One training picture (GET /api/ml/samples). doubt: the active model's test read it wrong; model: what it read
 * ([label, confidence], null if not stored). */
export type MlSample = {
  id: number;
  element: string;
  label: string;
  source: string;
  created: string;
  light: string; // dark / medium / bright / very_bright / ir / unknown
  panel: number | null;
  run: string | null;
  excluded: boolean;
  has_frame: boolean;
  image: string;
  doubt: boolean;
  model: [string, number] | null;
};
export type MlSamples = {
  items: MlSample[];
  total: number;
  next: number | null; // offset of the next page
  counts: Record<string, Record<string, number>>; // element -> label -> pictures (filters but element and label)
  elements: Record<string, { labels: string[]; in_setup: boolean }>;
  sources: string[];
};
