# stovewatch

Watches a stove through an IP camera (Reolink RLC-811A, RTSP) and reports whether the hob or the oven is still on.
Classical image processing with OpenCV. One small ML model (YOLOX-S, CPU) only for person detection.

## What it detects

| Signal | How | Works in |
|---|---|---|
| Hob indicator lamp, oven indicator lamp | bright spot vs. surrounding panel at a calibrated position | colour, IR, dark |
| Oven window (oven light) | brightness of the window vs. the panel | colour, dark (IR: own threshold) |
| Knob positions | each knob has a dark notch; at 0 it points up. Brightness at the calibrated notch position vs. the rest of the cap | colour only |
| Knob levels | a dark line painted on each cap (notch towards the centre) is found on a ring at 0.5-0.85 r; its clockwise angle from 0 is matched to the nearest entry of the knob's table in `layout.toml` (`[scales.*]`, measured from a video turning every knob through all positions) | colour only |
| Stove in view | panel template match; if that fails (unusual light), the knobs must still be found (circle + edge pattern) | colour, IR |
| Camera moved vs. something in front | areas away from the stove (cabinet, tiles, dishwasher, door frame) must still be at their place; if they are, a hidden stove means it is covered | colour, IR |
| No picture | almost no edges in the whole frame (black or covered lens) | always |
| Camera offline | RTSP port check + ffmpeg grab | always |
| Person in the picture | YOLOX-S person detection (~80 ms per frame on a MacBook CPU). Knobs inside a person's box are not read; lamps still count | colour, IR |

The oven indicator lamp is a heating lamp: it goes off when the oven reaches its temperature. It is not a reliable "oven on" signal on its own.

The oven is only switched on by the function knob: turning the temperature knob alone does not count as "oven on"
(the oven does not heat without a function). Temperature changes are still recorded.

Light and knobs are cross-checked: if a lamp or the oven window looks lit while every knob of that part is clearly
at 0, one reading is wrong. That part is then reported as unknown (the session tracker keeps its last state) and
the issue `oven_light_knobs_off` / `hob_light_knobs_off` is set. The oven window counts as lit from 1.4 × the panel
brightness (lit ~2.2, daylight on the glass up to ~0.85).

## Setup

```bash
uv sync
```

Needs `ffmpeg` on the PATH. Camera access is read from `~/.reolink` (override with `--env`):

```
USERNAME_CAM=admin
PASSWORD_CAM="..."
IP_ADDR="192.168.178.239"
```

Values are read literally (no shell expansion).

Home Assistant / MQTT, a motion sensor and ONVIF (IR mode) are optional plugins, see [Plugins](#plugins).

Person detection model (YOLOX-S, 35 MB, Apache 2.0, from the OpenCV model zoo): downloaded automatically on the
first start to `models/` (SHA-256 checked, not in git). In a container, mount `models/` as a volume so it is
downloaded only once. If the download fails, stovewatch prints a warning and runs without person detection
(`person: null`).
`--no-person` switches it off, `--person-model` points to another file.

## Calibrate

If the camera slipped only a little, just take a new reference: `calibrate` aligns it with the previous
calibration in the output directory and moves the whole layout by the measured shift (stored as `layout_shift`).

### Lights of your stove

`config/layout.toml` lists the lights the camera can see; every one is optional:

- `[[lamp]]`: an indicator lamp on the panel, as many as the stove has (none is fine). `parts` says what it
  belongs to: `["hob"]`, `["oven"]`, or `["hob", "oven"]` for one lamp for the whole stove (then the knobs tell
  which part is on). `shows = "on"`: lit exactly while that part is on, so a dark lamp means off.
  `shows = "heating"`: lit only while heating, e.g. an oven thermostat lamp that goes out once the oven is hot;
  then a dark lamp says nothing.
- `[oven_window]`: the oven light seen through the glass, with the same `shows`. Leave the section out if the
  camera cannot see it or the light does not follow the oven.

Without lamps the knobs decide alone. The check "light on, but every knob at 0" only runs for lights that exist.

### Knobs

Every `[[knob]]` in `config/layout.toml` says what it sets: `type = "plate"` (a hob plate, `steps` = number of
levels, 0 = off), `type = "temperature"` or `type = "mode"` (oven function), both with `positions` = labels from
off to the last position. `scale` points at a table of angles (`[scales.*]`) as a first guess.

**Learning phase** (web UI, "Learn", made for the phone): pick a knob and turn it one position at a time, from
off to the last one; step aside after each turn. A position is taken once the knob is seen clearly (nobody in front,
painted line found) and holds still for 3 checks, at least 8° away from the one before. Because the order is
known, every position has its true label without trusting the detection. At the end the page shows old and new
angles; "Apply" stores the table in `data/state/knob_tables.json` (used from then on, also after a restart, instead
of the table from `layout.toml`). The crops of every taken position are saved with their label for training:
`captures/learn/<run>/<step>_<label>/`, with `run.json` (labels, angles and the light of every step: picture mode,
brightness of the panel, IR mode). Discarded runs keep their crops too.

A knob can be learned several times, e.g. in daylight, with the kitchen light and with only the under-cabinet
light: every applied run is kept with its light, the table is the mean per position over all runs, and the page
shows how far the runs differ. A single run (e.g. one in bad light) can be removed again.

Whenever the camera is moved a lot:

1. Adjust the rough positions in `config/layout.toml` (panel, lamps, oven window, knobs).
2. Take reference frames with everything off: first one in colour with the kitchen light on, further ones in IR mode.
3. Run

```bash
uv run stovewatch snapshot data/ref_color.jpg
uv run stovewatch calibrate data/ref_color.jpg data/ref_ir.jpg
```

Check `config/calibration/calibration_check.jpg`: every knob circle must sit on the cap and its line must point at the notch.

## Run

```bash
uv run stovewatch check                 # one live frame, JSON to stdout
uv run stovewatch check --image f.jpg   # analyse a saved frame
uv run stovewatch watch --interval 60 --save
```

While hob or oven are on, `watch --save` also stores the stove (from above the pots down to the oven window) in
full resolution every `--cooking-interval` seconds (10) and on every change, under `data/captures/cooking/<day>/`
with one line per picture in `log.jsonl` (hob levels, oven temperature/mode, person, issues). Meant as training data,
e.g. for smoke or burning food; no pictures while the stove is off.

`--save` collects training data under `data/captures/`: one crop per knob and one line in `<day>/log.jsonl` on every check, the full frame and an annotated panel crop only when the state changes (`watch`) or always (`check`).

Output fields: `hob_on`, `oven_on` (`null` = cannot tell), `stove_visible`, `mode` (`color` / `ir` / `dark`),
`hob_level` (highest hob level), `oven_temp`, `oven_mode`, per-lamp and per-knob details (`angle`, `level`), `camera` (`in_place` / `moved` / `no_picture`),
`person` (`true` / `false` / `null` = not run) with `people` boxes,
`issues` (`stove_not_visible`, `stove_covered`, `camera_moved`, `no_picture`, `knobs_covered`, `person_in_front`, `unusual_lighting`, `too_dark_for_knobs`, `oven_light_knobs_off`, `hob_light_knobs_off`).

IR night mode is kept off on purpose: on a black frame the red lamps are the clearest signal. A black frame at
night is therefore normal; whether it is dark or the lens is covered has to be decided with outside context
(kitchen light state, sun position, a fresh lux value from the motion sensor).
`watch` adds `camera_offline` after `--offline-after` failed grabs in a row.

### Sessions and events (`watch`)

A change seen only on a shaky check (someone in front of the panel, knobs partly covered, stove hidden, panel
position unsure) counts once the next readable check shows the same value, with the time of the first sighting.

A single check often cannot tell (person in front, broken frame, camera offline). `watch` therefore keeps the
last state that was actually seen and adds it as `hob` / `oven` to every result: `on`, `since` (start of the
session), `minutes`, `held` (`true` = not seen in this check, value kept), `last_seen`, the levels per knob with the
time each was set, oven temperature and mode. Unknown checks never end or restart a session; only a check that
sees the stove off does. Every change (`hob_on`, `hob_off` with duration, `level`, `oven_on`, `oven_off`,
`oven_temp`, `oven_mode`) is appended to `data/state/events.jsonl` and published to `stovewatch/event`.
The state (`data/state/tracker.json`) survives a restart.

## Plugins

The core (detection, session tracker, history, web UI) needs only the camera. Everything else is an optional plugin
in `src/stovewatch/plugins/`. A plugin switches itself on when its settings are there (settings file or environment
variables); without them it stays off. The diagnostics page (and `GET /api/plugins`) lists every plugin with its
state: on, off with the missing setting, or the last error. A failing plugin never stops the checks.

| Plugin | Switched on by | What it does |
|---|---|---|
| `mqtt` | `MQTT_HOST` | status, events and the stove photo to MQTT, with Home Assistant discovery |
| `motion` | `MQTT_HOST` + `MQTT_MOTION_TOPIC` | a motion sensor wakes the checks at once and keeps fast mode on |
| `onvif` | `ONVIF_USER` + `ONVIF_PASSWORD` | reads the camera's IR mode, optionally keeps it (`IR_MODE`) |

`--no-mqtt` switches `mqtt` and `motion` off. A plugin is a subclass of `Plugin` (`plugins/__init__.py`) with the
hooks `start`, `values` (extra fields for the status of a check), `status`, `photo`, `events` and `stop`; it is
added in `load_plugins`.

### mqtt: Home Assistant

| Setting | Meaning |
|---|---|
| `MQTT_HOST`, `MQTT_PORT` (1883) | broker |
| `MQTT_USER`, `MQTT_PASSWORD` | login, if the broker needs one |
| `MQTT_LANG` | `en` (default) or `de`: entity names in Home Assistant |

Topics: `stovewatch/state` (full status as JSON, retained), `stovewatch/event` (one message per change),
`stovewatch/photo` (JPEG of the stove, retained; with every report, in fast mode every `--photo-interval` s = camera entity),
`stovewatch/status` (`online` / `offline`, last will), `homeassistant/device/stovewatch/config` (device discovery).
Home Assistant then shows one device with entities for what your stove has:

- hob (if it has plate knobs or a hob lamp): hob on, hob on since, hob highest level, and one level sensor per plate
  knob (id `<knob>_level`, e.g. `hob_1_level`; named by the plate's place, e.g. "Hob front left level");
- oven (if it has oven knobs, an oven lamp or a watched oven window): oven on, oven on since, and the oven
  temperature knob and oven mode if the stove has those knobs;
- always: state only held, person in view, stove visible, camera moved, no picture, light on but all knobs off
  (problem), camera connectivity, picture mode, issues, last check, and the stove photo as camera.

Hob and oven entities come from the session tracker, so they keep their value while the stove is hidden. `null`
values show as "unknown".

### motion: motion sensor

| Setting | Meaning |
|---|---|
| `MQTT_MOTION_TOPIC` | e.g. `zigbee2mqtt/<motion sensor>`; a JSON message with `"occupancy": true` makes the next check run at once instead of after `--interval` |

Uses the broker of the `mqtt` settings (own connection). Without the motion sensor stovewatch works the same; it
then only checks every `--interval` seconds (and back-to-back while the stove is on).

### onvif: IR mode of the camera

Reolink: same login as RTSP, port 8000.

| Setting | Meaning |
|---|---|
| `ONVIF_USER`, `ONVIF_PASSWORD` | the plugin is on when both are set (and `IP_ADDR`) |
| `ONVIF_PORT` | default 8000 |
| `IR_MODE` | `off` (always colour) or `auto` (IR in the dark): the camera is put back into this mode if it changed. Not set: the mode is only read |

The IR mode is read once a minute; it is shown on the status page and stored with every learning step.

### Fast mode

While the motion sensor reports occupancy, for `--fast-after-motion` minutes (5) after the last motion,
and while hob or oven are on, `watch` keeps the RTSP stream open and checks every key frame (one per
"Interframe Space" of the camera, 1-2 s; `--fast-interval` adds a pause). Outside fast mode each check opens a short
connection (~7 s), so the camera WLAN link stays idle. Log lines, MQTT messages and training crops are written on
every change at once and otherwise once per `--interval`; events always at once.

## Web UI

`watch` also serves a web UI on port 8080 (`--web-port`, `0` = off; files from `--web-dir`, default `web/dist`).
Login: the camera user and password (`USERNAME_CAM` / `PASSWORD_CAM`); after 5 wrong tries the IP is locked for
60 s. The session cookie is signed with a key in `data/state/web_secret` and lasts 30 days. Pages:

- **Status**: current stove photo with the camera state in one line below; the stove drawn as hob (four round
  plates, glowing with the level, "since" time per plate) and control panel (all six knobs at their read position,
  angles from `layout.toml`, the two red indicator lamps where they sit on the panel, lit as detected); below a
  log of the current run (`/api/run`: from the first "on" until everything is off) with the exact time of every
  change, and a small oven window that glows when the oven light is seen through the glass
- **Recordings**: every saved full frame of a day (`/api/frames`, `/api/frames/<YYYYMMDD>`), grouped by hour,
  filter stove on / person / notes; viewer with the whole picture or the control panel with the detection drawn in,
  and the knob positions read at that moment
- **History**: sessions per day (on → off with every setting change) and all events, each with the frame saved
  by that check (`captures/<day>/`, needs `--save`; click for the full frame and the detection crop)
- **Labels in the history**: every entry (the events of one check) shows the first picture after it with nobody in
  front of the stove (cooking photo or saved full frame, stove part only) and the hob as it stood afterwards. Click
  the picture or the hob to correct level, oven temperature/mode and set cookware and state per plate; every click
  saves (`captures/cooking/moments.json`). Corrections apply to the cooking photos until the next change, cookware
  carries on until it is changed or everything is off; entries on a single photo win. Every event can also be
  marked wrong (on/off together with its partner; `data/state/wrong_events.json`), such events make no sessions.
- **False detections** are hidden in history, cooking photos and the run log (a switch shows them): a finished
  session counts as false if the knobs of its part were read during it (`captures/<day>/log.jsonl`, colour mode)
  and stood at 0 every time. Sessions without a readable knob (dark, IR, covered) and running ones stay.
- **Cooking photos**: photos from `captures/cooking/`, one group per run (overlapping hob/oven sessions), newest run
  first, inside a run from the first to the last photo. Labelled for training in `captures/cooking/<day>/labels.json`:
  - per plate (front/back, left/right; knob → plate in `PLATES`, `layout.py`): what is on it (`none`, `pot`,
    `pot_lid`, `pan`, `other` = other cookware, `object` = no cookware, e.g. sponge or foil) and its state (`ok`,
    `smoke`, `burnt`, `boiling_over`), also for plates that are off
  - corrections when the camera read a setting wrong: level per plate, oven temperature and mode (`fix`; the
    detected values stay in `log.jsonl`)
  - for the whole photo: the same four states (keys 1-4)
  - "like previous photo" (V) and "copy to the next photos" (up to the next photo with own entries or a break of more
    than 5 min), so only the moments where something changes need entries
  - keys: Q W A S pick the plate (they sit like the plates), N T D P O G pick the vessel
  - format: `{"<file>": {"label": "smoke", "plates": {"front_right": {"vessel": "pan", "state": "burnt"}},
    "fix": {"levels": {"front_right": "8"}, "oven_temp": "200", "oven_mode": "fan"}}}`
- **Diagnostics**: detection overlay (knob circles, painted line, level), lamp values, storage use

Frontend: React + Vite + Tailwind in `web/`, German and English (`web/src/i18n/locales`).

```bash
cd web && npm install
npm run dev        # http://localhost:5173, /api goes to 127.0.0.1:8080 (STOVEWATCH_API to change)
npm test           # translation keys, formatting
```

## Docker

`ghcr.io/niclas3332/stovewatch:latest` (built by GitHub Actions on every push to `main`). Default command:
`watch --save`. The web UI listens on 8080. Settings come from environment variables (`USERNAME_CAM`, `PASSWORD_CAM`, `IP_ADDR`, `MQTT_*`, `TZ`).
Mounts:

| Path | Content |
|---|---|
| `/app/config/calibration` | output of `stovewatch calibrate` (not in the image: kitchen photos) |
| `/app/data` | `state/` (sessions, events) and `captures/` (training data) |
| `/app/models` | person model, downloaded on first start |

## Tests

```bash
uv run pytest
uv run ruff check src tests
```

The analysis tests use real frames in `data/samples/` (not in git) and are skipped without them; the person
tests also need the model file.

## License

Apache License 2.0, see [LICENSE](LICENSE). The person detection model (YOLOX-S, OpenCV model zoo) and the image
model used for learning (DINOv2-small) are Apache-2.0 too; they are downloaded at runtime and not part of the repository.
