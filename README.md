# stovewatch

Did I leave the stove on? stovewatch watches a stove through an IP camera and tells you whether the hob or the oven
is still on, since when, and at which level. It runs on a small home server (CPU only), keeps everything local, and
can notify you through Home Assistant.

It reads what a person would look at:

- **indicator lamps** on the control panel,
- **the oven light** through the oven window,
- **the knob positions** (rotary knobs): off / on, and the level of every hob plate, oven temperature and oven mode.

Classic image processing (OpenCV) does the geometry; small machine learning models, trained for your stove on
pictures you take in a guided learning mode, read the knobs. Corrections you make in the web UI become new training
pictures.

## Contents

- [Requirements](#requirements)
- [Quick start (Docker)](#quick-start-docker)
- [Setting up your stove](#setting-up-your-stove)
- [Learning mode](#learning-mode)
- [How the detection works](#how-the-detection-works)
- [Machine learning](#machine-learning)
- [Sessions and events](#sessions-and-events)
- [Plugins: Home Assistant, motion sensor, ONVIF](#plugins)
- [Web UI](#web-ui)
- [Privacy](#privacy)
- [Data folders and disk use](#data-folders-and-disk-use)
- [Command line](#command-line)
- [Development](#development)
- [License](#license)

## Requirements

- **A camera with an RTSP stream** that sees the control panel (knobs and lamps) and, if you want the oven light, the
  oven window. 4K helps: a knob should be at least ~50 px wide in the picture.
  The stream path is currently the one of Reolink cameras (`rtsp://<user>:<password>@<IP_ADDR>:554/h264Preview_01_main`,
  sound from `h264Preview_01_sub`); other cameras need that path changed in `src/stovewatch/camera.py`.
- **A computer that runs Docker** (or Python 3.13 with [uv](https://docs.astral.sh/uv/) and `ffmpeg`). No GPU:
  reading six knobs takes about 1.3 s on two cores of a Ryzen 5 4600G, and only knobs whose picture changed are read
  again. Memory: about 0.5 GB for the watch process with models, plus up to 0.5 GB while a training runs.
- **Rotary knobs.** Touch controls are not supported. For the learning mode every knob needs a dark line on its cap
  that points away from the centre (a thin marker line is enough; see [Learning mode](#learning-mode)).
- Optional: an MQTT broker (Home Assistant), a motion sensor on MQTT, ONVIF access to the camera.

## Quick start (Docker)

GitHub Actions builds the image on every push to `main` (`ghcr.io/<owner>/stovewatch`). If that package is not
public, build it yourself:

```bash
git clone <this repository> stovewatch && cd stovewatch
docker build -t stovewatch .
```

Settings come from environment variables (or a `KEY=VALUE` file passed with `--env`; values are read literally, no
shell expansion):

| Variable | Meaning |
|---|---|
| `USERNAME_CAM`, `PASSWORD_CAM`, `IP_ADDR` | camera login and address (RTSP). The same login protects the web UI |
| `TZ` | time zone for the timestamps, e.g. `Europe/Berlin` |
| `MQTT_*`, `ONVIF_*`, `IR_MODE` | optional plugins, see [Plugins](#plugins) |

```bash
docker run -d --name stovewatch -p 8080:8080 \
  -e USERNAME_CAM=admin -e PASSWORD_CAM='...' -e IP_ADDR=192.0.2.10 -e TZ=Europe/Berlin \
  -v $PWD/calibration:/app/config/calibration \
  -v $PWD/data:/app/data \
  -v $PWD/models:/app/models \
  stovewatch                      # default command: watch --save
```

| Mount | Content |
|---|---|
| `/app/config/calibration` | the calibration of your stove (reference picture, templates) |
| `/app/data` | `state/` (database, sessions, events, models) and `captures/` (pictures) |
| `/app/models` | downloaded models (person detection 35 MB, DINOv2-small 88 MB), checked by SHA-256 |

`watch` needs a first calibration to start. Make it once from rough positions, then fine-tune everything in the web
UI (next section):

```bash
docker run --rm -e USERNAME_CAM=... -e PASSWORD_CAM=... -e IP_ADDR=... -v $PWD/data:/app/data \
  stovewatch snapshot /app/data/reference.jpg          # one picture: everything off, kitchen light on
# open data/reference.jpg, enter the rough pixel positions in config/layout.toml (see the comments there)
docker run --rm -v $PWD/data:/app/data -v $PWD/calibration:/app/config/calibration \
  -v $PWD/config/layout.toml:/app/config/layout.toml stovewatch calibrate /app/data/reference.jpg
```

Check `calibration/calibration_check.jpg`: every knob circle must sit on its cap. Then start the container above and
open `http://<server>:8080`.

## Setting up your stove

The **Setup** page marks the parts of your stove on a still picture (made for the phone, with a zoom for the knobs):

1. **Picture**: take a still. It must be in colour with the light on (dark or night-mode pictures are refused).
2. **Panel**: a box around the control panel with all knobs and lamps. It is used to find the stove in every picture
   and to notice when the camera was moved.
3. **Knobs**: tap the centre of every knob, drag to move, set the radius. Per knob: what it sets (hob plate with its
   number of levels and which plate, oven temperature, oven mode) and its positions.
4. **Lamps**: tap every indicator lamp and say what it shows: `on` (lit while that part is on), `heating` (lit only
   while it heats, e.g. an oven thermostat lamp; dark says nothing), or `always` (a power lamp: ignored).
   No lamps is fine.
5. **Oven window**: a box around the oven glass if the oven light can be seen and follows the oven; else skip it.
6. **Apply**: a summary shows, per knob, whether it keeps its learned data or needs learning.

A knob marked again at the same place (same type and positions) keeps its name and with it everything learned: its
position table, learning runs, training pictures, models and history. New knobs get a name no knob had before. The
old calibration is kept as `calibration.json.bak-<time>`, and the running service switches to the new setup without
a restart. The extra night (IR) templates of an older calibration are kept as long as the panel stays at the same
place; the apply answer says if they were dropped.

What the stove has decides what is checked: without lamps the knobs decide alone, a stove without oven knobs, oven
lamp and oven window has no oven, and Home Assistant gets entities only for what exists.

## Learning mode

The **Learn** page (for the phone) teaches stovewatch your knobs. Pick a knob and turn it one position at a time,
from off to the last one; step aside after each turn. A position is taken once the knob is seen clearly (nobody in
front, the painted line found) and holds still for 3 checks at least 8° away from the one before. Because the order
is known, every position gets its true label without trusting the detection. "Apply" stores:

- the angle of every position (`data/state/knob_tables.json`), used instead of the rough table in `layout.toml`,
- 3 crops per position as training pictures with a sure label (`captures/learn/<run>/<step>_<label>/`, with
  `run.json`: labels, angles and the light of every step).

Learn a knob in different light (daylight, kitchen light, only the under-cabinet light): every applied run is kept
with its light, the table is the mean over all runs, and the page shows how far runs differ. A run can be removed
again. "Show learned data" lists every run with its pictures and values.

## How the detection works

| Signal | How | Works in |
|---|---|---|
| Indicator lamps | bright spot vs. the panel around it at the marked place (or a trained model) | colour, IR, dark |
| Oven light | brightness of the window vs. the panel (lit from 1.4 × the panel brightness) | colour, dark |
| Knob positions | trained model per knob, else the painted line: its clockwise angle from "off", matched to the knob's table | colour, panel brightness ≥ 35 |
| Knob covered | skin colour inside 1.3 × the knob radius (more than 0.2 % of the area), or the knob not found (circle + edge pattern) | colour |
| Stove in view | panel template match; if that fails, the knobs must still be found (circle + edge pattern) | colour, IR |
| Camera moved vs. something in front | areas away from the stove (cupboards, tiles) must still be at their place; if they are, a hidden stove means it is covered | colour, IR |
| No picture | almost no edges in the whole frame (black or covered lens) | always |
| Camera offline | RTSP port check + ffmpeg grab | always |
| Person in the picture | YOLOX-S person detection (CPU). Knobs inside a person's box are not read; lamps still count | colour, IR |

Rules that keep the readings honest:

- A knob is read only when it is clearly visible: nobody in front of it, no hand near it, and its whole row free
  (a hand on one knob of a row stops the readings of that row).
- Every change needs a second readable check with the same value before it counts (with the time of the first
  sighting).
- In the dark (panel brightness below 35) and in IR night mode, knobs are not read at all; only lamps and the oven
  light decide.
- A lamp or oven window that looks lit while every knob of that part is clearly at 0 means one reading is wrong: that
  part is reported as unknown (`oven_light_knobs_off` / `hob_light_knobs_off`) and the session keeps its last state.
- The oven counts as on only through its mode knob: turning the temperature knob alone does not heat.

IR night mode is best kept off: on a black frame the lit lamps are the clearest signal. Whether a black frame is a
dark kitchen or a covered lens has to come from outside context (kitchen light, sun position, a lux sensor).

## Machine learning

- **Backbone**: DINOv2-small (ONNX, Apache-2.0), downloaded on first use. Every crop is resized to 224 px; its 16×16
  patch grid pooled to 4×4 (6144 values) describes the knob, the CLS token describes lamps and the oven window.
- **Heads per installation**: one small model per element (`knob:<name>`, `lamp:<name>`, `window`, `covered:<knob>`),
  trained only on pictures of your stove: learning runs, corrections and imported pictures. Knob pictures are
  augmented (the cap turned to the neighbour positions, small turns, light variants). A knob head is a logistic
  regression over the positions, combined with a regression of the angle.
- **Reliability per light**: every model is tested by cross validation, grouped by learning run, and per light
  (`dark` < 35, `medium` < 65, `bright` < 110, `very_bright` panel brightness). A model reading counts only in light
  it was tested in (at least 10 test pictures) and above the confidence at which the test reached 98 %. Elsewhere the
  painted line decides, and in the dark only the lamps. With a single learning run the test is optimistic (its
  pictures are near copies) and the status says so. Learn in more light, or correct readings, to widen it.
- **Training** runs in its own low-priority process, a minute after the last trigger: on start (if there are new
  pictures), after a learning run, after a correction, or on request (`POST /api/ml/train`, `stovewatch train`).
  A new model replaces the active one only if its test accuracy is not more than 0.02 lower; otherwise it is kept
  inactive. With no backbone (download failed) or `watch --no-ml`, everything works with the classic detection.
- **Corrections**: correcting a moment in the history turns the corrected knobs into training pictures, cut from the
  full frame of the check that confirmed the change (only knobs that were clearly visible there). `POST
  /api/ml/correct` does the same for the live picture.
- Measured on one installation (1148 labelled knob pictures): 97.3 % exact positions; dark light 88 %, which is
  why the dark is left to the lamps.

`stovewatch evaluate` prints the test accuracy per element and light. Pictures of other stoves can be added with
`import-samples` (see [Command line](#command-line)).

## Sessions and events

A single check often cannot tell (person in front, broken frame, camera offline). `watch` therefore keeps the last
state that was actually seen and adds it as `hob` / `oven` to every result: `on`, `since` (start of the session),
`minutes`, `held` (`true` = not seen in this check, value kept), `last_seen`, the levels per knob with the time each
was set, oven temperature and mode. Unknown checks never end or restart a session; only a check that sees the stove
off does. Every change (`hob_on`, `hob_off` with duration, `level`, `oven_on`, `oven_off`, `oven_temp`, `oven_mode`)
is appended to `data/state/events.jsonl` with the full frame of the check that confirmed it, and published to MQTT.
The state (`data/state/tracker.json`) survives a restart.

Output of every check (JSON, one line per report): `hob_on`, `oven_on` (`null` = cannot tell), `stove_visible`,
`mode` (`color` / `ir` / `dark`), `light` (panel brightness), `hob_level`, `oven_temp`, `oven_mode`, per-lamp and
per-knob details (`angle`, `level`, `level_by`, `ml`), `camera` (`in_place` / `moved` / `no_picture`), `person` with
`people` boxes, and `issues` (`stove_not_visible`, `stove_covered`, `camera_moved`, `no_picture`, `knobs_covered`,
`person_in_front`, `unusual_lighting`, `too_dark_for_knobs`, `oven_light_knobs_off`, `hob_light_knobs_off`).

## Plugins

The core (detection, sessions, history, web UI) needs only the camera. Everything else is an optional plugin in
`src/stovewatch/plugins/`. A plugin switches itself on when its settings are there; the diagnostics page (and
`GET /api/plugins`) lists every plugin with its state. A failing plugin never stops the checks.

| Plugin | Switched on by | What it does |
|---|---|---|
| `mqtt` | `MQTT_HOST` | status, events and the stove photo to MQTT, with Home Assistant discovery |
| `motion` | `MQTT_HOST` + `MQTT_MOTION_TOPIC` | a motion sensor wakes the checks at once and keeps fast mode on |
| `onvif` | `ONVIF_USER` + `ONVIF_PASSWORD` | reads the camera's IR mode, optionally keeps it (`IR_MODE`) |

`watch --no-mqtt` switches `mqtt` and `motion` off. A plugin is a subclass of `Plugin` (`plugins/__init__.py`) with
the hooks `start`, `values` (extra fields for the status), `status`, `photo`, `events`, `relayout` (a new setup was
applied) and `stop`; it is added in `load_plugins`.

### mqtt: Home Assistant

| Setting | Meaning |
|---|---|
| `MQTT_HOST`, `MQTT_PORT` (1883) | broker |
| `MQTT_USER`, `MQTT_PASSWORD` | login, if the broker needs one |
| `MQTT_LANG` | `en` (default) or `de`: entity names in Home Assistant |

Topics: `stovewatch/state` (full status as JSON, retained), `stovewatch/event` (one message per change),
`stovewatch/photo` (JPEG of the stove, retained; the camera entity), `stovewatch/status` (`online` / `offline`, last
will), `homeassistant/device/stovewatch/config` (device discovery). Home Assistant then shows one device with:

- hob (if the stove has plate knobs or a hob lamp): hob on, on since, highest level, and one level sensor per plate
  (`<knob>_level`, named by the plate's place, e.g. "Hob front left level");
- oven (if it has oven knobs, an oven lamp or a watched oven window): oven on, on since, temperature and mode;
- always: state only held, person in view, stove visible, camera moved, no picture, light on but all knobs off,
  camera connectivity, picture mode, issues, last check, and the stove photo.

A new setup with other plates announces the new entities at once. Example automation: notify when `hob on` has been
on for 2 hours, or when everybody left the house while it is on.

### motion: motion sensor

`MQTT_MOTION_TOPIC`, e.g. `zigbee2mqtt/<sensor>`: a JSON message with `"occupancy": true` makes the next check run at
once. Uses the broker of the `mqtt` settings (own connection). Without it stovewatch checks every `--interval`
seconds, and back-to-back while the stove is on.

### onvif: IR mode of the camera

| Setting | Meaning |
|---|---|
| `ONVIF_USER`, `ONVIF_PASSWORD` | the plugin is on when both are set (and `IP_ADDR`) |
| `ONVIF_PORT` | default 8000 (Reolink) |
| `IR_MODE` | `off` (always colour) or `auto`: the camera is put back into this mode if it changed. Not set: only read |

The IR mode is read once a minute; it is shown on the status page and stored with every learning step.

### Fast mode

While the motion sensor reports someone in the kitchen (and `--fast-after-motion` minutes after the last motion),
while hob or oven are on, while a change waits for its second check, and during a learning run, `watch` keeps the
RTSP stream open and checks every key frame (1–2 s; `--fast-interval` adds a pause). Otherwise each check opens a
short connection every `--interval` seconds (60), so the camera's network link stays idle.

## Web UI

`watch` serves the web UI on port 8080 (`--web-port`, `0` = off). Login: the camera user and password; after 5 wrong
tries the address is locked for 60 s. German and English.

- **Status**: the stove photo, hob and control panel drawn as read (plates glowing with their level, knobs at their
  position, lamps lit as seen), the log of the current run, and the live sound of the kitchen.
- **History**: sessions per day and every change, each with the picture of the check that confirmed it. Click to
  correct a level, oven temperature or mode (this trains the models), mark a change as wrong, and label cookware and
  its state per plate. Sessions whose knobs were read at 0 the whole time are hidden as false detections.
- **Recordings**: a gallery of every file in the captures folder, by kind (full frames, stove crops, panel crops, knob
  crops, learning pictures, data files), day and hour, with the detection of each check.
- **Cooking photos**: the stove crops of every run, with labels for training (cookware, smoke, burnt, boiling over).
- **Learn**: the learning mode and the learned data.
- **Setup**: the setup wizard.
- **Diagnostics**: detection overlay, lamp values, plugins, storage use.

## Privacy

Everything runs on your machine. Pictures, the database and the models never leave it; the only outgoing
connections are the camera, your MQTT broker and the one-time model downloads (Hugging Face). The stove photo
goes to MQTT only if the `mqtt` plugin is on. Captures are kitchen pictures: keep `data/` out of backups you share,
and look through `export-samples` output before you share it.

## Data folders and disk use

| Path | What | How often |
|---|---|---|
| `state/stovewatch.db` | setups, training pictures (references), models (SQLite) | |
| `state/tracker.json`, `events.jsonl` | sessions and every change | on every change |
| `state/knob_tables.json` | learned knob positions | learning runs |
| `state/ml/` | models (~2 MB) and the feature cache (~85 MB) | training |
| `captures/<day>/log.jsonl` | one status line per report | every change, at least every `--interval` |
| `captures/knobs/<knob>/` | one crop per knob (~15 KB) | every report: at least 6 per minute (~130 MB a day) |
| `captures/<day>/<time>.jpg`, `_panel.jpg` | full frame (~1.7 MB) and annotated panel | when the state changes (stove visible, hob/oven on, picture mode, camera, person) and for every confirmed change |
| `captures/cooking/<day>/` | stove crop (~350 KB) | while hob or oven are on: every `--cooking-interval` s (10) and on every change |
| `captures/learn/<run>/` | learning pictures | 3 per learned position |
| `captures/corrections/<day>/` | crops of corrected readings | per correction |
| `captures/import/` | imported pictures | `import-samples` |

Only `watch --save` writes captures. Delete old `knobs/` and day folders whenever you like; learning, correction
and imported pictures are the training data.

## Command line

```
stovewatch [--env FILE] [--calibration DIR] [--captures DIR] [--models DIR] [--no-person] <command>
```

| Command | What it does |
|---|---|
| `watch [--save] [--interval 60] [--no-mqtt] [--no-ml] [--web-port 8080]` | the service: check, track sessions, web UI, plugins, training |
| `check [--image f.jpg] [--save]` | analyse one live frame (or a file), JSON to stdout |
| `snapshot out.jpg` | save one live frame |
| `calibrate ref.jpg [ir.jpg ...] [--layout config/layout.toml]` | calibration from `layout.toml`; first picture in colour with everything off, more pictures (e.g. IR) add night templates |
| `train [--element knob:hob_1] [--all]` | train models with new pictures now (the service does this by itself) |
| `evaluate [--element ...] [--json]` | test accuracy per element and light; nothing is saved |
| `import-samples DIR [--map OLD=NEW] [--all] [--dry-run]` | add labelled crops, e.g. of another stove |
| `export-samples DIR [--element ...] [--source learn]` | write the training pictures (crops only) with a manifest |

Sample folder format (`import-samples --help` shows it in full):

```
<dir>/knob/<knob name>/<label>/<file>.png     label = position, e.g. knob/hob_1/3/a.png
<dir>/lamp/<lamp name>/<on|off>/<file>
<dir>/covered/<knob name>/<yes|no>/<file>
<dir>/window/<on|off>/<file>
<dir>/manifest.json                            optional: file, element, label, light, angle per picture
```

Pictures must be cut like stovewatch cuts them: a knob crop is a square around the knob centre with a side of
3.2 × the knob radius, a lamp crop one with a side of 6 × the lamp radius. Names of another stove are mapped with `--map knob:front_left=knob:hob_1`; only elements and
labels of the active setup are taken unless `--all`. The same picture is never added twice.

## Development

```bash
uv sync
uv run pytest                    # tests; real-frame tests need data/samples/ and are skipped without it
uv run ruff check src tests && uv run ruff format src tests
uv run stovewatch --env ~/.camera.env watch --save     # settings file: KEY=VALUE lines as in the table above
```

Frontend: React, Vite, Tailwind in `web/`, translations in `web/src/i18n/locales` (de, en: same keys).

```bash
cd web && npm install
npm run dev        # http://localhost:5173, /api goes to 127.0.0.1:8080 (STOVEWATCH_API to change)
npm test
```

## License

Apache License 2.0, see [LICENSE](LICENSE). The models are downloaded at runtime and are not part of the repository:
the person detection model (YOLOX-S, OpenCV model zoo) and the image model (DINOv2-small, ONNX export by
onnx-community) are both Apache-2.0.
