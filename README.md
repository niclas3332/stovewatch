# stovewatch

Watches a stove through an IP camera (Reolink RLC-811A, RTSP) and reports whether the hob or the oven is still on.
Classical image processing with OpenCV. One small ML model (YOLOX-S, CPU) only for person detection.

## What it detects

| Signal | How | Works in |
|---|---|---|
| Hob indicator lamp, oven indicator lamp | bright spot vs. surrounding panel at a calibrated position | colour, IR, dark |
| Oven window (oven light) | brightness of the window vs. the panel | colour, dark (IR: own threshold) |
| Knob positions | each knob has a dark notch; at 0 it points up. Brightness at the calibrated notch position vs. the rest of the cap | colour only |
| Stove in view | panel template match; if that fails (unusual light), the knobs must still be found (circle + edge pattern) | colour, IR |
| Camera moved vs. something in front | areas away from the stove (cabinet, tiles, dishwasher, door frame) must still be at their place; if they are, a hidden stove means it is covered | colour, IR |
| No picture | almost no edges in the whole frame (black or covered lens) | always |
| Camera offline | RTSP port check + ffmpeg grab | always |
| Person in the picture | YOLOX-S person detection (~80 ms per frame on a MacBook CPU). Knobs inside a person's box are not read; lamps still count | colour, IR |

The oven indicator lamp is a heating lamp: it goes off when the oven reaches its temperature. It is not a reliable "oven on" signal on its own.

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

Person detection model (35 MB, Apache 2.0, from the OpenCV model zoo, not in git):

```bash
mkdir -p models
curl -L -o models/object_detection_yolox_2022nov.onnx \
  https://huggingface.co/opencv/object_detection_yolox/resolve/main/object_detection_yolox_2022nov.onnx
```

Without the file stovewatch prints a warning and runs without person detection (`person: null`).
`--no-person` switches it off, `--person-model` points to another file.

## Calibrate

Whenever the camera is moved:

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
uv run stovewatch watch --interval 30 --save
```

`--save` collects training data under `data/captures/`: one crop per knob and one line in `<day>/log.jsonl` on every check, the full frame and an annotated panel crop only when the state changes (`watch`) or always (`check`).

Output fields: `hob_on`, `oven_on` (`null` = cannot tell), `stove_visible`, `mode` (`color` / `ir` / `dark`),
per-lamp and per-knob details, `camera` (`in_place` / `moved` / `no_picture`),
`person` (`true` / `false` / `null` = not run) with `people` boxes,
`issues` (`stove_not_visible`, `stove_covered`, `camera_moved`, `no_picture`, `knobs_covered`, `person_in_front`, `unusual_lighting`, `too_dark_for_knobs`).

IR night mode is kept off on purpose: on a black frame the red lamps are the clearest signal. A black frame at
night is therefore normal; whether it is dark or the lens is covered has to be decided with outside context
(kitchen light state, sun position, a fresh lux value from the motion sensor).
`watch` adds `camera_offline` after `--offline-after` failed grabs in a row.

## Tests

```bash
uv run pytest
uv run ruff check src tests
```

The analysis tests use real frames in `data/samples/` (not in git) and are skipped without them; the person
tests also need the model file.
