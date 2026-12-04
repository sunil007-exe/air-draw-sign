# AirDraw Sign Language (v0.1 demo MVP)

A webcam tool that recognises **12 custom hand gestures** (10 words, 2 controls), builds them into a sentence, and speaks it with **offline** text-to-speech. A second input, **AirDraw**, lets you sketch in the air with a pinch. This is a small purpose-built vocabulary, not ASL or ISL; real sign language is future work.

Two front ends share one gesture dictionary in `config.py`:

- **Desktop app** (`main.py`): OpenCV window, fully offline.
- **Web app** (`web_server.py` + `index.html`): browser UI; the Python server provides offline speech, drawing export and the gesture config.

## Pipeline (every frame)

1. **Capture** 640x480, mirrored. 2. **Detect** 21 landmarks for one hand (MediaPipe). 3. **Classify** finger states -> gesture (rules; optional RandomForest). 4. **Stabilise** majority vote over 10 frames. 5. **Confirm** hold 1.0 s with a progress bar; fires once per hold, 1.5 s cooldown. 6. **Act** add word (max 12), speak, or delete. 7. **Speak and render** `pyttsx3` on a background thread; HUD drawn by OpenCV.

## Gestures

| # | Gesture | Pattern | Result |
|---|---------|---------|--------|
| 1 | Open palm | all five | Hello |
| 2 | Closed fist | none | Stop |
| 3 | Thumbs up | thumb, pointing up | Yes |
| 4 | Thumbs down | thumb, pointing down | No |
| 5 | Index finger | index | I / Me |
| 6 | Peace sign | index, middle | Thank you |
| 7 | Three fingers | index, middle, ring | Water |
| 8 | Four fingers | index to pinky, thumb folded | Help |
| 9 | Pinky | pinky | Sorry |
| 10 | Call sign | thumb, pinky | Food |
| 11 | L shape | thumb, index | **Control: speak sentence** |
| 12 | Rock sign | index, pinky | **Control: delete last word** |

**Rules.** A finger is up when its tip is higher on screen than its PIP joint. The thumb is extended when its tip is farther from the pinky base than its IP joint (works for either hand). Thumbs up vs down uses the tip's height relative to the thumb base; a sideways thumb is ignored so Yes/No never trigger by accident.

## Quick start

```bash
pip install -r requirements.txt     # Python 3.10 or 3.11 recommended
python main.py                      # desktop app
python web_server.py                # web app at http://localhost:8000
```

`main.py` options: `--camera 1` (device index), `--force-rules` (ignore the ML model).
`web_server.py` options: `--port 8001`, `--no-browser`.

`hand_landmarker.task` must sit next to `main.py` and `web_server.py`.

**Web app and the internet.** The browser loads the MediaPipe JavaScript from jsDelivr on first use. To run the web app fully offline, copy `vision_bundle.mjs` and the `wasm/` folder from the `@mediapipe/tasks-vision@0.10.14` npm package into a `vendor/` folder next to `web_server.py`; it is picked up automatically. The desktop app never needs the network.

## Keyboard

| Key | Action |
|-----|--------|
| Space | Speak sentence |
| Backspace | Delete last word |
| C | Clear sentence |
| D | Toggle Words / Draw mode |
| X | Clear drawing |
| U | Undo last stroke |
| S | Save drawing (`drawings/airdraw_YYYYMMDD_HHMMSS.png`, transparent) |
| M | Toggle instant-speak |
| H | Show / hide cheat sheet |
| Q / Esc | Quit (web: stop camera) |
| 1-9, 0, -, = | Simulate gestures 1-12 (Words mode) |

## AirDraw

Press `D`. Word recognition pauses so a pinch never adds a word. Pinch thumb tip and index tip (closer than 25% of palm size) to draw at the index fingertip; the stroke ends when you release (with a small hysteresis so it does not flicker). Positions use a 3-point moving average. The pen marker turns green while drawing.

## ML classifier (optional, FR-16)

```bash
python collect_data.py --generate-all --samples 150   # synthetic bootstrap (refuses to overwrite real data)
python collect_data.py --gesture open_palm --samples 100   # real webcam samples, run per gesture
python train_model.py                                  # writes gesture_model.joblib
```

Features are 63 wrist-relative, palm-scaled coordinates. At run time the model is used only when it is at least 80% confident (`ML_CONFIDENCE`); otherwise, and whenever no valid model file exists, the rules decide. A model trained only on synthetic data is a bootstrap: record real samples for the best accuracy.

## Tests

```bash
python -m unittest discover -s tests -p "test_*.py"
```

## Layout

```
index.html            web UI (claymorphic, light and dark)
web_server.py         local server: UI, /api/gestures, /api/speak, /api/drawings, /api/health
main.py               desktop loop, keyboard, single ActionHandler
config.py             thresholds, paths, gesture dictionary
hand_tracker.py       MediaPipe wrapper (Tasks API, Solutions fallback)
gesture_classifier.py rules + optional ML
sentence_builder.py   vote, hold, fire-once, cooldown, sentence
tts_engine.py         queue + background thread around pyttsx3
airdraw.py            pinch, smoothing, undo, PNG export
ui.py                 OpenCV HUD
collect_data.py / train_model.py / gesture_model.joblib
hand_landmarker.task  MediaPipe model (not included here; keep your copy)
tests/test_core.py    18 tests
drawings/             saved PNGs
```

## Demo script

1. Open palm for 1 s: *Hello*. 2. Three fingers: *Water*. 3. Peace sign: *Thank you*. 4. L shape (or Space): speaks "Hello Water Thank you". 5. Press `D`, pinch and draw a circle, press `S`.
