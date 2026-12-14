# Beat Shabber AI

A webcam **Beat Saber clone** in Python, built for a university Computer Vision demo.
Slice beat-synced blocks with light sabers driven by your hands — no headset, no GPU, no training. CPU only.

## How it plays

Blocks fly from the screen's vanishing point toward 4 lanes and land exactly on the beat.
Swing the matching-colour saber **along the arrow** while the block is in its hit window:

- **Left hand → RED saber, Right hand → BLUE saber** (MediaPipe handedness)
- In CLASSIC and MOUSE modes the single saber cuts both colours (direction still matters)
- Good cut: +100 × combo multiplier (×1 → ×2 @4 → ×4 @8 → ×8 @16)
- Wrong colour or wrong swipe direction = bad cut · unhit block = miss (resets combo)

## Stack

Python 3.11 – 3.15 · pygame (pygame-ce on 3.14+) · opencv-contrib-python · numpy · librosa · mediapipe · soundfile · scipy

## Setup

You need a webcam (or play with the mouse) and, for the first run, an internet connection.
Run these from the project folder. A virtual environment avoids clashes between OpenCV builds.

Windows (PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py
```

macOS / Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
```

On the first run the game downloads the MediaPipe hand model `hand_landmarker.task` (8 MB, checksum
verified) next to `tracking.py`. To fetch it by hand, for example before an offline demo
(in Windows PowerShell type `curl.exe`, not `curl`):

```bash
curl -L -o hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

Without the model the game still runs; press **M** to play with the mouse.

Drop any `.mp3` / `.wav` into `songs/` (optional — a 60 s 120 BPM click track is auto-generated if the folder is empty).

To run the headless tests (no camera or window needed), use the same environment:
`.venv\Scripts\python test_core.py` on Windows, `.venv/bin/python test_core.py` elsewhere.

## Controls

| Key | Action |
|---|---|
| ENTER / SPACE | Start song · back to menu |
| ↑ / ↓ | Select song |
| P / SPACE | Pause / resume during a song (also pauses when the window loses focus) |
| R | Restart the song · retry from the results screen |
| + / − | Music volume |
| F / F11 | Fullscreen |
| F5 | Rescan `songs/` from the menu |
| C | Toggle AI tracking ↔ CLASSIC colour-blob · from mouse mode, back to AI and retry the camera |
| M | Mouse fallback (one saber, both colours) — always playable, camera or not |
| K | Calibration screen (live landmarks / blob mask, HSV tuning) |
| W/S + ←/→ | Select / adjust HSV thresholds (CLASSIC calibration, SHIFT = steps of 10) |
| D | Debug overlay: FPS + camera picture-in-picture |
| Q | Abort song to menu |
| ESC | Back to menu · quit from the menu (camera released, pygame exits cleanly) |

## Tracking modes

- **AI** (default): MediaPipe Hand Landmarker, 2 hands. Saber = wrist (landmark 0) → index fingertip (landmark 8), extended 1.5×, EMA-smoothed (α=0.5). Frames are centre-cropped to 16:9. Capture + tracking run in a background thread; the render loop never blocks.
- **CLASSIC**: HSV colour-blob tracking (largest contour centroid = saber tip, one saber that cuts both colours). Tune the range on the calibration screen.
- **MOUSE**: mouse drives a single saber that cuts both colours. Auto-engaged with an on-screen message if the camera fails; press **C** to try the camera again.

## Beat sync

`librosa.beat.beat_track` extracts beat times before play (cached to `songs/<file>.beats.json`, rebuilt if the song file is newer).
Audio plays via `pygame.mixer.music`; the game clock syncs to `get_pos()`.
Blocks spawn at `beat_time − 1.2 s` and arrive on the beat; every 4th beat spawns a red+blue pair.

## Results & report data

- End screen: rank (S–D), score, accuracy, max combo, **TRACKING-LOSS %** (frames with no hand/blob ÷ total; n/a in mouse mode).
- The menu shows the best saved score for each song. Switching tracking mode mid-song restarts the loss count.
- `highscores.json` — top-20 scores.
- `results.csv` — `{mode, accuracy, tracking_loss_pct}` appended per song, for the AI-vs-CLASSIC report comparison. CLASSIC rows logged before the single saber could cut both colours are not comparable with newer ones.

## Project layout

```
main.py        entry point
game.py        pygame loop: menu / calibration / play / end, hit judging, FX
tracking.py    threaded webcam tracking (AI / CLASSIC), normalised coords
beats.py       beat detection + click-track fallback + JSON cache
core.py        pure gameplay math (segment∩rect, swipe angle, scoring) — headless-testable
test_core.py   beat detection, cache, hit judging, camera selection + reconnect
songs/         drop .mp3/.wav here
```

## Camera not working?

The game tries the first two cameras (on Windows with Media Foundation, then DirectShow) and takes the
first that shows a picture. Opening can take a few seconds; the menu shows the camera status.

- **"Camera image is black"**: open the lens cover, or turn the laptop's camera privacy switch back on.
- **"No camera found"** or **"Camera failed"**: check the privacy switch (some laptops, Lenovo for one,
  swap in a blank stand-in camera while it is off), close other apps using the webcam, check
  *Windows Settings → Privacy & security → Camera*, then press **C**.
- **"Hand tracking unavailable"**: the model download failed. Connect to the internet and the game
  retries on its own, or fetch the file by hand (see Setup).
- Press **K** to see what the camera sees and whether your hands are detected.

## Robustness

Camera/tracking wrapped in try/except with mouse auto-fallback · the only network call is the one-time hand-model download · clean shutdown on ESC.
