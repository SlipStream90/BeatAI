"""Background-thread webcam tracking: AI (MediaPipe Hands) / CLASSIC (HSV blob).

The game loop never blocks: it calls get_state() for the latest result.
All camera/tracking code is wrapped in try/except; on failure the tracker
reports camera_ok=False and the game auto-switches to mouse mode.
Coordinates are NORMALISED (0..1, mirrored) so the game can scale to any window.
"""
import os
import threading
import time

import numpy as np

CAM_W, CAM_H = 640, 360
EMA_ALPHA = 0.5
PREVIEW_W, PREVIEW_H = 426, 240  # camera preview kept for PiP / calibration
CAMERA_TIMEOUT = 2.0  # seconds without a frame before the camera counts as dead

# Default HSV range for CLASSIC blob mode (tune on calibration screen).
DEFAULT_HSV_LOW = [90, 80, 80]
DEFAULT_HSV_HIGH = [130, 255, 255]

MODEL_FILENAME = "hand_landmarker.task"  # Tasks-API hand model (newer mediapipe)


def _find_hand_model():
    """Locate the hand_landmarker.task bundle, or None if not downloaded."""
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [os.path.join(here, MODEL_FILENAME),
             os.path.join(os.getcwd(), MODEL_FILENAME),
             os.path.join(os.path.expanduser("~"), ".cache", "mediapipe",
                          MODEL_FILENAME)]
    for c in cands:
        if os.path.exists(c):
            return c
    return None


class _NS:
    """Tiny namespace so the Tasks backend can mimic the Solutions result."""
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _TasksHands:
    """Adapter: expose the Tasks HandLandmarker via the old Hands interface.

    process(rgb_ndarray) -> object with .multi_hand_landmarks /
    .multi_handedness, close() -> None. Timestamps are real milliseconds,
    forced strictly increasing as detect_for_video requires.
    """

    def __init__(self, landmarker):
        self._lm = landmarker
        self._t = 0

    def process(self, rgb):
        import mediapipe as mp
        self._t = max(self._t + 1, int(time.monotonic() * 1000))
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self._lm.detect_for_video(img, self._t)
        lms = list(getattr(res, "hand_landmarks", None) or [])
        handed = list(getattr(res, "handedness", None) or [])
        if not lms:
            return _NS(multi_hand_landmarks=None, multi_handedness=[])
        mhands = [_NS(landmark=list(hand)) for hand in lms]
        mness = []
        for h in handed:
            try:
                label = h[0].category_name
            except Exception:
                label = "Right"
            if label not in ("Left", "Right"):
                label = "Right"
            mness.append(_NS(classification=[_NS(label=label)]))
        # Pad handedness if the model returned fewer labels than hands.
        while len(mness) < len(mhands):
            mness.append(_NS(classification=[_NS(label="Right")]))
        return _NS(multi_hand_landmarks=mhands, multi_handedness=mness)

    def close(self):
        try:
            self._lm.close()
        except Exception:
            pass


def _open_camera():
    """Open the webcam, verifying it actually delivers frames.

    On Windows the default MSMF backend can report isOpened() == True
    while never delivering a frame; DirectShow (CAP_DSHOW) is tried
    first there. Returns an opened capture, or None.
    """
    import cv2
    makers = []
    if os.name == "nt" and hasattr(cv2, "CAP_DSHOW"):
        makers.append(lambda: cv2.VideoCapture(0, cv2.CAP_DSHOW))
    makers.append(lambda: cv2.VideoCapture(0))
    for make in makers:
        try:
            cap = make()
        except Exception:
            continue
        if cap is None:
            continue
        try:
            if not cap.isOpened():
                cap.release()
                continue
            try:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
            except Exception:
                pass
            # Some webcams drop the first few frames while warming up.
            for _attempt in range(10):
                ok, _ = cap.read()
                if ok:
                    return cap
                time.sleep(0.05)
            cap.release()
        except Exception:
            try:
                cap.release()
            except Exception:
                pass
    return None


class Tracker:
    def __init__(self, mode="AI"):
        self.mode = mode  # "AI" | "CLASSIC" | "MOUSE"
        self.lock = threading.Lock()
        self.running = False
        self.thread = None
        self.camera_ok = False
        self.message = ""
        # Normalised tips/bases (or None): red = Left hand, blue = Right hand.
        self.red_tip = None
        self.blue_tip = None
        self.red_base = None
        self.blue_base = None
        self.red_found = False
        self.blue_found = False
        self.landmarks = []  # [({"points": [(nx,ny)...], "hand": "Left"/"Right"})]
        self.pip_frame = None  # small BGR frame (mirrored, annotated) for PiP/calibration
        self.mask_frame = None  # small binary mask (CLASSIC mode)
        self.hsv_low = list(DEFAULT_HSV_LOW)
        self.hsv_high = list(DEFAULT_HSV_HIGH)
        # Tracking-loss stats (reset per song by game).
        self.total_frames = 0
        self.lost_frames = 0

    # ---------------- lifecycle ----------------
    def start(self):
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=2.0)
            self.thread = None

    def reset_stats(self):
        with self.lock:
            self.total_frames = 0
            self.lost_frames = 0

    def tracking_loss_pct(self):
        with self.lock:
            if self.total_frames <= 0:
                return 0.0
            return 100.0 * self.lost_frames / self.total_frames

    def get_state(self):
        with self.lock:
            return {
                "mode": self.mode,
                "camera_ok": self.camera_ok,
                "message": self.message,
                "red_tip": self.red_tip,
                "blue_tip": self.blue_tip,
                "red_base": self.red_base,
                "blue_base": self.blue_base,
                "red_found": self.red_found,
                "blue_found": self.blue_found,
                "landmarks": [dict(h) for h in self.landmarks],
                "pip_frame": None if self.pip_frame is None else self.pip_frame.copy(),
                "mask_frame": None if self.mask_frame is None else self.mask_frame.copy(),
                "hsv_low": list(self.hsv_low),
                "hsv_high": list(self.hsv_high),
            }

    # ---------------- internals ----------------
    def _loop(self):
        try:
            import cv2
        except Exception as e:
            with self.lock:
                self.camera_ok = False
                self.message = "OpenCV import failed: %s (press M for mouse)" % e
            return
        cap = None
        try:
            cap = _open_camera()
            if cap is None or not cap.isOpened():
                with self.lock:
                    self.camera_ok = False
                    self.message = "No camera found — mouse mode (M)"
                return
            with self.lock:
                self.camera_ok = True
                self.message = ""
        except Exception as e:
            with self.lock:
                self.camera_ok = False
                self.message = "Camera error: %s (press M for mouse)" % e
            return

        hands = None
        try:
            if self.mode != "MOUSE":
                hands = self._init_hands()
        except Exception:
            hands = None

        ema = {"red": None, "blue": None}
        hands_retry_at = 0.0  # throttle for hand-tracker (re)initialisation
        last_mode = self.mode
        last_frame_at = time.monotonic()
        while self.running:
            try:
                mode = self.mode
                if mode != last_mode:
                    ema = {"red": None, "blue": None}
                    last_mode = mode
                    last_frame_at = time.monotonic()
                if mode == "MOUSE":
                    time.sleep(0.05)
                    continue
                ok, frame = cap.read()
                if not ok or frame is None:
                    if time.monotonic() - last_frame_at > CAMERA_TIMEOUT:
                        self._camera_lost()
                    time.sleep(0.02)
                    continue
                last_frame_at = time.monotonic()
                with self.lock:
                    if not self.camera_ok:  # camera came back
                        self.camera_ok = True
                        self.message = ""
                    elif self.message.startswith("Tracking error"):
                        self.message = ""
                try:
                    frame = cv2.resize(frame, (CAM_W, CAM_H))
                except Exception:
                    pass
                frame = cv2.flip(frame, 1)  # mirrored
                if mode == "AI":
                    if hands is None and time.time() >= hands_retry_at:
                        try:
                            hands = self._init_hands()
                        except Exception:
                            hands = None
                            hands_retry_at = time.time() + 2.0
                    self._process_ai(frame, hands, ema)
                else:
                    self._process_classic(frame, ema)
            except Exception as e:
                with self.lock:
                    self.message = "Tracking error: %s" % e
                time.sleep(0.05)
        try:
            if hands is not None:
                hands.close()
        except Exception:
            pass
        try:
            if cap is not None:
                cap.release()
        except Exception:
            pass

    def _camera_lost(self):
        with self.lock:
            self.camera_ok = False
            self.message = "Camera failed: no frames (press M for mouse)"
            self.red_tip = self.blue_tip = None
            self.red_base = self.blue_base = None
            self.red_found = self.blue_found = False
            self.landmarks = []
            self.pip_frame = self.mask_frame = None

    def _init_hands(self):
        import mediapipe as mp
        # Legacy Solutions API (mediapipe 0.10.x, Python 3.11).
        try:
            solutions = getattr(mp, "solutions", None)
            if solutions is not None:
                legacy = solutions.hands.Hands(
                    static_image_mode=False,
                    max_num_hands=2,
                    model_complexity=0,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                with self.lock:
                    self.message = ""
                return legacy
        except Exception:
            pass
        # Tasks API (mediapipe >= 0.10.30, Python 3.13+). Needs the model bundle.
        try:
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision
            model = _find_hand_model()
            if model is None:
                raise RuntimeError(
                    "hand_landmarker.task not found — download it next to "
                    "tracking.py (press M for mouse mode)")
            base = mp_tasks.BaseOptions(model_asset_path=model)
            opts = vision.HandLandmarkerOptions(
                base_options=base,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5)
            landmarker = vision.HandLandmarker.create_from_options(opts)
            with self.lock:
                self.message = ""
            return _TasksHands(landmarker)
        except Exception as e:
            with self.lock:
                self.message = "Hand tracking unavailable: %s (press M for mouse)" % e
            raise

    def _smooth(self, ema, key, pt):
        prev = ema.get(key)
        if prev is None or pt is None:
            ema[key] = pt
            return pt
        sm = (EMA_ALPHA * pt[0] + (1 - EMA_ALPHA) * prev[0],
              EMA_ALPHA * pt[1] + (1 - EMA_ALPHA) * prev[1])
        ema[key] = sm
        return sm

    def _store_pip(self, frame, draw_landmarks=True, landmarks_px=None):
        try:
            import cv2
            small = cv2.resize(frame, (PREVIEW_W, PREVIEW_H))
            if draw_landmarks and landmarks_px:
                for pts in landmarks_px:
                    for (x, y) in pts:
                        sx = int(x * PREVIEW_W / CAM_W)
                        sy = int(y * PREVIEW_H / CAM_H)
                        cv2.circle(small, (sx, sy), 2, (0, 255, 0), -1)
            with self.lock:
                self.pip_frame = small
        except Exception:
            pass

    def _process_ai(self, frame, hands, ema):
        import cv2
        tips = {"red": None, "blue": None}
        bases = {"red": None, "blue": None}
        norm_lms = []
        lm_draw = []
        try:
            if hands is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = hands.process(rgb)
                if res and res.multi_hand_landmarks:
                    try:
                        handed = [h.classification[0].label for h in res.multi_handedness]
                    except Exception:
                        handed = ["Right"] * len(res.multi_hand_landmarks)
                    for lm, label in zip(res.multi_hand_landmarks, handed):
                        pts = [(p.x * CAM_W, p.y * CAM_H) for p in lm.landmark]
                        if len(pts) <= 8:
                            continue
                        lm_draw.append(pts)
                        norm_lms.append({"points": [(x / CAM_W, y / CAM_H) for (x, y) in pts],
                                         "hand": label})
                        color = "red" if label == "Left" else "blue"
                        if tips[color] is not None:  # both hands got the same label
                            color = "blue" if color == "red" else "red"
                            if tips[color] is not None:
                                continue
                        wx, wy = pts[0]
                        tx, ty = pts[8]
                        # Saber: wrist -> fingertip, extended 1.5x beyond fingertip.
                        ex = wx + (tx - wx) * 1.5
                        ey = wy + (ty - wy) * 1.5
                        tips[color] = (ex / CAM_W, ey / CAM_H)
                        bases[color] = (wx / CAM_W, wy / CAM_H)
                        # Draw saber line on frame for PiP.
                        cv2.line(frame, (int(wx), int(wy)), (int(ex), int(ey)),
                                 (0, 0, 255) if color == "red" else (255, 0, 0), 3)
        except Exception as e:
            with self.lock:
                self.message = "Tracking error: %s" % e
        # A lost hand resets its smoothing, so it reappears where it really is.
        for color in tips:
            tips[color] = self._smooth(ema, color, tips[color])
        found_any = any(t is not None for t in tips.values())
        with self.lock:
            self.red_tip, self.blue_tip = tips["red"], tips["blue"]
            self.red_base, self.blue_base = bases["red"], bases["blue"]
            self.red_found = tips["red"] is not None
            self.blue_found = tips["blue"] is not None
            self.landmarks = norm_lms
            self.total_frames += 1
            if not found_any:
                self.lost_frames += 1
        self._store_pip(frame, True, lm_draw)

    def _process_classic(self, frame, ema):
        import cv2
        with self.lock:
            low = np.array(self.hsv_low, dtype=np.uint8)
            high = np.array(self.hsv_high, dtype=np.uint8)
        tip = None
        found = False
        try:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, low, high)
            kernel = np.ones((5, 5), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                c = max(contours, key=cv2.contourArea)
                if cv2.contourArea(c) > 300:
                    M = cv2.moments(c)
                    if M["m00"] > 0:
                        cx = M["m10"] / M["m00"]
                        cy = M["m01"] / M["m00"]
                        tip = self._smooth(ema, "blue", (cx / CAM_W, cy / CAM_H))
                        found = True
                        cv2.circle(frame, (int(cx), int(cy)), 8, (255, 0, 0), -1)
                        cv2.drawContours(frame, [c], -1, (0, 255, 0), 2)
            with self.lock:
                self.mask_frame = cv2.resize(mask, (PREVIEW_W, PREVIEW_H))
        except Exception:
            pass
        if not found:
            ema["blue"] = None
        with self.lock:
            # CLASSIC: one saber only -> expose as BLUE saber.
            self.blue_tip = tip
            self.blue_base = None
            self.blue_found = found
            self.red_tip = None
            self.red_base = None
            self.red_found = False
            self.landmarks = []
            self.total_frames += 1
            if not found:
                self.lost_frames += 1
        self._store_pip(frame, False, None)
