"""Background-thread webcam tracking: AI (MediaPipe Hands) / CLASSIC (HSV blob).

The game loop never blocks: it calls get_state() for the latest result.
All camera/tracking code is wrapped in try/except; on failure the tracker
reports camera_ok=False and the game auto-switches to mouse mode.
Coordinates are NORMALISED (0..1, mirrored) so the game can scale to any window.
"""
import hashlib
import os
import threading
import time
import urllib.request

import numpy as np

CAM_W, CAM_H = 640, 360
EMA_ALPHA = 0.5
PREVIEW_W, PREVIEW_H = 426, 240  # camera preview kept for PiP / calibration
CAMERA_TIMEOUT = 2.0  # seconds without a frame before the camera counts as dead
CAMERA_RETRY = 2.0  # pause between attempts to (re)open the camera
CAMERA_INDICES = (0, 1)
WARMUP_TIMEOUT = 3.0  # auto-exposure may need a few seconds after opening
BLACK_LEVEL = 10.0  # mean brightness (0..255) below which a frame counts as black
BLACK_TIMEOUT = 3.0  # seconds of black frames before the player is told
BLACK_MESSAGE = "Camera image is black: check the privacy shutter/switch or lens cover"

# Default HSV range for CLASSIC blob mode (tune on calibration screen).
DEFAULT_HSV_LOW = [90, 80, 80]
DEFAULT_HSV_HIGH = [130, 255, 255]

MODEL_FILENAME = "hand_landmarker.task"  # Tasks-API hand model (newer mediapipe)
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
MODEL_RETRY = 15.0  # pause after a failed hand-tracker initialisation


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


def _download_hand_model():
    """Fetch the official model bundle next to this file and return its path."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), MODEL_FILENAME)
    with urllib.request.urlopen(MODEL_URL, timeout=20) as resp:
        data = resp.read()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise RuntimeError("downloaded hand model failed its checksum")
    part = path + ".part"
    with open(part, "wb") as f:
        f.write(data)
    os.replace(part, path)  # never leave a half-written model behind
    return path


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


def _is_black(frame):
    return float(frame.mean()) < BLACK_LEVEL


def _crop_16_9(frame):
    """Centre-crop to 16:9 so resizing to CAM_W x CAM_H does not squash hands."""
    h, w = frame.shape[:2]
    if h * 16 > w * 9:
        new_h = w * 9 // 16
        top = (h - new_h) // 2
        return frame[top:top + new_h]
    new_w = h * 16 // 9
    left = (w - new_w) // 2
    return frame[:, left:left + new_w]


def _release(cap):
    try:
        cap.release()
    except Exception:
        pass


def _probe(index, backend):
    """Open one camera/backend pair.

    Returns (capture or None, got_picture). isOpened() alone proves nothing:
    a backend can open yet deliver no frames, or only black ones. The capture
    resolution is left at the driver default because forcing one makes some
    webcams drop most of their frames.
    """
    import cv2
    cap = None
    try:
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            _release(cap)
            return None, False
        got_frame = False
        deadline = time.monotonic() + WARMUP_TIMEOUT
        while time.monotonic() < deadline:
            ok, frame = cap.read()
            if ok and frame is not None:
                got_frame = True
                if not _is_black(frame):
                    return cap, True
            else:
                time.sleep(0.05)
        if got_frame:
            return cap, False
    except Exception:
        pass
    if cap is not None:
        _release(cap)
    return None, False


def _open_camera():
    """Open the first webcam that shows a picture, else one that delivers black
    frames (covered lens), else return None.

    On Windows MSMF is tried before DirectShow: on some laptops DirectShow
    only delivers black frames at about 1 FPS from a working camera.
    """
    import cv2
    try:  # one warning per failed read would bury the console
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    except Exception:
        pass
    if os.name == "nt":
        backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW]
    else:
        backends = [cv2.CAP_ANY]
    black = None  # first (index, backend) that delivered only black frames
    for index in CAMERA_INDICES:
        for backend in backends:
            cap, got_picture = _probe(index, backend)
            if cap is None:
                continue
            if got_picture:
                return cap
            _release(cap)
            if black is None:
                black = (index, backend)
    if black is not None:
        return _probe(*black)[0]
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
        hands = None
        ema = {"red": None, "blue": None}
        hands_retry_at = 0.0  # throttle for hand-tracker (re)initialisation
        camera_retry_at = 0.0
        black_since = None
        just_opened = False
        last_mode = self.mode
        last_frame_at = time.monotonic()
        while self.running:
            try:
                mode = self.mode
                if mode != last_mode:
                    ema = {"red": None, "blue": None}
                    if last_mode == "MOUSE":
                        camera_retry_at = 0.0  # retry a lost camera at once
                        if cap is None:
                            with self.lock:
                                self.message = ""
                    last_mode = mode
                    last_frame_at = time.monotonic()
                if mode == "MOUSE":
                    time.sleep(0.05)
                    continue
                if cap is None:
                    if time.monotonic() < camera_retry_at:
                        time.sleep(0.05)
                        continue
                    cap = _open_camera()
                    if cap is None:
                        with self.lock:
                            self.camera_ok = False
                            self.message = "No camera found: check the privacy switch (C retries, M for mouse)"
                        camera_retry_at = time.monotonic() + CAMERA_RETRY
                        continue
                    with self.lock:
                        self.camera_ok = True
                        self.message = ""
                    black_since = None
                    just_opened = True
                    last_frame_at = time.monotonic()
                ok, frame = cap.read()
                if not ok or frame is None:
                    if time.monotonic() - last_frame_at > CAMERA_TIMEOUT:
                        # Reopen: a privacy switch or replug swaps the device.
                        self._camera_lost()
                        _release(cap)
                        cap = None
                        camera_retry_at = time.monotonic() + CAMERA_RETRY
                    time.sleep(0.02)
                    continue
                last_frame_at = time.monotonic()
                if not _is_black(frame):
                    black_since = None
                elif black_since is None:
                    # A camera that is black as soon as it opens already sat
                    # through the warm-up, so report it without waiting.
                    black_since = last_frame_at - (BLACK_TIMEOUT if just_opened else 0)
                just_opened = False
                black = (black_since is not None
                         and last_frame_at - black_since >= BLACK_TIMEOUT)
                with self.lock:
                    self.camera_ok = True
                    if black:
                        self.message = BLACK_MESSAGE
                    elif self.message.startswith(("Tracking error", BLACK_MESSAGE)):
                        self.message = ""
                frame = cv2.resize(_crop_16_9(frame), (CAM_W, CAM_H))
                frame = cv2.flip(frame, 1)  # mirrored
                if mode == "AI":
                    if hands is None and time.monotonic() >= hands_retry_at:
                        try:
                            hands = self._init_hands()
                        except Exception:
                            hands = None
                            hands_retry_at = time.monotonic() + MODEL_RETRY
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
        if cap is not None:
            _release(cap)

    def _camera_lost(self):
        with self.lock:
            self.camera_ok = False
            self.message = "Camera failed: no frames (C retries, M for mouse)"
            self.red_tip = self.blue_tip = None
            self.red_base = self.blue_base = None
            self.red_found = self.blue_found = False
            self.landmarks = []
            self.pip_frame = self.mask_frame = None

    def _clear_hand_message(self):
        """Drop hand-model status text without hiding a camera warning."""
        with self.lock:
            if self.message.startswith(("Downloading", "Hand tracking")):
                self.message = ""

    def _init_hands(self):
        import mediapipe as mp
        # Legacy Solutions API, if an older mediapipe is installed.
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
                self._clear_hand_message()
                return legacy
        except Exception:
            pass
        # Tasks API (mediapipe >= 0.10.30). Needs the model bundle.
        try:
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision
            model = _find_hand_model()
            if model is None:
                with self.lock:
                    self.message = "Downloading the hand model (8 MB, first run only)..."
                model = _download_hand_model()
            base = mp_tasks.BaseOptions(model_asset_path=model)
            opts = vision.HandLandmarkerOptions(
                base_options=base,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5)
            landmarker = vision.HandLandmarker.create_from_options(opts)
            self._clear_hand_message()
            return _TasksHands(landmarker)
        except Exception as e:
            with self.lock:
                self.message = "Hand tracking unavailable: %s (M for mouse)" % e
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
