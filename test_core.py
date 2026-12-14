"""Headless tests for Beat Shabber AI (no camera, no window, no network).

1. Beat detection on the generated 60 s / 120 BPM click track -> ~120 beats (+-10%).
2. Segment-rect intersection + swipe-direction + colour: 4 hand-written cases
   (hit, miss, wrong direction, wrong colour).
Run:  python test_core.py
"""
import os
import sys
import time

import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import core
import beats
import tracking

TMP_WAV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "songs", "_test_click.wav")
RECT = (100, 100, 80, 80)  # x, y, w, h -> covers (100..180, 100..180)


def test_beat_detection():
    beats.generate_click_track(TMP_WAV, bpm=120.0, seconds=60.0)
    times, tempo = beats.get_beat_times(TMP_WAV)
    n = len(times)
    print("beats found: %d (tempo %.1f)" % (n, tempo))
    assert 108 <= n <= 132, "expected ~120 beats in 60 s @120BPM, got %d" % n
    # Beats should be roughly evenly spaced at 0.5 s.
    gaps = [b - a for a, b in zip(times, times[1:])]
    avg = sum(gaps) / len(gaps)
    assert 0.4 <= avg <= 0.6, "mean beat gap %.3f s, expected ~0.5" % avg
    # Clean up wav + cache.
    for p in (TMP_WAV, TMP_WAV + beats.CACHE_SUFFIX):
        try:
            os.remove(p)
        except OSError:
            pass
    print("PASS beat detection (~120 beats, 0.5 s spacing)")


def test_stale_cache_ignored():
    song = TMP_WAV
    cache = song + beats.CACHE_SUFFIX
    try:
        beats.generate_click_track(song, bpm=120.0, seconds=5.0)
        with open(cache, "w", encoding="utf-8") as f:
            f.write('{"tempo": 1, "beats": [99.0]}')
        assert beats.get_beat_times(song)[0] == [99.0], "fresh cache should be used"
        old = os.path.getmtime(song) - 60
        os.utime(cache, (old, old))
        assert beats.get_beat_times(song)[0] != [99.0], "stale cache should be rebuilt"
        assert song not in beats.list_songs(), "_ prefixed files must stay hidden"
    finally:
        for p in (song, cache):
            if os.path.exists(p):
                os.remove(p)
    print("PASS beat cache invalidation")


def swipe(p0, p1, speed, color, arrow):
    return core.classify_cut(p0, p1, speed, color, RECT, "blue", arrow)


def test_hit():
    # Fast blue swipe straight down through the rect; arrow = down -> good.
    r = swipe((140, 40), (140, 200), 1500.0, "blue", "down")
    assert r == "good", "hit case -> %s" % r
    print("PASS hit (good cut)")


def test_miss():
    # Swipe far away from the rect -> no_hit even though fast + correct colour/dir.
    r = swipe((300, 300), (400, 400), 2000.0, "blue", "right")
    assert r == "no_hit", "miss case -> %s" % r
    # Too-slow swipe through the rect also must not count.
    r2 = core.classify_cut((140, 40), (140, 200), 50.0, "blue", RECT, "blue", "down")
    assert r2 == "no_hit", "slow swipe case -> %s" % r2
    print("PASS miss (no intersection / too slow)")


def test_wrong_direction():
    # Blue swipe through rect but horizontal while arrow demands down -> bad_direction.
    r = swipe((40, 140), (220, 140), 1500.0, "blue", "down")
    assert r == "bad_direction", "wrong-direction case -> %s" % r
    print("PASS wrong direction (bad cut)")


def test_wrong_colour():
    # Red swipe through a blue block with correct direction -> bad_colour.
    r = swipe((140, 40), (140, 200), 1500.0, "red", "down")
    assert r == "bad_colour", "wrong-colour case -> %s" % r
    print("PASS wrong colour (bad cut)")


def test_scoring_helpers():
    assert core.multiplier_for_combo(0) == 1
    assert core.multiplier_for_combo(4) == 2
    assert core.multiplier_for_combo(8) == 4
    assert core.multiplier_for_combo(16) == 8
    assert core.is_hittable(9.80, 10.0) and not core.is_hittable(9.0, 10.0)
    assert core.is_missed(10.3, 10.0, False) and not core.is_missed(10.1, 10.0, False)
    assert not core.is_missed(11.0, 10.0, True)
    print("PASS scoring helpers (multiplier / windows)")


class _FakeCap:
    def __init__(self, level):
        self.level = level  # None = opens but never delivers a frame

    def isOpened(self):
        return True

    def read(self):
        if self.level is None:
            return False, None
        return True, np.full((480, 640, 3), self.level, np.uint8)

    def release(self):
        pass


def test_camera_selection():
    import cv2
    real_capture, real_warmup = cv2.VideoCapture, tracking.WARMUP_TIMEOUT
    tracking.WARMUP_TIMEOUT = 0.1
    try:
        def opened(levels):
            """levels: brightness per index; the same for every backend."""
            cv2.VideoCapture = lambda i, b: _FakeCap(levels.get(i))
            return tracking._open_camera()

        assert opened({0: 0, 1: 120}).level == 120, "a picture beats black frames"
        assert opened({0: 0}).level == 0, "black frames still count as a camera"
        assert opened({}) is None, "no frames at all means no camera"
    finally:
        cv2.VideoCapture, tracking.WARMUP_TIMEOUT = real_capture, real_warmup
    for shape in ((480, 640), (720, 1280), (600, 800), (360, 960)):
        h, w = tracking._crop_16_9(np.zeros(shape + (3,), np.uint8)).shape[:2]
        assert abs(w / h - 16 / 9) < 0.01, "crop of %s gave %dx%d" % (shape, w, h)
    print("PASS camera selection (black / missing) and 16:9 crop")


def _wait_for(condition, secs=5.0):
    end = time.monotonic() + secs
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.02)
    return False


def test_camera_reconnect():
    """Black feed is reported; a vanished camera is reopened when it returns."""
    cam = _FakeCap(0)
    saved = tracking._open_camera, tracking.CAMERA_TIMEOUT, tracking.CAMERA_RETRY, tracking.BLACK_TIMEOUT
    tracking._open_camera = lambda: None if cam.level is None else cam
    tracking.CAMERA_TIMEOUT = tracking.CAMERA_RETRY = tracking.BLACK_TIMEOUT = 0.1
    tracker = tracking.Tracker("CLASSIC")  # no hand model needed
    try:
        tracker.start()
        state = tracker.get_state
        assert _wait_for(lambda: state()["message"] == tracking.BLACK_MESSAGE), "black feed not reported"
        cam.level = 120
        assert _wait_for(lambda: state()["message"] == ""), "black warning not cleared"
        cam.level = None
        assert _wait_for(lambda: state()["message"].startswith("No camera")), "lost camera not noticed"
        assert not state()["camera_ok"]
        cam.level = 120
        assert _wait_for(lambda: state()["camera_ok"]), "camera not reopened"
    finally:
        tracker.stop()
        (tracking._open_camera, tracking.CAMERA_TIMEOUT,
         tracking.CAMERA_RETRY, tracking.BLACK_TIMEOUT) = saved
    print("PASS camera black warning and reconnect")


if __name__ == "__main__":
    test_beat_detection()
    test_stale_cache_ignored()
    test_hit()
    test_miss()
    test_wrong_direction()
    test_wrong_colour()
    test_scoring_helpers()
    test_camera_selection()
    test_camera_reconnect()
    print("ALL TESTS PASSED")
