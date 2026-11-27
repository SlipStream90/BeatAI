"""Pygame front-end: menu / calibration / play / end screens + hit detection FX."""
import csv
import json
import math
import os
import random
import time

import pygame

import beats
import core
from core import TRAVEL_TIME
from tracking import Tracker

W, H = 960, 540
VP = (W // 2, int(H * 0.36))  # vanishing point
LANE_X = [int(W * 0.30), int(W * 0.43), int(W * 0.57), int(W * 0.70)]
LANE_Y = int(H * 0.78)

RED = (255, 70, 90)
BLUE = (70, 175, 255)
BG = (8, 8, 20)
BG_HORIZON = (38, 18, 62)
WHITE = (235, 235, 245)
DIM = (150, 150, 175)
ACCENT = (120, 220, 255)
GOLD = (255, 220, 110)
GREEN = (120, 255, 150)
WARN = (255, 125, 125)

ARROWS = ["up", "down", "left", "right"]
COLORS = ["red", "blue"]
SINGLE_SABER_MODES = ("MOUSE", "CLASSIC")  # one saber, cuts both colours

TRAIL_LEN = 8
MENU_ROWS = 5
VOLUME_STEP = 0.1

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HIGHSCORE_PATH = os.path.join(BASE_DIR, "highscores.json")
RESULTS_PATH = os.path.join(BASE_DIR, "results.csv")


def _text(font, s, color=WHITE):
    return font.render(s, True, color)


def _shade(color, factor):
    return tuple(max(0, min(255, int(c * factor))) for c in color)


def _fit(font, s, max_w):
    """Trim a string with an ellipsis until it fits max_w pixels."""
    if font.size(s)[0] <= max_w:
        return s
    while s and font.size(s + "...")[0] > max_w:
        s = s[:-1]
    return s + "..."


def load_highscores():
    """Saved score entries; an unreadable or malformed file counts as empty."""
    try:
        with open(HIGHSCORE_PATH, encoding="utf-8") as f:
            data = json.load(f)
        return [e for e in data if isinstance(e, dict)]
    except (OSError, ValueError, TypeError):
        return []


def grade_for(accuracy):
    for grade, floor in (("S", 95.0), ("A", 85.0), ("B", 70.0), ("C", 50.0)):
        if accuracy >= floor:
            return grade
    return "D"


def _make_background():
    """Pre-rendered gradient sky + floor, blitted once per frame."""
    bg = pygame.Surface((W, H))
    horizon = VP[1]
    for y in range(H):
        if y <= horizon:
            k = (y / horizon) ** 2
        else:
            k = max(0.0, 1.0 - (y - horizon) / (H - horizon) * 1.6)
        col = tuple(int(a + (b - a) * k) for a, b in zip(BG, BG_HORIZON))
        pygame.draw.line(bg, col, (0, y), (W, y))
    rng = random.Random(7)
    for _ in range(90):
        v = rng.randint(60, 150)
        bg.set_at((rng.randrange(W), rng.randrange(horizon - 20)), (v, v, v + 40))
    return bg


def _make_glow(color, radius):
    """Soft radial glow, meant to be blitted with BLEND_RGB_ADD."""
    surf = pygame.Surface((radius * 2, radius * 2))
    for r in range(radius, 0, -2):
        k = (1.0 - r / radius) ** 2 * 0.65
        pygame.draw.circle(surf, _shade(color, k), (radius, radius), r)
    return surf


def draw_arrow(surf, arrow, cx, cy, size, color):
    s = size // 2
    if arrow == "up":
        pts = [(cx, cy - s), (cx - s, cy + s), (cx + s, cy + s)]
    elif arrow == "down":
        pts = [(cx, cy + s), (cx - s, cy - s), (cx + s, cy - s)]
    elif arrow == "left":
        pts = [(cx - s, cy), (cx + s, cy - s), (cx + s, cy + s)]
    else:
        pts = [(cx + s, cy), (cx - s, cy - s), (cx - s, cy + s)]
    pygame.draw.polygon(surf, color, pts)
    pygame.draw.polygon(surf, (15, 15, 25), pts, 2)


def block_rect_at(progress, lane):
    """Pseudo-3D: lerp vanishing point -> lane target, growing with progress."""
    p = max(0.0, min(1.15, progress))
    tx, ty = LANE_X[lane], LANE_Y
    cx = VP[0] + (tx - VP[0]) * p
    cy = VP[1] + (ty - VP[1]) * p
    size = 16 + p * 70
    size = max(8.0, size)
    return (cx - size / 2, cy - size / 2, size, size), (cx, cy), size


class Game:
    def __init__(self):
        pygame.init()
        try:
            pygame.mixer.init()
            self.audio_ok = True
        except Exception:
            self.audio_ok = False
        try:
            # SCALED keeps the 960x540 coordinate system in fullscreen / high-DPI.
            self.screen = pygame.display.set_mode((W, H), pygame.SCALED)
        except pygame.error:
            self.screen = pygame.display.set_mode((W, H))
        pygame.display.set_caption("Beat Shabber AI")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 30)
        self.big = pygame.font.Font(None, 72)
        self.huge = pygame.font.Font(None, 150)
        self.small = pygame.font.Font(None, 22)
        self.background = _make_background()
        self.glows = {"red": _make_glow(RED, 80), "blue": _make_glow(BLUE, 80)}
        self.state = "menu"
        self.tracker = Tracker("AI")
        self.tracker.start()
        self.mode = "AI"  # AI | CLASSIC | MOUSE
        self.songs = beats.ensure_song()
        self.song_idx = 0
        self.highscores = load_highscores()
        self.volume = 0.8
        self.banner = ""
        self.banner_until = 0.0
        self.debug = False
        self.hsv_sel = 0
        self.running = True
        # per-song
        self.beat_times = []
        self.tempo = 120.0
        self.duration = 60.0
        self.chart = []
        self.spawn_idx = 0
        self.active = []
        self.debris = []
        self.particles = []
        self.popups = []
        self.score = 0
        self.combo = 0
        self.max_combo = 0
        self.good = 0
        self.bad = 0
        self.miss = 0
        self.song_t0 = 0.0
        self.paused_at = None  # wall-clock time of the pause, None while running
        self.paused_song_time = 0.0
        self.music_started = False
        self.final_loss = 0.0
        self.new_best = False
        self.sabers = {}
        self.trails = {}
        self.reset_sabers()
        self.fps = 0.0
        self._last_state = {}
        self._fb_done = False

    # ---------------- helpers ----------------
    def say(self, msg, secs=4.0):
        self.banner = msg
        self.banner_until = time.time() + secs

    def song_time(self):
        if self.paused_at is not None:
            return self.paused_song_time
        if self.audio_ok and self.music_started:
            try:
                pos = pygame.mixer.music.get_pos()
                if pos is not None and pos >= 0:
                    return pos / 1000.0
            except Exception:
                pass
        return time.time() - self.song_t0

    def accuracy(self):
        total = self.good + self.bad + self.miss
        return 100.0 * self.good / total if total else 100.0

    def best_score(self, song_name):
        return max((e.get("score", 0) for e in self.highscores
                    if e.get("song") == song_name), default=None)

    def reset_sabers(self):
        self.sabers = {c: {"prev": None, "tip": None, "speed": 0.0, "found": False}
                       for c in COLORS}
        self.trails = {c: [] for c in COLORS}

    def refresh_songs(self):
        current = self.songs[self.song_idx] if self.songs else None
        self.songs = beats.ensure_song()
        self.song_idx = self.songs.index(current) if current in self.songs else 0
        self.say("Song list refreshed: %d found" % len(self.songs), 2.0)

    def change_volume(self, delta):
        self.volume = round(max(0.0, min(1.0, self.volume + delta)), 2)
        if self.audio_ok:
            pygame.mixer.music.set_volume(self.volume)
        self.say("Volume %d%%" % round(self.volume * 100), 1.5)

    def toggle_fullscreen(self):
        try:
            pygame.display.toggle_fullscreen()
        except pygame.error:
            self.say("Fullscreen is not available on this display")

    # ---------------- song flow ----------------
    def start_song(self):
        path = self.songs[self.song_idx]
        self.draw_loading(os.path.basename(path))
        try:
            self.beat_times, self.tempo = beats.get_beat_times(path)
        except Exception as e:
            self.say("Could not read this song: %s" % (str(e) or type(e).__name__), 6.0)
            self.state = "menu"
            return
        # Skip beats in the first second (audio fade-in / music start latency).
        self.beat_times = [b for b in self.beat_times if b >= 1.0]
        if not self.beat_times:
            self.beat_times = [i * 0.5 for i in range(2, 122)]
            self.tempo = 120.0
        self.duration = beats.audio_duration(path)
        # Build chart: random colour/arrow/lane; every 4th beat spawns two blocks.
        self.chart = []
        lanes = list(range(4))
        for i, bt in enumerate(self.beat_times):
            lane = random.choice(lanes)
            self.chart.append({"beat": bt, "lane": lane,
                               "color": random.choice(COLORS),
                               "arrow": random.choice(ARROWS)})
            if i % 4 == 3:
                lane2 = random.choice([n for n in lanes if n != lane])
                other = "blue" if self.chart[-1]["color"] == "red" else "red"
                self.chart.append({"beat": bt, "lane": lane2, "color": other,
                                   "arrow": random.choice(ARROWS)})
        self.chart.sort(key=lambda b: b["beat"])
        self.spawn_idx = 0
        self.active = []
        self.debris = []
        self.particles = []
        self.popups = []
        self.score = self.combo = self.max_combo = 0
        self.good = self.bad = self.miss = 0
        self.paused_at = None
        self.new_best = False
        self.banner = ""
        self.reset_sabers()
        self.tracker.reset_stats()
        self.music_started = False
        if self.audio_ok:
            try:
                pygame.mixer.music.load(path)
                pygame.mixer.music.set_volume(self.volume)
                pygame.mixer.music.play()
                self.music_started = True
            except Exception as e:
                self.say("Audio unavailable, playing silently: %s" % e)
        self.song_t0 = time.time()
        self.state = "play"

    def stop_music(self):
        try:
            if self.audio_ok:
                pygame.mixer.music.stop()
        except Exception:
            pass
        self.music_started = False
        self.paused_at = None

    def quit_to_menu(self):
        self.stop_music()
        self.state = "menu"

    def toggle_pause(self):
        if self.paused_at is None:
            self.paused_song_time = self.song_time()
            self.paused_at = time.time()
            if self.music_started:
                pygame.mixer.music.pause()
        else:
            self.song_t0 += time.time() - self.paused_at
            self.paused_at = None
            if self.music_started:
                pygame.mixer.music.unpause()
            self.reset_sabers()  # no phantom swipe from the pre-pause position

    def end_song(self):
        self.stop_music()
        # Mouse mode has no camera tracking, so there is nothing to lose.
        loss = 0.0 if self.mode == "MOUSE" else self.tracker.tracking_loss_pct()
        self.final_loss = loss
        acc = self.accuracy()
        song = os.path.basename(self.songs[self.song_idx])
        # High scores.
        self.highscores = load_highscores()
        best = self.best_score(song)
        self.new_best = self.score > 0 and (best is None or self.score > best)
        entry = {"song": song,
                 "mode": self.mode, "score": self.score,
                 "accuracy": round(acc, 1), "max_combo": self.max_combo,
                 "tracking_loss_pct": round(loss, 1)}
        self.highscores = sorted(self.highscores + [entry],
                                 key=lambda e: e.get("score", 0), reverse=True)[:20]
        try:
            with open(HIGHSCORE_PATH, "w", encoding="utf-8") as f:
                json.dump(self.highscores, f, indent=1)
        except OSError:
            self.say("Could not save high score")
        # P5: per-song comparison log (AI vs CLASSIC).
        try:
            new = not os.path.exists(RESULTS_PATH)
            with open(RESULTS_PATH, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["mode", "accuracy", "tracking_loss_pct"])
                w.writerow([self.mode, round(acc, 1), round(loss, 1)])
        except OSError:
            self.say("Could not write results.csv (is it open elsewhere?)")
        self.state = "end"

    # ---------------- per-frame ----------------
    def update_sabers(self, st, dt):
        dt = max(dt, 1e-4)
        for color in COLORS:
            s = self.sabers[color]
            s["prev"] = s["tip"]
        if self.mode == "MOUSE":
            mx, my = pygame.mouse.get_pos()
            s = self.sabers["blue"]
            s["tip"] = (float(mx), float(my))
            s["found"] = True
            self.sabers["red"]["tip"] = None
            self.sabers["red"]["found"] = False
        else:
            for color, key in (("red", "red_tip"), ("blue", "blue_tip")):
                nt = st.get(key)
                s = self.sabers[color]
                if st.get("camera_ok") and nt is not None:
                    tip = (nt[0] * W, nt[1] * H)
                    s["tip"] = tip
                    s["found"] = True
                else:
                    s["tip"] = None
                    s["found"] = False
        for color in COLORS:
            s = self.sabers[color]
            if s["tip"] is not None and s["prev"] is not None:
                d = math.hypot(s["tip"][0] - s["prev"][0], s["tip"][1] - s["prev"][1])
                s["speed"] = d / dt
            else:
                s["speed"] = 0.0
            if s["tip"] is None:
                self.trails[color] = []
            else:
                self.trails[color] = (self.trails[color] + [s["tip"]])[-TRAIL_LEN:]

    def judge_block(self, block, rect):
        """Judge one hittable block against both sabers. Returns True if consumed."""
        results = {}
        single = self.mode in SINGLE_SABER_MODES
        for color in COLORS:
            s = self.sabers[color]
            if s["found"] and s["tip"] is not None and s["prev"] is not None:
                # A lone saber counts as whatever colour the block is.
                cut_as = block["color"] if single else color
                results[cut_as] = core.classify_cut(
                    s["prev"], s["tip"], s["speed"], cut_as,
                    rect, block["color"], block["arrow"])
        if not results:
            return False
        if "good" in results.values():
            self.on_cut(block, rect, good=True)
            return True
        # Matching-colour swipe with wrong direction takes priority over wrong colour.
        ms = results.get(block["color"])
        if ms == "bad_direction":
            self.on_cut(block, rect, good=False)
            return True
        if "bad_colour" in results.values():
            self.on_cut(block, rect, good=False)
            return True
        return False

    def add_popup(self, text, x, y, color):
        self.popups.append({"text": text, "x": x, "y": y, "life": 0.7, "color": color})

    def on_cut(self, block, rect, good):
        cx = rect[0] + rect[2] / 2
        cy = rect[1] + rect[3] / 2
        if good:
            self.combo += 1
            self.max_combo = max(self.max_combo, self.combo)
            points = 100 * core.multiplier_for_combo(self.combo)
            self.score += points
            self.good += 1
            self.add_popup("+%d" % points, cx, cy - 40, GOLD)
        else:
            self.combo = 0
            self.bad += 1
            self.add_popup("BAD CUT", cx, cy - 40, WARN)
        # Split halves fly apart along the cut (arrow) direction + particles.
        dx, dy = core.ARROW_DIRS[block["arrow"]]
        col = RED if block["color"] == "red" else BLUE
        for sign in (-1, 1):
            self.debris.append({"x": cx, "y": cy,
                                "vx": dx * sign * 320 + random.uniform(-60, 60),
                                "vy": dy * sign * 320 - 120,
                                "size": rect[2] / 2, "angle": 0.0,
                                "va": random.uniform(-540, 540),
                                "life": 0.6, "color": col})
        for _ in range(14):
            a = random.uniform(0, math.tau)
            sp = random.uniform(80, 420)
            self.particles.append({"x": cx, "y": cy,
                                   "vx": math.cos(a) * sp, "vy": math.sin(a) * sp - 100,
                                   "life": random.uniform(0.25, 0.6),
                                   "max": 0.6,
                                   "color": col if good else (200, 200, 200)})

    def update_play(self, dt, st):
        now = self.song_time()
        # Spawn blocks whose travel window has opened.
        while (self.spawn_idx < len(self.chart) and
               self.chart[self.spawn_idx]["beat"] - TRAVEL_TIME <= now):
            b = dict(self.chart[self.spawn_idx])
            b.update({"hit": False, "counted_miss": False})
            self.active.append(b)
            self.spawn_idx += 1
        # Judge + expire.
        for b in self.active:
            if b["hit"] or b["counted_miss"]:
                continue
            prog = 1.0 - (b["beat"] - now) / TRAVEL_TIME
            rect, center, _ = block_rect_at(prog, b["lane"])
            if core.is_hittable(now, b["beat"]):
                if self.judge_block(b, rect):
                    b["hit"] = True
            if core.is_missed(now, b["beat"], b["hit"]):
                b["counted_miss"] = True
                self.miss += 1
                self.combo = 0
                self.add_popup("MISS", center[0], center[1] - 40, DIM)
        self.active = [b for b in self.active
                       if not (b["hit"] or b["counted_miss"])]
        # FX.
        for d in self.debris:
            d["life"] -= dt
            d["x"] += d["vx"] * dt
            d["y"] += d["vy"] * dt
            d["vy"] += 900 * dt
            d["angle"] += d["va"] * dt
        self.debris = [d for d in self.debris if d["life"] > 0]
        for p in self.particles:
            p["life"] -= dt
            p["x"] += p["vx"] * dt
            p["y"] += p["vy"] * dt
            p["vy"] += 700 * dt
        self.particles = [p for p in self.particles if p["life"] > 0]
        for p in self.popups:
            p["life"] -= dt
            p["y"] -= 50 * dt
        self.popups = [p for p in self.popups if p["life"] > 0]
        # Song over?
        last = self.chart[-1]["beat"] if self.chart else 0
        if now > max(last + 2.5, self.duration + 1.0):
            self.end_song()

    # ---------------- drawing ----------------
    def blit_center(self, font, s, y, color=WHITE, cx=W // 2):
        surf = _text(font, s, color)
        self.screen.blit(surf, (cx - surf.get_width() // 2, y))

    def blit_right(self, font, s, x, y, color=WHITE):
        surf = _text(font, s, color)
        self.screen.blit(surf, (x - surf.get_width(), y))

    def panel(self, rect, alpha=190, border=(70, 70, 115)):
        box = pygame.Surface((rect[2], rect[3]), pygame.SRCALPHA)
        pygame.draw.rect(box, (14, 14, 32, alpha), box.get_rect(), 0, 12)
        pygame.draw.rect(box, border, box.get_rect(), 1, 12)
        self.screen.blit(box, (rect[0], rect[1]))

    def glow(self, color_name, x, y):
        g = self.glows[color_name]
        self.screen.blit(g, (int(x) - g.get_width() // 2, int(y) - g.get_height() // 2),
                         special_flags=pygame.BLEND_RGB_ADD)

    def blit_frame(self, frame, rect):
        """Draw a BGR or greyscale camera frame scaled into rect."""
        try:
            if frame.ndim == 2:
                rgb = frame[:, :, None].repeat(3, axis=2)
            else:
                rgb = frame[:, :, ::-1]
            h, w = rgb.shape[:2]
            surf = pygame.image.frombuffer(rgb.tobytes(), (w, h), "RGB")
            self.screen.blit(pygame.transform.smoothscale(surf, rect[2:]), rect[:2])
        except Exception as e:
            self.screen.blit(_text(self.small, "Preview error: %s" % e, WARN), rect[:2])

    def draw_floor(self, beat_phase):
        """Perspective grid that scrolls towards the player."""
        horizon = VP[1]
        for x in range(-W, W * 2 + 1, 160):
            pygame.draw.line(self.screen, (34, 28, 66), VP, (x, H))
        scroll = (time.monotonic() if self.paused_at is None else 0.0) * 0.6 % 1.0
        for i in range(9):
            k = ((i + scroll) / 9.0) ** 2
            y = horizon + int(k * (H - horizon))
            pygame.draw.line(self.screen, _shade((80, 55, 140), 0.25 + k), (0, y), (W, y))
        pygame.draw.line(self.screen, _shade((140, 90, 220), 0.5 + beat_phase * 0.5),
                         (0, horizon), (W, horizon), 2)

    def beat_phase(self, now):
        """1.0 right on a beat, fading to 0 shortly after."""
        gap = min((abs(now - b["beat"]) for b in self.active), default=1.0)
        return max(0.0, 1.0 - gap / 0.18)

    def draw_block(self, b, rect, center, size, hot):
        col = RED if b["color"] == "red" else BLUE
        r = pygame.Rect(int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
        radius = max(2, int(size * 0.14))
        if hot:
            self.glow(b["color"], center[0], center[1])
        depth = max(2, int(size * 0.12))
        pygame.draw.rect(self.screen, _shade(col, 0.35), r.move(0, -depth), 0, radius)
        pygame.draw.rect(self.screen, _shade(col, 0.8), r, 0, radius)
        inner = r.inflate(-int(size * 0.18), -int(size * 0.18))
        pygame.draw.rect(self.screen, col, inner, 0, radius)
        pygame.draw.rect(self.screen, WHITE if hot else _shade(col, 1.5), r,
                         4 if hot else 2, radius)
        draw_arrow(self.screen, b["arrow"], int(center[0]), int(center[1]),
                   int(size * 0.62), WHITE)

    def draw_sabers(self):
        for color, col in (("red", RED), ("blue", BLUE)):
            s = self.sabers[color]
            if not s["found"] or s["tip"] is None:
                continue
            tip = (int(s["tip"][0]), int(s["tip"][1]))
            trail = self.trails.get(color, [])
            for i in range(1, len(trail)):
                k = i / len(trail)
                pygame.draw.line(self.screen, _shade(col, 0.25 + 0.6 * k),
                                 trail[i - 1], trail[i], max(1, int(10 * k)))
            self.glow(color, *tip)
            base_n = None
            if self.mode == "AI":
                base_n = self._last_state.get("%s_base" % color)
            if base_n is not None:
                base = (int(base_n[0] * W), int(base_n[1] * H))
                pygame.draw.line(self.screen, _shade(col, 0.55), base, tip, 13)
                pygame.draw.line(self.screen, col, base, tip, 8)
                pygame.draw.line(self.screen, WHITE, base, tip, 3)
                pygame.draw.circle(self.screen, DIM, base, 8)
            else:
                pygame.draw.circle(self.screen, col, tip, 12)
                pygame.draw.circle(self.screen, WHITE, tip, 12, 2)

    def draw_hud(self, now):
        mult = core.multiplier_for_combo(self.combo)
        # Song progress.
        end = max(self.duration, 0.1)
        pygame.draw.rect(self.screen, (30, 30, 55), (0, 0, W, 5))
        pygame.draw.rect(self.screen, ACCENT,
                         (0, 0, int(W * max(0.0, min(1.0, now / end))), 5))
        self.panel((12, 14, 190, 70))
        self.screen.blit(_text(self.small, "SCORE", DIM), (26, 22))
        self.screen.blit(_text(self.big, str(self.score), WHITE), (24, 36))
        self.panel((W - 202, 14, 190, 70))
        self.blit_right(self.small, "ACCURACY", W - 26, 22, DIM)
        self.blit_right(self.big, "%.1f%%" % self.accuracy(), W - 24, 36)
        if self.combo > 1:
            self.blit_center(self.big, str(self.combo), 20, GOLD if mult > 1 else WHITE)
            self.blit_center(self.small, "COMBO  x%d" % mult, 68, DIM)
        name = _fit(self.small, os.path.basename(self.songs[self.song_idx]), 330)
        self.screen.blit(_text(self.small, "%s  |  %s" % (name, self.mode), DIM), (16, H - 28))
        self.blit_right(self.small, "P pause   R restart   M mouse   C camera   ESC menu",
                        W - 16, H - 28, DIM)

    def draw_play(self, now):
        self.screen.blit(self.background, (0, 0))
        phase = self.beat_phase(now)
        self.draw_floor(phase)
        # Lane guides + landing targets.
        for lx in LANE_X:
            pygame.draw.line(self.screen, (60, 55, 100), VP, (lx, LANE_Y), 1)
            target = pygame.Rect(0, 0, 86, 86)
            target.center = (lx, LANE_Y)
            pygame.draw.rect(self.screen, _shade((90, 90, 150), 0.7 + phase * 0.6),
                             target, 2, 14)
        # Blocks far -> near.
        items = []
        for b in self.active:
            prog = 1.0 - (b["beat"] - now) / TRAVEL_TIME
            rect, center, size = block_rect_at(prog, b["lane"])
            items.append((prog, b, rect, center, size))
        items.sort(key=lambda t: t[0])
        for _, b, rect, center, size in items:
            self.draw_block(b, rect, center, size, core.is_hittable(now, b["beat"]))
        # Debris halves.
        for d in self.debris:
            s = max(2, int(d["size"] * (d["life"] / 0.6)))
            pts = [(-s // 2, -s // 2), (s // 2, -s // 2), (0, s // 2)]
            a = math.radians(d["angle"])
            ca, sa = math.cos(a), math.sin(a)
            rp = [(d["x"] + x * ca - y * sa, d["y"] + x * sa + y * ca) for x, y in pts]
            pygame.draw.polygon(self.screen, d["color"], rp)
        for p in self.particles:
            r = max(1, int(5 * p["life"] / p["max"]))
            pygame.draw.circle(self.screen, p["color"], (int(p["x"]), int(p["y"])), r)
        self.draw_sabers()
        for p in self.popups:
            self.blit_center(self.font, p["text"], int(p["y"]), p["color"], int(p["x"]))
        self.draw_hud(now)
        if self.paused_at is not None:
            self.panel((W // 2 - 210, H // 2 - 80, 420, 160), 235, ACCENT)
            self.blit_center(self.big, "PAUSED", H // 2 - 55, ACCENT)
            self.blit_center(self.font, "P / SPACE resume", H // 2 + 8)
            self.blit_center(self.small, "R restart      ESC menu", H // 2 + 42, DIM)

    def draw_loading(self, name):
        """Beat analysis blocks the loop, so paint this frame first."""
        self.screen.blit(self.background, (0, 0))
        self.blit_center(self.big, "ANALYSING BEATS", H // 2 - 50, ACCENT)
        self.blit_center(self.font, _fit(self.font, name, W - 80), H // 2 + 20)
        self.blit_center(self.small, "First play of a song can take a little while.",
                         H // 2 + 56, DIM)
        pygame.display.flip()
        pygame.event.pump()

    def draw_menu(self, st):
        self.screen.blit(self.background, (0, 0))
        self.draw_floor(0.0)
        title_w = self.big.size("BEAT SHABBER AI")[0]
        x = W // 2 - title_w // 2
        self.screen.blit(_text(self.big, "BEAT SHABBER AI", RED), (x - 3, 39))
        self.screen.blit(_text(self.big, "BEAT SHABBER AI", BLUE), (x + 3, 45))
        self.screen.blit(_text(self.big, "BEAT SHABBER AI", WHITE), (x, 42))
        self.blit_center(self.font, "Webcam Beat Saber  |  CV demo  |  Mode: %s" % self.mode,
                         102, ACCENT)
        if self.mode != "MOUSE":
            if st.get("message"):
                status, col = st["message"], WARN
            elif st.get("camera_ok"):
                status, col = "Camera ready", GREEN
            else:
                status, col = "Starting camera...", DIM
        else:
            status, col = "Mouse mode: no camera needed", DIM
        self.blit_center(self.small, _fit(self.small, status, W - 40), 132, col)
        # Scrolling song list with the best score per song.
        self.panel((150, 164, W - 300, MENU_ROWS * 40 + 24))
        first = max(0, min(self.song_idx - MENU_ROWS // 2, len(self.songs) - MENU_ROWS))
        for row, i in enumerate(range(first, min(first + MENU_ROWS, len(self.songs)))):
            y = 176 + row * 40
            name = os.path.basename(self.songs[i])
            selected = i == self.song_idx
            if selected:
                pygame.draw.rect(self.screen, (52, 44, 100), (162, y, W - 324, 36), 0, 8)
                pygame.draw.rect(self.screen, ACCENT, (162, y, 5, 36), 0, 2)
            self.screen.blit(_text(self.font, _fit(self.font, name, 440),
                                   GOLD if selected else WHITE), (182, y + 8))
            best = self.best_score(name)
            self.blit_right(self.small, "no score yet" if best is None else "BEST %d" % best,
                            W - 178, y + 11, WHITE if selected else DIM)
        self.blit_center(self.small, "Song %d of %d" % (self.song_idx + 1, len(self.songs)),
                         402, DIM)
        self.blit_center(self.font, "ENTER start    UP/DOWN select    K calibrate    ESC quit",
                         H - 86)
        self.blit_center(self.small,
                         "C AI/CLASSIC   M mouse   F fullscreen   +/- volume   "
                         "F5 rescan songs   D debug", H - 56, DIM)
        hint = ("One saber cuts both colours." if self.mode in SINGLE_SABER_MODES
                else "Left hand = RED, right hand = BLUE.")
        self.blit_center(self.small, hint + " Swipe along the arrow.", H - 30, DIM)

    def draw_calibration(self, st):
        self.screen.fill(BG)
        self.screen.blit(_text(self.font, "CALIBRATION  |  %s mode" % self.mode, ACCENT), (20, 16))
        self.screen.blit(_text(self.small, "C switch tracking    M mouse    ENTER / ESC back",
                               DIM), (20, H - 62))
        view = (20, 52, 640, 360)
        self.panel((view[0] - 4, view[1] - 4, view[2] + 8, view[3] + 8))
        frame = None
        if self.mode != "MOUSE":
            frame = st.get("mask_frame" if self.mode == "CLASSIC" else "pip_frame")
        if frame is not None:
            self.blit_frame(frame, view)
        else:
            note = ("Camera is off in mouse mode" if self.mode == "MOUSE"
                    else "No camera frame yet...")
            self.blit_center(self.font, note, view[1] + 170, DIM, view[0] + view[2] // 2)
        x, y = 690, 66
        self.panel((676, 48, 264, 368))
        if self.mode == "CLASSIC":
            names = ["H low", "H high", "S low", "S high", "V low", "V high"]
            vals = st.get("hsv_low", [0, 0, 0]) + st.get("hsv_high", [0, 0, 0])
            order = [0, 3, 1, 4, 2, 5]
            for i, idx in enumerate(order):
                sel = i == self.hsv_sel
                col = GOLD if sel else WHITE
                self.screen.blit(_text(self.font, "%s%s" % ("> " if sel else "  ", names[i]),
                                       col), (x, y))
                self.blit_right(self.font, str(vals[idx]), 924, y, col)
                limit = 179 if i < 2 else 255
                pygame.draw.rect(self.screen, (40, 40, 70), (x, y + 24, 234, 5))
                pygame.draw.rect(self.screen, col, (x, y + 24, int(234 * vals[idx] / limit), 5))
                y += 50
            self.screen.blit(_text(self.small, "W/S select    LEFT/RIGHT adjust", DIM),
                             (x, y + 6))
            self.screen.blit(_text(self.small, "Hold SHIFT for steps of 10", DIM), (x, y + 28))
        elif self.mode == "AI":
            hands = st.get("landmarks") or []
            self.screen.blit(_text(self.font, "Hands detected: %d" % len(hands),
                                   GREEN if hands else WHITE), (x, y))
            for color, col, label in (("red", RED, "RED (left)"), ("blue", BLUE, "BLUE (right)")):
                y += 40
                found = st.get("%s_found" % color)
                pygame.draw.circle(self.screen, col if found else (60, 60, 80), (x + 8, y + 9), 8)
                self.screen.blit(_text(self.font, label, WHITE if found else DIM), (x + 26, y))
            self.screen.blit(_text(self.small, "Show both palms to the camera.", DIM),
                             (x, y + 48))
        else:
            self.screen.blit(_text(self.font, "Press C for camera", WHITE), (x, y))
        if self.mode != "MOUSE" and st.get("message"):
            self.screen.blit(_text(self.small, _fit(self.small, st["message"], W - 40), WARN),
                             (20, H - 34))

    def draw_end(self):
        self.screen.blit(self.background, (0, 0))
        self.draw_floor(0.0)
        self.blit_center(self.big, "RESULTS", 36, ACCENT)
        if self.new_best:
            self.blit_center(self.font, "NEW BEST SCORE!", 90, GOLD)
        self.panel((120, 124, 720, 300), 220)
        grade = grade_for(self.accuracy())
        grade_col = GOLD if grade in "SA" else (GREEN if grade == "B" else WHITE)
        self.blit_center(self.huge, grade, 200, grade_col, 250)
        self.blit_center(self.small, "RANK", 310, DIM, 250)
        loss = "n/a" if self.mode == "MOUSE" else "%.1f%%" % self.final_loss
        rows = [("Song", _fit(self.font, os.path.basename(self.songs[self.song_idx]), 330)),
                ("Mode", self.mode),
                ("Score", str(self.score)),
                ("Accuracy", "%.1f%%" % self.accuracy()),
                ("Good / bad / miss", "%d / %d / %d" % (self.good, self.bad, self.miss)),
                ("Max combo", str(self.max_combo)),
                ("Tracking loss", loss)]
        y = 150
        for label, value in rows:
            self.screen.blit(_text(self.font, label, DIM), (380, y))
            self.blit_right(self.font, value, 812, y)
            y += 38
        self.blit_center(self.font, "ENTER menu    R retry    ESC menu", H - 70, DIM)

    def draw_debug(self, st):
        if not self.debug:
            return
        self.blit_right(self.small, "FPS %.0f" % self.fps, W - 16, 96, GREEN)
        frame = st.get("pip_frame")
        if frame is not None and self.state == "play":  # would cover other screens' text
            rect = (W - 213 - 12, 116, 213, 120)
            self.blit_frame(frame, rect)
            pygame.draw.rect(self.screen, GREEN, rect, 1)

    def draw_banner(self):
        if not (self.banner and time.time() < self.banner_until):
            return
        t = _text(self.font, _fit(self.font, self.banner, W - 80), GOLD)
        y = {"menu": 422, "play": 96, "calib": H - 100, "end": H - 108}[self.state]
        x = W // 2 - t.get_width() // 2
        self.panel((x - 14, y - 7, t.get_width() + 28, t.get_height() + 14), 225)
        self.screen.blit(t, (x, y))

    # ---------------- main loop ----------------
    def set_mode(self, mode):
        if mode != self.mode:
            self.reset_sabers()
            self.tracker.reset_stats()  # loss % describes the current mode only
        self.mode = mode
        self.tracker.mode = mode
        self.say("Mode: %s" % mode)

    def check_camera(self, st):
        """Auto-fallback to the mouse if the camera is missing or dies mid-demo."""
        if st.get("camera_ok"):
            self._fb_done = False
            return
        msg = st.get("message") or ""
        if self.mode == "MOUSE" or self._fb_done:
            return
        if "No camera" in msg or "Camera error" in msg or "failed" in msg:
            self._fb_done = True
            self.set_mode("MOUSE")
            self.say("Camera failed, switched to mouse mode. " + msg, 6.0)

    def adjust_hsv(self, direction, step):
        # sel 0..5 -> (low/high list, channel, max)
        idx_map = [(0, 0, 179), (1, 0, 179), (0, 1, 255),
                   (1, 1, 255), (0, 2, 255), (1, 2, 255)]
        which, ch, hi = idx_map[self.hsv_sel]
        with self.tracker.lock:
            lst = self.tracker.hsv_low if which == 0 else self.tracker.hsv_high
            lst[ch] = max(0, min(hi, lst[ch] + direction * step))

    def handle_key(self, k, mod=0):
        # Keys that work everywhere.
        if k == pygame.K_d:
            self.debug = not self.debug
        elif k in (pygame.K_f, pygame.K_F11):
            self.toggle_fullscreen()
        elif k in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self.change_volume(-VOLUME_STEP)
        elif k in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
            self.change_volume(VOLUME_STEP)
        elif k == pygame.K_m:
            self.set_mode("MOUSE")
        elif k == pygame.K_c:
            self.set_mode("CLASSIC" if self.mode == "AI" else "AI")
        elif k == pygame.K_ESCAPE:
            # ESC steps back one screen; only the menu quits.
            if self.state == "menu":
                self.running = False
            else:
                self.quit_to_menu()
        elif self.state == "menu":
            if k == pygame.K_UP:
                self.song_idx = (self.song_idx - 1) % len(self.songs)
            elif k == pygame.K_DOWN:
                self.song_idx = (self.song_idx + 1) % len(self.songs)
            elif k == pygame.K_k:
                self.state = "calib"
            elif k == pygame.K_F5:
                self.refresh_songs()
            elif k in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                self.start_song()
        elif self.state == "calib":
            if k in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_BACKSPACE, pygame.K_k):
                self.state = "menu"
            elif k == pygame.K_w:
                self.hsv_sel = (self.hsv_sel - 1) % 6
            elif k == pygame.K_s:
                self.hsv_sel = (self.hsv_sel + 1) % 6
            elif k in (pygame.K_LEFT, pygame.K_RIGHT):
                self.adjust_hsv(-1 if k == pygame.K_LEFT else 1,
                                10 if mod & pygame.KMOD_SHIFT else 1)
        elif self.state == "play":
            if k == pygame.K_q:
                self.quit_to_menu()
            elif k in (pygame.K_p, pygame.K_SPACE):
                self.toggle_pause()
            elif k == pygame.K_r:
                self.stop_music()
                self.start_song()
        elif self.state == "end":
            if k in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                self.state = "menu"
            elif k == pygame.K_r:
                self.start_song()

    def frame(self, dt):
        """Process one frame: input, update, draw."""
        st = self.tracker.get_state()
        self._last_state = st
        self.check_camera(st)
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                self.running = False
            elif ev.type == pygame.KEYDOWN:
                self.handle_key(ev.key, ev.mod)
            elif ev.type == pygame.WINDOWFOCUSLOST:
                if self.state == "play" and self.paused_at is None:
                    self.toggle_pause()
        if self.state == "menu":
            self.draw_menu(st)
        elif self.state == "calib":
            self.draw_calibration(st)
        elif self.state == "play":
            if self.paused_at is None:
                self.update_sabers(st, dt)
                self.update_play(dt, st)
            if self.state == "play":  # may have ended mid-update
                self.draw_play(self.song_time())
        if self.state == "end":
            self.draw_end()
        self.draw_debug(st)
        self.draw_banner()
        pygame.display.flip()

    def run(self):
        try:
            while self.running:
                # Clamp dt so a stall (beat analysis, window drag) can't fling the FX.
                dt = min(self.clock.tick(60) / 1000.0, 0.1)
                self.fps = self.clock.get_fps()
                self.frame(dt)
        finally:
            self.close()

    def close(self):
        self.tracker.stop()
        self.stop_music()
        try:
            if self.audio_ok:
                pygame.mixer.quit()
        except Exception:
            pass
        pygame.quit()


def run():
    Game().run()
