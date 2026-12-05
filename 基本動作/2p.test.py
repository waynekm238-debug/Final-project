"""Hand Fighter 2P - two players, one webcam, one computer.

Install: python -m pip install opencv-python mediapipe
Run:     python stick_fighter_2p.py

Two players stand side by side in front of the webcam and raise ONE hand each.
The person on the left controls 1P (left fighter), the person on the right controls 2P.

Controls (each player, with their own hand):
  Move hand left / right ..................... walk
  Swipe DOWN ................................. slash
  Flick UP ................................... jump
  Hold hand LOW .............................. duck
  Fast flick TOWARD the enemy ................ dash slash          (skill 1)
  Fast flick AWAY from the enemy ............. backstep, invincible (skill 2)
  Hold hand HIGH and still, then swipe DOWN .. energy beam Lv1/Lv2  (skill 3)

  DUCK dodges SLASH and BEAM, JUMP dodges DASH, BACKSTEP dodges everything.
  S: sliders   R: restart   Q / Esc: quit
"""

import ctypes
from collections import deque
import math
import threading
import time
from pathlib import Path
import tempfile
from urllib.request import urlretrieve

import cv2
import mediapipe as mp
import numpy as np


WINDOW = "Hand Fighter 2P"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path(tempfile.gettempdir()) / "mediapipe_hand_landmarker.task"
CAMERA_SIZE = (640, 480)
RESOLUTION_STEPS = tuple(range(320, 641, 40))
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)

# ---------------- gestures (hand position is 0~1 of the camera picture) ----------------
SWIPE_MIN_Y = 0.12          # hand moves down this much in one tracking step -> slash
SWIPE_MAX_SECONDS = 0.45
JUMP_MIN_Y = 0.10           # hand flicks up this much -> jump
DASH_MIN_X = 0.09           # fast sideways flick -> dash slash / backstep
GESTURE_COOLDOWN = 0.35     # ignore gestures briefly after one, so the hand coming back doesn't count
MOVE_GAIN = 0.85            # how far the fighter walks when the hand moves sideways
CROUCH_ENTER = 0.70         # hand lower than this -> duck
CROUCH_EXIT = 0.60          # hand back above this -> stand up
CROUCH_HOLD = 0.15          # hand must stay low this long before ducking
CHARGE_MAX_Y = 0.42         # hand higher than this and still -> charge the beam
STILL_SPEED = 0.35          # slower than this counts as "still"
CHARGE_STEPS = (0.8, 1.6)   # seconds of holding to reach beam Lv1 / Lv2
CHARGE_KEEP = 4.0           # a full charge is lost after this many seconds unused

# ---------------- combat ----------------
MAX_HP = 100
SLASH_DMG = 8
DASH_DMG = 12
BEAM_DMG = (10, 18)         # Lv1, Lv2
ATTACK_SECONDS = 0.55
SLASH_REACH = 230           # pixels at 480p, scaled with the screen
DASH_REACH = 150
DASH_SECONDS = 0.20
DASH_SPEED = 1.4            # screen widths per second while dashing
DASH_COOLDOWN = 0.8
BACKSTEP_INVINCIBLE = 0.35
BEAM_SPEED = 0.9            # screen widths per second
KNOCKBACK = 40
MIN_GAP = 110               # fighters can't get closer than this
JUMP_RISE_SPEED = 1.55      # screen heights per second
JUMP_GRAVITY = 4.2

P1_ACCENT = (65, 220, 255)  # yellow (BGR)
P2_ACCENT = (255, 170, 60)  # blue (BGR)


def ensure_model() -> Path:
    if not MODEL_PATH.exists():
        print("Downloading the hand tracking model...")
        try:
            urlretrieve(MODEL_URL, MODEL_PATH)
        except Exception as exc:
            MODEL_PATH.unlink(missing_ok=True)
            raise RuntimeError("Could not download the hand model. Check your internet connection.") from exc
    return MODEL_PATH


def make_background(width: int, height: int):
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    for i in range(24):
        y0, y1 = i * height // 24, (i + 1) * height // 24
        shade = 24 + i
        cv2.rectangle(frame, (0, y0), (width, y1), (shade, shade // 2, shade // 2), -1)
    scale = height / 480
    tile = max(12, int(24 * scale))
    for i in range(0, width, tile * 3):
        building_h = int(height * (0.15 + ((i // max(1, tile * 3)) % 4) * 0.025))
        cv2.rectangle(frame, (i, int(height * .65) - building_h), (i + tile * 2, int(height * .82)), (35, 31, 55), -1)
    floor_y = int(height * .82)
    cv2.rectangle(frame, (0, floor_y), (width, height), (22, 28, 38), -1)
    cv2.rectangle(frame, (0, floor_y), (width, floor_y + max(5, int(8 * scale))), (70, 48, 90), -1)
    for x in range(-width, width * 2, tile * 4):
        cv2.line(frame, (width // 2, floor_y), (x, height), (38, 35, 52), max(1, int(scale)))
    # center line on the floor
    cv2.line(frame, (width // 2, floor_y + int(14 * scale)), (width // 2, height), (60, 50, 80), max(1, int(2 * scale)))
    return frame


def draw_stick_fighter(frame, x, ground_y, scale, phase, attacking, facing=1, crouch=0.0,
                       airborne=False, accent=P1_ACCENT, dim=1.0, flash=False) -> None:
    """Draw one fighter. facing: +1 looks right, -1 looks left. crouch: 0 standing ~ 1 ducking."""
    f = 1 if facing >= 0 else -1

    def c(col):
        return tuple(int(v * dim) for v in col)

    ink = c((90, 90, 255) if flash else (225, 235, 245))
    acc = c((80, 80, 255) if flash else accent)
    body = max(4, int(7 * scale))
    sy = scale * (1.0 - 0.38 * crouch)          # ducking squashes the body

    lunge = int((18 * scale) * math.sin(math.pi * min(1.0, max(0.0, phase)))) if attacking else 0
    x += f * lunge
    head_r = max(12, int(22 * scale))
    head = (x, ground_y - int(190 * sy))
    if dim >= 0.99:
        cv2.circle(frame, (head[0] + 4 * f, head[1] + 5), head_r, (20, 18, 30), -1)
    cv2.circle(frame, head, head_r, ink, body)
    ex0, ex1 = head[0] + f * int(7 * scale), head[0] + f * int(11 * scale)
    cv2.rectangle(frame, (min(ex0, ex1), head[1] - int(3 * scale)), (max(ex0, ex1), head[1] + int(2 * scale)), acc, -1)

    shoulder = (x, ground_y - int(155 * sy))
    hip = (x, ground_y - int(82 * sy))
    cv2.line(frame, shoulder, hip, ink, body)
    cv2.rectangle(frame, (shoulder[0] - int(17 * scale), shoulder[1] - int(5 * scale)),
                  (shoulder[0] + int(17 * scale), shoulder[1] + int(5 * scale)), acc, -1)
    cv2.rectangle(frame, (hip[0] - int(14 * scale), hip[1] - int(6 * scale)),
                  (hip[0] + int(14 * scale), hip[1] + int(6 * scale)), ink, -1)

    # legs: wider when ducking, tucked up in the air
    spread = 1.0 + 0.45 * crouch
    lift = int(26 * scale) if airborne else 0
    back_knee = (x - f * int(25 * scale * spread), ground_y - int(40 * sy) - lift)
    front_knee = (x + f * int(32 * scale * spread), ground_y - int(42 * sy) - lift)
    cv2.line(frame, hip, back_knee, ink, body)
    cv2.line(frame, back_knee, (x - f * int(49 * scale * spread), ground_y - lift // 2), ink, body)
    cv2.line(frame, hip, front_knee, ink, body)
    cv2.line(frame, front_knee, (x + f * int(55 * scale * spread), ground_y - lift // 2), ink, body)

    # guard arm and sword arm
    elbow = (x + f * int(28 * scale), ground_y - int(120 * sy))
    guard_hand = (x + f * int(47 * scale), ground_y - int(130 * sy))
    cv2.line(frame, shoulder, elbow, ink, body)
    cv2.line(frame, elbow, guard_hand, ink, body)
    sword_shoulder = (x + f * int(4 * scale), ground_y - int(153 * sy))
    hilt = (x + f * int(40 * scale), ground_y - int(140 * sy))
    blade_length = int(140 * scale)
    if attacking:
        sweep = min(1.0, max(0.0, phase / 0.38))
        angle = math.radians(-135) + (math.radians(40) - math.radians(-135)) * sweep
    else:
        angle = math.radians(-65)
    tip = (hilt[0] + f * int(blade_length * math.cos(angle)), hilt[1] + int(blade_length * math.sin(angle)))
    cv2.line(frame, sword_shoulder, hilt, ink, body)
    cv2.line(frame, hilt, tip, acc, max(4, int(13 * scale)))
    cv2.line(frame, hilt, tip, c((245, 250, 255)), max(2, int(4 * scale)))
    cv2.circle(frame, hilt, max(4, int(7 * scale)), c((75, 65, 100)), -1)


class Player:
    def __init__(self, pid, facing, accent, start_x):
        self.pid = pid
        self.facing = facing
        self.accent = accent
        self.start_x = start_x
        self.reset()

    def reset(self):
        self.x = self.start_x
        self.hp = MAX_HP
        self.jump_offset = 0.0
        self.jump_vy = 0.0
        self.crouching = False
        self.crouch_amt = 0.0
        self.low_since = None
        self.attack_started = -10.0
        self.last_gesture = -10.0
        self.dash_dir = 0
        self.dash_until = 0.0
        self.dash_ready = 0.0
        self.dash_attack = False
        self.dash_hit_done = True
        self.invincible_until = 0.0
        self.charge_level = 0
        self.charge_progress = 0.0
        self.still_since = None
        self.charge_reached = 0.0
        self.flash_until = 0.0
        self.last_palm = None
        self.last_palm_time = -10.0
        self.seen_pos = None
        self.seen_time = -10.0
        self.hand_points = None
        self.trail = deque(maxlen=20)
        self.ghosts = deque(maxlen=8)

    @property
    def on_ground(self):
        return self.jump_offset <= 0.0 and self.jump_vy == 0.0


def assign_hands(result, players, now):
    """Give each detected hand to 1P or 2P. Returns {1: (x, y, landmarks) or None, 2: ...}.
    Two hands: the left one is 1P. One hand: whoever had their hand closest to it last time."""
    hands = []
    if result is not None and result.hand_landmarks:
        for lm in result.hand_landmarks:
            x = 1.0 - sum(p.x for p in lm) / len(lm)    # mirrored, same as the screen
            y = sum(p.y for p in lm) / len(lm)
            hands.append((x, y, lm))
    slots = {1: None, 2: None}
    if len(hands) >= 2:
        hands.sort(key=lambda h: h[0])
        slots[1], slots[2] = hands[0], hands[-1]
    elif len(hands) == 1:
        h = hands[0]
        known = {pid: p.seen_pos for pid, p in players.items()
                 if p.seen_pos is not None and now - p.seen_time < 1.0}
        if known:
            pid = min(known, key=lambda k: (known[k][0] - h[0]) ** 2 + (known[k][1] - h[1]) ** 2)
        else:
            pid = 1 if h[0] < 0.5 else 2
        slots[pid] = h
    return slots


class Game:
    def __init__(self, width, height):
        self.w, self.h = width, height
        self.scale = height / 480
        self.ground_y = int(height * .82)
        self.p1 = Player(1, +1, P1_ACCENT, int(width * .28))
        self.p2 = Player(2, -1, P2_ACCENT, int(width * .72))
        self.players = {1: self.p1, 2: self.p2}
        self.beams = []
        self.floaters = []
        self.winner = None

    def opponent(self, p):
        return self.p2 if p is self.p1 else self.p1

    def reset(self):
        for p in self.players.values():
            p.reset()
        self.beams.clear()
        self.floaters.clear()
        self.winner = None

    def float_text(self, p, text, color, now):
        # keep the text below the hint lines at the top, even when the fighter is in the air
        y = max(int(190 * self.scale), self.ground_y - int(p.jump_offset) - int(240 * self.scale))
        self.floaters.append({"text": text, "x": p.x, "y": y, "t": now, "color": color})

    # ---------- input ----------
    def handle_hand(self, p, x, y, now, sens=1.0):
        s = self.scale
        opp = self.opponent(p)
        p.seen_pos = (x, y)
        p.seen_time = now
        if p.last_palm is not None:
            dtm = max(1e-3, now - p.last_palm_time)
            dx = (x - p.last_palm[0]) * sens
            dy = (y - p.last_palm[1]) * sens
            p.x += int(dx * self.w * MOVE_GAIN)                      # walk
            fresh = dtm <= SWIPE_MAX_SECONDS
            can = self.winner is None and now - p.last_gesture > GESTURE_COOLDOWN
            vertical = abs(dy) > abs(dx) * 1.2
            horizontal = abs(dx) > abs(dy) * 1.2
            if fresh and can:
                if vertical and dy >= SWIPE_MIN_Y and now - p.attack_started > ATTACK_SECONDS:
                    p.last_gesture = now
                    if p.charge_level > 0:                            # charged -> beam
                        self.fire_beam(p, now)
                    else:                                             # slash
                        p.attack_started = now
                        gap = (opp.x - p.x) * p.facing
                        if 0 < gap <= SLASH_REACH * s:
                            self.try_hit(p, opp, "slash", SLASH_DMG, now)
                elif vertical and -dy >= JUMP_MIN_Y and p.on_ground:  # jump
                    p.jump_vy = JUMP_RISE_SPEED * self.h
                    p.crouching = False
                    p.last_gesture = now
                elif horizontal and abs(dx) >= DASH_MIN_X and now >= p.dash_ready:
                    d = 1 if dx > 0 else -1
                    p.dash_dir = d
                    p.dash_until = now + DASH_SECONDS
                    p.dash_ready = now + DASH_COOLDOWN
                    p.last_gesture = now
                    if d == p.facing:                                 # toward enemy -> dash slash
                        p.dash_attack = True
                        p.dash_hit_done = False
                        p.attack_started = now
                    else:                                             # away -> backstep
                        p.dash_attack = False
                        p.dash_hit_done = True
                        p.invincible_until = now + BACKSTEP_INVINCIBLE
            # charge: hand held high and still
            speed = math.hypot(dx, dy) / dtm
            if (speed < STILL_SPEED and y < CHARGE_MAX_Y and p.on_ground
                    and not p.crouching and self.winner is None):
                if p.still_since is None:
                    p.still_since = now
                held = now - p.still_since
                lvl = sum(1 for t in CHARGE_STEPS if held >= t)
                if lvl > p.charge_level:
                    p.charge_level = lvl
                    p.charge_reached = now
                    self.float_text(p, f"CHARGE Lv{lvl}", p.accent, now)
                p.charge_progress = min(1.0, held / CHARGE_STEPS[-1])
            else:
                p.still_since = None
                p.charge_progress = p.charge_level / len(CHARGE_STEPS)
        # duck: hand held low
        if p.on_ground and y >= CROUCH_ENTER:
            if p.low_since is None:
                p.low_since = now
            if (not p.crouching and now - p.low_since >= CROUCH_HOLD
                    and now - p.last_gesture > GESTURE_COOLDOWN):
                p.crouching = True
                p.still_since = None
        else:
            p.low_since = None
            if p.crouching and (y <= CROUCH_EXIT or not p.on_ground):
                p.crouching = False
        p.last_palm = (x, y)
        p.last_palm_time = now

    def lose_hand(self, p, now):
        if now - p.last_palm_time > 0.3:
            p.last_palm = None
            p.hand_points = None
            p.trail.clear()
            p.crouching = False
            p.low_since = None
            p.still_since = None

    # ---------- combat ----------
    def fire_beam(self, p, now):
        s = self.scale
        lvl = p.charge_level
        p.charge_level = 0
        p.charge_progress = 0.0
        p.still_since = None
        p.attack_started = now
        sy = s * (1 - 0.38 * p.crouch_amt)
        self.beams.append({"owner": p, "x": float(p.x + p.facing * int(70 * s)),
                           "y": self.ground_y - int(p.jump_offset) - int(130 * sy),
                           "dir": p.facing, "lvl": lvl, "resolved": False})
        self.float_text(p, f"BEAM Lv{lvl}!", p.accent, now)

    def try_hit(self, att, dfn, kind, dmg, now):
        grey = (230, 230, 230)
        if now < dfn.invincible_until:
            self.float_text(dfn, "DODGE!", grey, now)
            return False
        if kind in ("slash", "beam") and dfn.crouch_amt > 0.5:
            self.float_text(dfn, "DUCK!", grey, now)
            return False
        if kind == "dash" and not dfn.on_ground:
            self.float_text(dfn, "JUMPED!", grey, now)
            return False
        dfn.hp = max(0, dfn.hp - dmg)
        dfn.flash_until = now + 0.25
        dfn.x += att.facing * int(KNOCKBACK * self.scale)
        self.float_text(dfn, f"-{dmg}", (70, 70, 255), now)
        if dfn.hp <= 0 and self.winner is None:
            self.winner = att
        return True

    def resolve_positions(self):
        lo, hi = int(self.w * 0.06), int(self.w * 0.94)
        gap = int(MIN_GAP * self.scale)
        a, b = self.p1, self.p2
        a.x = max(lo, min(hi - gap, a.x))
        b.x = max(lo + gap, min(hi, b.x))
        if b.x - a.x < gap:
            mid = (a.x + b.x) // 2
            a.x = max(lo, mid - gap // 2)
            b.x = a.x + gap
            if b.x > hi:
                b.x = hi
                a.x = hi - gap

    def update(self, now, dt):
        s = self.scale
        for p in (self.p1, self.p2):
            opp = self.opponent(p)
            if p.jump_offset > 0.0 or p.jump_vy != 0.0:              # jump physics
                p.jump_offset += p.jump_vy * dt
                p.jump_vy -= JUMP_GRAVITY * self.h * dt
                if p.jump_offset <= 0.0:
                    p.jump_offset = 0.0
                    p.jump_vy = 0.0
            target = 1.0 if p.crouching else 0.0                     # smooth duck animation
            p.crouch_amt += (target - p.crouch_amt) * min(1.0, dt * 14)
            if p.charge_level > 0 and now - p.charge_reached > CHARGE_KEEP and p.still_since is None:
                p.charge_level = 0
                p.charge_progress = 0.0
            if now < p.dash_until:                                   # dash movement
                p.x += int(p.dash_dir * DASH_SPEED * self.w * dt)
                p.ghosts.append((p.x, self.ground_y - int(p.jump_offset), p.crouch_amt, now))
                if p.dash_attack and not p.dash_hit_done:
                    if (opp.x - p.x) * p.facing <= DASH_REACH * s:
                        p.dash_hit_done = True
                        p.dash_until = now
                        if self.winner is None:
                            self.try_hit(p, opp, "dash", DASH_DMG, now)
            elif p.dash_attack and not p.dash_hit_done:
                p.dash_hit_done = True
        self.resolve_positions()
        for b in self.beams:                                         # beams fly
            b["x"] += b["dir"] * BEAM_SPEED * self.w * dt
            if not b["resolved"] and self.winner is None:
                dfn = self.opponent(b["owner"])
                if (dfn.x - b["x"]) * b["dir"] <= int(25 * s):
                    b["resolved"] = True
                    if self.try_hit(b["owner"], dfn, "beam", BEAM_DMG[b["lvl"] - 1], now):
                        b["dead"] = True
        self.beams = [b for b in self.beams if not b.get("dead") and -50 < b["x"] < self.w + 50]
        self.floaters = [f for f in self.floaters if now - f["t"] < 0.9]

    # ---------- drawing ----------
    def draw(self, frame, now):
        s = self.scale
        g = self.ground_y
        thin = max(1, int(2 * s / 1.5))
        for p in (self.p1, self.p2):
            cv2.ellipse(frame, (p.x, g + int(7 * s)), (int(80 * s), int(14 * s)), 0, 0, 360, (18, 18, 28), -1)
        for p in (self.p1, self.p2):
            for gx, gy, gc, gt in p.ghosts:                          # dash afterimages
                age = now - gt
                if age < 0.22:
                    draw_stick_fighter(frame, gx, gy, s, 0.0, False, p.facing, gc, False,
                                       p.accent, dim=0.35 * (1 - age / 0.22))
            cy = g - int(p.jump_offset) - int(110 * s * (1 - 0.38 * p.crouch_amt))
            if p.charge_level > 0:                                   # charged aura
                r = int((75 + 10 * math.sin(now * 12)) * s)
                col = p.accent if p.charge_level == 1 else (120, 120, 255)
                cv2.circle(frame, (p.x, cy), r, col, max(2, int((2 + 2 * p.charge_level) * s / 1.5)))
            elif p.still_since is not None and p.charge_progress > 0.05:
                cv2.circle(frame, (p.x, cy), int((30 + 45 * p.charge_progress) * s), p.accent, thin)
            if now < p.invincible_until:                             # backstep shield
                cv2.circle(frame, (p.x, cy), int(95 * s), (235, 235, 235), thin)
            attacking = 0 <= now - p.attack_started <= ATTACK_SECONDS
            draw_stick_fighter(frame, p.x, g - int(p.jump_offset), s, now - p.attack_started, attacking,
                               p.facing, p.crouch_amt, not p.on_ground, p.accent, 1.0, now < p.flash_until)
        for b in self.beams:
            bx, by = int(b["x"]), int(b["y"])
            r = int((16 if b["lvl"] == 1 else 26) * s)
            acc = b["owner"].accent
            cv2.line(frame, (bx - b["dir"] * int(70 * s), by), (bx, by), acc, max(2, r // 2))
            cv2.circle(frame, (bx, by), r, acc, -1)
            cv2.circle(frame, (bx, by), max(3, r // 2), (250, 250, 255), -1)
        for p in (self.p1, self.p2):                                 # the players' hands
            pts = tuple(p.trail)
            for a, b2 in zip(pts, pts[1:]):
                cv2.line(frame, a, b2, p.accent, max(2, int(3 * s)))
            if p.hand_points:
                for a, b2 in HAND_CONNECTIONS:
                    cv2.line(frame, p.hand_points[a], p.hand_points[b2], p.accent, thin)
                for pt in p.hand_points:
                    cv2.circle(frame, pt, max(2, int(3 * s / 1.5)), (240, 240, 240), -1)
                lx, ly = p.hand_points[0]
                cv2.putText(frame, f"{p.pid}P", (lx - int(14 * s), ly + int(30 * s)),
                            cv2.FONT_HERSHEY_SIMPLEX, .6 * s, p.accent, thin)
        for f in self.floaters:
            age = now - f["t"]
            size = .7 * s
            th = max(2, int(2 * s))
            (tw, _), _ = cv2.getTextSize(f["text"], cv2.FONT_HERSHEY_SIMPLEX, size, th)
            cv2.putText(frame, f["text"], (int(f["x"] - tw / 2), int(f["y"] - age * 40 * s)),
                        cv2.FONT_HERSHEY_SIMPLEX, size, f["color"], th)
        self.draw_hud(frame, now)

    def draw_hud(self, frame, now):
        s, w, h = self.scale, self.w, self.h
        font = cv2.FONT_HERSHEY_SIMPLEX
        bar_w, bar_h = int(w * 0.36), int(16 * s)
        top, margin = int(18 * s), int(30 * s)
        for p in (self.p1, self.p2):
            x0 = margin if p.pid == 1 else w - margin - bar_w
            ratio = p.hp / MAX_HP
            fill = int(bar_w * ratio)
            col = (80, 200, 90) if ratio > .5 else (40, 190, 235) if ratio > .25 else (60, 60, 235)
            cv2.rectangle(frame, (x0, top), (x0 + bar_w, top + bar_h), (45, 35, 55), -1)
            if p.pid == 1:
                cv2.rectangle(frame, (x0, top), (x0 + fill, top + bar_h), col, -1)
            else:
                cv2.rectangle(frame, (x0 + bar_w - fill, top), (x0 + bar_w, top + bar_h), col, -1)
            cv2.rectangle(frame, (x0, top), (x0 + bar_w, top + bar_h), p.accent, max(1, int(2 * s / 1.5)))
            dash_txt = "DASH OK" if now >= p.dash_ready else "DASH .."
            if p.charge_level:
                beam_txt = f"BEAM Lv{p.charge_level}"
            elif p.still_since is not None and p.charge_progress > .05:
                beam_txt = "CHARGING"
            else:
                beam_txt = "BEAM -"
            info = f"{p.pid}P  HP {p.hp}   {dash_txt}   {beam_txt}"
            (tw, _), _ = cv2.getTextSize(info, font, .5 * s, max(1, int(s)))
            ty = top + bar_h + int(20 * s)
            cv2.putText(frame, info, (x0 if p.pid == 1 else x0 + bar_w - tw, ty), font, .5 * s, p.accent, max(1, int(s)))
            cb_w, cb_h, cb_y = int(bar_w * 0.5), int(6 * s), ty + int(10 * s)
            cbx = x0 if p.pid == 1 else x0 + bar_w - cb_w
            cv2.rectangle(frame, (cbx, cb_y), (cbx + cb_w, cb_y + cb_h), (45, 35, 55), -1)
            cv2.rectangle(frame, (cbx, cb_y), (cbx + int(cb_w * p.charge_progress), cb_y + cb_h), p.accent, -1)
        (tw, _), _ = cv2.getTextSize("VS", font, .9 * s, max(2, int(2 * s)))
        cv2.putText(frame, "VS", (w // 2 - tw // 2, top + bar_h), font, .9 * s, (230, 220, 245), max(2, int(2 * s)))
        hints = [
            "WALK: hand L/R  |  SLASH: swipe DOWN  |  JUMP: flick UP  |  DUCK: hold hand LOW",
            "DASH: flick toward foe  |  BACKSTEP: flick away  |  BEAM: hold hand HIGH, then swipe DOWN",
            "DUCK dodges SLASH & BEAM  |  JUMP dodges DASH  |  BACKSTEP dodges everything",
        ]
        y = int(92 * s)
        for line in hints:
            (tw, _), _ = cv2.getTextSize(line, font, .42 * s, max(1, int(s)))
            cv2.putText(frame, line, (w // 2 - tw // 2, y), font, .42 * s, (170, 205, 230), max(1, int(s)))
            y += int(18 * s)
        if self.winner is not None:
            band = frame[h // 2 - int(70 * s):h // 2 + int(60 * s), :]   # dark band so the text reads over the fighters
            band[:] = (band * 0.35).astype(band.dtype)
            text = f"{self.winner.pid}P WINS!"
            th = max(3, int(4 * s))
            (tw, _), _ = cv2.getTextSize(text, font, 2.0 * s, th)
            cv2.putText(frame, text, (w // 2 - tw // 2, h // 2), font, 2.0 * s, self.winner.accent, th)
            sub = "press R to play again"
            (tw2, _), _ = cv2.getTextSize(sub, font, .7 * s, max(1, int(2 * s)))
            cv2.putText(frame, sub, (w // 2 - tw2 // 2, h // 2 + int(40 * s)), font, .7 * s, (230, 230, 240), max(1, int(2 * s)))


def main() -> None:
    try:
        width = ctypes.windll.user32.GetSystemMetrics(0)
        height = ctypes.windll.user32.GetSystemMetrics(1)
    except (AttributeError, OSError):
        width, height = 1280, 720
    game = Game(width, height)
    scale = game.scale
    background = make_background(width, height)
    frame = np.empty_like(background)

    model_path = ensure_model()
    result_lock = threading.Lock()
    latest_result = None
    latest_time = 0.0
    result_sequence = 0

    def on_result(result, _image, _timestamp):
        nonlocal latest_result, latest_time, result_sequence
        with result_lock:
            latest_result = result
            latest_time = time.monotonic()
            result_sequence += 1

    vision = mp.tasks.vision
    # Two people stand farther from the camera, so start at a higher inference resolution.
    settings = {"detection": 0.50, "presence": 0.45, "tracking": 0.40, "resolution": 480, "sensitivity": 1.0}
    settings_visible = False
    active_slider = None
    settings_dirty = False
    tracker_settings_dirty = False

    def slider_layout():
        ui_scale = max(0.8, min(1.15, scale))
        panel_width, panel_height = int(395 * ui_scale), int(220 * ui_scale)
        panel_x = width - panel_width - int(20 * ui_scale)
        panel_y = int(105 * ui_scale)
        bar_x, bar_width = panel_x + int(145 * ui_scale), int(225 * ui_scale)
        rows = {
            name: (bar_x, bar_x + bar_width, panel_y + int((54 + index * 38) * ui_scale))
            for index, name in enumerate(("detection", "presence", "tracking", "resolution", "sensitivity"))
        }
        return panel_x, panel_y, panel_width, panel_height, rows, ui_scale

    def change_slider(name, mouse_x):
        _, _, _, _, rows, _ = slider_layout()
        left, right, _ = rows[name]
        ratio = max(0.0, min(1.0, (mouse_x - left) / max(1, right - left)))
        if name == "resolution":
            settings[name] = RESOLUTION_STEPS[round(ratio * (len(RESOLUTION_STEPS) - 1))]
        elif name == "sensitivity":
            settings[name] = round(ratio * 2.0, 2)
        else:
            settings[name] = round(0.30 + ratio * 0.60, 2)

    def on_mouse(event, x, y, flags, _parameter):
        nonlocal active_slider, settings_dirty, tracker_settings_dirty
        if not settings_visible:
            return
        _, _, _, _, rows, ui_scale = slider_layout()
        if event == cv2.EVENT_LBUTTONDOWN:
            for name, (left, right, row_y) in rows.items():
                if left - 12 <= x <= right + 12 and abs(y - row_y) <= int(13 * ui_scale):
                    active_slider = name
                    change_slider(name, x)
                    break
        elif event == cv2.EVENT_MOUSEMOVE and active_slider is not None and flags & cv2.EVENT_FLAG_LBUTTON:
            change_slider(active_slider, x)
        elif event == cv2.EVENT_LBUTTONUP and active_slider is not None:
            tracker_settings_dirty = active_slider != "sensitivity"
            change_slider(active_slider, x)
            active_slider = None
            settings_dirty = True

    def draw_settings(frame):
        if not settings_visible:
            return
        panel_x, panel_y, panel_width, panel_height, rows, ui_scale = slider_layout()
        roi = frame[panel_y:panel_y + panel_height, panel_x:panel_x + panel_width]
        if roi.size:
            overlay = roi.copy()
            overlay[:] = (28, 24, 52)
            cv2.addWeighted(overlay, 0.86, roi, 0.14, 0, roi)
        cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (130, 105, 230), max(2, int(3 * ui_scale)))
        cv2.putText(frame, "TRACKING SETTINGS - RELEASE TO APPLY", (panel_x + int(14 * ui_scale), panel_y + int(30 * ui_scale)), cv2.FONT_HERSHEY_SIMPLEX, .52 * ui_scale, (245, 245, 255), max(1, int(2 * ui_scale)))
        labels = {
            "detection": f"DETECTION  {settings['detection']:.2f}",
            "presence": f"PRESENCE   {settings['presence']:.2f}",
            "tracking": f"TRACKING   {settings['tracking']:.2f}",
            "resolution": f"RESOLUTION {settings['resolution']}x{settings['resolution'] * 3 // 4}",
            "sensitivity": f"MOVE SENS  {settings['sensitivity']:.2f}x",
        }
        for name, (left, right, row_y) in rows.items():
            cv2.putText(frame, labels[name], (panel_x + int(14 * ui_scale), row_y + int(6 * ui_scale)), cv2.FONT_HERSHEY_PLAIN, .85 * ui_scale, (235, 235, 255), max(1, int(ui_scale)))
            cv2.line(frame, (left, row_y), (right, row_y), (95, 90, 125), max(5, int(8 * ui_scale)))
            if name == "resolution":
                ratio = RESOLUTION_STEPS.index(settings[name]) / (len(RESOLUTION_STEPS) - 1)
            elif name == "sensitivity":
                ratio = settings[name] / 2.0
            else:
                ratio = (settings[name] - 0.30) / 0.60
            knob_x = int(left + ratio * (right - left))
            cv2.line(frame, (left, row_y), (knob_x, row_y), (130, 105, 230), max(5, int(8 * ui_scale)))
            knob = max(5, int(8 * ui_scale))
            cv2.rectangle(frame, (knob_x - knob, row_y - knob), (knob_x + knob, row_y + knob), (255, 245, 190), -1)

    camera = cv2.VideoCapture(0)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_SIZE[0])
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_SIZE[1])
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not camera.isOpened():
        raise RuntimeError("Could not open the camera.")

    last_sequence = 0
    previous_time = time.monotonic()

    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.setMouseCallback(WINDOW, on_mouse)
        while True:
            resolution = settings["resolution"]
            inference_size = (resolution, resolution * 3 // 4)
            options = vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.LIVE_STREAM,
                result_callback=on_result,
                num_hands=2,                                   # one hand per player
                min_hand_detection_confidence=settings["detection"],
                min_hand_presence_confidence=settings["presence"],
                min_tracking_confidence=settings["tracking"],
            )
            landmarker = vision.HandLandmarker.create_from_options(options)
            restart_tracking = False
            try:
                while True:
                    ok, camera_frame = camera.read()
                    if not ok:
                        break
                    now = time.monotonic()
                    dt = min(now - previous_time, 0.05)
                    previous_time = now

                    small = cv2.resize(camera_frame, inference_size, interpolation=cv2.INTER_AREA)
                    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    landmarker.detect_async(image, time.monotonic_ns() // 1_000_000)

                    with result_lock:
                        result = latest_result
                        result_age = now - latest_time
                        sequence = result_sequence
                    if result_age > 0.5:
                        result = None

                    if sequence != last_sequence:
                        last_sequence = sequence
                        slots = assign_hands(result, game.players, now)
                        for pid, p in game.players.items():
                            hand = slots[pid]
                            if hand is not None:
                                x, y, lm = hand
                                p.hand_points = [(int((1.0 - pt.x) * width), int(pt.y * height)) for pt in lm]
                                p.trail.append((int(x * width), int(y * height)))
                                game.handle_hand(p, x, y, now, settings["sensitivity"])
                            else:
                                game.lose_hand(p, now)
                    for p in game.players.values():
                        game.lose_hand(p, now)   # only clears once the hand has been gone a while

                    game.update(now, dt)

                    np.copyto(frame, background)
                    game.draw(frame, now)

                    hud_y = height - int(18 * scale)
                    p1_ok = game.p1.hand_points is not None
                    p2_ok = game.p2.hand_points is not None
                    status = f"1P HAND {'OK' if p1_ok else '--'}    2P HAND {'OK' if p2_ok else '--'}"
                    if not (p1_ok and p2_ok):
                        status += "    (stand side by side, raise ONE hand each)"
                    cv2.putText(frame, status, (int(30 * scale), hud_y), cv2.FONT_HERSHEY_SIMPLEX, .5 * scale,
                                (125, 245, 165) if p1_ok and p2_ok else (120, 170, 250), max(1, int(scale)))
                    keys = "S: SLIDERS  R: RESTART  Q/ESC: QUIT"
                    (tw, _), _ = cv2.getTextSize(keys, cv2.FONT_HERSHEY_SIMPLEX, .45 * scale, max(1, int(scale)))
                    cv2.putText(frame, keys, (width - tw - int(30 * scale), hud_y), cv2.FONT_HERSHEY_SIMPLEX,
                                .45 * scale, (215, 210, 225), max(1, int(scale)))
                    draw_settings(frame)
                    cv2.imshow(WINDOW, frame)

                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key in (ord("s"), ord("S")):
                        settings_visible = not settings_visible
                    if key in (ord("r"), ord("R")):
                        game.reset()
                    if settings_dirty:
                        settings_dirty = False
                        if tracker_settings_dirty:
                            tracker_settings_dirty = False
                            restart_tracking = True
                            for p in game.players.values():
                                p.last_palm = None
                                p.hand_points = None
                                p.trail.clear()
                            break
                    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        break
            finally:
                landmarker.close()
                with result_lock:
                    latest_result = None
                    latest_time = 0.0
                    result_sequence += 1
            if not restart_tracking:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
