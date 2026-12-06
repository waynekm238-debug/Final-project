"""Hand Fighter ONLINE - two players, two computers (each with its own webcam), same Wi-Fi.

Install (on BOTH computers): python -m pip install opencv-python mediapipe
Run:
  computer 1 (1P, opens the room):  python hand_fighter_online.py host
  computer 2 (2P, joins):           python hand_fighter_online.py join 192.168.x.x   (1P's IP, shown on 1P's screen)
  (or just run it and answer the question in the black window)

Each camera only sees its own player, so stand close and keep your hands big in the picture.
1P's computer runs the game; 2P's computer reads 2P's hands and sends the moves over the Wi-Fi.
Can't connect? Both on the same Wi-Fi (school Wi-Fi often blocks this: use a phone hotspot), allow
Python when Windows Firewall asks (tick private AND public networks), check the IP.

RIGHT hand (does everything)
  move left / right ........ walk
  palm OPEN, move UP ....... jump (any hand that is not a fist)
  FIST, move DOWN .......... duck (dodges the slash); bring the hand back up to stand
  flick the WRIST .......... sword slash (turn the palm quickly, like swinging a sword)
  (open palm down / fist up do nothing, so you can move your hand back to the middle)

  COMBOS - jump or duck and flick the wrist at the same time (or flick while in the air / ducking):
  JUMP + flick ............. JUMP SLASH: chops down from above, ducking does NOT dodge it (12 damage)
  DUCK + flick ............. LOW SLASH: sweeps the legs, only JUMPING dodges it (8 damage)
  normal slash ............. ducking dodges it (8 damage)
LEFT hand
  skills - not added yet. The game already follows it, so it never moves your fighter.

Background: put a picture called background.png in the same folder and the game uses it
(its floor at about 82 % of the height, where the fighters stand).

Keys: Esc how to play, S sliders, R restart, Q quit.
"""

import ctypes
from collections import deque
import json
import math
import os
import socket
import sys
import threading
import time
from pathlib import Path
import tempfile
from urllib.request import urlretrieve

import cv2
import mediapipe as mp
import numpy as np


WINDOW = "Hand Fighter ONLINE"
TOO_DARK = 60               # camera picture darker than this (0~255) -> "TOO DARK" warning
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

# Set to True if the player at THIS computer is left-handed: the LEFT hand does everything.
LEFT_HANDED = False
SWAP_HANDS = {1: LEFT_HANDED, 2: False}   # (key 1 = the player at this computer)
# When only ONE of a player's hands is visible, the game needs to know if it is the left or the right
# one. Whenever both hands are up it learns how MediaPipe labels them (on some computers the labels
# are swapped, so it can't just trust them). What it learned is saved for next time.
HAND_LABEL_FILE = Path(tempfile.gettempdir()) / "stick_fighter_right_hand.txt"
HAND_LABEL_VOTES = {"Left": 0, "Right": 0}   # votes for "this MediaPipe label = the player's right hand"
LOCK_VOTES = 3                               # this many more votes for one label -> learned
# Each hand is FOLLOWED from frame to frame, so it keeps its job even when the hands cross
# (the left hand walking past the right one) or a hand goes a bit over the middle line.
TRACK_KEEP = 0.7            # a hand the camera lost is still waited for this long (seconds)
TRACK_MAX_MOVE = 0.22       # a hand can't jump farther than this between two tracking frames
                            # (+ a bit more for every moment it was lost)
LABEL_PENALTY = 0.12        # MediaPipe says it's the other hand -> this much less likely to match
CROSS_PENALTY = 0.08        # hand is on the other player's half -> this much less likely to match
FIX_FRAMES = 6              # MediaPipe says this many frames in a row that the hands are swapped -> swap
HANDS_APART = 0.12          # a player's two hands farther apart than this: trust where they are
YOUNG = 0.25                # a hand that appeared less than this long ago can still be re-sorted by position
SOLO = {"on": True}         # online: this camera only sees this computer's player

# Finding hands: MediaPipe shrinks the picture a lot before looking for palms, so small hands far away
# get missed. With two players, the left and right halves are searched separately (each hand looks
# twice as big). Set to False if the game gets slow on your computer.
SPLIT_VIEW = True
SPLIT_OVERLAP = 0.12        # the two halves overlap this much around the middle (part of the width)
HAND_LOST_WAIT = 0.6        # a hand the camera lost: keep ducking etc. this long before giving up
GESTURE_MAX_GAP = 0.3       # a hand lost longer than this starts its jump / duck / slash fresh
                            # (so a hand coming back after being lost doesn't fire a move)
GESTURE_WINDOW = 0.3        # jump / duck: how far the hand moved within this much time (any frame rate)
SLASH_WINDOW = 0.25         # slash: how far the sword hand turned within this much time
SLASH_MAX_MOVE = 0.06       # a slash is the wrist turning in place: if the hand moved up / down more
                            # than this, it was a jump / duck, not a slash (left / right is fine: walk + slash)
HAND_SETTLE = 0.35          # a hand that just came into view (raised from below) can't jump / duck / slash yet

# ---------------- gestures (hand position is 0~1 of the camera picture) ----------------
SWIPE_MIN_Y = 0.08          # (only used by the skills / guard add-ons)
SWIPE_MAX_SECONDS = 0.45
JUMP_MIN_Y = 0.07           # the open hand moves up this much (part of the picture height) -> jump
GESTURE_COOLDOWN = 0.25     # per hand: ignore gestures briefly so the hand coming back doesn't count (was 0.35)
MOVE_GAIN = 1.3             # how far the fighter walks when the hand moves sideways         (was 0.85)
WRIST_SWING_DEG = 30        # the sword hand turns this many degrees within SLASH_WINDOW -> slash
DUCK_MIN_Y = 0.07           # the fist moves down this much -> duck
STAND_RISE = 0.05           # while ducking, the hand coming back up this much -> stand up
NO_JUMP_AFTER_STAND = 0.3   # no jump right after standing up (the same upward motion)
REQUIRE_OPEN_PALM = True    # jump needs a hand that is NOT a fist, duck needs a fist (False = any hand shape)
OPEN_RATIO = 1.45           # a finger is stretched when fingertip-to-wrist > this x knuckle-to-wrist
OPEN_FINGERS = 3            # this many stretched fingers = open palm
OPEN_KEEP = 0.35            # the palm counts as open for this long after it was last seen open
FIST_RATIO = 1.15           # a finger is curled when fingertip-to-wrist < this x knuckle-to-wrist
FIST_FINGERS = 3            # this many curled fingers = fist
FIST_KEEP = 0.35            # the hand counts as a fist for this long after it was last seen as one

# ---------------- combat ----------------
MAX_HP = 100
SLASH_DMG = 8               # normal slash (ducking dodges it)
JUMP_SLASH_DMG = 12         # jump + slash: chops from above, ducking does NOT dodge it
LOW_SLASH_DMG = 8           # duck + slash: sweeps the legs, only jumping dodges it
LOW_DODGE_HEIGHT = 0.06     # in the air higher than this (part of the screen height) -> the low slash misses
COMBO_TURN_DEG = 40         # the wrist turns this much DURING the jump / duck move -> jump slash / low slash
ATTACK_SECONDS = 0.42       # time between slashes (was 0.55)
SLASH_REACH = 230           # pixels at 480p, scaled with the screen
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
    custom = load_custom_background(width, height)     # background.png next to this file, if there is one
    if custom is not None:
        return custom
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
    cv2.line(frame, (width // 2, floor_y + int(14 * scale)), (width // 2, height), (60, 50, 80), max(1, int(2 * scale)))
    return frame


def hand_is_open(lm) -> bool:
    """True when the palm is open (fingers stretched out)."""
    wrist = lm[0]

    def dist(a, b):
        return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)

    stretched = sum(1 for tip, knuckle in ((8, 5), (12, 9), (16, 13), (20, 17))
                    if dist(lm[tip], wrist) > OPEN_RATIO * dist(lm[knuckle], wrist))
    return stretched >= OPEN_FINGERS


def hand_is_fist(lm) -> bool:
    """True when the hand is a fist (fingers curled in)."""
    wrist = lm[0]

    def dist(a, b):
        return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)

    curled = sum(1 for tip, knuckle in ((8, 5), (12, 9), (16, 13), (20, 17))
                 if dist(lm[tip], wrist) < FIST_RATIO * dist(lm[knuckle], wrist))
    return curled >= FIST_FINGERS


def hand_shape(slot, now):
    """'open', 'fist' or None, from whichever shape was seen last (and recently enough)."""
    if slot.open_seen >= slot.fist_seen:
        return "open" if now - slot.open_seen < OPEN_KEEP else None
    return "fist" if now - slot.fist_seen < FIST_KEEP else None


def hand_angle(lm) -> float:
    """Direction the palm points on the screen, in degrees (wrist -> middle of the four knuckles)."""
    kx = sum(lm[i].x for i in (5, 9, 13, 17)) / 4
    ky = sum(lm[i].y for i in (5, 9, 13, 17)) / 4
    return math.degrees(math.atan2(ky - lm[0].y, -(kx - lm[0].x) * 4 / 3))   # mirrored, camera is 4:3


SWING_ARCS = {"normal": (-135, 40), "jump": (-170, 80), "low": (-15, 70)}   # sword angle from -> to (degrees)


def draw_stick_fighter(frame, x, ground_y, scale, phase, attacking, facing=1, crouch=0.0,
                       airborne=False, accent=P1_ACCENT, flash=False, kind="normal") -> None:
    """Draw one fighter. facing +1 looks right, -1 looks left. crouch 0 standing ~ 1 ducking."""
    f = 1 if facing >= 0 else -1
    ink = (90, 90, 255) if flash else (225, 235, 245)
    acc = (80, 80, 255) if flash else accent
    body = max(4, int(7 * scale))
    sy = scale * (1.0 - 0.38 * crouch)          # ducking squashes the body

    lunge = int((18 * scale) * math.sin(math.pi * min(1.0, max(0.0, phase)))) if attacking else 0
    x += f * lunge
    head_r = max(12, int(22 * scale))
    head = (x, ground_y - int(190 * sy))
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

    spread = 1.0 + 0.45 * crouch                # wider stance when ducking
    lift = int(26 * scale) if airborne else 0   # legs tucked in the air
    back_knee = (x - f * int(25 * scale * spread), ground_y - int(40 * sy) - lift)
    front_knee = (x + f * int(32 * scale * spread), ground_y - int(42 * sy) - lift)
    cv2.line(frame, hip, back_knee, ink, body)
    cv2.line(frame, back_knee, (x - f * int(49 * scale * spread), ground_y - lift // 2), ink, body)
    cv2.line(frame, hip, front_knee, ink, body)
    cv2.line(frame, front_knee, (x + f * int(55 * scale * spread), ground_y - lift // 2), ink, body)

    elbow = (x + f * int(28 * scale), ground_y - int(120 * sy))
    guard_hand = (x + f * int(47 * scale), ground_y - int(130 * sy))
    cv2.line(frame, shoulder, elbow, ink, body)
    cv2.line(frame, elbow, guard_hand, ink, body)
    sword_shoulder = (x + f * int(4 * scale), ground_y - int(153 * sy))
    hilt = (x + f * int(40 * scale), ground_y - int(140 * sy))
    blade_length = int(140 * scale)
    if attacking:
        sweep = min(1.0, max(0.0, phase / 0.38))
        a0, a1 = SWING_ARCS.get(kind, SWING_ARCS["normal"])
        angle = math.radians(a0 + (a1 - a0) * sweep)
        # the path the sword tip has swept so far
        arc = [(hilt[0] + f * int(blade_length * math.cos(math.radians(a0 + (a1 - a0) * sweep * k / 12))),
                hilt[1] + int(blade_length * math.sin(math.radians(a0 + (a1 - a0) * sweep * k / 12))))
               for k in range(13)]
        trail = (255, 255, 255) if kind == "normal" else acc
        cv2.polylines(frame, [np.array(arc, np.int32)], False, trail, max(2, int((5 if kind != "normal" else 3) * scale)))
    else:
        angle = math.radians(-65)
    tip = (hilt[0] + f * int(blade_length * math.cos(angle)), hilt[1] + int(blade_length * math.sin(angle)))
    cv2.line(frame, sword_shoulder, hilt, ink, body)
    cv2.line(frame, hilt, tip, acc, max(4, int(13 * scale)))
    cv2.line(frame, hilt, tip, (245, 250, 255), max(2, int(4 * scale)))
    cv2.circle(frame, hilt, max(4, int(7 * scale)), (75, 65, 100), -1)


class HandSlot:
    """Tracking state for one hand of one player."""

    def __init__(self):
        self.seen_pos = None
        self.seen_time = -10.0
        self.reset_tracking()

    def reset_tracking(self):
        self.last = None
        self.last_time = -10.0
        self.points = None
        self.trail = deque(maxlen=16)
        self.last_gesture = -10.0
        self.open_seen = -10.0          # last time this hand was seen with an open palm
        self.fist_seen = -10.0          # last time this hand was seen as a fist
        self.wrist = None               # wrist position this frame (set in main)
        self.angle = None               # palm angle this frame (set in main)
        self.prev_wrist = None
        self.prev_angle = None
        self.prev_angle_time = -10.0
        self.track_vel = (0.0, 0.0)     # how fast the hand moves (for following it)
        self.track_start = -10.0        # when this hand appeared
        self.pos_hist = deque()         # (time, wrist x, wrist y, hand shape) of the last moment
        self.ang_hist = deque()         # (time, palm angle) of the last moment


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
        self.duck_low = 0.0             # lowest wrist position while ducking
        self.stood_at = -10.0
        self.attack_started = -10.0
        self.attack_kind = "normal"     # "normal", "jump" (jump slash) or "low" (low slash)
        self.flash_until = 0.0
        self.fix_count = 0              # frames in a row MediaPipe says this player's hands are swapped
        self.action = ("", -10.0)       # last move the game recognised (shown next to the hand)
        self.hands = {"skill": HandSlot(), "main": HandSlot()}   # left hand = skills, right hand = everything else

    @property
    def on_ground(self):
        return self.jump_offset <= 0.0 and self.jump_vy == 0.0


_last_pick = {}     # pid -> (x, y, time) of the hand used last time


def _other(label):
    return "Left" if label == "Right" else "Right"


def right_label():
    """The MediaPipe label that means "right hand", or None while the game is still learning it."""
    diff = HAND_LABEL_VOTES["Right"] - HAND_LABEL_VOTES["Left"]
    if diff >= LOCK_VOTES:
        return "Right"
    if diff <= -LOCK_VOTES:
        return "Left"
    return None


def save_hand_label():
    label = right_label()
    if label:
        try:
            HAND_LABEL_FILE.write_text(label)
        except OSError:
            pass


def load_hand_label():
    try:
        label = HAND_LABEL_FILE.read_text().strip()
    except OSError:
        return
    if label in ("Left", "Right"):
        HAND_LABEL_VOTES[label] = LOCK_VOTES * 2
        HAND_LABEL_VOTES[_other(label)] = 0


def swap_hand_labels():
    """H key: swap what the game thinks is the right hand. Does nothing before it has learned."""
    label = right_label()
    if label is None:
        return False
    HAND_LABEL_VOTES[_other(label)] = LOCK_VOTES * 2
    HAND_LABEL_VOTES[label] = 0
    _last_pick.clear()
    save_hand_label()
    return True


class _Pt:
    __slots__ = ("x", "y", "z")

    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z


class _Merged:
    def __init__(self, hand_landmarks, handedness):
        self.hand_landmarks = hand_landmarks
        self.handedness = handedness


def merge_results(parts):
    """parts = [(x0, x1, result)]: results for strips of the camera picture (x0~x1 of its width).
    Puts every hand back into whole-picture coordinates and drops a hand found twice where the
    strips overlap (keeps the copy that was farther from a strip edge, i.e. less cut off)."""
    found = []   # (landmarks, handedness, distance from the strip edge)
    for x0, x1, res in parts:
        if res is None or not res.hand_landmarks:
            continue
        wf = x1 - x0
        handed = getattr(res, "handedness", None) or []
        for i, lm in enumerate(res.hand_landmarks):
            cx = sum(pt.x for pt in lm) / len(lm)
            pts = [_Pt(x0 + pt.x * wf, pt.y, pt.z * wf) for pt in lm]
            found.append((pts, handed[i] if i < len(handed) else [], min(cx, 1.0 - cx) * wf))
    found.sort(key=lambda h: -h[2])
    kept, centers = [], []
    for pts, handed, _ in found:
        cx = sum(pt.x for pt in pts) / len(pts)
        cy = sum(pt.y for pt in pts) / len(pts)
        if any(abs(cx - kx) + abs(cy - ky) < 0.08 for kx, ky in centers):
            continue                                    # the same hand, seen in both strips
        kept.append((pts, handed))
        centers.append((cx, cy))
    return _Merged([k[0] for k in kept], [k[1] for k in kept])


def _side_pid(x):
    return 1 if SOLO["on"] or x < 0.5 else 2


def _roles(pid):
    """(left hand's job, right hand's job) for this player."""
    return ("main", "skill") if SWAP_HANDS[pid] else ("skill", "main")


def _label_role(hand, pid, min_score):
    """The job MediaPipe's left/right label points to, or None if not learned / not sure."""
    known = right_label()
    if known is None or hand[3] is None or hand[4] < min_score:
        return None
    left_role, right_role = _roles(pid)
    return right_role if hand[3] == known else left_role


def assign_hands(result, players, now):
    """Give each detected hand to a player and a job ("skill" = left hand, "main" = right hand).
    Returns {(pid, role): (x, y, landmarks), "ignored": [...]}.
    Hands are followed from the last frame; a new hand goes to the half of the screen it is on
    (left = 1P), and with two new hands the one more to the left is the left hand."""
    hands = []   # (x, y, landmarks, label, score)
    if result is not None and result.hand_landmarks:
        handed = getattr(result, "handedness", None) or []
        for i, lm in enumerate(result.hand_landmarks):
            x = 1.0 - sum(p.x for p in lm) / len(lm)    # mirrored, same as the screen
            y = sum(p.y for p in lm) / len(lm)
            label, score = None, 0.0
            if i < len(handed) and handed[i]:
                label, score = handed[i][0].category_name, handed[i][0].score
                if label not in ("Left", "Right"):
                    label = None
            hands.append((x, y, lm, label, score))

    # 1) follow the hands we already know
    tracks = []      # (pid, role, predicted x, predicted y)
    for pid, pl in players.items():
        if SOLO["on"] and pid == 2:
            continue
        for role, slot in pl.hands.items():
            if slot.seen_pos is not None and now - slot.seen_time < TRACK_KEEP:
                ahead = min(now - slot.seen_time, 0.1)
                tracks.append((pid, role, slot.seen_pos[0] + slot.track_vel[0] * ahead,
                               slot.seen_pos[1] + slot.track_vel[1] * ahead))

    def cost(h, tr):
        pid, role, px, py = tr
        d = math.hypot(h[0] - px, h[1] - py)
        gap = now - players[pid].hands[role].seen_time
        if d > TRACK_MAX_MOVE + 0.5 * min(gap, TRACK_KEEP):
            return None
        lr = _label_role(h, pid, 0.7)
        if lr is not None and lr != role:
            d += LABEL_PENALTY
        if _side_pid(h[0]) != pid:
            d += CROSS_PENALTY
        return d

    best = [float("inf"), {}]
    def search(i, used, total, pairs):
        if total >= best[0]:
            return
        if i == len(hands):
            best[0], best[1] = total, dict(pairs)
            return
        for ti, tr in enumerate(tracks):
            if ti not in used:
                c = cost(hands[i], tr)
                if c is not None:
                    pairs[i] = ti
                    used.add(ti)
                    search(i + 1, used, total + c, pairs)
                    used.discard(ti)
                    del pairs[i]
        search(i + 1, used, total + 1.0, pairs)         # or: this hand is new
    search(0, set(), 0.0, {})

    got = {}          # (pid, role) -> hand tuple
    followed = set()
    for hi, ti in best[1].items():
        pid, role = tracks[ti][0], tracks[ti][1]
        got[(pid, role)] = hands[hi]
        followed.add((pid, role))

    # 2) new hands
    new = sorted((hands[i] for i in range(len(hands)) if i not in best[1]), key=lambda h: h[0])
    ignored = []
    for h in new:
        pid = _side_pid(h[0])
        left_role, right_role = _roles(pid)
        free = [r for r in ("skill", "main") if (pid, r) not in got]
        if not free:
            ignored.append((h[0], h[1], "extra hand (ignored)"))
            continue
        if len(free) == 1:
            role = free[0]
        else:
            mates = [o for o in new if o is not h and _side_pid(o[0]) == pid
                     and not any(v is o for v in got.values())]
            lr = _label_role(h, pid, 0.6)
            if mates:                                   # two new hands: the left one is the left hand
                role = left_role if h[0] <= mates[0][0] else right_role
            elif lr is not None:
                role = lr
            else:
                slots = players[pid].hands
                known = {k: s.seen_pos for k, s in slots.items() if s.seen_pos is not None and now - s.seen_time < 1.0}
                if known:
                    role = min(known, key=lambda k: (known[k][0] - h[0]) ** 2 + (known[k][1] - h[1]) ** 2)
                else:
                    role = right_role                       # a hand on its own: most likely the right hand
        got[(pid, role)] = h

    # 2b) a hand that only just appeared: its job was a guess. Once both hands are seen, sort them
    #     by position (the one more to the left on screen is the left hand).
    for pid, pl in players.items():
        m, a = got.get((pid, "skill")), got.get((pid, "main"))
        if m is None or a is None:
            continue
        young = any((pid, r) not in followed or now - pl.hands[r].track_start < YOUNG for r in ("skill", "main"))
        lh, rh = (a, m) if SWAP_HANDS[pid] else (m, a)        # what we think are the left / right hands
        labels_agree = _label_role(m, pid, 0.8) == "skill" and _label_role(a, pid, 0.8) == "main"
        if young and lh[0] > rh[0] and not (labels_agree and lh[0] - rh[0] <= HANDS_APART):
            pl.hands["skill"], pl.hands["main"] = pl.hands["main"], pl.hands["skill"]
            got[(pid, "skill")], got[(pid, "main")] = a, m
            followed = {(q, _swap_role(r)) if q == pid else (q, r) for q, r in followed}

    # 3) MediaPipe keeps saying a player's hands are the other way round -> swap them.
    #    Only when one hand is seen, or the two are close together: when they are clearly apart,
    #    where they are on screen is more trustworthy than MediaPipe's label.
    for pid, pl in players.items():
        m, a = got.get((pid, "skill")), got.get((pid, "main"))
        wrong = [role for role, h in (("skill", m), ("main", a))
                 if h is not None and _label_role(h, pid, 0.8) not in (None, role)]
        if m is not None and a is not None:
            bad = len(wrong) == 2 and abs(m[0] - a[0]) <= HANDS_APART
        else:
            bad = len(wrong) == 1
        pl.fix_count = pl.fix_count + 1 if bad else 0
        if pl.fix_count >= FIX_FRAMES:
            pl.fix_count = 0
            pl.hands["skill"], pl.hands["main"] = pl.hands["main"], pl.hands["skill"]   # keep each hand's state
            for role, h in (("skill", a), ("main", m)):
                if h is None:
                    got.pop((pid, role), None)
                else:
                    got[(pid, role)] = h
            followed = {(q, _swap_role(r)) if q == pid else (q, r) for q, r in followed}

    # 4) learn MediaPipe's labels when a player's two hands are clearly apart the right way round
    for pid in players:
        m, a = got.get((pid, "skill")), got.get((pid, "main"))
        if m is None or a is None:
            continue
        lh, rh = (a, m) if SWAP_HANDS[pid] else (m, a)
        if rh[0] - lh[0] > HANDS_APART and rh[3] and lh[3] and rh[3] != lh[3]:
            before = right_label()
            HAND_LABEL_VOTES[rh[3]] += 1
            if sum(HAND_LABEL_VOTES.values()) > 40:
                for k in HAND_LABEL_VOTES:
                    HAND_LABEL_VOTES[k] //= 2
            if right_label() != before and right_label() is not None:
                save_hand_label()

    # 5) remember how fast each followed hand moves
    out = {}
    for (pid, role), h in got.items():
        slot = players[pid].hands[role]
        dt = now - slot.seen_time
        if (pid, role) in followed and slot.seen_pos is not None and 0 < dt < 0.3:
            vx = max(-3.0, min(3.0, (h[0] - slot.seen_pos[0]) / dt))
            vy = max(-3.0, min(3.0, (h[1] - slot.seen_pos[1]) / dt))
            slot.track_vel = (0.5 * slot.track_vel[0] + 0.5 * vx, 0.5 * slot.track_vel[1] + 0.5 * vy)
        else:
            slot.track_vel = (0.0, 0.0)
        if (pid, role) not in followed:
            slot.track_start = now
        out[(pid, role)] = h[:3]
    out["ignored"] = ignored
    return out


def _swap_role(role):
    return "main" if role == "skill" else "skill"


class Game:
    def __init__(self, width, height):
        self.w, self.h = width, height
        self.scale = height / 480
        self.ground_y = int(height * .82)
        self.p1 = Player(1, +1, P1_ACCENT, int(width * .28))
        self.p2 = Player(2, -1, P2_ACCENT, int(width * .72))
        self.players = {1: self.p1, 2: self.p2}
        self.floaters = []
        self.winner = None

    def opponent(self, p):
        return self.p2 if p is self.p1 else self.p1

    def reset(self):
        for p in self.players.values():
            p.reset()
        self.floaters.clear()
        self.winner = None

    def float_text(self, p, text, color, now):
        y = max(int(150 * self.scale), self.ground_y - int(p.jump_offset) - int(240 * self.scale))
        self.floaters.append({"text": text, "x": p.x, "y": y, "t": now, "color": color})

    # ---------- input ----------
    def handle_player(self, p, hands, now, sens=1.0):
        """hands = {"skill": (x, y), "main": (x, y)} from one tracking frame (a hand not seen is left out).
        main() also sets each slot's .wrist, .angle and .open_seen / .fist_seen from the landmarks."""
        self.handle_skill_hand(p, hands.get("skill"), now)
        alive = self.winner is None
        hs = p.hands["main"]
        pos = hands.get("main")
        if pos is None:
            if now - hs.last_time > HAND_LOST_WAIT:         # hand gone for a while: forget it and stand up
                hs.reset_tracking()
                p.crouching = False
            return
        hs.seen_pos = pos
        hs.seen_time = now
        w = hs.wrist if hs.wrist is not None else pos       # walking / jumping / ducking follow the WRIST

        if hs.prev_wrist is not None and now - hs.last_time <= SWIPE_MAX_SECONDS:
            dx = (w[0] - hs.prev_wrist[0]) * sens
            p.x += int(dx * self.w * MOVE_GAIN)             # left / right = walk

        # what the hand did during the last moment (starts fresh after the hand was lost)
        hist, ahist = hs.pos_hist, hs.ang_hist
        if hist and now - hist[-1][0] > GESTURE_MAX_GAP:
            hist.clear()
            ahist.clear()
        hist.append((now, w[0], w[1], hand_shape(hs, now)))
        while now - hist[0][0] > GESTURE_WINDOW:
            hist.popleft()
        if hs.angle is not None:
            ahist.append((now, hs.angle))
        while ahist and now - ahist[0][0] > SLASH_WINDOW:
            ahist.popleft()

        settled = now - hs.track_start >= HAND_SETTLE       # just raised into view: no moves yet
        if not settled:                                     # ...and the raising itself doesn't count later
            while len(hist) > 1:
                hist.popleft()
            while len(ahist) > 1:
                ahist.popleft()
        fired = False
        if p.crouching:                                     # ducking: hand back up = stand
            p.duck_low = max(p.duck_low, w[1])
            if w[1] <= p.duck_low - STAND_RISE:
                p.crouching = False
                p.stood_at = now
                hs.last_gesture = now
                hist.clear()
                ahist.clear()                               # the rest of this motion is not a slash
                fired = True
        elif settled and alive and p.on_ground and now - hs.last_gesture > GESTURE_COOLDOWN and len(hist) >= 2:
            shapes = [e[3] for e in hist]
            # lowest / highest point of the last moment (the latest frame there = where the move started)
            low_y, high_y = max(e[2] for e in hist), min(e[2] for e in hist)
            low = [e for e in hist if e[2] >= low_y - 0.015][-1]
            high = [e for e in hist if e[2] <= high_y + 0.015][-1]
            rise, rise_side = (low[2] - w[1]) * sens, abs(w[0] - low[1]) * sens
            fall, fall_side = (w[1] - high[2]) * sens, abs(w[0] - high[1]) * sens
            # hand shape when the move started (the fast part can blur the fingers)
            not_fist = low[3] != "fist"
            was_fist = high[3] == "fist" or ("fist" in shapes and "open" not in shapes)
            # did the wrist also turn a lot during this move? -> jump slash / low slash
            turned = max((abs((hs.angle - a + 180.0) % 360.0 - 180.0) for _, a in ahist), default=0.0) \
                if hs.angle is not None else 0.0
            combo = turned >= COMBO_TURN_DEG and now - p.attack_started > ATTACK_SECONDS
            if (rise >= JUMP_MIN_Y and rise > rise_side and (not_fist or not REQUIRE_OPEN_PALM)
                    and now - p.stood_at > NO_JUMP_AFTER_STAND):
                p.jump_vy = JUMP_RISE_SPEED * self.h        # hand (not a fist) UP = jump
                hs.last_gesture = now
                p.action = ("JUMP", now)
                if combo:
                    self.do_slash(p, now)                   # in the air now -> JUMP SLASH
                    p.action = ("JUMP SLASH", now)
                hist.clear()
                ahist.clear()                               # the rest of this motion is not another slash
                fired = True
            elif fall >= DUCK_MIN_Y and fall > fall_side and (was_fist or not REQUIRE_OPEN_PALM):
                p.crouching = True                          # FIST DOWN = duck
                p.duck_low = w[1]
                hs.last_gesture = now
                p.action = ("DUCK", now)
                if combo:
                    self.do_slash(p, now)                   # ducking now -> LOW SLASH
                    p.action = ("LOW SLASH", now)
                hist.clear()
                ahist.clear()                               # the rest of this motion is not another slash
                fired = True

        # flick the wrist IN PLACE = sword slash (a hand moving up / down a lot is a jump / duck instead)
        if (not fired and settled and hs.angle is not None and len(ahist) >= 2 and alive
                and now - p.attack_started > ATTACK_SECONDS):
            turn = max(abs((hs.angle - a + 180.0) % 360.0 - 180.0) for _, a in ahist)
            moved = max((abs(w[1] - e[2]) for e in hist if now - e[0] <= SLASH_WINDOW), default=0.0)
            if turn >= WRIST_SWING_DEG and moved < SLASH_MAX_MOVE:
                hs.last_gesture = now
                self.do_slash(p, now)                       # in the air / ducking -> jump slash / low slash
                p.action = ({"jump": "JUMP SLASH", "low": "LOW SLASH"}.get(p.attack_kind, "SLASH"), now)
                ahist.clear()
                hist.clear()
                hist.append((now, w[0], w[1], hand_shape(hs, now)))

        hs.last = pos
        hs.last_time = now
        hs.prev_wrist = w
        hs.prev_angle = hs.angle
        hs.prev_angle_time = now

    def handle_skill_hand(self, p, pos, now):
        """LEFT hand: skills go here later. For now it is only followed (so it never moves the fighter)."""
        ss = p.hands["skill"]
        if pos is None:
            if now - ss.last_time > HAND_LOST_WAIT:
                ss.reset_tracking()
            return
        ss.seen_pos = pos
        ss.seen_time = now
        ss.last = pos
        ss.last_time = now

    def expire_hands(self, now):
        for p in self.players.values():
            for slot in p.hands.values():
                if slot.last is not None and now - slot.last_time > HAND_LOST_WAIT + 0.2:
                    slot.reset_tracking()

    # ---------- combat ----------
    def do_slash(self, p, now):
        """Swing the sword. In the air = JUMP SLASH, ducking = LOW SLASH, otherwise a normal slash."""
        kind = "jump" if not p.on_ground else "low" if p.crouching else "normal"
        p.attack_started = now
        p.attack_kind = kind
        if kind != "normal":
            self.float_text(p, "JUMP SLASH!" if kind == "jump" else "LOW SLASH!", p.accent, now)
        opp = self.opponent(p)
        gap = (opp.x - p.x) * p.facing
        if 0 < gap <= SLASH_REACH * self.scale and self.winner is None:
            if kind == "normal" and opp.crouch_amt > 0.5:
                self.float_text(opp, "DUCK!", (230, 230, 230), now)     # ducking dodges a normal slash
                return
            if kind == "low" and opp.jump_offset > LOW_DODGE_HEIGHT * self.h:
                self.float_text(opp, "JUMP!", (230, 230, 230), now)     # only jumping dodges a low slash
                return
            dmg = {"jump": JUMP_SLASH_DMG, "low": LOW_SLASH_DMG}.get(kind, SLASH_DMG)
            opp.hp = max(0, opp.hp - dmg)
            opp.flash_until = now + 0.25
            opp.x += p.facing * int(KNOCKBACK * self.scale)
            self.float_text(opp, f"-{dmg}", (70, 70, 255), now)
            if opp.hp <= 0:
                self.winner = p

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
        for p in (self.p1, self.p2):
            if p.jump_offset > 0.0 or p.jump_vy != 0.0:                  # jump physics
                p.jump_offset += p.jump_vy * dt
                p.jump_vy -= JUMP_GRAVITY * self.h * dt
                if p.jump_offset <= 0.0:
                    p.jump_offset = 0.0
                    p.jump_vy = 0.0
            target = 1.0 if p.crouching else 0.0                         # smooth duck animation
            p.crouch_amt += (target - p.crouch_amt) * min(1.0, dt * 14)
        self.resolve_positions()
        self.floaters = [f for f in self.floaters if now - f["t"] < 0.9]

    # ---------- drawing ----------
    def draw(self, frame, now):
        s = self.scale
        g = self.ground_y
        thin = max(1, int(2 * s / 1.5))
        for p in (self.p1, self.p2):
            cv2.ellipse(frame, (p.x, g + int(7 * s)), (int(80 * s), int(14 * s)), 0, 0, 360, (18, 18, 28), -1)
        for p in (self.p1, self.p2):
            attacking = 0 <= now - p.attack_started <= ATTACK_SECONDS
            draw_stick_fighter(frame, p.x, g - int(p.jump_offset), s, now - p.attack_started, attacking,
                               p.facing, p.crouch_amt, not p.on_ground, p.accent, now < p.flash_until, p.attack_kind)
        for p in (self.p1, self.p2):                                     # the players' hands
            for role, slot in p.hands.items():
                pts = tuple(slot.trail)
                for a, b2 in zip(pts, pts[1:]):
                    cv2.line(frame, a, b2, p.accent, max(2, int(3 * s)))
                if slot.points:
                    lost = now - slot.seen_time > 0.12          # camera lost it: grey, waiting for it
                    col = (120, 120, 120) if lost else p.accent
                    for a, b2 in HAND_CONNECTIONS:
                        cv2.line(frame, slot.points[a], slot.points[b2], col, thin)
                    for pt in slot.points:
                        cv2.circle(frame, pt, max(2, int(3 * s / 1.5)), (240, 240, 240), -1)
                    lx, ly = slot.points[0]
                    label = f"{p.pid}P {'SKILL (later)' if role == 'skill' else 'HAND'}"
                    if lost:
                        label += " (lost)"
                    elif REQUIRE_OPEN_PALM and role == "main":
                        shape = hand_shape(slot, now)
                        label += " (open)" if shape == "open" else " (fist)" if shape == "fist" else ""
                    cv2.putText(frame, label, (lx - int(30 * s), ly + int(28 * s)),
                                cv2.FONT_HERSHEY_SIMPLEX, .5 * s, col, thin)
                    if role == "main" and now - p.action[1] < 0.5:   # the move the game just saw
                        cv2.putText(frame, p.action[0], (lx - int(30 * s), ly + int(52 * s)),
                                    cv2.FONT_HERSHEY_SIMPLEX, .6 * s, (255, 255, 255), max(1, int(2 * s)))
        for f in self.floaters:
            age = now - f["t"]
            size = .7 * s
            th = max(2, int(2 * s))
            (tw, _), _ = cv2.getTextSize(f["text"], cv2.FONT_HERSHEY_SIMPLEX, size, th)
            cv2.putText(frame, f["text"], (int(f["x"] - tw / 2), int(f["y"] - age * 40 * s)),
                        cv2.FONT_HERSHEY_SIMPLEX, size, f["color"], th)
        self.draw_hud(frame)

    def draw_hud(self, frame):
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
            info = f"{p.pid}P  HP {p.hp}"
            (tw, _), _ = cv2.getTextSize(info, font, .5 * s, max(1, int(s)))
            ty = top + bar_h + int(20 * s)
            cv2.putText(frame, info, (x0 if p.pid == 1 else x0 + bar_w - tw, ty), font, .5 * s, p.accent, max(1, int(s)))
        (tw, _), _ = cv2.getTextSize("VS", font, .9 * s, max(2, int(2 * s)))
        cv2.putText(frame, "VS", (w // 2 - tw // 2, top + bar_h), font, .9 * s, (230, 220, 245), max(2, int(2 * s)))
        hints = [
            "RIGHT hand: move L/R = walk  |  palm UP = jump  |  FIST DOWN = duck  |  flick WRIST = slash (ducking dodges)",
            "JUMP + flick = JUMP SLASH (ducking can't dodge)   |   DUCK + flick = LOW SLASH (only jumping dodges)",
            "LEFT hand: skills (coming later)",
        ]
        y = int(88 * s)
        for line in hints:
            (tw, _), _ = cv2.getTextSize(line, font, .45 * s, max(1, int(s)))
            cv2.putText(frame, line, (w // 2 - tw // 2, y), font, .45 * s, (170, 205, 230), max(1, int(s)))
            y += int(19 * s)
        if self.winner is not None:
            band = frame[h // 2 - int(70 * s):h // 2 + int(60 * s), :]
            band[:] = (band * 0.35).astype(band.dtype)
            text = f"{self.winner.pid}P WINS!"
            th = max(3, int(4 * s))
            (tw, _), _ = cv2.getTextSize(text, font, 2.0 * s, th)
            cv2.putText(frame, text, (w // 2 - tw // 2, h // 2), font, 2.0 * s, self.winner.accent, th)
            sub = "press R to play again"
            (tw2, _), _ = cv2.getTextSize(sub, font, .7 * s, max(1, int(2 * s)))
            cv2.putText(frame, sub, (w // 2 - tw2 // 2, h // 2 + int(40 * s)), font, .7 * s, (230, 230, 240), max(1, int(2 * s)))



# =============================== networking ===============================
PORT = 50555                # change on both computers if this port is taken
SEND_RATE = 30              # game updates per second, 1P -> 2P


def say(zh, en):
    """Print to the black window (falls back to English if it can't show Chinese)."""
    try:
        print(zh)
    except UnicodeEncodeError:
        print(en)


def lan_ip():
    """This computer's address on the Wi-Fi (what 2P has to type in)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))           # no data is sent; just asks which network card would be used
        return s.getsockname()[0]
    except OSError:
        try:
            return socket.gethostbyname(socket.gethostname())
        except OSError:
            return "127.0.0.1"
    finally:
        s.close()


class Link:
    """One TCP connection; JSON lines are sent and received in background threads,
    so a slow network never freezes the game."""

    def __init__(self, keep_out):
        self.lock = threading.Lock()
        self.inbox = deque(maxlen=400)
        self.outbox = deque(maxlen=keep_out)
        self.wake = threading.Event()
        self.sock = None
        self.peer = ""
        self.running = True
        threading.Thread(target=self._send_loop, daemon=True).start()

    @property
    def connected(self):
        return self.sock is not None

    def _attach(self, sock, peer):
        sock.settimeout(None)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        with self.lock:
            old, self.sock, self.peer = self.sock, sock, peer
            self.outbox.clear()
        if old is not None:
            try:
                old.close()
            except OSError:
                pass
        threading.Thread(target=self._read_loop, args=(sock,), daemon=True).start()

    def _drop(self, sock):
        with self.lock:
            if self.sock is sock:
                self.sock = None
        try:
            sock.close()
        except OSError:
            pass

    def _read_loop(self, sock):
        buf = b""
        try:
            while self.running:
                data = sock.recv(65536)
                if not data:
                    break
                buf += data
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if not line.strip():
                        continue
                    try:
                        msg = json.loads(line)
                    except ValueError:
                        continue
                    with self.lock:
                        self.inbox.append((msg, time.monotonic()))
        except OSError:
            pass
        self._drop(sock)

    def _send_loop(self):
        while self.running:
            self.wake.wait(0.2)
            self.wake.clear()
            while True:
                with self.lock:
                    if not self.outbox or self.sock is None:
                        break
                    data, sock = self.outbox.popleft(), self.sock
                try:
                    sock.sendall(data)
                except OSError:
                    self._drop(sock)
                    break

    def send(self, obj):
        data = (json.dumps(obj, separators=(",", ":")) + "\n").encode()
        with self.lock:
            if self.sock is None:
                return
            self.outbox.append(data)
        self.wake.set()

    def receive(self):
        """[(message, time it arrived)] since the last call."""
        with self.lock:
            items = list(self.inbox)
            self.inbox.clear()
        return items

    def close(self):
        self.running = False
        with self.lock:
            sock, self.sock = self.sock, None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        self.wake.set()


class HostLink(Link):
    """1P: waits for 2P to connect (and again after 2P drops out)."""

    def __init__(self, port):
        super().__init__(keep_out=3)            # only the newest game states matter
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind(("", port))
        self.server.listen(1)
        self.server.settimeout(0.5)
        threading.Thread(target=self._accept_loop, daemon=True).start()

    def _accept_loop(self):
        while self.running:
            try:
                sock, addr = self.server.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self._attach(sock, addr[0])

    def close(self):
        super().close()
        try:
            self.server.close()
        except OSError:
            pass


class ClientLink(Link):
    """2P: keeps trying to reach 1P (and reconnects if the Wi-Fi drops)."""

    def __init__(self, host, port):
        super().__init__(keep_out=90)           # every hand frame matters (moves are read over time)
        self.host, self.port = host, port
        threading.Thread(target=self._connect_loop, daemon=True).start()

    def _connect_loop(self):
        while self.running:
            if self.sock is None:
                try:
                    sock = socket.create_connection((self.host, self.port), timeout=2.0)
                except OSError:
                    time.sleep(1.0)
                    continue
                self._attach(sock, self.host)
            time.sleep(0.3)


class ClockSync:
    """Turns 2P's clock into 1P's clock. The fastest message so far shows the real difference
    (slower ones were just delayed on the Wi-Fi), so moves keep their real timing."""

    def __init__(self):
        self.samples = deque(maxlen=150)
        self.last = 0.0

    def to_local(self, sent, arrived):
        self.samples.append(arrived - sent)
        t = sent + min(self.samples)
        t = max(t, self.last + 1e-4)
        t = min(t, arrived)
        self.last = t
        return t


def track_local_hands(result, me, now, width, height):
    """Find this computer's player's hands in the camera result and update their slots.
    Returns (hands {role: (x, y)}, shapes {role: (open, fist)}, ignored hands)."""
    assigned = assign_hands(result, {1: me}, now)
    hands, shapes = {}, {}
    for role in ("skill", "main"):
        hit = assigned.get((1, role))
        if hit is None:
            continue
        x, y, lm = hit
        slot = me.hands[role]
        slot.points = [(int((1.0 - pt.x) * width), int(pt.y * height)) for pt in lm]
        slot.trail.append((int(x * width), int(y * height)))
        is_open = hand_is_open(lm)
        is_fist = not is_open and hand_is_fist(lm)
        if is_open:
            slot.open_seen = now
        elif is_fist:
            slot.fist_seen = now
        slot.wrist = (1.0 - lm[0].x, lm[0].y)
        slot.angle = hand_angle(lm)
        slot.seen_pos = (x, y)
        slot.seen_time = now
        hands[role] = (x, y)
        shapes[role] = (is_open, is_fist)
    return hands, shapes, assigned["ignored"]


def make_input(me, hands, shapes, now, sens):
    """2P -> 1P: what 2P's hands did in this camera frame."""
    msg = {"t": round(now, 4), "sens": sens}
    hs = me.hands["main"]
    if "main" in hands and hs.wrist is not None and hs.angle is not None:
        is_open, is_fist = shapes.get("main", (False, False))
        msg["main"] = {"x": round(hands["main"][0], 4), "y": round(hands["main"][1], 4),
                       "wx": round(hs.wrist[0], 4), "wy": round(hs.wrist[1], 4), "ang": round(hs.angle, 2),
                       "open": is_open, "fist": is_fist, "age": round(min(now - hs.track_start, 99.0), 3)}
    if "skill" in hands:
        msg["skill"] = {"x": round(hands["skill"][0], 4), "y": round(hands["skill"][1], 4)}
    return msg


def apply_remote_input(game, p, msg, t):
    """1P's computer: feed 2P's hand frame into the game, as if it came from a camera here at time t."""
    hands = {}
    hs = p.hands["main"]
    m = msg.get("main")
    if m:
        hs.wrist = (m["wx"], m["wy"])
        hs.angle = m["ang"]
        if m.get("open"):
            hs.open_seen = t
        elif m.get("fist"):
            hs.fist_seen = t
        hs.track_start = t - m.get("age", 99.0)
        hands["main"] = (m["x"], m["y"])
    s = msg.get("skill")
    if s:
        hands["skill"] = (s["x"], s["y"])
    game.handle_player(p, hands, t, msg.get("sens", 1.0))


def game_state(game, now):
    """1P -> 2P: everything 2P's screen needs (positions as parts of the screen, times as ages)."""
    players = []
    for p in (game.p1, game.p2):
        players.append({
            "x": round(p.x / game.w, 5), "hp": p.hp, "jo": round(p.jump_offset / game.h, 5), "air": not p.on_ground,
            "ca": round(p.crouch_amt, 3), "cr": p.crouching, "ak": p.attack_kind,
            "aa": round(min(now - p.attack_started, 99.0), 3), "fl": round(max(0.0, p.flash_until - now), 3),
            "act": p.action[0], "acta": round(min(now - p.action[1], 99.0), 3)})
    return {"state": players, "win": game.winner.pid if game.winner is not None else 0,
            "fx": [{"s": f["text"], "x": round(f["x"] / game.w, 4), "y": round(f["y"] / game.h, 4),
                    "a": round(now - f["t"], 3), "c": list(f["color"])} for f in game.floaters]}


def apply_state(game, st, now):
    """2P's computer: show the game exactly as 1P's computer has it."""
    for p, d in zip((game.p1, game.p2), st["state"]):
        p.x = int(d["x"] * game.w)
        p.hp = d["hp"]
        p.jump_offset = d["jo"] * game.h
        p.jump_vy = 1.0 if d["air"] else 0.0          # (only used to know "in the air" when drawing)
        p.crouch_amt = d["ca"]
        p.crouching = d["cr"]
        p.attack_kind = d["ak"]
        p.attack_started = now - d["aa"]
        p.flash_until = now + d["fl"]
        p.action = (d["act"], now - d["acta"])
    game.winner = game.players.get(st["win"])
    game.floaters = [{"text": f["s"], "x": int(f["x"] * game.w), "y": int(f["y"] * game.h),
                      "t": now - f["a"], "color": tuple(f["c"])} for f in st["fx"]]


def choose_mode():
    """('host', None) or ('join', ip) from the command line, or by asking in the black window."""
    args = [a for a in sys.argv[1:] if a.strip()]
    if args and args[0].lower() in ("host", "1"):
        return "host", None
    if args and args[0].lower() in ("join", "2"):
        if len(args) > 1:
            return "join", args[1]
        return "join", input("1P's IP (on 1P's screen) = ").strip()
    say("1 = 開房間,我是 1P      2 = 加入房間,我是 2P", "1 = open a room (I am 1P)      2 = join a room (I am 2P)")
    choice = input("1 / 2 : ").strip()
    if choice == "2":
        say("輸入 1P 畫面上顯示的 IP,例如 192.168.1.23", "Type the IP shown on 1P's screen, e.g. 192.168.1.23")
        return "join", input("IP = ").strip()
    return "host", None



# =========================== how-to-play screen (Esc) ===========================
HELP_FONTS = (                      # (file, which face inside it); the first one that exists is used
    ("C:/Windows/Fonts/msjhbd.ttc", 0), ("C:/Windows/Fonts/msjh.ttc", 0),       # Microsoft JhengHei (Windows)
    ("C:/Windows/Fonts/mingliu.ttc", 0), ("C:/Windows/Fonts/msyh.ttc", 0),
    ("/System/Library/Fonts/PingFang.ttc", 2), ("/System/Library/Fonts/STHeiti Medium.ttc", 0),   # macOS
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 3),                 # Linux (Noto Sans CJK TC)
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 3),
)
_help_cache = {}


def _help_texts(pid, zh):
    """pid 1 / 2 = 'you are this player' (online), 0 = both players on one computer."""
    if zh:
        if pid == 1:
            who = "你是 1P（黃色，在左邊）"
            fwd = "手往右 = 前進（靠近對手），手往左 = 後退"
        elif pid == 2:
            who = "你是 2P（藍色，在右邊）"
            fwd = "手往左 = 前進（靠近對手），手往右 = 後退"
        else:
            who = "1P = 站左邊的人（黃色）      2P = 站右邊的人（藍色）"
            fwd = "1P 手往右 = 前進；2P 手往左 = 前進（往對手的方向就是前進）"
        return {
            "title": "怎麼玩", "keys": "ESC 關閉說明      R 重新開始      S 偵測設定      Q 離開遊戲", "who": who,
            "cards": [
                ("前進 / 後退", "walk", "右手左右移動就會走路。" + fwd),
                ("跳", "jump", "張開手掌（不是握拳）往上揮。"),
                ("蹲下閃避", "duck", "握拳往下壓，手抬回來就站起來。蹲下可以閃過普通揮劍。"),
                ("揮劍", "slash", "手腕在原地快速轉一下，像在揮劍。傷害 8。"),
                ("跳劈", "jumpslash", "往上跳的同時甩手腕，或跳起來後在空中甩。蹲下閃不掉！傷害 12。"),
                ("蹲劈", "lowslash", "握拳往下的同時甩手腕，或蹲著的時候甩。只有跳起來才閃得掉。傷害 8。"),
                ("把手移回中間", "reset", "張開手往下、握拳往上都不算動作，可以放心把手移回中間。"),
                ("左手", "skill", "之後放技能。現在左手舉起來也不會控制角色。"),
            ],
            "rules": "克制：普通揮劍 → 對手蹲下就閃過      跳劈 → 蹲下閃不掉      蹲劈 → 只有跳起來閃得掉",
            "tips": "小技巧：站近一點讓手大一點 · 手掌朝鏡頭 · 光線打在正面 · 畫面下方會顯示鏡頭看到幾隻手",
        }
    if pid == 1:
        who, fwd = "You are 1P (yellow, on the left)", "Hand RIGHT = forward (toward the enemy), hand LEFT = back."
    elif pid == 2:
        who, fwd = "You are 2P (blue, on the right)", "Hand LEFT = forward (toward the enemy), hand RIGHT = back."
    else:
        who, fwd = "1P = person on the left (yellow)    2P = person on the right (blue)", "Toward the enemy = forward."
    return {
        "title": "HOW TO PLAY", "keys": "ESC close    R restart    S tracking settings    Q quit", "who": who,
        "cards": [
            ("FORWARD / BACK", "walk", "Move the right hand left / right to walk. " + fwd),
            ("JUMP", "jump", "Open hand (not a fist), move it UP."),
            ("DUCK", "duck", "Fist, push it DOWN. Hand back up = stand. Ducking dodges a normal slash."),
            ("SLASH", "slash", "Flick the wrist in place, like swinging a sword. 8 damage."),
            ("JUMP SLASH", "jumpslash", "Jump and flick at the same time (or flick in the air). Ducking can't dodge it! 12 damage."),
            ("LOW SLASH", "lowslash", "Fist down and flick at the same time (or flick while ducking). Only jumping dodges it. 8 damage."),
            ("HAND BACK TO THE MIDDLE", "reset", "Open hand moving down / fist moving up do nothing."),
            ("LEFT HAND", "skill", "Skills later. For now it never moves your fighter."),
        ],
        "rules": "Normal slash: ducking dodges it    Jump slash: ducking can't dodge    Low slash: only jumping dodges",
        "tips": "Tips: stand close, palm toward the camera, light on your face, check 'camera sees N hands' at the bottom",
    }


def _help_font(size):
    from PIL import ImageFont
    for path, index in HELP_FONTS:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size, index=index), True
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size), False          # Pillow 10.1+: no Chinese, English is used
    except TypeError:
        return ImageFont.load_default(), False


def _draw_icon(d, kind, cx, cy, u, accent):
    """Little pictures for the help cards (u = size unit)."""
    white, grey = (240, 240, 250), (130, 130, 150)

    def hand(x, y, col, fist=False):
        if fist:
            d.rounded_rectangle((x - 30 * u, y - 26 * u, x + 30 * u, y + 30 * u), radius=14 * u, fill=col)
            for k in range(3):
                kx = x - 15 * u + k * 15 * u
                d.line((kx, y - 24 * u, kx, y - 6 * u), fill=(60, 50, 90), width=max(1, int(3 * u)))
            d.rounded_rectangle((x - 34 * u, y - 2 * u, x + 6 * u, y + 12 * u), radius=7 * u, fill=col, outline=(60, 50, 90),
                                width=max(1, int(2 * u)))
        else:
            d.rounded_rectangle((x - 26 * u, y - 10 * u, x + 26 * u, y + 34 * u), radius=12 * u, fill=col)
            for k, h in enumerate((44, 52, 48, 38)):
                fx = x - 22 * u + k * 14.5 * u
                d.rounded_rectangle((fx, y - h * u, fx + 11 * u, y), radius=5 * u, fill=col)
            d.rounded_rectangle((x - 46 * u, y + 2 * u, x - 18 * u, y + 14 * u), radius=6 * u, fill=col)

    def arrow(x0, y0, x1, y1, col):
        w = max(2, int(6 * u))
        d.line((x0, y0, x1, y1), fill=col, width=w)
        ang = math.atan2(y1 - y0, x1 - x0)
        h = 16 * u
        d.polygon([(x1, y1), (x1 - h * math.cos(ang - 0.5), y1 - h * math.sin(ang - 0.5)),
                   (x1 - h * math.cos(ang + 0.5), y1 - h * math.sin(ang + 0.5))], fill=col)

    def flick(x, y, col):
        r = 42 * u
        d.arc((x - r, y - r, x + r, y + r), start=200, end=330, fill=col, width=max(2, int(6 * u)))
        ex, ey = x + r * math.cos(math.radians(330)), y + r * math.sin(math.radians(330))
        arrow(ex - 10 * u, ey - 10 * u, ex + 2 * u, ey + 4 * u, col)

    if kind == "walk":
        hand(cx, cy - 6 * u, white)
        arrow(cx - 20 * u, cy + 48 * u, cx - 80 * u, cy + 48 * u, accent)
        arrow(cx + 20 * u, cy + 48 * u, cx + 80 * u, cy + 48 * u, accent)
    elif kind == "jump":
        hand(cx - 20 * u, cy + 10 * u, white)
        arrow(cx + 50 * u, cy + 40 * u, cx + 50 * u, cy - 50 * u, accent)
    elif kind == "duck":
        hand(cx - 20 * u, cy, white, fist=True)
        arrow(cx + 50 * u, cy - 40 * u, cx + 50 * u, cy + 50 * u, accent)
    elif kind == "slash":
        hand(cx, cy + 14 * u, white)
        flick(cx, cy - 4 * u, accent)
    elif kind == "jumpslash":
        hand(cx - 26 * u, cy + 18 * u, white)
        flick(cx - 26 * u, cy, accent)
        arrow(cx + 56 * u, cy + 40 * u, cx + 56 * u, cy - 50 * u, accent)
    elif kind == "lowslash":
        hand(cx - 26 * u, cy + 6 * u, white, fist=True)
        flick(cx - 26 * u, cy - 4 * u, accent)
        arrow(cx + 56 * u, cy - 40 * u, cx + 56 * u, cy + 50 * u, accent)
    elif kind == "reset":
        hand(cx - 50 * u, cy + 4 * u, grey)
        arrow(cx - 10 * u, cy - 30 * u, cx - 10 * u, cy + 40 * u, grey)
        hand(cx + 34 * u, cy + 4 * u, grey, fist=True)
        arrow(cx + 74 * u, cy + 40 * u, cx + 74 * u, cy - 30 * u, grey)
    elif kind == "skill":
        hand(cx, cy + 4 * u, grey)
        d.text((cx + 34 * u, cy - 56 * u), "?", fill=grey, font=_help_font(int(46 * u))[0])


def _wrap(d, text, font, width):
    """Break a line to fit the width (works for Chinese, which has no spaces, and English)."""
    lines, cur = [], ""
    tokens = list(text) if any("\u4e00" <= ch <= "\u9fff" for ch in text) else text.replace(" ", " \0").split("\0")
    no_start, no_end = "。，、；：！？）)」.,!?:;", "（(「"
    for tok in tokens:
        if d.textlength(cur + tok, font=font) <= width or not cur or tok in no_start:
            cur += tok                                  # (punctuation stays at the end of the line)
        else:
            carry = ""
            while cur and cur[-1] in no_end:            # an opening bracket moves to the next line
                carry, cur = cur[-1] + carry, cur[:-1]
            lines.append(cur.rstrip())
            cur = carry + tok.lstrip()
    if cur:
        lines.append(cur.rstrip())
    return lines


def build_help(width, height, pid):
    """The whole how-to-play screen as one picture (made once, then reused every frame)."""
    key = (width, height, pid)
    if key in _help_cache:
        return _help_cache[key]
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        _help_cache[key] = None
        return None
    u = min(width / 1920, height / 1080) * 1.0
    big, zh = _help_font(int(64 * u))
    mid = _help_font(int(30 * u))[0]
    small = _help_font(int(22 * u))[0]
    t = _help_texts(pid, zh)
    accent = {1: (255, 220, 65), 2: (60, 170, 255)}.get(pid, (255, 220, 65))
    img = Image.new("RGB", (width, height), (16, 12, 30))
    d = ImageDraw.Draw(img)

    def center(text, y, font, col):
        d.text(((width - d.textlength(text, font=font)) / 2, y), text, font=font, fill=col)

    center(t["title"], 34 * u, big, (255, 255, 255))
    center(t["who"], 118 * u, mid, accent)
    center(t["keys"], 162 * u, small, (190, 190, 215))

    cols, rows = 4, 2
    margin, gap = 60 * u, 24 * u
    top = 214 * u
    card_w = (width - 2 * margin - (cols - 1) * gap) / cols
    card_h = (height - top - 150 * u - (rows - 1) * gap) / rows
    for i, (title, icon, desc) in enumerate(t["cards"]):
        x0 = margin + (i % cols) * (card_w + gap)
        y0 = top + (i // cols) * (card_h + gap)
        dim = icon in ("reset", "skill")
        d.rounded_rectangle((x0, y0, x0 + card_w, y0 + card_h), radius=18 * u,
                            fill=(30, 25, 52) if dim else (40, 33, 70), outline=(85, 72, 140), width=max(1, int(2 * u)))
        _draw_icon(d, icon, x0 + card_w / 2, y0 + 92 * u, u, accent)
        ty = y0 + 168 * u
        d.text((x0 + 22 * u, ty), title, font=mid, fill=(170, 170, 190) if dim else accent)
        ty += 44 * u
        for line in _wrap(d, desc, small, card_w - 44 * u):
            if ty > y0 + card_h - 28 * u:
                break
            d.text((x0 + 22 * u, ty), line, font=small, fill=(225, 225, 240))
            ty += 31 * u

    center(t["rules"], height - 120 * u, mid, (255, 255, 255))
    center(t["tips"], height - 66 * u, small, (180, 180, 205))
    pic = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    _help_cache[key] = pic
    return pic


def draw_help(frame, pid):
    """Show the how-to-play screen over the game (the game keeps going faintly behind it)."""
    pic = build_help(frame.shape[1], frame.shape[0], pid)
    if pic is None:                                   # no Pillow: a short English list instead
        frame[:] = (frame * 0.15).astype(frame.dtype)
        lines = ["HOW TO PLAY  (ESC to close)", "Right hand: move left/right = walk (toward the enemy = forward)",
                 "Open hand UP = jump     Fist DOWN = duck     Flick the wrist = slash",
                 "Jump + flick = JUMP SLASH (ducking can't dodge)   Duck + flick = LOW SLASH (only jumping dodges)",
                 "Open hand down / fist up = nothing (move your hand back)     Left hand: skills later"]
        s = frame.shape[0] / 720
        for i, line in enumerate(lines):
            cv2.putText(frame, line, (int(40 * s), int((120 + 60 * i) * s)), cv2.FONT_HERSHEY_SIMPLEX, .7 * s,
                        (255, 255, 255), max(1, int(2 * s)))
        return
    frame[:] = pic


# ================================ background ================================
# Put a picture called background.png (or .jpg) in the same folder as this file and the game uses it.
# Its floor should be at about 82 % of the height (where the fighters stand).
BACKGROUND_FILES = ("background.png", "background.jpg", "background.jpeg", "background.webp")
BACKGROUND_DIM = 0.80       # the picture is darkened a bit so the fighters stand out (1.0 = as it is)


def load_custom_background(width, height):
    try:
        folder = Path(__file__).resolve().parent
    except NameError:
        return None
    for name in BACKGROUND_FILES:
        path = folder / name
        if not path.exists():
            continue
        # np.fromfile + imdecode: works even if the folder name has Chinese in it (cv2.imread doesn't)
        img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        ih, iw = img.shape[:2]
        k = max(width / iw, height / ih)                  # fill the screen, cut off what sticks out
        img = cv2.resize(img, (max(width, int(round(iw * k))), max(height, int(round(ih * k)))),
                         interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        ih, iw = img.shape[:2]
        x0 = (iw - width) // 2
        y0 = min(ih - height, max(0, int(ih * 0.82 - height * 0.82)))   # keep its floor where the fighters stand
        img = img[y0:y0 + height, x0:x0 + width]
        return np.ascontiguousarray((img.astype(np.float32) * BACKGROUND_DIM).astype(np.uint8))
    return None


def main() -> None:
    mode, host_ip = choose_mode()
    hosting = mode == "host"
    try:
        width = ctypes.windll.user32.GetSystemMetrics(0)
        height = ctypes.windll.user32.GetSystemMetrics(1)
    except (AttributeError, OSError):
        width, height = 1280, 720
    game = Game(width, height)
    scale = game.scale
    me = game.p1 if hosting else game.p2
    background = make_background(width, height)
    frame = np.empty_like(background)

    if hosting:
        my_ip = lan_ip()
        try:
            link = HostLink(PORT)
        except OSError:
            say(f"開不了房間:port {PORT} 被佔用了(遊戲是不是已經開著了?關掉再開,或把 PORT 改成別的數字,兩台都要改)",
                f"Can't open the room: port {PORT} is in use (is the game already running? close it, or change PORT on both computers)")
            input("Enter = close")
            return
        say(f"房間開好了。叫 2P 輸入這個 IP: {my_ip}   (Windows 防火牆跳出來要按允許)",
            f"Room open. 2P types this IP: {my_ip}   (allow Python if Windows Firewall asks)")
    else:
        my_ip = ""
        link = ClientLink(host_ip, PORT)
        say(f"連線到 {host_ip} ...", f"Connecting to {host_ip} ...")
    clock = ClockSync()
    was_connected = False
    last_sent = 0.0
    last_state = 0.0

    model_path = ensure_model()
    result_lock = threading.Lock()
    latest = {"result": None, "time": 0.0, "count": 0}

    def on_result(result, _image, _timestamp):
        with result_lock:
            latest["result"], latest["time"] = result, time.monotonic()
            latest["count"] += 1

    vision = mp.tasks.vision
    settings = {"detection": 0.40, "presence": 0.35, "tracking": 0.35, "resolution": 640, "sensitivity": 1.0}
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

    def put(text, y, color, size=.5, center=False):
        th = max(1, int(scale * (2 if size >= .7 else 1)))
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size * scale, th)
        x = width // 2 - tw // 2 if center else int(30 * scale)
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size * scale, color, th)

    load_hand_label()
    # DirectShow opens most webcams on Windows (the default sometimes fails and the game closes at once)
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
    if not camera.isOpened():
        camera = cv2.VideoCapture(0)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_SIZE[0])
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_SIZE[1])
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not camera.isOpened():
        link.close()
        raise RuntimeError("Could not open the camera.")

    ignored_hands = []
    result = None
    last_count = 0
    last_process = 0.0
    tracker_fps = 0.0
    brightness = 128.0
    previous_time = time.monotonic()
    help_open = False
    opened_at = time.monotonic()
    build_help(width, height, me.pid)                   # make the help screen now, so Esc opens it at once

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
                num_hands=2,                                    # one player per camera
                min_hand_detection_confidence=settings["detection"],
                min_hand_presence_confidence=settings["presence"],
                min_tracking_confidence=settings["tracking"],
            )
            landmarker = vision.HandLandmarker.create_from_options(options)
            restart_tracking = False
            quit_game = False
            try:
                while True:
                    ok, camera_frame = camera.read()
                    if not ok:
                        quit_game = True
                        break
                    now = time.monotonic()
                    dt = min(now - previous_time, 0.05)
                    previous_time = now

                    small = cv2.resize(camera_frame, inference_size, interpolation=cv2.INTER_AREA)
                    brightness = 0.9 * brightness + 0.1 * float(small.mean())
                    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                    landmarker.detect_async(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                            time.monotonic_ns() // 1_000_000)
                    with result_lock:
                        got, got_time, count = latest["result"], latest["time"], latest["count"]
                    if now - got_time > 0.5:
                        result = None

                    # ---- this computer's player ----
                    if count != last_count:
                        last_count = count
                        result = got
                        if last_process:
                            tracker_fps = 0.8 * tracker_fps + 0.2 / max(1e-3, now - last_process)
                        last_process = now
                        hands, shapes, ignored_hands = track_local_hands(result, me, now, width, height)
                        if hosting:
                            game.handle_player(me, hands, now, settings["sensitivity"])
                        else:
                            link.send(make_input(me, hands, shapes, now, settings["sensitivity"]))

                    # ---- the other computer ----
                    connected = link.connected
                    if hosting:
                        if connected and not was_connected:          # 2P just joined: new fight
                            game.reset()
                            game.float_text(game.p2, "2P JOINED!", P2_ACCENT, now)
                        for msg, arrived in link.receive():
                            if msg.get("restart"):
                                game.reset()
                            if "t" in msg:
                                apply_remote_input(game, game.p2, msg, clock.to_local(msg["t"], arrived))
                        game.handle_player(game.p2, {}, now)          # 2P's hands gone for a while -> stand
                        game.expire_hands(now)
                        game.update(now, dt)
                        if connected and now - last_sent >= 1.0 / SEND_RATE:
                            last_sent = now
                            link.send(game_state(game, now))
                    else:
                        for msg, arrived in link.receive():
                            if "state" in msg:
                                apply_state(game, msg, now)
                                last_state = now
                        for slot in me.hands.values():                # forget hands the camera lost long ago
                            if slot.points is not None and now - slot.seen_time > HAND_LOST_WAIT + 0.2:
                                slot.reset_tracking()
                    was_connected = connected

                    # ---- drawing ----
                    np.copyto(frame, background)
                    game.draw(frame, now)
                    head = (me.x, game.ground_y - int(me.jump_offset) - int(250 * scale))
                    (tw, _), _ = cv2.getTextSize("YOU", cv2.FONT_HERSHEY_SIMPLEX, .6 * scale, max(1, int(2 * scale)))
                    cv2.putText(frame, "YOU", (head[0] - tw // 2, max(int(130 * scale), head[1])),
                                cv2.FONT_HERSHEY_SIMPLEX, .6 * scale, me.accent, max(1, int(2 * scale)))
                    if result is not None:
                        for ix, iy, text in ignored_hands:
                            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .5 * scale, 1)
                            cv2.putText(frame, text, (int(ix * width) - tw // 2, int(iy * height)),
                                        cv2.FONT_HERSHEY_SIMPLEX, .5 * scale, (140, 140, 140), max(1, int(scale)))
                    if brightness < TOO_DARK:
                        put(f"TOO DARK ({int(brightness)}) - the camera can't see hands well: turn on a light, face the light",
                            int(height * 0.30), (80, 80, 255), .6, center=True)

                    hud_y = height - int(18 * scale)
                    if hosting:
                        if connected:
                            net_line, net_col = f"YOU ARE 1P (yellow)   -   2P CONNECTED ({link.peer})", (125, 245, 165)
                        else:
                            net_line, net_col = f"YOU ARE 1P (yellow)   -   waiting for 2P...   your IP: {my_ip}", (90, 210, 250)
                            put(f"WAITING FOR 2P  -  on 2P's computer type:  {my_ip}", int(height * 0.40), (90, 210, 250), .8, center=True)
                    else:
                        stale = connected and now - last_state > 1.5
                        if connected and not stale:
                            net_line, net_col = f"YOU ARE 2P (blue)   -   CONNECTED to 1P ({host_ip})", (125, 245, 165)
                        else:
                            net_line, net_col = f"YOU ARE 2P (blue)   -   connecting to {host_ip}...", (90, 210, 250)
                            put(f"CONNECTING TO 1P ({host_ip})...", int(height * 0.40), (90, 210, 250), .8, center=True)
                            put("same Wi-Fi?  right IP?  1P started first?  Windows Firewall allowed on 1P's computer?",
                                int(height * 0.40) + int(34 * scale), (200, 200, 220), .5, center=True)
                    put(net_line, hud_y - int(48 * scale), net_col)
                    if me.hands["main"].points is None:
                        put("raise your RIGHT hand (stand close to the camera)", hud_y - int(24 * scale), (90, 210, 250))
                    elif right_label() is None:
                        put("raise BOTH hands once, so the game learns which is your left hand (then it never moves you)",
                            hud_y - int(24 * scale), (90, 210, 250))
                    seen = len(result.hand_landmarks) if result is not None else 0
                    ok_hand = me.hands["main"].points is not None
                    put(f"RIGHT HAND {'OK' if ok_hand else '--'}    camera sees {seen} hand{'s' if seen != 1 else ''}, {tracker_fps:.0f} fps",
                        hud_y, (125, 245, 165) if ok_hand else (120, 170, 250))
                    keys = "ESC: HOW TO PLAY  S: SLIDERS  R: RESTART  Q: QUIT"
                    (tw, _), _ = cv2.getTextSize(keys, cv2.FONT_HERSHEY_SIMPLEX, .45 * scale, max(1, int(scale)))
                    cv2.putText(frame, keys, (width - tw - int(30 * scale), hud_y), cv2.FONT_HERSHEY_SIMPLEX,
                                .45 * scale, (215, 210, 225), max(1, int(scale)))
                    if not help_open and now - opened_at < 12:
                        put("press ESC to see how to play", hud_y - int(72 * scale), (255, 255, 255))
                    draw_settings(frame)
                    if help_open:
                        draw_help(frame, me.pid)
                    cv2.imshow(WINDOW, frame)

                    key = cv2.waitKey(1) & 0xFF
                    if key == 27:                               # Esc: how-to-play screen on / off
                        help_open = not help_open
                    if key in (ord("q"), ord("Q")):
                        quit_game = True
                        break
                    if key in (ord("s"), ord("S")):
                        settings_visible = not settings_visible
                    if key in (ord("r"), ord("R")):
                        if hosting:
                            game.reset()
                        else:
                            link.send({"restart": 1})
                    if settings_dirty:
                        settings_dirty = False
                        if tracker_settings_dirty:
                            tracker_settings_dirty = False
                            restart_tracking = True
                            for slot in me.hands.values():
                                slot.reset_tracking()
                            break
                    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        quit_game = True
                        break
            finally:
                landmarker.close()
                with result_lock:
                    latest["result"], latest["time"] = None, 0.0
                result = None
            if quit_game or not restart_tracking:
                break
    finally:
        link.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
