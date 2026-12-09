"""Hand Fighter ONLINE - two players, two computers (each with its own webcam), same Wi-Fi.

Install (on BOTH computers): python -m pip install opencv-python mediapipe
Run:
  computer 1 (1P, opens the room):  python hand_fighter_online.py host
  computer 2 (2P, joins):           python hand_fighter_online.py join 192.168.x.x   (1P's IP, shown on 1P's screen)
  (or just run it: pick 1P / 2P and type the IP in the game window)

Each camera only sees its own player, so stand close and keep your hands big in the picture.
1P's computer runs the game; 2P's computer reads 2P's hands and sends the moves over the Wi-Fi.
Can't connect? Both on the same Wi-Fi (school Wi-Fi often blocks this: use a phone hotspot), allow
Python when Windows Firewall asks (tick private AND public networks), check the IP.

RIGHT hand (does everything)
  move left / right ........ walk (small shaking is ignored: the hand must move a bit first)
  flip it over ............. turn around (back of the hand to the camera); flip it back = turn back
  palm OPEN, move UP ....... jump (any hand that is not a fist): 1 unit high, just onto a stone or platform
                             in the air: hand down a bit, then UP again = DOUBLE JUMP (1 more unit)
  FIST, move DOWN .......... duck: the body is 0.5 tall (dodges the slash, fits under low things); hand back up = stand
  Stone and platforms are SOLID: you can't walk into them or jump up through them from below.
  Hit boxes: a body is 1 tall (0.5 ducking), a sword wave 0.5; feet 0.5 up = jumped over low attacks.
  flick the WRIST .......... sword slash (turn the palm quickly, like swinging a sword)
  (open palm down / fist up do nothing, so you can move your hand back to the middle)

  COMBOS - jump or duck and flick the wrist at the same time (or flick while in the air / ducking):
  JUMP + flick ............. JUMP SLASH: chops down from above, ducking does NOT dodge it (12 damage)
  DUCK + flick ............. LOW SLASH: sweeps the legs, only JUMPING dodges it (8 damage)
  normal slash ............. ducking dodges it (8 damage)
LEFT hand (skills; it never walks / jumps / slashes)
  open hand PUSHED at the enemy ... SWORD WAVE: flies 4 units, 10 damage (jump over it; from the air: duck)
  FIST up ......................... SHIELD: blocks everything for 1.5 s
  FIST swiped left / right ........ DASH: 5 units that way, nothing hits you meanwhile
  open hand up .................... HEAL: +15 HP
  FIST slammed down ............... QUAKE: the floor shakes 3 units around you 0.35 s later, 8 damage (jump)

Background: put a picture called background.png in the same folder and the game uses it
(its floor at about 82 % of the height, where the fighters stand).

Maps: 1P picks one of four after opening the room (1-4, or <- -> and Enter); M changes it during the game.

Keys: Esc how to play, M map (1P), S sliders, R restart, Q quit.
"""

import ctypes
import faulthandler
from collections import deque
import json
import math
import os
import socket
import sys
import threading
import time
import traceback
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
MOVE_GAIN = 1.0             # walking: the hand moving across the whole camera picture walks MAP_W x this many units
                            # (1.0 = 15 units = the whole map; 1/10 of the picture = 1.5 units)
WALK_MAX_SPEED = 8.0        # walking never goes faster than this (units per second); the fighter walks the
                            # hand's distance smoothly, every screen frame, instead of in jumps
WALK_BACKLOG = 3.0          # at most this much walking (units) can be waiting (a very fast hand move)
WALK_GLITCH = 0.2           # the hand "moving" more than this (part of the picture) between two looks = the camera
                            # lost track for a moment: not walking
WALK_DEADZONE = 0.015       # ANTI-SHAKE: the hand must move more than this (part of the picture) before the fighter
                            # walks. A hand held still always shakes a little (and so does the camera's tracking):
                            # that is ignored, so the fighter doesn't twitch
FACE_DEADZONE = 0.3         # the fighters turn to face each other only when one is clearly (units) on the other side,
                            # so they don't flicker left / right when they are close or above each other
TURN_HOLD = 0.15            # right hand flipped over for this long (seconds) = turn around (flip it back = turn back)
HAND_SIDE_MIN = 0.25        # how flat the palm / the back must face the camera to count (0 = edge-on, 1 = flat)
NORMAL_SIDE = -1            # -1: palm to the camera = normal, back of the hand = turned around
                            # (if it is the wrong way round on your camera, use 1)
SCREEN_FPS = 60             # the screen draws this often, whatever speed the camera has (the camera has its own thread)
CAMERA_GIVE_UP = 5.0        # no picture from the camera for this long (seconds) = it really stopped (a webcam often
                            # fails a few reads while it starts up: those are just tried again)
CAMERA_THREAD = True        # True: the camera has its own thread (it opens, reads and closes the camera there), so the
                            # screen runs at SCREEN_FPS. False: the camera is read like in the older versions (the
                            # screen waits for each camera picture). If the game ever closes by itself, try False.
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

# ---------------- world size: game distances below are in UNITS (one player = 1 wide, 1 tall) ----------------
MAP_W = 15.0                # the whole map is 15 units long ...
MAP_H = 4.0                 # ... and 4 units tall. All of it fits on the screen (1 unit = 128 px on 1920 x 1080)
PLAYER_W = 1.0              # a player is 1 unit wide (two players can't overlap) ...
PLAYER_H = 1.0              # ... and 1 unit tall
CROUCH_H = 0.5              # ducking: the body is only 0.5 tall (normal slashes and air waves go over it,
                            # and you fit under low platforms)
PLATFORM_T = 0.2            # floating platforms are this thick. Everything is SOLID: you can't walk into it,
                            # can't jump up through it (your head bumps) and you can stand on it
AIR_JUMPS = 1               # jumps you get in the air: 1 = double jump
DOUBLE_JUMP_DIP = 0.03      # double jump = in the air, the open hand goes DOWN a bit, then UP again
STEP_UP = 0.35              # walking up a step this high (or lower) happens by itself; higher ones you jump onto
SLASH_REACH_UP = 1.8        # a slash reaches a body this far above / below you (units)
LAVA_DMG = 3                # standing in lava: this much damage ...
LAVA_TICK = 0.4             # ... every this many seconds

# ---------------- the four maps (units: x from the left end, top = height of the top surface) ----------------
#   block    = solid stone from the floor up to "top": stand on it; it stops you (and sword waves) from the side
#   platform = thin floating platform: jump up through it from below, land on it from above
#   lava     = floor that hurts while you stand in it
MAPS = [
    {"name": "競技場", "en": "ARENA", "start": (4.2, 10.8),
     "desc": "平坦的地面，面對面決勝負。", "desc_en": "Flat ground: face to face.",
     "terrain": []},
    {"name": "空中平台", "en": "SKY PLATFORMS", "start": (4.2, 10.8),
     "desc": "平台是實心的。兩邊高 2 格要連跳上去，中間高 2.6 格。",
     "desc_en": "Solid platforms: the side ones are 2 high (double jump from beside them), the middle one 2.6.",
     "terrain": [("platform", 2.0, 5.0, 2.0), ("platform", 10.0, 13.0, 2.0), ("platform", 6.3, 8.7, 2.6)]},
    {"name": "山丘", "en": "HILL", "start": (3.0, 12.0),
     "desc": "中間是高地，走上台階就到；兩邊 1 格高的石柱可以跳上去，還能擋劍氣。",
     "desc_en": "High ground in the middle (walk up the steps); 1-high stone pillars block waves - jump onto them.",
     "terrain": [("block", 4.5, 5.5, 0.3), ("block", 5.5, 9.5, 0.6), ("block", 9.5, 10.5, 0.3),
                 ("block", 1.3, 1.8, 1.0), ("block", 13.2, 13.7, 1.0)]},
    {"name": "熔岩", "en": "LAVA", "start": (2.0, 13.0),
     "desc": "熔岩會一直扣血。上面的平台是實心的，跳上去走過去。",
     "desc_en": "Lava burns while you stand in it - cross on the platforms above. A stone block in the middle.",
     "terrain": [("lava", 3.5, 5.5, 0.0), ("lava", 9.5, 11.5, 0.0), ("platform", 3.3, 5.7, 1.0),
                 ("platform", 9.3, 11.7, 1.0), ("block", 6.8, 8.2, 0.5)]},
]

# ---------------- combat ----------------
MAX_HP = 100
SLASH_DMG = 8               # normal slash (ducking dodges it)
JUMP_SLASH_DMG = 12         # jump + slash: chops from above, ducking does NOT dodge it
LOW_SLASH_DMG = 8           # duck + slash: sweeps the legs, only jumping dodges it
JUMP_DODGE_HEIGHT = 0.5     # feet this high above where you stand (units) = you jumped OVER the low attacks:
                            # low slash, ground quake (and a ground sword wave, which is 0.5 tall)
LOW_DODGE_HEIGHT = JUMP_DODGE_HEIGHT
COMBO_TURN_DEG = 35         # the wrist turns this much DURING the jump / duck move -> jump slash / low slash
COMBO_GRACE = 0.3           # after a jump / duck starts, a flick that finishes within this time still makes the combo
COMBO_WAIT = 0.15           # flick while the hand starts moving up / down: wait this long to see if it's a combo
COMBO_START_MOVE = 0.025    # ...that is, when the hand has already moved this much up / down
UPGRADE_WINDOW = 0.2        # a normal slash this recent turns into a jump slash / low slash if you jump / duck now

# ---------------- LEFT hand skills ----------------
SKILL_SWIPE_X = 0.10        # the left hand moves sideways this much (within GESTURE_WINDOW) -> wave / dash
SKILL_RAISE_Y = 0.08        # the left hand moves up / down this much -> shield, heal / quake
SKILL_GAP = 0.4             # after a skill, no other skill for this long
WAVE_COOLDOWN = 3.5         # SWORD WAVE: open left hand PUSHED toward the enemy -> a wave flies at them
WAVE_DMG = 10
WAVE_SPEED = 13.5           # units per second
WAVE_RANGE = 4.0            # a sword wave flies this far (units) from your sword, then it's gone
WAVE_H = 0.5                # a sword wave is 0.5 tall, starting at the feet of whoever fired it; it hits a body it touches
                            # (from the ground: jump 0.5 to clear it, ducking doesn't help; from the air: duck under it)
WAVE_DODGE_HEIGHT = JUMP_DODGE_HEIGHT   # fired with the feet this high = AIR WAVE (ducking gets under it)
SHIELD_COOLDOWN = 6.0       # SHIELD: left FIST raised UP -> blocks every slash and wave for SHIELD_TIME
SHIELD_TIME = 1.5
DASH_COOLDOWN = 2.5         # DASH: left FIST swiped left / right -> dash that way, nothing can hit you meanwhile
DASH_DIST = 5.0             # a dash goes exactly this far (units), unless stone or the other player stops it
DASH_SPEED = 25.0           # units per second while dashing ...
DASH_TIME = DASH_DIST / DASH_SPEED   # ... so a dash takes 0.2 s
HEAL_COOLDOWN = 12.0        # HEAL: open left hand raised UP -> get HEAL_HP back
HEAL_HP = 15
QUAKE_COOLDOWN = 8.0        # GROUND QUAKE: left FIST slammed DOWN -> after QUAKE_DELAY the floor shakes around you
QUAKE_DMG = 8
QUAKE_DELAY = 0.35          # time to see it coming and jump
QUAKE_DODGE_HEIGHT = JUMP_DODGE_HEIGHT   # in the air this high (units) when it lands -> no damage
QUAKE_RANGE = 3.0           # the shock runs this far to each side of you (units); farther away it misses
# Skills in the AIR:  wave = flies at your height (the other one must DUCK, jumping doesn't help)
#                     quake = you slam straight down and the floor shakes when you land
#                     dash = you hang in the air while dashing;  shield / heal = the same as on the ground
AIR_QUAKE_DMG = 10
SLAM_SPEED = 16.0           # how fast you fall when slamming down (units per second)
BOTH_HANDS_WINDOW = 0.25    # the left hand going up / down together with the right hand's jump / duck
                            # is just following it: no shield / heal / quake from that
RETURN_WINDOW = 0.8         # after a left-hand skill move, the hand coming BACK the other way doesn't count
                            # (quake = fist down, then back up is not a shield; shield then down is not a quake;
                            #  dash right, then back left is not another dash)
SKILLS = ("wave", "shield", "dash", "heal", "quake")
SKILL_COOLDOWN = {"wave": WAVE_COOLDOWN, "shield": SHIELD_COOLDOWN, "dash": DASH_COOLDOWN,
                  "heal": HEAL_COOLDOWN, "quake": QUAKE_COOLDOWN}
ATTACK_SECONDS = 0.42       # time between slashes (was 0.55)
SLASH_REACH = 1.1           # the sword reaches this far past the front of your body (units)
KNOCKBACK = 0.2             # a hit pushes the other player back this far (units)
JUMP_HEIGHT = 1.2           # a jump goes this high (units): just onto a 1-unit block or platform, never 2
JUMP_GRAVITY = 20.0         # units per second per second
JUMP_RISE_SPEED = math.sqrt(2 * JUMP_GRAVITY * JUMP_HEIGHT)   # about 6.9 units per second, 0.7 s in the air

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


def hand_side(lm) -> int:
    """Which side of the RIGHT hand the camera sees: -1 the palm, +1 the back, 0 can't tell (edge-on).
    (wrist -> index knuckle) x (wrist -> little-finger knuckle): flipping the hand over flips its sign,
    turning the hand around in the picture doesn't change it."""
    ax, ay = (lm[5].x - lm[0].x) * 4 / 3, lm[5].y - lm[0].y          # (camera picture, not mirrored; it is 4:3)
    bx, by = (lm[17].x - lm[0].x) * 4 / 3, lm[17].y - lm[0].y
    n = math.hypot(ax, ay) * math.hypot(bx, by)
    if n < 1e-9:
        return 0
    s = (ax * by - ay * bx) / n
    return 1 if s > HAND_SIDE_MIN else -1 if s < -HAND_SIDE_MIN else 0


SWING_ARCS = {"normal": (-135, 40), "jump": (-170, 80), "low": (-15, 70)}   # sword angle from -> to (degrees)


def draw_stick_fighter(frame, x, ground_y, scale, phase, attacking, facing=1, crouch=0.0,
                       airborne=False, accent=P1_ACCENT, flash=False, kind="normal") -> None:
    """Draw one fighter. facing +1 looks right, -1 looks left. crouch 0 standing ~ 1 ducking."""
    f = 1 if facing >= 0 else -1
    ink = (90, 90, 255) if flash else (225, 235, 245)
    acc = (80, 80, 255) if flash else accent
    body = max(2, int(7 * scale))
    sy = scale * (1.0 - 0.38 * crouch)          # ducking squashes the body

    lunge = int((18 * scale) * math.sin(math.pi * min(1.0, max(0.0, phase)))) if attacking else 0
    x += f * lunge
    head_r = max(4, int(22 * scale))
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
    cv2.line(frame, hilt, tip, acc, max(3, int(13 * scale)))
    cv2.line(frame, hilt, tip, (245, 250, 255), max(2, int(4 * scale)))
    cv2.circle(frame, hilt, max(2, int(7 * scale)), (75, 65, 100), -1)


def draw_terrain(frame, terrain, sx, sy, U, now):
    """Stone blocks, floating platforms and lava. sx / sy turn units into pixels."""
    floor = sy(0.0)
    for t in terrain:
        x0, x1 = sx(t["x0"]), sx(t["x1"])
        if t["kind"] == "block":
            top = sy(t["top"])
            cv2.rectangle(frame, (x0, top), (x1, floor), (72, 62, 92), -1)
            for k in range(1, int(t["top"] / 0.3) + 1):                  # stone layers
                yy = sy(t["top"] - k * 0.3)
                if yy < floor:
                    cv2.line(frame, (x0, yy), (x1, yy), (58, 50, 76), max(1, int(0.02 * U)))
            cv2.rectangle(frame, (x0, top), (x1, floor), (120, 104, 150), max(1, int(0.03 * U)))
            cv2.line(frame, (x0, top), (x1, top), (185, 170, 215), max(2, int(0.05 * U)))
        elif t["kind"] == "platform":
            top = sy(t["top"])
            th = max(3, int(PLATFORM_T * U))                                # (as thick as it is solid)
            cv2.rectangle(frame, (x0, top), (x1, top + th), (98, 82, 132), -1)
            cv2.line(frame, (x0, top), (x1, top), (210, 198, 240), max(2, int(0.04 * U)))
            for xx in (x0 + th, x1 - th):                                  # little glowing ends
                cv2.circle(frame, (xx, top + th // 2), max(2, th // 2), (190, 170, 255), -1)
        else:                                                              # lava
            top = floor - max(3, int(0.08 * U))
            cv2.rectangle(frame, (x0, top), (x1, floor + max(3, int(0.12 * U))), (20, 75, 230), -1)
            n = max(2, int((t["x1"] - t["x0"]) * 3))
            for k in range(n):                                             # bubbles
                bx = x0 + int((k + 0.5) / n * (x1 - x0))
                ph = (now * 1.7 + k * 0.37) % 1.0
                cv2.circle(frame, (bx, top - int(ph * 0.25 * U)), max(2, int((1 - ph) * 0.05 * U)), (60, 170, 255), -1)
            cv2.line(frame, (x0, top), (x1, top), (90, 205, 255), max(2, int(0.04 * U)))


def map_preview(map_id, w, h):
    """A small picture of a map (for the map select screen)."""
    img = np.full((h, w, 3), (46, 34, 60), np.uint8)
    U = min(w / (MAP_W + 0.6), h * 0.8 / MAP_H)
    left, floor = (w - MAP_W * U) / 2, int(h * 0.88)
    sx = lambda x: int(left + x * U)
    sy = lambda yy: int(floor - yy * U)
    cv2.rectangle(img, (0, floor), (w, h), (38, 30, 46), -1)
    cv2.line(img, (0, floor), (w, floor), (110, 80, 140), max(1, int(0.04 * U)))
    m = MAPS[map_id]
    draw_terrain(img, [{"kind": k, "x0": a, "x1": b, "top": c} for k, a, b, c in m["terrain"]], sx, sy, U, 0.3)
    for x, col in zip(m["start"], (P1_ACCENT, P2_ACCENT)):              # where 1P and 2P start
        gy = 0.0
        for k, a, b, c in m["terrain"]:
            if k == "block" and a < x < b:
                gy = max(gy, c)
        cv2.rectangle(img, (sx(x) - int(0.25 * U), sy(gy + 1.0)), (sx(x) + int(0.25 * U), sy(gy)), col, -1)
    return img


def choose_map(background, current=0, cancel_ok=False):
    """Map select screen in the game window: 1-4 picks a map, <- / -> and Enter also work.
    Returns the map number (0-3), or None for Q (quit). With cancel_ok, Esc keeps the current map."""
    h, w = background.shape[:2]
    sel = current
    cache = {}
    while True:
        if sel not in cache:
            frame = (background * 0.3).astype(np.uint8)
            u = min(w / 1920, h / 1080)
            cw, gap = int((w - 2 * 60 * u - 3 * 30 * u) / 4), int(30 * u)
            ph = int(cw * 0.42)
            y0 = int(250 * u)
            for i in range(len(MAPS)):
                x0 = int(60 * u) + i * (cw + gap)
                frame[y0:y0 + ph, x0:x0 + cw] = map_preview(i, cw, ph)
                col = (90, 230, 255) if i == sel else (110, 95, 140)
                cv2.rectangle(frame, (x0 - 3, y0 - 3), (x0 + cw + 3, y0 + int(ph * 1.9) + 3), col, max(2, int((6 if i == sel else 2) * u)))
            lines = [("選擇地圖", "CHOOSE A MAP", 64, (255, 255, 255), w // 2, int(70 * u), True),
                     ("按 1 ~ 4 直接選，或用 ← → 再按 Enter" + ("　　Esc 取消" if cancel_ok else "") + "　　Q 離開",
                      "Press 1-4, or <- -> and Enter" + ("   Esc: cancel" if cancel_ok else "") + "   Q: quit",
                      30, (190, 185, 215), w // 2, int(160 * u), True)]
            for i, m in enumerate(MAPS):
                x0 = int(60 * u) + i * (cw + gap)
                lines.append((f"{i + 1}  {m['name']}", f"{i + 1}  {m['en']}", 40, (90, 230, 255) if i == sel else (240, 240, 250),
                              x0 + int(10 * u), y0 + ph + int(20 * u), False))
                lines.append((m["desc"], m["desc_en"], 24, (200, 195, 220), x0 + int(10 * u), y0 + ph + int(80 * u), False, cw - int(20 * u)))
            try:
                from PIL import Image, ImageDraw
                img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                d = ImageDraw.Draw(img)
                for item in lines:
                    zh, en, size, col, x, y, centred = item[:7]
                    font, has_zh = _help_font(int(size * u))
                    text = zh if has_zh else en
                    if len(item) > 7:                                    # wrap the description into the card
                        for row in _wrap(d, text, font, item[7]):
                            d.text((x, y), row, font=font, fill=tuple(col[::-1]))
                            y += int(size * u * 1.45)
                        continue
                    if centred:
                        x -= d.textlength(text, font=font) / 2
                    d.text((x, y), text, font=font, fill=tuple(col[::-1]))
                frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
            except Exception:                                            # no Pillow: English with OpenCV
                for item in lines:
                    en, size, col, x, y, centred = item[1], item[2], item[3], item[4], item[5], item[6]
                    sc = size * u / 34
                    (tw, _), _ = cv2.getTextSize(en, cv2.FONT_HERSHEY_SIMPLEX, sc, 1)
                    cv2.putText(frame, en[:60], (int(x - tw / 2) if centred else x, y + int(size * u)),
                                cv2.FONT_HERSHEY_SIMPLEX, sc, col, max(1, int(2 * u)))
            cache[sel] = frame
        cv2.imshow(WINDOW, cache[sel])
        key = cv2.waitKeyEx(30)
        try:
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return None
        except cv2.error:
            return None
        if key == -1:
            continue
        low = key & 0xFF
        if ord("1") <= low <= ord(str(len(MAPS))) and key < 256:
            return low - ord("1")
        if key in (2424832, 65361, 81) or (key < 256 and low in (ord("a"), ord("A"))):     # left arrow / A
            sel = (sel - 1) % len(MAPS)
        elif key in (2555904, 65363, 83) or (key < 256 and low in (ord("d"), ord("D"))):   # right arrow / D
            sel = (sel + 1) % len(MAPS)
        elif low in (13, 10) and key < 256:
            return sel
        elif low == 27 and cancel_ok:
            return current
        elif low in (ord("q"), ord("Q")) and key < 256:
            return None


def open_camera():
    """Open the webcam at CAMERA_SIZE (DirectShow on Windows: the default sometimes fails and the game closes at once)."""
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
    if not camera.isOpened():
        camera = cv2.VideoCapture(0)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_SIZE[0])
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_SIZE[1])
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return camera


class CameraReader:
    """The camera. With CAMERA_THREAD it lives in its own thread - opened, read and closed only there (webcam drivers
    on Windows don't like being used from two threads) - so the screen never waits for it: the game moves and draws
    SCREEN_FPS times a second even when the camera only gives 15 pictures a second (a dark room).
    Without CAMERA_THREAD, latest() reads the camera right there, like the older versions."""

    def __init__(self, threaded=True):
        self.threaded = threaded
        self.lock = threading.Lock()
        self.frame, self.count, self.ok, self.fps = None, 0, True, 0.0
        self.camera, self.open_ok, self.opened = None, False, threading.Event()
        self.failing_since, self.last = None, 0.0
        self.running = True
        self.thread = None
        if threaded:
            self.thread = threading.Thread(target=self._run, name="camera", daemon=True)
            self.thread.start()
        else:
            self._open()

    def _open(self):
        try:
            self.camera = open_camera()
            self.open_ok = bool(self.camera.isOpened())
        except cv2.error:
            self.open_ok = False
        self.opened.set()

    def wait_open(self, timeout=20.0):
        """True when the camera opened."""
        self.opened.wait(timeout)
        return self.open_ok

    def _read_once(self):
        """Read one picture. A webcam often fails a few reads while it starts: those are tried again; only after
        CAMERA_GIVE_UP seconds without any picture does it count as stopped (returns False)."""
        try:
            ok, frame = self.camera.read()
        except cv2.error:
            ok, frame = False, None
        now = time.monotonic()
        if not ok or frame is None:
            if self.failing_since is None:
                self.failing_since = now
            if now - self.failing_since > CAMERA_GIVE_UP:
                with self.lock:
                    self.ok = False
                return False
            return True
        self.failing_since = None
        with self.lock:
            self.frame, self.count = frame, self.count + 1
        if self.last:
            self.fps = 0.9 * self.fps + 0.1 / max(1e-3, now - self.last)
        self.last = now
        return True

    def _run(self):
        self._open()
        try:
            if not self.open_ok:
                return
            while self.running:
                before = self.count
                if not self._read_once():
                    return
                if self.count == before:
                    time.sleep(0.05)                    # (no picture this time: a moment before trying again)
        finally:
            if self.camera is not None:
                self.camera.release()                   # (closed in the same thread that opened it)

    def latest(self):
        """(camera still works, the newest picture or None if none came yet, its number)"""
        if not self.threaded and self.ok and self.open_ok:
            self._read_once()                           # the older way: wait for the camera here
        with self.lock:
            return self.ok, self.frame, self.count

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        elif self.camera is not None:
            self.camera.release()


CRASH_LOG = Path(__file__).resolve().with_name("crash_log.txt")
EXIT = {"why": "?", "old_camera_auto": False}  # why the game ended (written to crash_log.txt)


def earlier_run_closed_by_itself():
    """True if crash_log.txt has a run with the camera thread that never got to 'closed' (the game vanished)."""
    try:
        text = CRASH_LOG.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    runs = text.split("\n===== ")[1:]
    return any("CAMERA_THREAD=True" in run.split("\n")[0] and "\nclosed" not in run for run in runs)


def start_crash_log():
    """If the game ever closes by itself, crash_log.txt (next to this file) says where it was: send it to us.
    It also catches crashes inside the camera / hand-tracking libraries, which close the game without any message."""
    try:
        if CRASH_LOG.exists() and CRASH_LOG.stat().st_size > 500_000:          # keep it small
            CRASH_LOG.write_text(CRASH_LOG.read_text(encoding="utf-8", errors="replace")[-100_000:], encoding="utf-8")
        log = open(CRASH_LOG, "a", encoding="utf-8")
        auto = " (auto: the game closed by itself before with the camera thread)" if EXIT["old_camera_auto"] else ""
        log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')}  {Path(__file__).name} started  "
                  f"(python {sys.version.split()[0]}, opencv {cv2.__version__}, CAMERA_THREAD={CAMERA_THREAD}{auto}) =====\n")
        log.flush()
        faulthandler.enable(file=log, all_threads=True)

        def thread_error(args):
            log.write(f"error in thread {args.thread.name if args.thread else '?'}:\n")
            traceback.print_exception(args.exc_type, args.exc_value, args.exc_traceback, file=log)
            log.flush()
        threading.excepthook = thread_error
        return log
    except OSError:
        return None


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
        self.side = 0                   # -1 palm / +1 back of the hand to the camera / 0 edge-on (set in main)
        self.walk_anchor = None         # anti-shake: where the hand counts as being for walking
        self.prev_wrist = None
        self.prev_angle = None
        self.prev_angle_time = -10.0
        self.track_vel = (0.0, 0.0)     # how fast the hand moves (for following it)
        self.track_start = -10.0        # when this hand appeared
        self.pos_hist = deque()         # (time, wrist x, wrist y, hand shape) of the last moment
        self.ang_hist = deque()         # (time, palm angle) of the last moment
        self.pending_slash = None       # time a flick was seen while a jump / duck may be starting
        self.combo_until = -10.0        # until then, finishing the flick still makes a jump slash / low slash


class Player:
    def __init__(self, pid, facing, accent, start_x):
        self.pid = pid
        self.start_facing = facing
        self.facing = facing
        self.accent = accent
        self.start_x = start_x
        self.reset()

    def reset(self):
        self.turned = False             # turned around with the right hand (faces away from the other player)
        self.turn_want, self.turn_since = False, -10.0
        self.toward = self.start_facing # the way to the other player
        self.x = self.start_x
        self.prev_x = self.start_x      # where it was last frame (to see what it walked into)
        self.ground = 0.0               # height of the surface under the feet (units)
        self.facing = self.start_facing
        self.lava_next = 0.0            # next time standing in lava hurts
        self.hp = MAX_HP
        self.jump_offset = 0.0
        self.jump_vy = 0.0
        self.crouching = False
        self.crouch_amt = 0.0
        self.low_ceiling = False        # squeezed under something lower than a standing body: stays ducked
        self.walk_left = 0.0            # walking still to do (units): update() walks it smoothly ...
        self.walk_rate = 0.0            # ... at this speed (units per second): done by the next look at the hand
        self.walk_spread = 1.0 / 30     # time between two looks at the hand (seconds, smoothed)
        self.net_x, self.net_feet, self.shown_feet = self.x, 0.0, 0.0   # (2P's computer: 1P's latest update)
        self.air_jumps = AIR_JUMPS      # double jumps left (back to AIR_JUMPS on landing)
        self.jump_hand_top = 0.0        # highest the right hand got since the last jump ...
        self.jump_hand_dipped = False   # ... and whether it came down a bit since (needed for a double jump)
        self.duck_low = 0.0             # lowest wrist position while ducking
        self.stood_at = -10.0
        self.attack_started = -10.0
        self.attack_kind = "normal"     # "normal", "jump" (jump slash) or "low" (low slash)
        self.slash_result = ""          # what the last slash did: "hit", "dodged" or "miss"
        self.flash_until = 0.0
        self.fix_count = 0              # frames in a row MediaPipe says this player's hands are swapped
        self.action = ("", -10.0)       # last move the game recognised (shown next to the hand)
        self.skill_ready = {k: 0.0 for k in SKILLS}   # when each left-hand skill can be used again
        self.skill_used = -10.0         # last time a skill gesture was seen
        self.skill_action = ("", -10.0) # last skill (or "not ready yet") shown next to the left hand
        self.shield_until = -10.0
        self.dash_until = -10.0
        self.dash_dir = 1
        self.dash_left = 0.0            # how much of the dash is still to go (units)
        self.quake_at = -10.0           # when this player's ground quake lands (-10 = none coming)
        self.quake_fx = -10.0           # when it landed (for the shock on the floor)
        self.heal_fx = -10.0            # when this player last healed (for the green glow)
        self.quake_dmg = QUAKE_DMG
        self.slam = False               # slamming down from the air: quake when landing
        self.main_move_at = -10.0       # last time the RIGHT hand made a jump / duck / stand-up ...
        self.main_move_dir = 0          # ... and which way: -1 up (jump, stand up), +1 down (duck)
        self.left_move = (-10.0, "", 0) # last left-hand skill move: (time, "up/down" or "side", which way)
        self.hands = {"skill": HandSlot(), "main": HandSlot()}   # left hand = skills, right hand = everything else

    @property
    def on_ground(self):
        return self.jump_offset <= 0.0 and self.jump_vy == 0.0

    @property
    def body_h(self):
        """How tall the body is now: ducking (or squeezed under something low) = CROUCH_H, else PLAYER_H."""
        return CROUCH_H if (self.crouching or self.low_ceiling) else PLAYER_H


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
    def __init__(self, width, height, map_id=0):
        self.w, self.h = width, height
        self.scale = height / 480                           # size of text and the HUD
        self.ground_y = int(height * .82)                   # the floor (pixels)
        # 1 unit in pixels: the whole MAP_W x MAP_H map fits between the floor and the HUD at the top
        self.U = min(width / MAP_W, height * 0.52 / MAP_H)
        self.map_left = (width - MAP_W * self.U) / 2
        self.fig = PLAYER_H * self.U / 212.0                # the stick figure is drawn 212 "figure pixels" tall
        self.p1 = Player(1, +1, P1_ACCENT, MAP_W * .28)     # positions are in units: 0 .. MAP_W
        self.p2 = Player(2, -1, P2_ACCENT, MAP_W * .72)
        self.players = {1: self.p1, 2: self.p2}
        self.floaters = []
        self.waves = []                 # sword waves flying across the screen
        self.winner = None
        self.set_map(map_id)

    def set_map(self, map_id):
        """Use map 0..3 (MAPS) and start a new fight on it."""
        self.map_id = map_id % len(MAPS)
        m = MAPS[self.map_id]
        self.terrain = [{"kind": k, "x0": x0, "x1": x1, "top": top,
                         "bottom": top - PLATFORM_T if k == "platform" else 0.0}      # (solid from bottom to top)
                        for k, x0, x1, top in m["terrain"]]
        self.p1.start_x, self.p2.start_x = m["start"]
        self.reset()

    def support(self, x, y, step=0.0):
        """Height of the highest surface under a player at x (1 unit wide) whose feet are at height y.
        Surfaces up to `step` above the feet count too (walking up a small step)."""
        best = 0.0
        half = PLAYER_W / 2
        for t in self.terrain:
            if t["kind"] == "lava" or not (t["x0"] < x + half - 1e-6 and t["x1"] > x - half + 1e-6):
                continue
            if t["top"] <= y + step + 1e-6 and t["top"] > best:
                best = t["top"]
        return best

    def ceiling(self, x, y, h):
        """Where a head stops: the lowest solid bottom above a body at x whose feet are at y and is h tall
        (the top of the map, MAP_H, if nothing is there)."""
        best = MAP_H
        half = PLAYER_W / 2
        for t in self.terrain:
            if t["kind"] == "lava" or not (t["x0"] < x + half - 1e-6 and t["x1"] > x - half + 1e-6):
                continue
            if t["bottom"] >= y + h - 1e-6 and t["bottom"] < best:
                best = t["bottom"]
        return best

    def wall_stop(self, p, old_x):
        """Solid things stop you from the side (unless you are above or below them, or it's a small step)."""
        y = p.ground + p.jump_offset
        lim = STEP_UP if p.on_ground else 0.0
        half = PLAYER_W / 2
        h = p.body_h
        for t in self.terrain:
            if t["kind"] == "lava" or t["top"] <= y + lim + 1e-6 or t["bottom"] >= y + h - 1e-6:
                continue                                                # under the feet / a small step / over the head
            if old_x + half <= t["x0"] + 1e-6 and p.x + half > t["x0"]:       # walked right into its left side
                p.x = t["x0"] - half
            elif old_x - half >= t["x1"] - 1e-6 and p.x - half < t["x1"]:     # walked left into its right side
                p.x = t["x1"] + half

    def in_lava(self, p):
        return p.on_ground and p.ground == 0.0 and any(
            t["kind"] == "lava" and t["x0"] < p.x < t["x1"] for t in self.terrain)

    def opponent(self, p):
        return self.p2 if p is self.p1 else self.p1

    def reset(self):
        for p in self.players.values():
            p.reset()
        self.floaters.clear()
        self.waves.clear()
        for p in self.players.values():                                  # stand on the ground of this map
            p.ground = self.support(p.x, 0.0, step=1.0)
        self.winner = None

    def sx(self, x):
        """map position (units) -> screen x (pixels)"""
        return int(self.map_left + x * self.U)

    def sy(self, height):
        """height above the floor (units) -> screen y (pixels)"""
        return int(self.ground_y - height * self.U)

    def float_text(self, p, text, color, now):
        """A word floating up above a player (stored in units, drawn in pixels)."""
        self.floaters.append({"text": text, "x": p.x, "y": p.ground + p.jump_offset + PLAYER_H + 0.35, "t": now,
                              "color": color})

    # ---------- input ----------
    def handle_player(self, p, hands, now, sens=1.0):
        """hands = {"skill": (x, y), "main": (x, y)} from one tracking frame (a hand not seen is left out).
        main() also sets each slot's .wrist, .angle and .open_seen / .fist_seen from the landmarks.
        The right hand goes first, so the left hand knows if it is only following a jump / duck."""
        self.handle_main_hand(p, hands, now, sens)
        self.handle_skill_hand(p, hands.get("skill"), now, sens)

    def handle_main_hand(self, p, hands, now, sens=1.0):
        """RIGHT hand: walk, jump, duck, slash and the combos."""
        alive = self.winner is None
        hs = p.hands["main"]
        pos = hands.get("main")
        if pos is None:
            if now - hs.last_time > HAND_LOST_WAIT:         # hand gone for a while: forget it and stand up
                hs.reset_tracking()
                p.crouching = False
                p.walk_left = 0.0
            return
        hs.seen_pos = pos
        hs.seen_time = now
        w = hs.wrist if hs.wrist is not None else pos       # walking / jumping / ducking follow the WRIST

        if hs.prev_wrist is not None and now - hs.last_time <= SWIPE_MAX_SECONDS:
            if hs.walk_anchor is None or abs(w[0] - hs.prev_wrist[0]) > WALK_GLITCH:
                hs.walk_anchor = w[0]                       # (a bigger jump = the camera lost track: start again here)
            # anti-shake: the anchor follows the hand only once it is more than WALK_DEADZONE away from it
            anchor = min(max(hs.walk_anchor, w[0] - WALK_DEADZONE), w[0] + WALK_DEADZONE)
            dx = (anchor - hs.walk_anchor) * sens
            hs.walk_anchor = anchor
            if dx:
                p.walk_left += dx * MAP_W * MOVE_GAIN       # left / right = walk (units); update() walks it smoothly,
                p.walk_left = max(-WALK_BACKLOG, min(WALK_BACKLOG, p.walk_left))
                gap = min(max(now - hs.last_time, 1.0 / 60), 0.15)
                p.walk_spread = 0.3 * p.walk_spread + 0.7 * gap
                p.walk_rate = abs(p.walk_left) / (1.25 * p.walk_spread)   # spread out until (just after) the next look
        else:
            hs.walk_anchor = w[0]                           # (hand just came back: walking starts from here)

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
        if hs.side:                                         # right hand flipped over (back to the camera) = TURN AROUND
            flipped = hs.side != NORMAL_SIDE
            if flipped != p.turn_want:
                p.turn_want, p.turn_since = flipped, now
            elif flipped != p.turned and settled and now - p.turn_since >= TURN_HOLD:
                p.turned = flipped
                p.action = ("TURN", now)
        if not p.on_ground:                                 # in the air: did the hand come down a bit? (double jump)
            p.jump_hand_top = min(p.jump_hand_top, w[1])
            if w[1] >= p.jump_hand_top + DOUBLE_JUMP_DIP:
                p.jump_hand_dipped = True
        if not settled:                                     # ...and the raising itself doesn't count later
            while len(hist) > 1:
                hist.popleft()
            while len(ahist) > 1:
                ahist.popleft()
        turn = max((abs((hs.angle - a + 180.0) % 360.0 - 180.0) for _, a in ahist), default=0.0) \
            if hs.angle is not None else 0.0                 # how far the wrist turned in the last moment
        moved = max((abs(w[1] - e[2]) for e in hist if now - e[0] <= SLASH_WINDOW), default=0.0)
        ready = alive and now - p.attack_started > ATTACK_SECONDS

        def slash():
            self.do_slash(p, now)                           # in the air / ducking -> jump slash / low slash
            p.action = ({"jump": "JUMP SLASH", "low": "LOW SLASH"}.get(p.attack_kind, "SLASH"), now)
            hs.pending_slash = None
            ahist.clear()
            hist.clear()
            hist.append((now, w[0], w[1], hand_shape(hs, now)))

        def combo_or_wait(kind):
            """A jump / duck just started: add the slash if the flick is there (or was just used)."""
            if ready and (turn >= COMBO_TURN_DEG or hs.pending_slash is not None):
                self.do_slash(p, now)
                p.action = ("JUMP SLASH" if kind == "jump" else "LOW SLASH", now)
                ahist.clear()
            elif p.attack_kind == "normal" and now - p.attack_started <= UPGRADE_WINDOW:
                self.upgrade_slash(p, kind, now)            # flicked a moment too early: still counts
                p.action = ("JUMP SLASH" if kind == "jump" else "LOW SLASH", now)
                ahist.clear()
            else:
                hs.combo_until = now + COMBO_GRACE          # the flick can still finish in a moment
            hs.pending_slash = None

        fired = False
        starting = False                                    # the hand is starting a jump / duck move
        if p.crouching:                                     # ducking: hand back up = stand
            p.duck_low = max(p.duck_low, w[1])
            if w[1] <= p.duck_low - STAND_RISE:
                p.crouching = False
                p.stood_at = now
                p.main_move_at, p.main_move_dir = now, -1
                hs.last_gesture = now
                hs.pending_slash = None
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
            not_fist = low[3] != "fist" or not REQUIRE_OPEN_PALM
            was_fist = high[3] == "fist" or ("fist" in shapes and "open" not in shapes) or not REQUIRE_OPEN_PALM
            if rise >= JUMP_MIN_Y and rise > rise_side and not_fist and now - p.stood_at > NO_JUMP_AFTER_STAND:
                p.jump_vy = JUMP_RISE_SPEED                 # hand (not a fist) UP = jump
                p.jump_hand_top, p.jump_hand_dipped = w[1], False
                hs.last_gesture = now
                p.action = ("JUMP", now)
                p.main_move_at, p.main_move_dir = now, -1
                combo_or_wait("jump")                       # + flick = JUMP SLASH
                hist.clear()
                fired = True
            elif fall >= DUCK_MIN_Y and fall > fall_side and was_fist:
                p.crouching = True                          # FIST DOWN = duck
                p.duck_low = w[1]
                hs.last_gesture = now
                p.action = ("DUCK", now)
                p.main_move_at, p.main_move_dir = now, +1
                combo_or_wait("low")                        # + flick = LOW SLASH
                hist.clear()
                fired = True
            else:
                starting = ((rise >= COMBO_START_MOVE and rise > rise_side and not_fist)
                            or (fall >= COMBO_START_MOVE and fall > fall_side and was_fist))
        elif (settled and alive and not p.on_ground and p.air_jumps > 0 and not p.slam and p.jump_hand_dipped
              and now - hs.last_gesture > GESTURE_COOLDOWN and len(hist) >= 2):
            low_y = max(e[2] for e in hist)                 # in the air: open hand down a bit, then UP again
            low = [e for e in hist if e[2] >= low_y - 0.015][-1]
            rise, rise_side = (low[2] - w[1]) * sens, abs(w[0] - low[1]) * sens
            if rise >= JUMP_MIN_Y and rise > rise_side and (low[3] != "fist" or not REQUIRE_OPEN_PALM):
                p.jump_vy = JUMP_RISE_SPEED                 # DOUBLE JUMP: another 1.2 up from here
                p.air_jumps -= 1
                p.jump_hand_top, p.jump_hand_dipped = w[1], False
                hs.last_gesture = now
                p.action = ("DOUBLE JUMP", now)
                p.main_move_at, p.main_move_dir = now, -1
                combo_or_wait("jump")                       # + flick = JUMP SLASH
                hist.clear()
                fired = True

        # flick the wrist = sword slash
        if not fired and settled and hs.angle is not None and len(ahist) >= 2 and ready:
            if not p.on_ground or p.crouching:              # in the air / ducking: jump slash / low slash
                need = WRIST_SWING_DEG if (moved < SLASH_MAX_MOVE or now < hs.combo_until) else COMBO_TURN_DEG
                if turn >= need:
                    slash()
            elif turn >= WRIST_SWING_DEG and moved < SLASH_MAX_MOVE and hs.pending_slash is None:
                if starting:
                    hs.pending_slash = now                  # a jump / duck may follow: wait a moment
                else:
                    slash()                                 # wrist turned in place: normal slash at once
        if hs.pending_slash is not None and not fired and now - hs.pending_slash >= COMBO_WAIT:
            if ready and p.on_ground and not p.crouching:
                slash()                                     # it was just a slash after all
            hs.pending_slash = None

        hs.last = pos
        hs.last_time = now
        hs.prev_wrist = w
        hs.prev_angle = hs.angle
        hs.prev_angle_time = now

    def handle_skill_hand(self, p, pos, now, sens=1.0):
        """LEFT hand = skills: open hand PUSHED toward the enemy = sword wave, fist raised UP = shield,
        fist SWIPED left / right = dash (it never walks, jumps or slashes)."""
        ss = p.hands["skill"]
        if pos is None:
            if now - ss.last_time > HAND_LOST_WAIT:
                ss.reset_tracking()
            return
        ss.seen_pos = pos
        ss.seen_time = now
        ss.last = pos
        ss.last_time = now
        w = ss.wrist if ss.wrist is not None else pos
        hist = ss.pos_hist                                  # where the hand was during the last moment
        if hist and now - hist[-1][0] > GESTURE_MAX_GAP:
            hist.clear()
        hist.append((now, w[0], w[1], hand_shape(ss, now)))
        while now - hist[0][0] > GESTURE_WINDOW:
            hist.popleft()
        if now - ss.track_start < HAND_SETTLE:              # just raised into view: that doesn't count
            while len(hist) > 1:
                hist.popleft()
            return
        if len(hist) < 2 or self.winner is not None or now - p.skill_used < SKILL_GAP:
            return

        shapes = [e[3] for e in hist]

        def shape_at(entry):                                # the shape when the move started (fast moves blur)
            if entry[3] == "fist" or ("fist" in shapes and "open" not in shapes):
                return "fist"
            return "open"

        left_x, right_x = min(e[1] for e in hist), max(e[1] for e in hist)
        low_y, high_y = max(e[2] for e in hist), min(e[2] for e in hist)
        to_right, to_left = (w[0] - left_x) * sens, (right_x - w[0]) * sens
        skill, direction = None, 0
        if max(to_right, to_left) >= SKILL_SWIPE_X:         # a sideways swipe
            direction = 1 if to_right >= to_left else -1
            if direction > 0:
                start = [e for e in hist if e[1] <= left_x + 0.015][-1]
            else:
                start = [e for e in hist if e[1] >= right_x - 0.015][-1]
            if max(to_right, to_left) > 1.5 * abs(w[1] - start[2]) * sens:
                if shape_at(start) == "fist":
                    skill = "dash"                          # fist swipe: dash that way
                elif direction == p.facing:
                    skill = "wave"                          # open hand pushed toward the enemy: sword wave
        rise, fall = (low_y - w[1]) * sens, (w[1] - high_y) * sens
        if skill is None and rise >= SKILL_RAISE_Y:         # raised up: fist = shield, open hand = heal
            start = [e for e in hist if e[2] >= low_y - 0.015][-1]
            if rise > abs(w[0] - start[1]) * sens:
                skill = "shield" if shape_at(start) == "fist" else "heal"
        if skill is None and fall >= SKILL_RAISE_Y:         # slammed down: fist = ground quake
            start = [e for e in hist if e[2] <= high_y + 0.015][-1]
            if fall > abs(w[0] - start[1]) * sens and shape_at(start) == "fist":
                skill = "quake"
        if skill is None:
            return
        while len(hist) > 1:                                # used up: the next move starts from where the hand is now
            hist.popleft()
        axis = "side" if skill in ("wave", "dash") else "updown"
        way = direction if axis == "side" else (+1 if skill == "quake" else -1)
        last_t, last_axis, last_way = p.left_move
        if now - last_t < RETURN_WINDOW and last_axis == axis and last_way == -way:
            return                                          # the hand coming back after the last skill move
        p.left_move = (now, axis, way)
        if skill in ("shield", "heal", "quake"):            # up / down: is the left hand just following the right?
            mh = p.hands["main"].pos_hist
            ys = [e[2] for e in mh]
            right_up = len(ys) > 1 and max(ys) - ys[-1] >= 0.04
            right_down = len(ys) > 1 and ys[-1] - min(ys) >= 0.04
            followed = now - p.main_move_at < BOTH_HANDS_WINDOW and p.main_move_dir == way   # quake = down (+1)
            if followed or (right_down if way > 0 else right_up):
                return                                      # both hands moved the same way: only the jump / duck counts
        if now < p.skill_ready[skill]:                      # still cooling down (doesn't block other skills)
            p.skill_action = (f"{skill.upper()} {p.skill_ready[skill] - now:.1f}s", now)
            return
        if skill == "heal" and p.hp >= MAX_HP:              # nothing to heal: don't waste it
            p.skill_action = ("HP FULL", now)
            return
        p.skill_used = now
        p.skill_ready[skill] = now + SKILL_COOLDOWN[skill]
        p.skill_action = (skill.upper() + "!", now)
        if skill == "wave":                                 # flies at your height (in the air: duck to dodge it)
            air = p.jump_offset >= WAVE_DODGE_HEIGHT
            self.waves.append({"owner": p.pid, "x": p.x + p.facing * 0.6, "x0": p.x + p.facing * 0.6, "dir": p.facing,
                               "born": now, "passed": False, "h": round(p.jump_offset, 4), "air": air,
                               "level": round(p.ground, 4)})
            self.float_text(p, "AIR WAVE!" if air else "WAVE!", p.accent, now)
        elif skill == "shield":
            p.shield_until = now + SHIELD_TIME
            self.float_text(p, "SHIELD!", p.accent, now)
        elif skill == "dash":
            p.dash_until = now + DASH_TIME
            p.dash_dir = direction
            p.dash_left = DASH_DIST
            self.float_text(p, "DASH!", p.accent, now)
        elif skill == "heal":
            p.hp = min(MAX_HP, p.hp + HEAL_HP)
            p.heal_fx = now
            self.float_text(p, f"+{HEAL_HP}", (120, 255, 140), now)
        elif not p.on_ground:                               # in the air: slam straight down, quake on landing
            p.slam = True
            p.jump_vy = -SLAM_SPEED
            p.dash_until = min(p.dash_until, now)
            p.dash_left = 0.0
            p.quake_dmg = AIR_QUAKE_DMG
            self.float_text(p, "SLAM!", p.accent, now)
        else:
            p.quake_at = now + QUAKE_DELAY                  # lands in a moment: the other one can still jump
            p.quake_dmg = QUAKE_DMG
            self.float_text(p, "QUAKE!", p.accent, now)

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
        dy = abs((opp.ground + opp.jump_offset) - (p.ground + p.jump_offset))
        if 0 < gap <= PLAYER_W + SLASH_REACH and dy <= SLASH_REACH_UP and self.winner is None:   # within reach
            why = self.defends(opp, kind, now)
            if why:
                self.float_text(opp, why, (230, 230, 230), now)         # ducked / jumped / blocked / dashed away
                p.slash_result = "dodged"
                return
            self.hit(p, opp, {"jump": JUMP_SLASH_DMG, "low": LOW_SLASH_DMG}.get(kind, SLASH_DMG), now)
            p.slash_result = "hit"
        else:
            p.slash_result = "miss"

    def defends(self, opp, kind, now):
        """Why opp is NOT hit by this attack (the text to show), or None if it hits.
        kind: "normal" / "jump" / "low" slash, "wave" or "quake"."""
        if now < opp.dash_until:
            return "DODGE!"                                 # dashing: nothing hits
        if now < opp.shield_until:
            return "BLOCK!"                                 # shield: blocks everything
        if kind == "normal" and opp.body_h <= CROUCH_H:
            return "DUCK!"                                  # ducking (0.5 tall) dodges a normal slash
        if kind == "low" and opp.jump_offset >= LOW_DODGE_HEIGHT:
            return "JUMP!"                                  # only jumping 0.5 high dodges a low slash
        if kind == "quake" and opp.jump_offset >= QUAKE_DODGE_HEIGHT:
            return "JUMP!"                                  # 0.5 in the air when the floor shakes
        return None                                         # (sword waves: update_waves checks the 0.5-tall wave vs the body)

    def hit(self, p, opp, dmg, now, push=True):
        opp.hp = max(0, opp.hp - dmg)
        opp.flash_until = now + 0.25
        if push:
            opp.x += p.facing * KNOCKBACK
        self.float_text(opp, f"-{dmg}", (70, 70, 255), now)
        if opp.hp <= 0:
            self.winner = p

    def upgrade_slash(self, p, kind, now):
        """A normal slash from a moment ago becomes a jump slash / low slash (you flicked a bit early)."""
        p.attack_kind = kind
        self.float_text(p, "JUMP SLASH!" if kind == "jump" else "LOW SLASH!", p.accent, now)
        opp = self.opponent(p)
        full = JUMP_SLASH_DMG if kind == "jump" else LOW_SLASH_DMG
        if p.slash_result == "hit" and full > SLASH_DMG and self.winner is None:
            self.hit(p, opp, full - SLASH_DMG, now, push=False)          # top up to the combo's damage
        elif p.slash_result == "dodged" and self.winner is None:          # ducked the normal slash...
            if self.defends(opp, kind, now) is None:
                self.hit(p, opp, full, now)                               # ...but not the combo
                p.slash_result = "hit"

    def resolve_positions(self):
        """Stay on the map; two players at the same height (each PLAYER_W wide) can't overlap,
        but one can pass over / under the other. They always face each other."""
        lo, hi = PLAYER_W / 2, MAP_W - PLAYER_W / 2
        for p in (self.p1, self.p2):
            p.x = max(lo, min(hi, p.x))
        a, b = sorted((self.p1, self.p2), key=lambda q: q.x)
        fa, fb = a.ground + a.jump_offset, b.ground + b.jump_offset
        same_height = fa < fb + b.body_h - 1e-6 and fb < fa + a.body_h - 1e-6   # the two bodies overlap up / down
        if same_height and b.x - a.x < PLAYER_W:
            mid = (a.x + b.x) / 2
            a.x, b.x = mid - PLAYER_W / 2, mid + PLAYER_W / 2
            if a.x < lo:
                a.x, b.x = lo, lo + PLAYER_W
            if b.x > hi:
                b.x, a.x = hi, hi - PLAYER_W
        if abs(self.p2.x - self.p1.x) > FACE_DEADZONE:                   # face each other (only when clearly on
            self.p1.toward = 1 if self.p2.x > self.p1.x else -1          #  one side: no flickering when close)
            self.p2.toward = -self.p1.toward
        for p in (self.p1, self.p2):
            p.facing = -p.toward if p.turned else p.toward               # (turned around with the right hand)

    def update(self, now, dt):
        for p in (self.p1, self.p2):
            if p.walk_left:                                              # walking: a bit every frame, at most WALK_MAX_SPEED
                most = min(WALK_MAX_SPEED, max(p.walk_rate, 0.5)) * dt
                step = max(-most, min(most, p.walk_left))
                p.x += step
                p.walk_left -= step
            if p.dash_left > 0.0:                                        # dashing: DASH_DIST units in all
                step = min(DASH_SPEED * dt, p.dash_left)
                p.x += p.dash_dir * step
                p.dash_left -= step
                if p.dash_left <= 1e-6:
                    p.dash_left = 0.0
                    p.dash_until = now                                   # dash done
                else:
                    p.dash_until = max(p.dash_until, now + p.dash_left / DASH_SPEED)
            x_free = p.x
            self.wall_stop(p, p.prev_x)                                  # stone stops walking / dashing / knockback
            if p.x != x_free:
                p.walk_left = 0.0                                        # walked into a wall: stop trying
            y = p.ground + p.jump_offset                                 # feet height (units)
            if now < p.dash_until and p.jump_offset > 0.0:               # air dash: hang in the air
                p.jump_vy = 0.0
            elif p.jump_offset > 0.0 or p.jump_vy != 0.0:                # in the air
                below = self.support(p.x, y)                             # what we would land on
                fall = 0.0 if p.slam else JUMP_GRAVITY
                y_new = y + p.jump_vy * dt - 0.5 * fall * dt * dt         # (exact: the same height at any frame rate)
                p.jump_vy -= fall * dt
                if y_new > y:                                            # going up: the head bumps into solid things
                    roof = self.ceiling(p.x, y, p.body_h)
                    if y_new + p.body_h > roof:
                        y_new = max(y, roof - p.body_h)
                        p.jump_vy = 0.0
                if y_new <= below and y_new <= y:                        # landed
                    y = below
                    p.jump_vy = 0.0
                    if p.slam:                                           # slammed down: the floor shakes now
                        p.slam = False
                        p.quake_at = now
                else:
                    y = y_new
            else:                                                        # on the ground: walk up small steps
                y = max(y, self.support(p.x, y, STEP_UP))
            p.ground = self.support(p.x, y)                              # (walked off an edge: falls next frame)
            p.jump_offset = max(0.0, y - p.ground)
            p.low_ceiling = self.ceiling(p.x, y, CROUCH_H) - y < PLAYER_H - 1e-6   # no room to stand up here
            if p.on_ground:
                p.air_jumps = AIR_JUMPS                                  # landed: the double jump is back
            target = 1.0 if (p.crouching or p.low_ceiling) else 0.0      # smooth duck animation
            p.crouch_amt += (target - p.crouch_amt) * min(1.0, dt * 14)
            if self.in_lava(p) and self.winner is None:                  # lava burns
                if now >= p.lava_next:
                    p.lava_next = now + LAVA_TICK
                    p.hp = max(0, p.hp - LAVA_DMG)
                    p.flash_until = now + 0.2
                    self.float_text(p, f"-{LAVA_DMG}", (40, 140, 255), now)
                    if p.hp <= 0:
                        self.winner = self.opponent(p)
            else:
                p.lava_next = now + 0.15
        self.update_waves(now, dt)
        for p in (self.p1, self.p2):                                     # a ground quake lands
            if p.quake_at > 0 and now >= p.quake_at:
                p.quake_at = -10.0
                p.quake_fx = now
                opp = self.opponent(p)
                if self.winner is None and abs(opp.x - p.x) - PLAYER_W / 2 <= QUAKE_RANGE:   # the shock reaches them
                    why = self.defends(opp, "quake", now)
                    if why is None:
                        self.hit(p, opp, p.quake_dmg, now, push=False)
                    else:
                        self.float_text(opp, why, (230, 230, 230), now)
        self.resolve_positions()
        for p in (self.p1, self.p2):
            p.prev_x = p.x
        self.floaters = [f for f in self.floaters if now - f["t"] < 0.9]

    def update_waves(self, now, dt):
        alive = []
        for wv in self.waves:
            x_old = wv["x"]
            wv["x"] += wv["dir"] * WAVE_SPEED * dt
            end = wv.setdefault("x0", x_old) + wv["dir"] * WAVE_RANGE
            if (wv["x"] - end) * wv["dir"] >= 0:                         # flew WAVE_RANGE units: last frame
                wv["x"] = end
                wv["done"] = True
            level = wv.get("level", 0.0)
            w_lo = level + wv.get("h", 0.0)                              # the wave: from w_lo up to w_hi (0.5 tall)
            w_hi = w_lo + WAVE_H
            if any(t["kind"] != "lava" and t["x0"] <= wv["x"] <= t["x1"] and t["top"] > w_lo + 1e-6
                   and t["bottom"] < w_hi - 1e-6 for t in self.terrain):
                continue                                                 # hit stone / a platform: gone
            owner, target = self.players[wv["owner"]], self.players[3 - wv["owner"]]
            lo, hi = min(x_old, wv["x"]), max(x_old, wv["x"])
            if not wv["passed"] and lo <= target.x + PLAYER_W / 2 and hi >= target.x - PLAYER_W / 2:   # reached the body
                feet = target.ground + target.jump_offset
                if self.winner is not None:
                    why = "-"
                elif feet < w_hi - 1e-6 and feet + target.body_h > w_lo + 1e-6:   # the wave touches the body
                    why = self.defends(target, "wave", now)                     # (shield / dash still save you)
                elif target.jump_offset > 0.0 and feet >= w_hi - 1e-6:
                    why = "JUMP!"                                        # jumped over it (0.5 high is enough)
                elif target.body_h <= CROUCH_H and feet + PLAYER_H > w_lo + 1e-6:
                    why = "DUCK!"                                        # ducked under it
                else:
                    why = "-"                                            # on another level: it flies past
                if why is None:
                    self.hit(owner, target, WAVE_DMG, now)
                    continue                                             # the wave is used up
                if why != "-":
                    self.float_text(target, why, (230, 230, 230), now)
                wv["passed"] = True                                      # it flies on past
            if -1.0 < wv["x"] < MAP_W + 1.0 and now - wv["born"] < 4.0 and not wv.get("done"):
                alive.append(wv)
        for a in alive:                                                  # two waves meeting cancel each other
            for b in alive:
                if a["owner"] == 1 and b["owner"] == 2 and not a.get("gone") and not b.get("gone") \
                        and abs(a.get("level", 0.0) + a.get("h", 0.0) - b.get("level", 0.0) - b.get("h", 0.0)) < WAVE_H \
                        and (a["x"] - b["x"]) * a["dir"] >= -0.15:
                    a["gone"] = b["gone"] = True
                    self.floaters.append({"text": "CLASH!", "x": (a["x"] + b["x"]) / 2, "y": a.get("level", 0.0) + 1.3, "t": now,
                                          "color": (255, 255, 255)})
        self.waves = [wv for wv in alive if not wv.get("gone")]

    # ---------- drawing ----------
    def draw(self, frame, now):
        s = self.scale                                                   # text / HUD size
        g = self.ground_y
        U = self.U                                                       # 1 unit in pixels
        fs = self.fig                                                    # stick-figure size
        thin = max(1, int(2 * s / 1.5))
        if self.map_left > 2:                                            # map narrower than the screen: mark its ends
            for x in (self.sx(0), self.sx(MAP_W)):
                cv2.line(frame, (x, g), (x, self.sy(MAP_H)), (90, 75, 120), max(1, int(2 * s)))
        draw_terrain(frame, self.terrain, self.sx, self.sy, U, now)       # stone, platforms, lava
        for p in (self.p1, self.p2):                                     # shadows
            cv2.ellipse(frame, (self.sx(p.x), self.sy(p.ground) + int(0.03 * U)), (int(0.38 * U), int(0.07 * U)),
                        0, 0, 360, (18, 18, 28), -1)
        for p in (self.p1, self.p2):                                     # ground quake: warning, then shock
            X, gy = self.sx(p.x), self.sy(p.ground)
            if p.quake_at > now:
                k = 1.0 - (p.quake_at - now) / QUAKE_DELAY
                cv2.ellipse(frame, (X, gy + int(0.03 * U)), (int((0.3 + (QUAKE_RANGE - 0.3) * k) * U), int((0.05 + 0.09 * k) * U)),
                            0, 0, 360, p.accent, max(2, int(4 * fs)))
            age = now - p.quake_fx
            if 0 <= age < 0.45:
                step = max(4, int(0.12 * U))
                for d in (-1, 1):
                    end = self.sx(min(MAP_W, p.x + QUAKE_RANGE)) if d > 0 else self.sx(max(0.0, p.x - QUAKE_RANGE))
                    reach = int(abs(end - X) * min(1.0, age / 0.2))
                    pts = [(X + d * i, gy + int(((i // step) % 2) * 0.05 * U - 0.02 * U)) for i in range(0, reach, step)]
                    if len(pts) > 1:
                        cv2.polylines(frame, [np.array(pts, np.int32)], False, p.accent, max(2, int(4 * fs)))
        for p in (self.p1, self.p2):
            X, feet = self.sx(p.x), self.sy(p.ground + p.jump_offset)
            attacking = 0 <= now - p.attack_started <= ATTACK_SECONDS
            if now < p.dash_until + 0.08:                               # dash streaks behind the fighter
                for k, hy in enumerate((0.33, 0.54, 0.75)):
                    x1, y1 = X - p.dash_dir * int(0.14 * U), feet - int(hy * U)
                    cv2.line(frame, (x1, y1), (x1 - p.dash_dir * int((0.42 - 0.1 * k) * U), y1), p.accent, max(2, int(3 * fs)))
            draw_stick_fighter(frame, X, feet, fs, now - p.attack_started, attacking,
                               p.facing, p.crouch_amt, not p.on_ground, p.accent, now < p.flash_until, p.attack_kind)
            if now - p.heal_fx < 0.6:                                    # healing glow
                a = now - p.heal_fx
                cy = feet - int(0.5 * U)
                cv2.circle(frame, (X, cy), int((0.42 + 0.28 * a) * U), (120, 255, 140), max(2, int(3 * fs)))
                for k in range(3):
                    px, py = X + int((k - 1) * 0.24 * U), cy - int((0.19 + 0.57 * a + k * 0.07) * U)
                    r = max(2, int(0.045 * U))
                    cv2.line(frame, (px - r, py), (px + r, py), (120, 255, 140), max(2, int(4 * fs)))
                    cv2.line(frame, (px, py - r), (px, py + r), (120, 255, 140), max(2, int(4 * fs)))
            left = p.shield_until - now
            if left > 0 and (left > 0.4 or int(now * 12) % 2 == 0):    # shield bubble (blinks before it ends)
                cy = feet - int(0.5 * U * (1.0 - 0.3 * p.crouch_amt))
                cv2.circle(frame, (X, cy), int(0.56 * U), p.accent, max(2, int(4 * fs)))
                cv2.circle(frame, (X, cy), int(0.51 * U), (255, 255, 255), max(1, int(1.5 * fs)))
        for wv in self.waves:                                            # sword waves (at the height they were fired)
            col = self.players[wv["owner"]].accent
            cx, cy = self.sx(wv["x"]), self.sy(wv.get("level", 0.0) + wv.get("h", 0.0) + WAVE_H / 2)   # as tall as it hits
            a0, a1 = (-70, 70) if wv["dir"] > 0 else (110, 250)
            ax, ay = int(0.13 * U), int(WAVE_H / 2 * U)
            for k in range(3, 0, -1):                                    # fading trail
                tx = cx - wv["dir"] * int(k * 0.1 * U)
                cv2.ellipse(frame, (tx, cy), (ax, ay), 0, a0, a1,
                            tuple(int(c * (0.25 + 0.15 * (3 - k))) for c in col), max(2, int(5 * fs)))
            cv2.ellipse(frame, (cx, cy), (ax, ay), 0, a0, a1, col, max(3, int(9 * fs)))
            cv2.ellipse(frame, (cx, cy), (ax, ay), 0, a0, a1, (255, 255, 255), max(1, int(3 * fs)))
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
                    label = f"{p.pid}P {'SKILL' if role == 'skill' else 'HAND'}"
                    if lost:
                        label += " (lost)"
                    elif REQUIRE_OPEN_PALM:
                        shape = hand_shape(slot, now)
                        label += " (open)" if shape == "open" else " (fist)" if shape == "fist" else ""
                    cv2.putText(frame, label, (lx - int(30 * s), ly + int(28 * s)),
                                cv2.FONT_HERSHEY_SIMPLEX, .5 * s, col, thin)
                    shown = p.action if role == "main" else p.skill_action
                    if now - shown[1] < (0.5 if role == "main" else 0.9):   # the move the game just saw
                        cv2.putText(frame, shown[0], (lx - int(30 * s), ly + int(52 * s)),
                                    cv2.FONT_HERSHEY_SIMPLEX, .6 * s,
                                    (255, 255, 255) if not shown[0].endswith("s") else (160, 160, 175), max(1, int(2 * s)))
        for f in self.floaters:                                          # floating words (stored in units)
            age = now - f["t"]
            size = .6 * s
            th = max(2, int(2 * s))
            (tw, _), _ = cv2.getTextSize(f["text"], cv2.FONT_HERSHEY_SIMPLEX, size, th)
            cv2.putText(frame, f["text"], (self.sx(f["x"]) - tw // 2, int(self.sy(f["y"]) - age * 40 * s)),
                        cv2.FONT_HERSHEY_SIMPLEX, size, f["color"], th)
        self.draw_hud(frame, now)

    def draw_hud(self, frame, now=None):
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
            if now is not None:                                          # left-hand skills: ready or cooling down
                bw, bh, gap = int(46 * s), int(16 * s), int(4 * s)
                n = len(SKILLS)
                bx = x0 + tw + int(14 * s) if p.pid == 1 else x0 + bar_w - tw - int(14 * s) - n * bw - (n - 1) * gap
                for k, name in enumerate(SKILLS):
                    x1 = bx + k * (bw + gap)
                    wait = max(0.0, p.skill_ready[name] - now)
                    ready = 1.0 - min(1.0, wait / SKILL_COOLDOWN[name])
                    cv2.rectangle(frame, (x1, ty - bh + int(3 * s)), (x1 + bw, ty + int(3 * s)), (45, 35, 55), -1)
                    cv2.rectangle(frame, (x1, ty - bh + int(3 * s)), (x1 + int(bw * ready), ty + int(3 * s)),
                                  p.accent if wait == 0 else (90, 80, 110), -1)
                    text = name.upper() if wait == 0 else f"{wait:.1f}"
                    (lw, _), _ = cv2.getTextSize(text, font, .3 * s, 1)
                    cv2.putText(frame, text, (x1 + bw // 2 - lw // 2, ty - int(1 * s)), font, .3 * s,
                                (30, 25, 40) if wait == 0 else (230, 230, 240), max(1, int(s)))
        (tw, _), _ = cv2.getTextSize("VS", font, .9 * s, max(2, int(2 * s)))
        cv2.putText(frame, "VS", (w // 2 - tw // 2, top + bar_h), font, .9 * s, (230, 220, 245), max(2, int(2 * s)))
        mname = f"MAP {self.map_id + 1}: {MAPS[self.map_id]['en']}"
        (tw, _), _ = cv2.getTextSize(mname, font, .4 * s, max(1, int(s)))
        cv2.putText(frame, mname, (w // 2 - tw // 2, top + bar_h + int(20 * s)), font, .4 * s, (190, 180, 215), max(1, int(s)))
        hints = [
            "RIGHT hand: L/R = walk  |  flip over = turn  |  palm UP = jump (again in air = double)  |  FIST DOWN = duck  |  flick = slash",
            "JUMP + flick = JUMP SLASH (ducking can't dodge)   |   DUCK + flick = LOW SLASH (only jumping dodges)",
            "LEFT hand:  open PUSH = WAVE  |  FIST UP = SHIELD  |  FIST SWIPE = DASH  |  open UP = HEAL  |  FIST DOWN = QUAKE",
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
NET_SMOOTH = 20.0           # 2P's screen glides toward each update this fast (per second) instead of jumping
NET_SNAP = 2.5              # ... but a bigger jump than this (units: restart, new map) is shown at once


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
        slot.side = hand_side(lm)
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
                       "side": hs.side,
                       "open": is_open, "fist": is_fist, "age": round(min(now - hs.track_start, 99.0), 3)}
    ss = me.hands["skill"]
    if "skill" in hands and ss.wrist is not None:            # the left hand (skills)
        is_open, is_fist = shapes.get("skill", (False, False))
        msg["skill"] = {"x": round(hands["skill"][0], 4), "y": round(hands["skill"][1], 4),
                        "wx": round(ss.wrist[0], 4), "wy": round(ss.wrist[1], 4),
                        "open": is_open, "fist": is_fist, "age": round(min(now - ss.track_start, 99.0), 3)}
    return msg


def apply_remote_input(game, p, msg, t):
    """1P's computer: feed 2P's hand frame into the game, as if it came from a camera here at time t."""
    hands = {}
    hs = p.hands["main"]
    m = msg.get("main")
    if m:
        hs.wrist = (m["wx"], m["wy"])
        hs.angle = m["ang"]
        hs.side = m.get("side", 0)
        if m.get("open"):
            hs.open_seen = t
        elif m.get("fist"):
            hs.fist_seen = t
        hs.track_start = t - m.get("age", 99.0)
        hands["main"] = (m["x"], m["y"])
    s = msg.get("skill")
    if s:
        ss = p.hands["skill"]
        if "wx" in s:
            ss.wrist = (s["wx"], s["wy"])
            if s.get("open"):
                ss.open_seen = t
            elif s.get("fist"):
                ss.fist_seen = t
            ss.track_start = t - s.get("age", 99.0)
        hands["skill"] = (s["x"], s["y"])
    game.handle_player(p, hands, t, msg.get("sens", 1.0))


def game_state(game, now):
    """1P -> 2P: everything 2P's screen needs (positions in units, times as ages)."""
    players = []
    for p in (game.p1, game.p2):
        players.append({
            "x": round(p.x, 4), "hp": p.hp, "jo": round(p.jump_offset, 4), "air": not p.on_ground,
            "gr": round(p.ground, 4), "f": p.facing,
            "ca": round(p.crouch_amt, 3), "cr": p.crouching, "ak": p.attack_kind,
            "aa": round(min(now - p.attack_started, 99.0), 3), "fl": round(max(0.0, p.flash_until - now), 3),
            "act": p.action[0], "acta": round(min(now - p.action[1], 99.0), 3),
            "sk": p.skill_action[0], "ska": round(min(now - p.skill_action[1], 99.0), 3),
            "cd": [round(max(0.0, p.skill_ready[k] - now), 2) for k in SKILLS],
            "sh": round(max(0.0, p.shield_until - now), 3), "da": round(max(0.0, p.dash_until - now), 3),
            "dd": p.dash_dir, "qa": round(max(0.0, p.quake_at - now), 3) if p.quake_at > 0 else 0.0,
            "qf": round(min(now - p.quake_fx, 99.0), 3), "hf": round(min(now - p.heal_fx, 99.0), 3)})
    return {"state": players, "win": game.winner.pid if game.winner is not None else 0, "map": game.map_id,
            "wv": [{"x": round(wv["x"], 4), "d": wv["dir"], "o": wv["owner"], "h": wv.get("h", 0.0),
                    "air": wv.get("air", False), "lv": wv.get("level", 0.0)} for wv in game.waves],
            "fx": [{"s": f["text"], "x": round(f["x"], 4), "y": round(f["y"], 4),
                    "a": round(now - f["t"], 3), "c": list(f["color"])} for f in game.floaters]}


def smooth_players(game, dt):
    """2P's computer: glide the fighters toward where 1P's computer has them. 1P sends 30 updates a second and
    the network delivers them unevenly; gliding draws smooth movement between them."""
    k = min(1.0, dt * NET_SMOOTH)
    for p in (game.p1, game.p2):
        p.x += (p.net_x - p.x) * k
        p.shown_feet += (p.net_feet - p.shown_feet) * k
        p.jump_offset = max(0.0, p.shown_feet - p.ground)


def apply_state(game, st, now):
    """2P's computer: show the game exactly as 1P's computer has it."""
    if st.get("map", 0) != game.map_id:                         # 1P picked another map
        game.set_map(st.get("map", 0))
    for p, d in zip((game.p1, game.p2), st["state"]):
        feet = d.get("gr", 0.0) + d["jo"]               # (units: the same on every screen size)
        if abs(d["x"] - p.net_x) > NET_SNAP or abs(feet - p.net_feet) > NET_SNAP:
            p.x, p.shown_feet = d["x"], feet            # restart / new map: there at once
        p.net_x, p.net_feet = d["x"], feet              # where 1P's computer has them; smooth_players() glides there
        p.hp = d["hp"]
        p.ground = d.get("gr", 0.0)
        p.jump_offset = max(0.0, p.shown_feet - p.ground)
        p.facing = d.get("f", p.facing)
        p.jump_vy = 1.0 if d["air"] else 0.0          # (only used to know "in the air" when drawing)
        p.crouch_amt = d["ca"]
        p.crouching = d["cr"]
        p.attack_kind = d["ak"]
        p.attack_started = now - d["aa"]
        p.flash_until = now + d["fl"]
        p.action = (d["act"], now - d["acta"])
        p.skill_action = (d.get("sk", ""), now - d.get("ska", 99.0))
        for k, wait in zip(SKILLS, d.get("cd", [0] * len(SKILLS))):
            p.skill_ready[k] = now + wait
        p.quake_at = now + d["qa"] if d.get("qa", 0.0) > 0 else -10.0
        p.quake_fx = now - d.get("qf", 99.0)
        p.heal_fx = now - d.get("hf", 99.0)
        p.shield_until = now + d.get("sh", 0.0) if d.get("sh", 0.0) > 0 else -10.0
        p.dash_until = now + d.get("da", 0.0) if d.get("da", 0.0) > 0 else -10.0
        p.dash_dir = d.get("dd", 1)
    game.winner = game.players.get(st["win"])
    game.waves = [{"x": wv["x"], "dir": wv["d"], "owner": wv["o"], "born": now, "passed": True,
                   "h": wv.get("h", 0.0), "air": wv.get("air", False), "level": wv.get("lv", 0.0)}
                  for wv in st.get("wv", [])]
    game.floaters = [{"text": f["s"], "x": f["x"], "y": f["y"],
                      "t": now - f["a"], "color": tuple(f["c"])} for f in st["fx"]]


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
            "title": "怎麼玩", "keys": "ESC 關閉說明      M 換地圖      R 重新開始      S 偵測設定      Q 離開遊戲", "who": who,
            "cards": [
                ("前進 / 後退 / 轉身", "walk", "右手左右移動就會走路。" + fwd + "。右手翻過來（手背朝鏡頭）= 轉身，翻回來 = 轉回來"),
                ("跳 / 連跳", "jump", "張開手往上揮，跳 1 格。空中手稍微放下再往上揮＝連跳。石頭、平台是實心的，從下面跳不過去。"),
                ("蹲下閃避", "duck", "握拳往下壓，身體變 0.5 格高，閃過普通揮劍、空中劍氣，也能鑽到低的平台下。手抬回來就站起來。"),
                ("揮劍", "slash", "手腕在原地快速轉一下。傷害 8。"),
                ("跳劈", "jumpslash", "跳的同時甩手腕，或在空中甩。蹲下閃不掉！傷害 12。"),
                ("蹲劈", "lowslash", "握拳往下的同時甩手腕，或蹲著甩。只有跳起來閃得掉。傷害 8。"),
                ("把手移回中間", "reset", "張開手往下、握拳往上都不算動作，可以放心把手移回中間。"),
                ("左手：劍氣", "wave", "左手張開往對手推，飛 4 格，高 0.5 格，傷害 10。地上放的跳 0.5 格閃，空中放的蹲下閃。冷卻 3.5 秒。"),
                ("左手：護盾", "shield", "左手握拳往上舉。1.5 秒內擋下所有攻擊。冷卻 6 秒。"),
                ("左手：衝刺", "dash", "左手握拳往左或往右快揮，往那邊衝 5 格，衝的時候打不到你。空中衝會停在空中。冷卻 2.5 秒。"),
                ("左手：治療", "heal", "左手張開往上舉。回復 15 HP。冷卻 12 秒。"),
                ("左手：震地", "quake", "左手握拳往下砸，0.35 秒後左右 3 格震地，傷害 8，跳起來閃。空中砸會直接摔下去震地，傷害 10。冷卻 8 秒。"),
            ],
            "rules": "蹲下（0.5 格）閃普通揮劍、空中劍氣 · 跳過 0.5 格閃蹲劈、地面劍氣、震地 · 跳劈蹲不掉 · 護盾擋全部 · 衝刺閃全部",
            "tips": "五個技能在空中也能放 · 站近一點讓手大一點 · 手掌朝鏡頭 · 光線打在正面",
        }
    if pid == 1:
        who, fwd = "You are 1P (yellow, on the left)", "Hand RIGHT = forward (toward the enemy), hand LEFT = back."
    elif pid == 2:
        who, fwd = "You are 2P (blue, on the right)", "Hand LEFT = forward (toward the enemy), hand RIGHT = back."
    else:
        who, fwd = "1P = person on the left (yellow)    2P = person on the right (blue)", "Toward the enemy = forward."
    return {
        "title": "HOW TO PLAY", "keys": "ESC close    M change map    R restart    S tracking settings    Q quit", "who": who,
        "cards": [
            ("WALK / TURN", "walk", "Move the right hand left / right to walk. " + fwd + ". Flip the right hand over = turn around."),
            ("JUMP / DOUBLE", "jump", "Open hand UP: jump 1 unit. In the air: hand down a bit, then UP again = double jump. Stone and platforms are solid."),
            ("DUCK", "duck", "Fist, push it DOWN: the body is 0.5 tall. Dodges a normal slash and air waves, fits under low things."),
            ("SLASH", "slash", "Flick the wrist in place, like swinging a sword. 8 damage."),
            ("JUMP SLASH", "jumpslash", "Jump and flick at the same time (or flick in the air). Ducking can't dodge it! 12 damage."),
            ("LOW SLASH", "lowslash", "Fist down and flick at the same time (or flick while ducking). Only jumping dodges it. 8 damage."),
            ("RESET HAND", "reset", "Open hand moving down / fist moving up do nothing: move your hand back."),
            ("LEFT: WAVE", "wave", "Open left hand PUSHED toward the enemy. Flies 4 units, 0.5 tall, 10 damage. From the ground: jump to dodge; from the air: duck. 3.5 s cooldown."),
            ("LEFT: SHIELD", "shield", "Left FIST raised UP. Blocks every attack for 1.5 s. 6 s cooldown."),
            ("LEFT: DASH", "dash", "Left FIST swiped left / right: dash 5 units that way, nothing hits you. In the air you hang there. 2.5 s cooldown."),
            ("LEFT: HEAL", "heal", "Open left hand raised UP. Get 15 HP back. 12 s cooldown."),
            ("LEFT: QUAKE", "quake", "Left FIST slammed DOWN: 0.35 s later the floor shakes 3 units around you, 8 damage unless they jump. In the air: slam down, 10. 8 s cooldown."),
        ],
        "rules": "Duck (0.5): slash, air wave  ·  Jump 0.5: low slash, ground wave, quake  ·  Jump slash: can't duck  ·  Shield / dash: all",
        "tips": "All five skills work in the air too.  Tips: stand close, palm toward the camera, light on your face",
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
        hand(cx - 62 * u, cy + 4 * u, grey)
        arrow(cx - 18 * u, cy - 30 * u, cx - 18 * u, cy + 40 * u, grey)
        hand(cx + 34 * u, cy + 4 * u, grey, fist=True)
        arrow(cx + 80 * u, cy + 40 * u, cx + 80 * u, cy - 30 * u, grey)
    elif kind == "wave":
        hand(cx - 40 * u, cy + 6 * u, white)
        arrow(cx - 4 * u, cy + 6 * u, cx + 40 * u, cy + 6 * u, accent)
        for k in range(3):                                   # the flying wave
            r = 30 * u + k * 9 * u
            d.arc((cx + 46 * u - r, cy + 6 * u - r * 1.6, cx + 46 * u + r, cy + 6 * u + r * 1.6), start=-60, end=60,
                  fill=accent, width=max(2, int((6 - 2 * k) * u)))
    elif kind == "shield":
        hand(cx, cy + 14 * u, white, fist=True)
        arrow(cx + 52 * u, cy + 40 * u, cx + 52 * u, cy - 40 * u, accent)
        d.ellipse((cx - 70 * u, cy - 62 * u, cx + 70 * u, cy + 78 * u), outline=accent, width=max(2, int(5 * u)))
    elif kind == "heal":
        hand(cx - 16 * u, cy + 14 * u, white)
        arrow(cx + 48 * u, cy + 40 * u, cx + 48 * u, cy - 40 * u, accent)
        g = (120, 255, 140)
        d.line((cx + 70 * u, cy - 50 * u, cx + 94 * u, cy - 50 * u), fill=g, width=max(2, int(7 * u)))
        d.line((cx + 82 * u, cy - 62 * u, cx + 82 * u, cy - 38 * u), fill=g, width=max(2, int(7 * u)))
    elif kind == "quake":
        hand(cx - 16 * u, cy - 6 * u, white, fist=True)
        arrow(cx + 48 * u, cy - 40 * u, cx + 48 * u, cy + 40 * u, accent)
        pts = [(cx - 90 * u + k * 22 * u, cy + 60 * u + (k % 2) * 12 * u) for k in range(9)]
        d.line(pts, fill=accent, width=max(2, int(5 * u)))
    elif kind == "dash":
        hand(cx - 10 * u, cy + 4 * u, white, fist=True)
        arrow(cx - 30 * u, cy + 56 * u, cx - 90 * u, cy + 56 * u, accent)
        arrow(cx + 10 * u, cy + 56 * u, cx + 70 * u, cy + 56 * u, accent)
        for k, yy in enumerate((-30, -6, 18)):               # speed lines
            d.line((cx + 40 * u, cy + yy * u, cx + (80 - 10 * k) * u, cy + yy * u), fill=accent, width=max(2, int(4 * u)))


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
        pic = _build_help_picture(width, height, pid)
    except Exception as exc:                            # e.g. an old Pillow: use the plain English list instead
        print("help screen: using the simple version (" + repr(exc) + ")")
        pic = None
    _help_cache[key] = pic
    return pic


def _build_help_picture(width, height, pid):
    from PIL import Image, ImageDraw
    u = min(width / 1920, height / 1080) * 1.0
    big, zh = _help_font(int(64 * u))
    mid = _help_font(int(30 * u))[0]
    small = _help_font(int(20 * u))[0]
    t = _help_texts(pid, zh)
    accent = {1: (255, 220, 65), 2: (60, 170, 255)}.get(pid, (255, 220, 65))
    img = Image.new("RGB", (width, height), (16, 12, 30))
    d = ImageDraw.Draw(img)

    def center(text, y, font, col):
        d.text(((width - d.textlength(text, font=font)) / 2, y), text, font=font, fill=col)

    center(t["title"], 34 * u, big, (255, 255, 255))
    center(t["who"], 118 * u, mid, accent)
    center(t["keys"], 162 * u, small, (190, 190, 215))

    cols, rows = 6, 2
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
        _draw_icon(d, icon, x0 + card_w / 2, y0 + 76 * u, u * 0.8, accent)
        ty = y0 + 134 * u
        d.text((x0 + 22 * u, ty), title, font=mid, fill=(170, 170, 190) if dim else accent)
        ty += 42 * u
        for line in _wrap(d, desc, small, card_w - 44 * u):
            if ty > y0 + card_h - 30 * u:
                break
            d.text((x0 + 22 * u, ty), line, font=small, fill=(225, 225, 240))
            ty += 28 * u

    center(t["rules"], height - 120 * u, mid, (255, 255, 255))
    center(t["tips"], height - 66 * u, small, (180, 180, 205))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def draw_help(frame, pid):
    """Show the how-to-play screen over the game (the game keeps going faintly behind it)."""
    pic = build_help(frame.shape[1], frame.shape[0], pid)
    if pic is None:                                   # no Pillow: a short English list instead
        frame[:] = (frame * 0.15).astype(frame.dtype)
        lines = ["HOW TO PLAY  (ESC to close)", "Right hand: move left/right = walk (toward the enemy = forward)",
                 "Open hand UP = jump (again in the air = double jump)     Fist DOWN = duck     Flick the wrist = slash",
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


LAST_IP_FILE = Path(tempfile.gettempdir()) / "hand_fighter_last_ip.txt"
_menu_cache = {}


def mode_from_command_line():
    """('host', None) / ('join', ip) if given when starting the game, else None (then the menu asks)."""
    args = [a for a in sys.argv[1:] if a.strip()]
    if args and args[0].lower() in ("host", "1"):
        return "host", None
    if args and args[0].lower() in ("join", "2") and len(args) > 1:
        return "join", args[1]
    return None


def menu_frame(background, lines):
    """A dark screen with centred lines [(chinese, english, size, (b, g, r))]; Chinese when a font is found."""
    h, w = background.shape[:2]
    key = (w, h, tuple(lines))
    if key in _menu_cache:
        return _menu_cache[key].copy()
    frame = (background * 0.3).astype(np.uint8)
    u = min(w / 1920, h / 1080)
    try:
        from PIL import Image, ImageDraw
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img)
        y = 0.16 * h
        for zh, en, size, col in lines:
            font, has_zh = _help_font(int(size * u))
            text = zh if has_zh else en
            if text:
                d.text(((w - d.textlength(text, font=font)) / 2, y), text, font=font, fill=tuple(col[::-1]))
            y += size * u * 1.7
        frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    except Exception:                                   # no Pillow: English with OpenCV's font
        y = int(0.16 * h)
        for _, en, size, col in lines:
            th = max(1, int(size * u / 14))
            (tw, _), _ = cv2.getTextSize(en, cv2.FONT_HERSHEY_SIMPLEX, size * u / 30, th)
            cv2.putText(frame, en, (w // 2 - tw // 2, y + int(size * u)), cv2.FONT_HERSHEY_SIMPLEX, size * u / 30, col, th)
            y += int(size * u * 1.7)
    if len(_menu_cache) > 40:
        _menu_cache.clear()
    _menu_cache[key] = frame
    return frame.copy()


def window_closed():
    try:
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def start_menu(background):
    """Pick 1P or 2P in the game window; 2P types 1P's IP here. Returns ('host', None), ('join', ip) or None."""
    try:
        last_ip = LAST_IP_FILE.read_text().strip()
    except OSError:
        last_ip = ""
    yellow, blue, white, grey = (65, 220, 255), (255, 170, 60), (245, 245, 255), (175, 170, 195)
    typed = None                                        # None = choosing 1 / 2, text = typing the IP
    while True:
        if typed is None:
            frame = menu_frame(background, (
                ("手勢格鬥 連線對戰", "HAND FIGHTER ONLINE", 72, white),
                ("按 1：開房間（我是 1P，黃色）", "Press 1: open a room (I am 1P, yellow)", 44, yellow),
                ("按 2：加入房間（我是 2P，藍色）", "Press 2: join a room (I am 2P, blue)", 44, blue),
                ("", "", 20, grey),
                ("1P 先開。兩台電腦要連同一個 Wi-Fi 或手機熱點。", "1P starts first. Both computers on the same Wi-Fi / phone hotspot.", 28, grey),
                ("按 Q 離開", "Press Q to quit", 28, grey),
            ))
        else:
            blink = "_" if int(time.monotonic() * 2) % 2 == 0 else " "
            frame = menu_frame(background, (
                ("加入房間（我是 2P）", "JOIN A ROOM (I am 2P)", 64, blue),
                ("輸入 1P 畫面上顯示的 IP：", "Type the IP shown on 1P's screen:", 36, white),
                (typed + blink, typed + blink, 72, (120, 255, 200)),
                ("", "", 16, grey),
                ("數字和點直接打，Backspace 刪除，Enter 連線，Esc 回上一頁", "digits and dots, Backspace = delete, Enter = connect, Esc = back", 28, grey),
                ("（上次輸入的 IP 已經幫你填好）" if last_ip and typed == last_ip else "",
                 "(last time's IP is already filled in)" if last_ip and typed == last_ip else "", 26, grey),
            ))
        cv2.imshow(WINDOW, frame)
        key = cv2.waitKey(30) & 0xFF
        if window_closed():
            return None
        if typed is None:
            if key == ord("1"):
                return "host", None
            if key == ord("2"):
                typed = last_ip
            elif key in (ord("q"), ord("Q"), 27):
                return None
        else:
            if (ord("0") <= key <= ord("9") or key == ord(".")) and len(typed) < 40:
                typed += chr(key)
            elif key == 8:                              # Backspace
                typed = typed[:-1]
            elif key in (13, 10) and typed:             # Enter
                try:
                    LAST_IP_FILE.write_text(typed)
                except OSError:
                    pass
                return "join", typed
            elif key == 27:                             # Esc: back
                typed = None


def show_message(background, lines):
    """A message in the game window until a key is pressed (used for errors before the game starts)."""
    frame = menu_frame(background, lines + (("", "", 20, (0, 0, 0)), ("按任意鍵關閉", "press any key to close", 28, (175, 170, 195))))
    while True:
        cv2.imshow(WINDOW, frame)
        if (cv2.waitKey(50) & 0xFF) != 255 or window_closed():
            return


def main() -> None:
    try:
        width = ctypes.windll.user32.GetSystemMetrics(0)
        height = ctypes.windll.user32.GetSystemMetrics(1)
    except (AttributeError, OSError):
        width, height = 1280, 720
    background = make_background(width, height)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    choice = mode_from_command_line() or start_menu(background)     # 1P or 2P, picked in the game window
    if choice is None:
        cv2.destroyAllWindows()
        return
    mode, host_ip = choice
    hosting = mode == "host"
    map_id = 0
    if hosting:                                                     # 1P picks the map (2P gets it from 1P)
        map_id = choose_map(background, 0)
        if map_id is None:
            cv2.destroyAllWindows()
            return
    game = Game(width, height, map_id)
    scale = game.scale
    me = game.p1 if hosting else game.p2
    frame = np.empty_like(background)

    if hosting:
        my_ip = lan_ip()
        try:
            link = HostLink(PORT)
        except OSError:
            show_message(background, (
                ("開不了房間", "Can't open the room", 64, (80, 80, 255)),
                (f"port {PORT} 被佔用了：遊戲是不是已經開著了？", f"port {PORT} is in use: is the game already running?", 34, (245, 245, 255)),
                ("關掉再開一次，或把檔案裡的 PORT 改成別的數字（兩台都要改）", "Close it and try again, or change PORT in the file (on both computers)", 30, (175, 170, 195)),
            ))
            cv2.destroyAllWindows()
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
    reader = CameraReader(CAMERA_THREAD)                # opens the camera (in its own thread with CAMERA_THREAD)
    if not reader.wait_open():
        link.close()
        reader.stop()
        raise RuntimeError("Could not open the camera.")
    last_frame_no = 0
    screen_fps = 0.0

    ignored_hands = []
    result = None
    last_count = 0
    last_process = 0.0
    tracker_fps = 0.0
    brightness = 128.0
    previous_time = time.monotonic()
    help_open = False
    opened_at = time.monotonic()
    hidden_for = 0.0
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
                    loop_start = time.monotonic()
                    ok, camera_frame, frame_no = reader.latest()
                    if not ok:
                        raise RuntimeError("鏡頭 5 秒都沒有畫面：可能被其他程式用著（Zoom、Teams、相機 App、另一個開著的遊戲），關掉後再開一次。"
                                           "(The camera gave no picture for 5 seconds - is another program using it?)")
                    now = time.monotonic()
                    screen_fps = 0.95 * screen_fps + 0.05 / max(1e-3, now - previous_time)
                    dt = min(now - previous_time, 0.05)
                    previous_time = now

                    if camera_frame is not None and frame_no != last_frame_no:   # a new camera picture: find the hands
                        last_frame_no = frame_no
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
                        smooth_players(game, dt)                      # glide between 1P's updates
                        for slot in me.hands.values():                # forget hands the camera lost long ago
                            if slot.points is not None and now - slot.seen_time > HAND_LOST_WAIT + 0.2:
                                slot.reset_tracking()
                    was_connected = connected

                    # ---- drawing ----
                    np.copyto(frame, background)
                    game.draw(frame, now)
                    head = (game.sx(me.x), game.sy(me.ground + me.jump_offset + PLAYER_H) - int(30 * scale))
                    (tw, _), _ = cv2.getTextSize("YOU", cv2.FONT_HERSHEY_SIMPLEX, .6 * scale, max(1, int(2 * scale)))
                    cv2.putText(frame, "YOU", (head[0] - tw // 2, max(int(130 * scale), head[1])),
                                cv2.FONT_HERSHEY_SIMPLEX, .6 * scale, me.accent, max(1, int(2 * scale)))
                    if result is not None:
                        for ix, iy, text in ignored_hands:
                            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .5 * scale, 1)
                            cv2.putText(frame, text, (int(ix * width) - tw // 2, int(iy * height)),
                                        cv2.FONT_HERSHEY_SIMPLEX, .5 * scale, (140, 140, 140), max(1, int(scale)))
                    if camera_frame is None:
                        put("STARTING THE CAMERA...", int(height * 0.30), (90, 210, 250), .8, center=True)
                    elif brightness < TOO_DARK:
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
                    put(f"RIGHT HAND {'OK' if ok_hand else '--'}   sees {seen} hand{'s' if seen != 1 else ''}   "
                        f"fps: hands {tracker_fps:.0f}  camera {reader.fps:.0f}  screen {screen_fps:.0f}",
                        hud_y, (125, 245, 165) if ok_hand else (120, 170, 250))
                    keys = "ESC: HOW TO PLAY  M: MAP  S: SLIDERS  R: RESTART  Q: QUIT"
                    (tw, _), _ = cv2.getTextSize(keys, cv2.FONT_HERSHEY_SIMPLEX, .45 * scale, max(1, int(scale)))
                    cv2.putText(frame, keys, (width - tw - int(30 * scale), hud_y), cv2.FONT_HERSHEY_SIMPLEX,
                                .45 * scale, (215, 210, 225), max(1, int(scale)))
                    if not help_open and now - opened_at < 12:
                        put("press ESC to see how to play", hud_y - int(72 * scale), (255, 255, 255))
                    if EXIT["old_camera_auto"] and now - opened_at < 15:
                        put("OLD CAMERA MODE: the game closed by itself last time (see crash_log.txt)",
                            hud_y - int(96 * scale), (90, 210, 250))
                    draw_settings(frame)
                    if help_open:
                        draw_help(frame, me.pid)
                    cv2.imshow(WINDOW, frame)

                    key = cv2.waitKey(1) & 0xFF
                    spare = 1.0 / SCREEN_FPS - (time.monotonic() - loop_start)   # (waiting for the camera counts too)
                    if spare > 0.002:
                        time.sleep(spare)                       # (SCREEN_FPS, no faster: leave the computer to the hands)
                    if key == 27:                               # Esc: how-to-play screen on / off
                        help_open = not help_open
                    if key in (ord("q"), ord("Q")):
                        EXIT["why"] = "Q pressed"
                        quit_game = True
                        break
                    if key in (ord("s"), ord("S")):
                        settings_visible = not settings_visible
                    if key in (ord("r"), ord("R")):
                        if hosting:
                            game.reset()
                        else:
                            link.send({"restart": 1})
                    if key in (ord("m"), ord("M")):
                        if hosting:                                 # 1P changes the map (2P follows)
                            chosen = choose_map(background, game.map_id, cancel_ok=True)
                            if chosen is None:
                                quit_game = True
                                break
                            game.set_map(chosen)
                            previous_time = time.monotonic()
                        else:
                            game.float_text(me, "1P PICKS THE MAP", (200, 200, 220), now)
                    if settings_dirty:
                        settings_dirty = False
                        if tracker_settings_dirty:
                            tracker_settings_dirty = False
                            restart_tracking = True
                            for slot in me.hands.values():
                                slot.reset_tracking()
                            break
                    try:
                        hidden = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
                    except cv2.error:
                        hidden = True
                    hidden_for = hidden_for + dt if hidden else 0.0   # (only if it stays so: Windows can say so for a
                    if hidden_for > 0.3:                                #  moment while switching windows)
                        EXIT["why"] = "the game window was closed (X / Alt+F4) or Windows hid it"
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
        reader.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    if CAMERA_THREAD and earlier_run_closed_by_itself():
        CAMERA_THREAD = False                           # last time it vanished with the camera thread: the old way now
        EXIT["old_camera_auto"] = True
        print("上次遊戲自己關掉了：這次改用舊的鏡頭讀法 (CAMERA_THREAD = False)。")
    crash_log = start_crash_log()
    try:
        main()
        if crash_log:
            crash_log.write(f"closed: {EXIT['why']}\n")
            crash_log.flush()
        if EXIT["why"] != "Q pressed":
            print(f"\n遊戲結束了，原因 (why it ended): {EXIT['why']}")
            try:
                input("截圖這段文字傳給我，或把 crash_log.txt 傳給我。按 Enter 關閉。 (press Enter to close)")
            except (EOFError, UnicodeEncodeError):
                pass
    except Exception:                                   # keep the window open so the error can be read
        traceback.print_exc()
        if crash_log:
            traceback.print_exc(file=crash_log)
            crash_log.flush()
        try:
            input("\n出錯了:把上面的錯誤訊息截圖傳給我。按 Enter 關閉。 (Error above - press Enter to close)")
        except (EOFError, UnicodeEncodeError):
            pass
