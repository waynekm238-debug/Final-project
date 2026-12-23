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
  (you always face the other player: no turning around)
  palm OPEN, move UP ....... jump (any hand that is not a fist): 1 unit high, just onto a stone or platform
                             in the air: hand down a bit, then UP again = DOUBLE JUMP (1 more unit)
  FIST, move DOWN .......... duck: the body is 0.5 tall (dodges the slash, fits under low things); hand back up = stand
  Stone is SOLID: you can't walk into it. Platforms (1 high, 2 wide) take no room: walk and jump up through them,
  land on them from above.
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
  FIST slammed down ............... QUAKE: the floor shakes 1.5 units around you 0.35 s later, 8 damage (jump)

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
import random
import socket
import sys
import threading
import time
import traceback
from pathlib import Path
import tempfile
from urllib.request import urlretrieve


def _stay_open_on_error(kind, value, tb):
    """Any error the moment the game starts: show it, write it to crash_log.txt, and keep the window open
    (double-clicked, the black window would otherwise close before anyone can read it)."""
    traceback.print_exception(kind, value, tb)
    try:
        with open(Path(__file__).resolve().parent / "crash_log.txt", "a", encoding="utf-8") as f:
            f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} start error (python {sys.version.split()[0]}, "
                    f"{sys.executable}) =====\n")
            traceback.print_exception(kind, value, tb, file=f)
    except OSError:
        pass
    try:
        input("\n啟動時出錯了：把上面的錯誤訊息截圖傳給我（也寫進 crash_log.txt 了）。按 Enter 關閉。")
    except (EOFError, UnicodeEncodeError):
        pass


sys.excepthook = _stay_open_on_error

try:
    import cv2
    import mediapipe as mp
    import numpy as np
except ImportError as _e:                                # (this Python has no opencv / mediapipe / numpy)
    print(f"這個 Python 沒有裝遊戲需要的套件：{_e}\n用的 Python 是：{sys.executable} (版本 {sys.version.split()[0]})\n"
          f"請用平常玩這個遊戲的那個 Python 開，或在命令提示字元輸入：\n"
          f"  \"{sys.executable}\" -m pip install opencv-python mediapipe numpy pygame")
    raise


WINDOW = "Hand Fighter ONLINE"
TOO_DARK = 60               # camera picture darker than this (0~255) -> "TOO DARK" warning
AUTO_LIGHT = 110            # camera picture darker than this (0~255): brightened for the hand finder (dim rooms)
_light_luts = {}


def auto_light(img, level):
    """Brighten a dark camera picture for the hand finder: a gamma curve lifts the dark parts and keeps the
    bright ones (the screen doesn't change). level = how bright the picture is (0~255)."""
    if level >= AUTO_LIGHT or level <= 1:
        return img
    g = round(max(0.45, min(1.0, math.log(AUTO_LIGHT / 255.0) / math.log(level / 255.0))), 2)
    lut = _light_luts.get(g)
    if lut is None:
        lut = _light_luts[g] = np.array([min(255, int(255.0 * (i / 255.0) ** g + 0.5)) for i in range(256)], np.uint8)
    return cv2.LUT(img, lut)

def camera_light(img, gain):
    """The S window's camera brightness, as a curve: the dark parts get `gain` times brighter, the bright parts less,
    so a lit hand doesn't turn white (a plain multiply turned everything above 255 / gain pure white: no knuckles)."""
    if abs(gain - 1.0) < 1e-3:
        return img
    key = ("camera", round(gain, 2))
    lut = _light_luts.get(key)
    if lut is None:
        lut = _light_luts[key] = np.array([min(255, int(255.0 * (1.0 - (1.0 - i / 255.0) ** key[1]) + 0.5))
                                           for i in range(256)], np.uint8)
    return cv2.LUT(img, lut)


# Backlight: a bright window / lamp behind the player makes the camera darken the whole picture, so the hands come out
# almost black. Then (and whenever the hands are dark) the hand finder gets a picture with more contrast in the dark
# parts (CLAHE: each small piece of the picture is stretched on its own). The screen doesn't change.
BACKLIGHT_WHITE = 0.05      # this part of the picture almost white (a window, a lamp) + dark hands = backlit (a warning)
HAND_DARK = 90              # the hands (or the picture, with no hand seen) darker than this (0~255): more contrast ...
HAND_DARK_OFF = 105         # ... until they are brighter than this again
HAND_TARGET = 110           # then dark hands are also brightened (a curve) to about this, before the contrast
LIGHT_TIP_TIME = 10.0       # the backlight / slow camera tips: shown this long when it starts (always with H)


class LightCheck:
    """Watches how dark the hands are. update() once per camera picture; finder_rgb() makes the hand finder's picture."""

    def __init__(self):
        self.white, self.hand, self.boost = 0.0, 128.0, False
        self.backlit_since = None
        self.clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

    def update(self, img, boxes, dark_room, now):
        """img = the BGR picture; boxes = where the hands were (0..1, not mirrored); dark_room = the whole picture dark."""
        g = cv2.cvtColor(cv2.resize(img, (80, 60), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        white = float(np.count_nonzero(g > 235)) / g.size
        levels = []
        for x0, y0, x1, y1 in boxes:
            a, b = int(max(0.0, x0) * 80), int(min(1.0, x1) * 80)
            c, d = int(max(0.0, y0) * 60), int(min(1.0, y1) * 60)
            part = g[c:max(c + 1, d), a:max(a + 1, b)]
            if part.size:
                levels.append(float(part.mean()))
        if levels:
            hand = min(levels)                                  # the darker hand counts
        else:                                                   # no hand seen: the middle of the not-white part
            rest = g[g <= 235]
            hand = float(np.median(rest)) if rest.size else 255.0
        self.white = 0.8 * self.white + 0.2 * white
        self.hand = 0.8 * self.hand + 0.2 * hand
        if self.hand < HAND_DARK or dark_room:
            self.boost = True
        elif self.hand > HAND_DARK_OFF:
            self.boost = False
        if self.white > BACKLIGHT_WHITE and self.hand < HAND_DARK:
            if self.backlit_since is None:
                self.backlit_since = now
        else:
            self.backlit_since = None
        return self.boost

    def backlit(self, now):
        """Backlit for a while (not just a moment)."""
        return self.backlit_since is not None and now - self.backlit_since > 1.5

    def finder_rgb(self, img):
        """The picture for the hand finder (RGB), with more contrast in the dark parts when the hands are dark."""
        if not self.boost:
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        y = cv2.extractChannel(ycc, 0)
        if self.hand < HAND_TARGET:                         # dark hands: brighter (a curve, white stays white) ...
            g = round(20 * max(0.45, min(1.0, math.log(HAND_TARGET / 255.0) / math.log(max(2.0, self.hand) / 255.0)))) / 20
            lut = _light_luts.get(("hand", g))
            if lut is None:
                lut = _light_luts[("hand", g)] = np.array([min(255, int(255.0 * (i / 255.0) ** g + 0.5))
                                                           for i in range(256)], np.uint8)
            y = cv2.LUT(y, lut)
        cv2.insertChannel(self.clahe.apply(y), ycc, 0)      # ... and more contrast in each small piece
        return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


def hand_boxes(players, now, keep=0.5):
    """Boxes (x0, y0, x1, y1), 0..1 of the camera picture (NOT mirrored), around the hands seen a moment ago."""
    out = []
    for pl in players.values():
        for slot in pl.hands.values():
            if slot.view is not None and now - slot.view_time < keep:
                xs, ys = [1.0 - vx for vx, vy in slot.view], [vy for vx, vy in slot.view]
                out.append((min(xs), min(ys), max(xs), max(ys)))
    return out


# Finding a lost hand again: when the camera loses a hand (far away and small, at the edge of the picture, blurred by
# a fast swing), a second hand finder looks for it in a square of the picture around where it was (and where it was
# going), enlarged: a far hand looks about twice as big there. When fewer hands are seen than there should be and none
# was just lost, it searches the picture piece by piece for a small far hand.
ZOOM_FIND = True            # False: only the normal hand finder (a slow computer)
ZOOM_KEEP = 0.8             # a lost hand is searched for around where it was for this long (seconds)
ZOOM_SIDE = 0.5             # the square: at least this part of the picture's height ...
ZOOM_MAX = 0.8              # ... at most this (a hand close to the camera needs a big square)
ZOOM_SCAN = True            # fewer hands than there should be: search the picture in 6 pieces (every other picture)
ZOOM_SCAN_SIDE = 0.55       # the pieces: this part of the picture's height
ZOOM_AGE = 0.2              # a hand found this way is used only if it was found less than this long ago (seconds)


def _centers(result):
    """[(x, y)] of the hands in a hand finder result, on the screen (mirrored)."""
    if result is None or not result.hand_landmarks:
        return []
    return [(1.0 - sum(p.x for p in lm) / len(lm), sum(p.y for p in lm) / len(lm)) for lm in result.hand_landmarks]


def lost_hands(players, result, now):
    """Hands seen in the last ZOOM_KEEP seconds that `result` (the normal hand finder) doesn't have:
    {(pid, role): (x, y, size, vx, vy, lost for)}, in the camera picture (0..1, NOT mirrored; size in picture heights)."""
    seen = _centers(result)
    out = {}
    for pid, pl in players.items():
        for role, slot in pl.hands.items():
            if slot.seen_pos is None or now - slot.seen_time > ZOOM_KEEP:
                continue
            if any(abs(slot.seen_pos[0] - sx) + abs(slot.seen_pos[1] - sy) < 0.15 for sx, sy in seen):
                continue                                    # the normal finder has it
            size = 0.1
            if slot.view is not None:
                v = slot.view
                size = max(0.04, math.hypot((v[9][0] - v[0][0]) * 4 / 3, v[9][1] - v[0][1]))
            out[(pid, role)] = (1.0 - slot.seen_pos[0], slot.seen_pos[1], size, -slot.track_vel[0], slot.track_vel[1],
                                max(0.0, now - slot.seen_time))
    return out


def zoom_box(targets, tick, aspect):
    """The square to search (x0, y0, x1, y1: 0..1 of the picture) around lost hands; aspect = picture width / height.
    Both hands in one square if they fit, else one at a time, taking turns."""
    pts = []
    for x, y, size, vx, vy, gap in targets:
        ahead = min(gap, 0.15)                              # where it was going
        speed = math.hypot(vx * aspect, vy)
        pts.append(((x + vx * ahead) * aspect, y + vy * ahead, max(ZOOM_SIDE, 3.5 * size + 0.12 * speed)))
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    side = max(max(xs) - min(xs), max(ys) - min(ys)) + max(p[2] for p in pts) * 0.7
    if len(pts) > 1 and side <= ZOOM_MAX:
        cx, cy, side = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2, max(side, max(p[2] for p in pts))
    else:
        cx, cy, side = pts[tick % len(pts)]
    side = min(side, ZOOM_MAX, aspect)
    x0 = min(max(0.0, cx - side / 2), aspect - side)
    y0 = min(max(0.0, cy - side / 2), 1.0 - side)
    return (x0 / aspect, y0, (x0 + side) / aspect, y0 + side)


def scan_box(i, aspect):
    """Piece i of the picture (2 rows x 3, overlapping) for searching small far hands."""
    side = min(ZOOM_SCAN_SIDE, aspect)
    cols, rows = 3, 2
    k = i % (cols * rows)
    c, r = k % cols, k // cols
    x0 = (aspect - side) * c / (cols - 1)
    y0 = (1.0 - side) * r / (rows - 1)
    return (x0 / aspect, y0, (x0 + side) / aspect, y0 + side)


def add_found(result, found):
    """The normal hand finder's result plus the hands the zoom finder found that it doesn't have."""
    lms, handed = found
    if not lms:
        return result
    base = list(result.hand_landmarks) if result is not None and result.hand_landmarks else []
    labels = list(getattr(result, "handedness", None) or []) if result is not None else []
    labels = (labels + [[]] * len(base))[:len(base)]
    centers = [(sum(p.x for p in lm) / len(lm), sum(p.y for p in lm) / len(lm)) for lm in base]
    for lm, hd in zip(lms, handed):
        cx, cy = sum(p.x for p in lm) / len(lm), sum(p.y for p in lm) / len(lm)
        if any(abs(cx - kx) + abs(cy - ky) < 0.08 for kx, ky in centers):
            continue                                        # the same hand
        base.append(lm)
        labels.append(hd)
        centers.append((cx, cy))
    return _Merged(base, labels)


class ZoomFinder:
    """One extra hand finder for the zoom search: feed() gives it a square of the picture, take() gives the hands it
    found since last time, in whole-picture coordinates."""

    def __init__(self, create):
        self.lock = threading.Lock()
        self.boxes = {}                 # time stamp -> the square searched in that picture
        self.found = None               # (landmarks, handedness, when)
        self.landmarker = create(self._on_result)

    def _on_result(self, result, _image, stamp):
        with self.lock:
            box = self.boxes.pop(stamp, None)
            for k in [k for k in self.boxes if k < stamp]:      # (pictures the finder skipped while busy)
                del self.boxes[k]
        if box is None or result is None or not result.hand_landmarks:
            return
        x0, y0, x1, y1 = box
        w, h = x1 - x0, y1 - y0
        lms = [[_Pt(x0 + p.x * w, y0 + p.y * h, p.z * w) for p in lm] for lm in result.hand_landmarks]
        handed = list(getattr(result, "handedness", None) or [])
        handed = (handed + [[]] * len(lms))[:len(lms)]
        with self.lock:
            self.found = (lms, handed, time.monotonic())

    def feed(self, rgb, box, stamp):
        h, w = rgb.shape[:2]
        a, b, c, d = int(box[0] * w), int(box[2] * w), int(box[1] * h), int(box[3] * h)
        if b - a < 16 or d - c < 16:
            return
        piece = np.ascontiguousarray(rgb[c:d, a:b])
        with self.lock:
            self.boxes[stamp] = (a / w, c / h, b / w, d / h)    # (the square really cut out)
            while len(self.boxes) > 30:
                del self.boxes[min(self.boxes)]
        self.landmarker.detect_async(mp.Image(image_format=mp.ImageFormat.SRGB, data=piece), stamp)

    def take(self, now):
        """(landmarks, handedness) found since the last take(), if found less than ZOOM_AGE ago."""
        with self.lock:
            f, self.found = self.found, None
        if f is None or now - f[2] > ZOOM_AGE:
            return [], []
        return f[0], f[1]

    def close(self):
        self.landmarker.close()


class ZoomSearch:
    """The zoom search (ZOOM_FIND): ZOOM_FINDERS extra hand finders. Each lost hand gets one of its own, which follows
    it (the same finder every picture, so MediaPipe keeps tracking it inside the square); a finder with no lost hand
    searches the picture piece by piece when fewer hands are seen than there should be."""

    def __init__(self, create, count=2):
        self.finders = [ZoomFinder(create) for _ in range(count)]
        self.owner = [None] * count     # which hand (pid, role) each finder follows
        self.tick = self.scan_i = 0

    def run(self, players, result, expected, now, rgb, stamp):
        """Search this camera picture. result = the normal hand finder's last answer."""
        self.tick += 1
        aspect = rgb.shape[1] / rgb.shape[0]
        targets = lost_hands(players, result, now)
        self.owner = [k if k in targets else None for k in self.owner]          # found again / given up
        for k in targets:
            if k not in self.owner and None in self.owner:
                self.owner[self.owner.index(None)] = k
        scan = ZOOM_SCAN and len(_centers(result)) + len(targets) < expected and self.tick % 2 == 0
        for i, finder in enumerate(self.finders):
            k = self.owner[i]
            if k is not None:
                finder.feed(rgb, zoom_box([targets[k]], self.tick, aspect), stamp)
            elif scan:                                  # (one piece per picture: light on the computer)
                scan = False
                self.scan_i += 1
                finder.feed(rgb, scan_box(self.scan_i, aspect), stamp)

    def take(self, now):
        lms, handed = [], []
        for finder in self.finders:
            a, b = finder.take(now)
            lms += a
            handed += b
        return lms, handed

    def close(self):
        for finder in self.finders:
            finder.close()


ZOOM_FINDERS = 2            # extra hand finders for the zoom search (one per lost hand)


def make_zoom_finder(vision, model_path, confidences):
    """The ZoomSearch with its own MediaPipe hand finders, or None (ZOOM_FIND off). A new hand needs a bit more here
    (at least 0.5), so the enlarged pieces don't make other things look like hands."""
    if not ZOOM_FIND:
        return None

    def create(callback):
        return vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.LIVE_STREAM,
            result_callback=callback,
            num_hands=2,
            min_hand_detection_confidence=max(0.5, confidences[0]),
            min_hand_presence_confidence=confidences[1],
            min_tracking_confidence=confidences[2],
        ))
    return ZoomSearch(create, ZOOM_FINDERS)


_label_pics = {}


def label_pic(frame, zh, en, x, y, size, color):
    """A short label centred on (x, y): Chinese with the help screen's font when there is one, else English."""
    key = (zh, en, size, color)
    if key not in _label_pics:
        try:
            from PIL import Image, ImageDraw
            font, has_zh = _help_font(size)
            text = zh if has_zh else en
            box = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), text, font=font)
            w, h = box[2] - box[0] + 4, box[3] - box[1] + 6
            mask = Image.new("L", (w, h), 0)
            ImageDraw.Draw(mask).text((2 - box[0], 2 - box[1]), text, font=font, fill=255)
            _label_pics[key] = np.asarray(mask, np.float32)[:, :, None] / 255.0
        except Exception:
            _label_pics[key] = None
    m = _label_pics[key]
    if m is None:                                           # no Pillow: English with OpenCV
        sc = size / 30
        (tw, th), _ = cv2.getTextSize(en, cv2.FONT_HERSHEY_SIMPLEX, sc, 1)
        cv2.putText(frame, en, (int(x - tw / 2), int(y + th / 2)), cv2.FONT_HERSHEY_SIMPLEX, sc, color, 1)
        return
    h, w = m.shape[:2]
    x, y = int(x - w / 2), int(y - h / 2)
    x0, y0, x1, y1 = max(0, x), max(0, y), min(frame.shape[1], x + w), min(frame.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    mm = m[y0 - y:y1 - y, x0 - x:x1 - x]
    roi = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (roi * (1 - mm) + np.array(color, np.float32) * mm).astype(np.uint8)


CAMERA_SLOW_FPS = 20        # the camera giving fewer pictures a second than this: a tip (dark room = slow shutter = blur)


def camera_tip(frame, light, cam_fps, now, tips, info, x, y, size):
    """A tip when the camera itself makes hands hard to find: backlight, or a slow camera (a dark room: the camera
    keeps its shutter open longer, so a fast swing is a blur). Shown for LIGHT_TIP_TIME when it starts; always with H."""
    slow = 0.0 < cam_fps < CAMERA_SLOW_FPS
    if not slow:
        tips["slow"] = None
    elif tips.get("slow") is None:
        tips["slow"] = now
    if light.backlit(now):
        start = light.backlit_since + 1.5
        zh = "背光：光從你後面照過來，手變暗了 → 面向光源、拉上窗簾，或按 C 打開鏡頭的「背光補償」"
        en = "BACKLIT: the light behind you darkens your hands - face the light, or press C (backlight compensation)"
    elif tips.get("slow") is not None and now - tips["slow"] > 3.0:
        start = tips["slow"] + 3.0
        zh = f"鏡頭只有 {cam_fps:.0f} fps：太暗了鏡頭快門會變慢，甩手就糊掉抓不到 → 開燈，或按 C 關掉鏡頭的「低光源補償」"
        en = f"CAMERA ONLY {cam_fps:.0f} FPS: too dark, fast swings blur - turn on a light, or press C (low-light compensation off)"
    else:
        return
    if info or now - start < LIGHT_TIP_TIME:
        label_pic(frame, zh, en, x, y, size, (90, 210, 250))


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
# The THUMB tells the two hands apart: on the screen (a mirror), with the palm to the camera, the RIGHT hand has its
# thumb on the left and the LEFT hand has it on the right. It is worked out from the order thumb -> little finger
# round the palm, so it still works with the hand pointing sideways or down (slashing). A fist is left out: a fist
# is often shown with the back of the hand to the camera, which turns it the other way round.
THUMB_RULE = True           # False: only where the hands are and MediaPipe's left / right label are used
THUMB_MIN = 0.35            # how clearly (0..1): a hand seen edge-on can't be told
THUMB_PENALTY = 0.25        # following a hand: the thumb says it's the other hand -> this much less likely to match
THUMB_FIX_FRAMES = 3        # the thumbs say this many frames in a row that a player's hands are swapped -> swap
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
MOVE_FOLLOW = True          # the fighter goes where your hand is: hand at the left of your part of the camera = the
                            # left end of the map, in the middle = the middle (walking there, walls stop it).
                            # False: moving the hand walks (hand moves left a bit = walk left a bit)
FOLLOW_MODE = "move"        # "move": the fighter moves as much as your hand moves (like a mouse): the hand moving
                            # across your part of the camera = across the map; the hand standing still = the fighter
                            # stands; the camera losing / mixing up the hand doesn't throw the fighter across the map.
                            # "place": the fighter goes to the spot matching where the hand is in the camera picture
FOLLOW_SPAN = 1.15          # "move": the hand across your part of the camera moves the fighter this many maps' widths
FOLLOW_JUMP = 0.12          # "move": the hand "jumping" more than this (part of the picture) in one look = the camera
                            # lost it or saw the wrong hand: ignored
FOLLOW_STILL = 0.004        # "move": smaller wobbles than this (part of the picture) are the hand trembling: ignored
FOLLOW_LEAD = 0.3           # "move": when a wall / stone stops the fighter, its goal stays within this many units
                            # (so moving the hand back moves it back at once)
FOLLOW_MARGIN = 0.12        # "place": the outer 12% on each side of your part of the camera count as the map's ends
HAND_AREAS = {}                          # (each player has a whole camera)
MOVE_GAIN = 1.0             # walking: the hand moving across the whole camera picture walks MAP_W x this many units
                            # (1.0 = 11 units = the whole map; 1/10 of the picture = 1.1 units)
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
TURN_GESTURE = False        # False: you always face the other player (flipping the right hand over does nothing)
TURN_HOLD = 0.15            # (TURN_GESTURE True: right hand flipped over this long = turn around, flip it back = turn back)
HAND_SIDE_MIN = 0.25        # how flat the palm / the back must face the camera to count (0 = edge-on, 1 = flat)
NORMAL_SIDE = -1            # -1: palm to the camera = normal, back of the hand = turned around
                            # (if it is the wrong way round on your camera, use 1)
SHOW_INFO = False           # False: a clean screen (no hand tracking lines, no info text). Press H in the game to
                            # show / hide them (handy when setting up the camera)
VIEW = {"info": SHOW_INFO}
SCREEN_TEXT = False         # False: no words over the game while playing: no hints, key help or warnings (H shows them).
                            # Still shown: waiting for 2P, who won, and what a key you just pressed changed
SHOW_FLOATS = False         # True: words float up in fights (-6, FREEZE!, DASH! ...)
HAND_TIPS = False           # True: "at the edge" / "come closer" written in the hand windows (the orange edge stays)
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
SIGN_OPEN = 1.35            # ☝ / ✌ (left hand): a finger is up when tip-to-wrist > this x knuckle-to-wrist ...
SIGN_CURL = 1.2             # ... and down when it is < this

# ---------------- world size: game distances below are in UNITS (one player = 1 wide, 1 tall) ----------------
MAP_W = 11.0                # the whole map is 11 units long ...
HAND_PANEL_W = 2.0          # hand windows left and right of the map, this many units wide: the knuckles the camera
                            # sees, left hand left, right hand right. 2 + 11 + 2 = 15 units across the screen
HAND_EDGE = 0.02            # hand window: a hand this close to the camera picture's edge -> "at the edge" (orange)
HAND_FAR = 0.07             # hand window: a palm smaller than this (part of the picture's height) -> "come closer"
MAP_H = 4.0                 # ... and 4 units tall. All of it fits on the screen (1 unit = 140 px on 1920 x 1080)
PLAYER_W = 1.0              # a player is 1 unit wide (two players can't overlap) ...
PLAYER_H = 0.7              # ... and 0.7 units tall (shorter than the 0.8 gap under the 1-high ledges: you fit under)
PLATFORM_PASS = 1.0         # a platform less than this far above your feet: you jump up through it and land on top
                            # (as when the fighters were 1 tall); a higher one (a balcony) stops your head
CROUCH_H = 0.5              # ducking: the body is only 0.5 tall (normal slashes and air waves go over it,
                            # and you fit under low platforms)
PLATFORM_T = 0.2            # floating platforms are this thick
FOOT_W = 0.5                # you stand on a platform only if this much around your middle is over it (a gap
                            # between two platforms you fall through; off the edge you fall)
PLATFORMS_SOLID = True      # platforms: jumping up under one you bump your head (get on from the side or from above);
                            # they have no sides: you walk under / into them without stopping or ducking.
                            # False: jump up through them too
AIR_JUMPS = 2               # jumps you get in the air: 1 = double jump, 2 = a third jump too
WALL_NEAR = 0.3             # WALL JUMP: in the air this close to a wall (the map's ends, the side of a stone block / ice
                            # wall), the jump move kicks off it: up and away from it, and the double jump is back -
                            # wall to wall to wall as often as you like
WALL_LEAP_SPEED = 5.0       # ... away from the wall this fast (units / s) until you land or reach the next wall
WALL_JUMP_GAP = 0.2         # (at most one wall jump every this many seconds)
WALL_SLIDE_SPEED = 2.0      # pushing into a wall while falling: slide down it this slowly (units / s)
DOUBLE_JUMP_DIP = 0.03      # double jump = in the air, the open hand goes DOWN a bit, then UP again
STEP_UP = 0.35              # walking up a step this high (or lower) happens by itself; higher ones you jump onto
SLASH_REACH_UP = 1.8        # (old: a slash reached a body this far above / below you; now SLASH_ABOVE / SLASH_BELOW)
SLASH_ABOVE = 0.3           # a sword reaches this far above your head ...
SLASH_BELOW = {"normal": 0.05, "low": 0.05, "jump": 0.5}   # ... and this far below your feet (a jump slash cuts down):
                            # standing on a ledge you can't cut someone under it, nor them you (jump at them instead)
LAVA_DMG = 3                # standing in lava: this much damage ...
LAVA_TICK = 0.4             # ... every this many seconds
LAVA_HOP_SPEED = 4.2        # burned by lava: you hop up (about 0.45 units) ...
LAVA_HOP_PUSH = 2.6         # ... and out toward its nearer edge at this speed (units / s) ...
LAVA_HOP_TIME = 0.4         # ... for this long: you never stay stuck in it

# ---------------- the four maps (units: x from the left end, top = height of the top surface) ----------------
#   block    = solid stone from the floor up to "top": stand on it; it stops you (and sword waves) from the side
#   platform = thin floating platform: walk / jump up through it, land on it from above.
#              A 5th item makes it move: {"dx": .., "dy": .., "period": seconds, "phase": 0..1} (back and forth)
#   lava     = floor that hurts while you stand in it
# (MAPS: after the trap settings below)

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
UPGRADE_WINDOW = 0.25       # a normal slash this recent turns into a jump slash / low slash if you jump / duck now
                            # (so the slash never waits for a jump / duck: it comes out at once, the combo upgrades it)
SLASH_BUFFER = 0.3          # flicked again a bit before the sword is ready: it swings as soon as it is (within 0.3 s) ...
SLASH_BUFFER_AFTER = 0.18   # ... if the flick came at least this long after the last slash, the same way round
SLASH_RETURN_TIME = 0.45    # this soon after a slash, the wrist turning the OTHER way is just the hand coming back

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
QUAKE_RANGE = 1.5           # the shock runs this far to each side of you (units); farther away it misses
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
SLASH_REACH = 1.0           # the sword reaches this far past the front of your body (units): 1 unit
KNOCKBACK = 0.2             # a hit pushes the other player back this far (units)

# ---------- weapons (each player picks one before every fight: the weapon screen) ----------
# dmg = times the slash damage (8 / jump 12 / low 8), gap = seconds between slashes, reach = units past the body,
# blade = how long the sword is drawn. "longsword" is the old sword: exactly the same as before.
WEAPON_ORDER = ("longsword", "katana", "flame", "frost", "energy")
WEAPONS = {
    "longsword": {"zh": "長劍", "en": "LONGSWORD", "dmg": 1.0, "gap": 0.42, "reach": 1.0, "blade": 1.0,
                  "tip": "平衡型：傷害、速度、距離都普通，最好上手",
                  "tip_en": "Balanced: normal damage, speed and reach. Easy to use."},
    "katana": {"zh": "武士刀", "en": "KATANA", "dmg": 0.75, "gap": 0.30, "reach": 1.0, "blade": 1.0,
               "tip": "最快：0.30 秒就能再揮一刀，但每刀傷害少 25%",
               "tip_en": "Fastest: slash again after 0.30 s, but 25% less damage per hit."},
    "flame": {"zh": "火焰劍", "en": "FLAME SWORD", "dmg": 1.25, "gap": 0.58, "reach": 1.0, "blade": 1.0, "burn": True,
              "tip": "最重：傷害最高但揮得慢；打中會燒 2 秒（每 0.5 秒 -1）",
              "tip_en": "Heaviest: most damage but slow. A hit burns for 2 s (-1 every 0.5 s)."},
    "frost": {"zh": "冰霜劍", "en": "FROST SWORD", "dmg": 0.9, "gap": 0.45, "reach": 1.0, "blade": 1.0, "slow": True,
              "tip": "打中會冰凍：對手 1.5 秒內走路只剩一半速度",
              "tip_en": "A hit freezes: the other player walks at half speed for 1.5 s."},
    "energy": {"zh": "能量劍", "en": "ENERGY BLADE", "dmg": 0.85, "gap": 0.45, "reach": 1.4, "blade": 1.25,
               "tip": "最長：多砍到 0.4 格遠，但傷害少 15%",
               "tip_en": "Longest: reaches 0.4 units farther, but 15% less damage."},
}
BURN_DMG = 1                # flame sword: a hit burns ...
BURN_EVERY = 0.5            # ... -1 every 0.5 s ...
BURN_TICKS = 4              # ... 4 times (2 s). Another hit starts the 2 s again (it doesn't add up).
FROST_TIME = 1.5            # frost sword: a hit slows the other player's walking ...
FROST_SLOW = 0.5            # ... to half speed for 1.5 s


def weapon_of(p):
    """The weapon a player holds (WEAPONS entry)."""
    return WEAPONS.get(getattr(p, "weapon", "longsword"), WEAPONS["longsword"])


def slash_damage(p, kind):
    """Damage of this player's slash: "normal", "jump" or "low", times the weapon's damage."""
    base = {"jump": JUMP_SLASH_DMG, "low": LOW_SLASH_DMG}.get(kind, SLASH_DMG)
    return max(1, int(round(base * weapon_of(p)["dmg"])))


# ---------- characters: each has its own walking speed, HP, strength and element ----------
# speed: walking speed x; hp: full HP; melee / ranged: damage x of close moves / flying moves;
# elem: what a hit does - wind (knocks far back), thunder (stuns), earth (guards), fire (burns)
CLASSES = {
    "knight": {"zh": "騎士", "en": "KNIGHT", "speed": 1.0, "hp": 100, "melee": 1.0, "ranged": 1.0, "elem": None,
               "tip": "什麼都平均，沒有元素", "tip_en": "Balanced, no element"},
    "ninja": {"zh": "忍者", "en": "NINJA", "speed": 1.5, "hp": 80, "melee": 0.85, "ranged": 0.85, "elem": "wind",
              "tip": "風：打中會把對手擊退得很遠", "tip_en": "Wind: hits knock the enemy far back"},
    "samurai": {"zh": "武士", "en": "SAMURAI", "speed": 1.2, "hp": 90, "melee": 1.15, "ranged": 1.0, "elem": "thunder",
                "tip": "雷：打中讓對手麻痺 0.4 秒不能走", "tip_en": "Thunder: hits stun for 0.4 s"},
    "heavy": {"zh": "重裝戰士", "en": "HEAVY", "speed": 0.7, "hp": 140, "melee": 1.2, "ranged": 1.0, "elem": "earth",
              "tip": "土：受到的傷害少 20%，不會被擊退", "tip_en": "Earth: takes 20% less damage, never pushed"},
    "mage": {"zh": "法師", "en": "MAGE", "speed": 1.0, "hp": 80, "melee": 0.8, "ranged": 1.4, "elem": "fire",
             "tip": "火：打中讓對手燃燒；左手 5 招全是自己的法術", "tip_en": "Fire: hits burn; 5 spells of its own"},
}
CLASS_ORDER = ("knight", "ninja", "samurai", "heavy", "mage")
CLASS_PICKS = {1: "knight", 2: "knight"}   # picked on the weapon screen (W / S, up / down)
ELEM_COLORS = {"wind": (190, 235, 150), "thunder": (90, 235, 255), "earth": (70, 130, 175), "fire": (40, 120, 255)}
WIND_PUSH = 1.5             # ninja: a hit pushes this much more (times KNOCKBACK)
STUN_TIME = 0.4             # samurai: a hit stops the other player walking this long (s)
EARTH_GUARD = 0.8           # heavy: takes this much of the damage


def class_of(p):
    return CLASSES.get(getattr(p, "cls", "knight"), CLASSES["knight"])


def max_hp(p):
    return class_of(p)["hp"]


def next_class(p, settings=None):
    """K / L in the fight: this player's next character (the HP keeps its share; remembered for next time)."""
    cls = CLASS_ORDER[(CLASS_ORDER.index(getattr(p, "cls", "knight")) + 1) % len(CLASS_ORDER)]
    set_class(p, cls)
    CLASS_PICKS[p.pid] = HELP_CLASSES[p.pid] = cls
    if settings is not None:
        settings[f"c{p.pid}"] = cls
    return cls


def set_class(p, cls):
    """Change a player's character; the HP keeps the same share of the (new) full HP."""
    if cls not in CLASSES or cls == getattr(p, "cls", None):
        return
    old = max_hp(p)
    p.cls = cls
    if hasattr(p, "hp") and p.hp > 0:
        p.hp = max(1, int(round(p.hp * max_hp(p) / old)))


# ---------- weapon moves: the WAVE / SHIELD / QUAKE gestures do something else with each weapon ----------
# (the gestures stay the same; DASH and HEAL are the same for everyone)
WEAPON_MOVES = {
    "longsword": {"wave": "wave", "shield": "shield", "quake": "quake"},
    "katana": {"wave": "knife", "shield": "parry", "quake": "spin"},
    "flame": {"wave": "fireball", "shield": "aura", "quake": "blaze"},
    "frost": {"wave": "icicle", "shield": "icewall", "quake": "freeze"},
    "energy": {"wave": "laser", "shield": "mirror", "quake": "burst"},
}
SLOT_GESTURES = {"wave": ("左手推", "PUSH"), "shield": ("握拳舉", "FIST UP"), "quake": ("握拳砸", "FIST DOWN"),
                 "dash": ("握拳揮", "SWIPE"), "heal": ("張開舉", "HAND UP")}
MOVES = {   # en = the name on the HUD (6 letters at most), cd = cooldown (seconds)
    "wave": {"zh": "劍氣", "en": "WAVE", "cd": WAVE_COOLDOWN, "tip": "飛 4 格，10 傷害", "tip_en": "flies 4 units, 10 damage"},
    "shield": {"zh": "護盾", "en": "SHIELD", "cd": SHIELD_COOLDOWN, "tip": "1.5 秒擋下所有攻擊", "tip_en": "blocks everything 1.5 s"},
    "quake": {"zh": "震地", "en": "QUAKE", "cd": QUAKE_COOLDOWN, "tip": "身邊 1.5 格 8 傷害，跳起來躲", "tip_en": "8 damage 1.5 units around, jump it"},
    "dash": {"zh": "衝刺", "en": "DASH", "cd": DASH_COOLDOWN},
    "heal": {"zh": "治療", "en": "HEAL", "cd": HEAL_COOLDOWN},
    "knife": {"zh": "三把飛刀", "en": "KNIFE", "cd": 3.5, "tip": "一次扇形丟出 3 把（往上、平、往下），各 4 傷害", "tip_en": "3 knives in a fan (up, level, down), 4 each"},
    "parry": {"zh": "見切", "en": "PARRY", "cd": 5.0, "tip": "0.7 秒內被打就擋下並反砍 10", "tip_en": "0.7 s: block a hit and cut back 10"},
    "spin": {"zh": "迴旋斬", "en": "SPIN", "cd": 7.0, "tip": "前後 1.2 格 9 傷害，蹲下躲", "tip_en": "hits front AND back 9, duck it"},
    "fireball": {"zh": "火球", "en": "FIRE", "cd": 4.0, "tip": "拋物線丟出，落地爆炸（周圍 1 格），8 傷害＋燒 2 秒", "tip_en": "lobbed: bursts where it lands, 8 + burns 2 s"},
    "aura": {"zh": "火焰護體", "en": "AURA", "cd": 7.0, "tip": "1.2 秒擋攻擊，砍你的人著火", "tip_en": "blocks 1.2 s, burns who cuts you"},
    "blaze": {"zh": "火海", "en": "BLAZE", "cd": 9.0, "tip": "身邊 2 格燒 2.5 秒，每 0.5 秒 -2", "tip_en": "floor burns 2 units, -2 / 0.5 s"},
    "icicle": {"zh": "冰刺", "en": "ICE", "cd": 3.5, "tip": "地上一路冒出冰刺 4.5 格，6 傷害＋冰凍 2 秒（跳過去躲）", "tip_en": "ice spikes burst along the floor, 6 + frozen (jump)"},
    "icewall": {"zh": "冰牆", "en": "WALL", "cd": 7.0, "tip": "面前冰牆 3 秒，擋招式和走路", "tip_en": "ice wall in front for 3 s"},
    "freeze": {"zh": "冰封大地", "en": "FREEZE", "cd": 8.0, "tip": "身邊 2 格 6 傷害＋冰凍 2.5 秒", "tip_en": "6 damage 2 units around + frozen"},
    "laser": {"zh": "雷射", "en": "LASER", "cd": 4.5, "tip": "先瞄準 0.35 秒（出現細線），再整條射穿 6 格，9 傷害", "tip_en": "aims 0.35 s (a thin line), then a 6-unit beam, 9"},
    "mirror": {"zh": "反射", "en": "MIRROR", "cd": 6.0, "tip": "1 秒內飛來的招式彈回去", "tip_en": "1 s: sends flying moves back"},
    "burst": {"zh": "能量爆發", "en": "BURST", "cd": 9.0, "tip": "0.6 秒後身邊 2 格爆炸 10", "tip_en": "0.6 s later explodes 2 units, 10"},
}
KNIFE_HEIGHT = CROUCH_H     # katana knives fly at head height: from 0.5 to 1.0 over the thrower's feet, so they hit
                            # the top half of a standing body and go over someone ducking (only 0.5 tall)
PROJECTILES = {     # the flying moves: damage, speed (units / s), how far, extras (height: flies this much higher)
    "wave": {"dmg": WAVE_DMG, "speed": WAVE_SPEED, "range": WAVE_RANGE},
    # each flies its OWN way (not just another colour):
    "knife": {"dmg": 4, "speed": 12.0, "range": 5.0, "count": 3, "fan": 1.6,       # KNIVES: 3 at once in a fan from the
              "height": KNIFE_HEIGHT, "size": 0.18},                             # head: up, straight, down (small)
    "fireball": {"dmg": 8, "speed": 6.0, "range": 7.0, "burn": True, "lob": 5.5,     # FIREBALL: thrown in an arc, bursts
                 "boom": 1.1},                                                   # where it lands (1.1 around: no ducking)
    "icicle": {"dmg": 6, "speed": 9.0, "range": 4.5, "slow": 2.0, "ground": True},  # ICE: spikes burst up out of the
                                                                                 # floor in a line (jump over them)
    "laser": {"dmg": 9, "speed": 0.0, "range": 6.0, "charge": 0.35, "beam": 0.15, "height": 0.25},  # LASER: aims
}                                                                     # 0.35 s (a thin line shows where), then hits all along it
FIREBALL_GRAVITY = 12.0     # the fireball's arc
ICE_SPIKE_H = 0.6           # the ice spikes: this tall (feet above them = jumped over)
PARRY_TIME = 0.7            # katana PARRY: hit within 0.7 s -> blocked, and you cut back at once ...
PARRY_DMG = 10              # ... for this much
SPIN_REACH = 1.2            # katana SPIN: hits this far past your body, in front AND behind ...
SPIN_DMG = 9                # ... (ducking dodges it, like a normal slash)
AURA_TIME = 1.2             # flame AURA: blocks everything this long; whoever slashes you catches fire
BLAZE_RANGE = 2.0           # flame BLAZE: the floor burns this far around you ...
BLAZE_TIME = 2.5            # ... this long ...
BLAZE_DMG = 2               # ... -2 ...
BLAZE_EVERY = 0.5           # ... every 0.5 s to anyone standing in it (jump over it)
ICEWALL_TIME = 3.0          # frost ICE WALL: a solid wall of ice in front of you this long ...
ICEWALL_W = 0.4             # ... this wide ...
ICEWALL_H = 1.3             # ... and this tall (stops waves and walking, like stone)
FREEZE_RANGE = 2.0          # frost FREEZE: the floor freezes this far around you ...
FREEZE_DMG = 6              # ... 6 damage ...
AIR_FREEZE_DMG = 8          # ... (8 slammed down from the air) ...
FREEZE_SLOW = 2.5           # ... and they walk at half speed for 2.5 s (jump to dodge it)
MIRROR_TIME = 1.0           # energy MIRROR: flying moves bounce back for 1 s (slashes are blocked)
BURST_DELAY = 0.6           # energy BURST: charges 0.6 s, then explodes ...
BURST_RANGE = 2.0           # ... this far around you (up and down too: jumping doesn't help) ...
BURST_DMG = 10              # ... for this much
MOVE_COLOURS = {"freeze": (255, 225, 160), "blaze": (30, 140, 255)}   # shock on the floor (others: team colour)


# ---------- the mage: five spells of its own on all five left-hand gestures (whatever the staff) ----------
MAGE_MOVES = {"wave": "meteor", "shield": "ward", "quake": "chain", "dash": "blink", "heal": "drain"}
MOVES.update({
    "meteor": {"zh": "隕石術", "en": "METEOR", "cd": 5.0, "tip": "0.9 秒後隕石砸在對手站的位置，8 傷害（走開就躲掉）",
               "tip_en": "0.9 s later a meteor hits where they stood, 8 (move away)"},
    "ward": {"zh": "魔力屏障", "en": "WARD", "cd": 9.0, "tip": "4 秒內吸收 15 點傷害",
             "tip_en": "4 s: soaks up 15 damage"},
    "chain": {"zh": "連鎖閃電", "en": "CHAIN", "cd": 7.0, "tip": "前方 1.2、2.4、3.6 格依序落雷，各 5 傷害（跳也躲不掉）",
              "tip_en": "lightning 1.2, 2.4, 3.6 ahead, 5 each (jumping won't help)"},
    "blink": {"zh": "閃現", "en": "BLINK", "cd": 3.0, "tip": "瞬間移動 3 格，可以穿過對手",
              "tip_en": "teleport 3 units, even past them"},
    "drain": {"zh": "生命吸取", "en": "DRAIN", "cd": 10.0, "tip": "3 格內吸對手 6 血補給自己",
              "tip_en": "within 3 units: take 6 HP from them"},
})
MOVES["dash"].update({"tip": "往那邊衝 5 格，衝的時候打不到你", "tip_en": "dash 5 units, nothing hits you"})
MOVES["heal"].update({"tip": "回復 15 HP", "tip_en": "get 15 HP back"})
METEOR_DELAY = 0.9          # mage METEOR: lands this long after it is cast ...
METEOR_R = 0.7              # ... this wide around where they stood (plus half a body) ...
METEOR_DMG = 8              # ... for this much (x the mage's ranged 1.4)
WARD_TIME, WARD_HP = 4.0, 15    # mage WARD: soaks up this much damage for this long
CHAIN_STEPS = (1.2, 2.4, 3.6)   # mage CHAIN: lightning this far ahead ...
CHAIN_FIRST, CHAIN_GAP = 0.25, 0.2   # ... the first after 0.25 s, then every 0.2 s ...
CHAIN_R, CHAIN_DMG = 0.5, 5     # ... hitting this close (any height) for this much
BLINK_DIST = 3.0            # mage BLINK: teleport this far
FOLLOW_STUCK = 0.6          # hand-follow walking: more than this short of the DASH / BLINK spot = blocked there
DRAIN_RANGE, DRAIN_DMG = 3.0, 6     # mage DRAIN: from this close, take this much HP


# ---------- the ninja, samurai and heavy: five skills of their own too (the knight: the weapon's moves) ----------
MOVES.update({
    "decoy": {"zh": "替身術", "en": "DECOY", "cd": 8.0, "tip": "2.5 秒內被打到：換成木頭，你閃到對手背後",
              "tip_en": "2.5 s: a hit only hits a log; you appear behind them"},
    "smoke": {"zh": "煙霧彈", "en": "SMOKE", "cd": 9.0, "tip": "身邊 1.6 格煙霧 3 秒，對手在裡面走路變一半慢",
              "tip_en": "smoke 1.6 around you for 3 s: they walk at half speed in it"},
    "haste": {"zh": "疾走", "en": "HASTE", "cd": 12.0, "tip": "5 秒內走路快 1.6 倍", "tip_en": "walk x1.6 for 5 s"},
    "iaido": {"zh": "居合斬", "en": "IAIDO", "cd": 6.0, "tip": "瞬間往前斬 2.5 格，路上的對手 12 傷害",
              "tip_en": "flash 2.5 units ahead, cutting who's in the way for 12"},
    "counter": {"zh": "心眼", "en": "COUNTR", "cd": 7.0, "tip": "1 秒內被打：完全不痛，反砍 10",
                "tip_en": "1 s: a hit does nothing and you cut back 10"},
})
MOVES.update({
    "hook": {"zh": "鎖鏈鉤", "en": "HOOK", "cd": 6.0, "tip": "4.5 格內把對手拉到面前，3 傷害＋定住 0.3 秒",
             "tip_en": "pulls them right in front of you (4.5 range), 3 + held 0.3 s"},
    "shadow": {"zh": "影步", "en": "SHADOW", "cd": 4.0, "tip": "瞬間繞到對手背後", "tip_en": "appear right behind them"},
    "break": {"zh": "破甲斬", "en": "BREAK", "cd": 6.0, "tip": "前方 1.4 格重劈 15，護盾擋不住還會被打破",
              "tip_en": "heavy cut 1.4 ahead, 15: shields can't stop it, they break"},
    "sheathe": {"zh": "納刀", "en": "SHEATH", "cd": 6.0, "tip": "收刀蓄力 0.8 秒不能動，下一刀傷害 ×2",
                "tip_en": "sheathe 0.8 s (can't move): the next cut x2"},
    "focus": {"zh": "鬥氣", "en": "FOCUS", "cd": 12.0, "tip": "6 秒內刀的傷害 ×1.3", "tip_en": "cuts x1.3 for 6 s"},
    "shove": {"zh": "震掌", "en": "SHOVE", "cd": 5.0, "tip": "前方 1.8 格一掌把對手打飛 3.5 格，6 傷害",
              "tip_en": "palm blast 1.8 ahead: knocks them 3.5 away, 6"},
    "thorns": {"zh": "尖刺甲", "en": "THORNS", "cd": 9.0, "tip": "3.5 秒內被砍只痛一半，砍你的人反受 6 並被彈開",
               "tip_en": "3.5 s: cuts do half, and who cuts you takes 6 and bounces off"},
    "launch": {"zh": "地裂衝", "en": "LAUNCH", "cd": 8.0, "tip": "3.5 格內地上的對手被石柱頂飛，7 傷害＋1 秒不能動（跳起來躲）",
               "tip_en": "a rock pillar throws them up (3.5, on the ground): 7, held 1 s (jump it)"},
    "throw": {"zh": "過肩摔", "en": "THROW", "cd": 5.0, "tip": "抓住 1.3 格內的對手往那邊摔 3 格，12 傷害（護盾擋不住）",
              "tip_en": "grab them (1.3) and throw them 3 that way: 12, shields don't help"},
    "giant": {"zh": "巨人化", "en": "GIANT", "cd": 14.0, "tip": "5 秒內身體變大，受到的傷害只剩 6 成",
              "tip_en": "5 s: you grow, damage to you x0.6"},
})
CLASS_MOVES = {     # each class's own five skills on the SAME five gestures, each a different KIND of thing:
    #            push (wave)   fist up (shield)  fist down (quake)   fist swipe (dash)   open hand up (heal)
    # knight:    flies (weapon) blocks           ground around you   dash                heal
    "ninja": {"wave": "hook", "shield": "decoy", "quake": "smoke", "dash": "shadow", "heal": "haste"},
    #            pulls them     a log, behind    slows them          behind them         walk faster
    "samurai": {"wave": "iaido", "shield": "counter", "quake": "break", "dash": "knife", "heal": "focus"},
    #            cut through    cut back         breaks guards       3 throwing knives   cuts stronger
    "heavy": {"wave": "shove", "shield": "thorns", "quake": "launch", "dash": "throw", "heal": "giant"},
    #            knocks away    hurts who hits   throws them up      grab and throw      takes less
    "mage": MAGE_MOVES,
    #            meteor later   soaks damage     lightning in a row  teleport            takes their HP
}
# each class fires its five skills with its own left-hand gestures: (hand shape, motion)
# shapes: open (palm), fist, point (only the index finger up), v (index + middle up)
# motions: fwd (pushed toward the enemy), back (pulled back toward you), side (swiped left or right: that way),
#          up (raised), down (slammed down)
_KNIGHT_GESTURES = {"wave": ("open", "fwd"), "shield": ("fist", "up"), "quake": ("fist", "down"),
                    "dash": ("fist", "side"), "heal": ("open", "up")}
CLASS_GESTURES = {c: _KNIGHT_GESTURES for c in ("knight", "ninja", "samurai", "heavy", "mage")}   # the same hand moves
USE_SIGNS = False           # ☝ / ✌ left-hand signs (not used now: every class uses the same five gestures)
SHAPE_NAMES = {"open": ("張開", "open hand"), "fist": ("握拳", "fist"), "point": ("只伸食指", "index finger up"),
               "v": ("比 YA（食指＋中指）", "V sign")}
MOTION_NAMES = {"fwd": ("往對手推", "pushed toward them"), "back": ("往自己拉回", "pulled back to you"),
                "side": ("往左或往右快揮", "swiped left / right"), "up": ("往上舉", "raised up"), "down": ("往下砸", "slammed down")}


SHAPE_SHORT = {"open": "張開", "fist": "握拳", "point": "食指", "v": "比YA"}
MOTION_SHORT = {"fwd": "推", "back": "拉回", "side": "左右揮", "up": "舉", "down": "砸"}


def gesture_of(cls, slot):
    return CLASS_GESTURES.get(cls, CLASS_GESTURES["knight"])[slot]


def gesture_name(cls, slot, zh=True, short=False):
    """How to fire this skill, in words: 'left hand ✌ V sign, raised up'."""
    shape, motion = gesture_of(cls, slot)
    if zh:
        return f"{SHAPE_SHORT[shape]}{MOTION_SHORT[motion]}" if short else \
            f"左手{SHAPE_NAMES[shape][0]}{MOTION_NAMES[motion][0]}"
    return f"{SHAPE_NAMES[shape][1]} {MOTION_NAMES[motion][1]}" if short else \
        f"Left {SHAPE_NAMES[shape][1]}, {MOTION_NAMES[motion][1]}"


CLASS_SKILLS = {m for ms in CLASS_MOVES.values() for m in ms.values()} - set(PROJECTILES)   # (cast(); not the flying ones)
DECOY_TIME, DECOY_BEHIND = 2.5, 0.9      # ninja DECOY: works this long; you appear this far behind them
HOOK_RANGE, HOOK_DMG, HOOK_HOLD = 4.5, 3, 0.3   # ninja HOOK
BREAK_RANGE, BREAK_DMG = 1.4, 13         # samurai BREAK (x1.15 = 15)
SHEATHE_TIME, SHEATHE_BONUS = 0.8, 2.0   # samurai SHEATHE: can't move this long; the next cut (within 4 s) x this
SHOVE_RANGE, SHOVE_PUSH, SHOVE_DMG = 1.8, 3.5, 5   # heavy SHOVE (x1.2 = 6)
THORNS_TIME, THORNS_DMG = 3.5, 6         # heavy THORNS
LAUNCH_R, LAUNCH_DMG, LAUNCH_UP = 3.5, 6, 1.5   # heavy LAUNCH: range, damage (x1.2 = 7), how high
THROW_REACH, THROW_DIST, THROW_DMG = 1.3, 3.0, 10   # heavy THROW (x1.2 = 12)
GIANT_TIME, GIANT_GUARD, GIANT_SIZE = 5.0, 0.6, 1.3   # heavy GIANT
SMOKE_TIME, SMOKE_R, SMOKE_SLOW = 3.0, 1.6, 0.5   # ninja SMOKE: how long, how wide, their walking speed in it
HASTE_TIME, HASTE_MULT = 5.0, 1.6        # ninja HASTE
IAIDO_DIST, IAIDO_DMG = 2.5, 12          # samurai IAIDO
COUNTER_TIME, COUNTER_DMG = 1.0, 10      # samurai COUNTER
FOCUS_TIME, FOCUS_MULT = 6.0, 1.3       # samurai FOCUS: cuts x1.3 for 6 s


def move_of(p, slot):
    """What this player's WAVE / SHIELD / QUAKE gesture does with their weapon (DASH / HEAL: the same for all).
    The ninja, samurai, heavy and mage have five skills of their own instead (CLASS_MOVES)."""
    cls = getattr(p, "cls", "knight")
    if cls in CLASS_MOVES:
        return CLASS_MOVES[cls].get(slot, slot)
    return WEAPON_MOVES.get(getattr(p, "weapon", "longsword"), WEAPON_MOVES["longsword"]).get(slot, slot)


def skill_cooldown(p, slot):
    return MOVES[move_of(p, slot)]["cd"]


def skill_label(p, slot):
    """The name on the HUD for this player's skill slot (WAVE / FIRE / LASER ...)."""
    return MOVES[move_of(p, slot)]["en"]
JUMP_HEIGHT = 1.05          # a jump goes 1 unit up (just onto a surface 1 unit higher; the double jump: 1 more)
JUMP_GRAVITY = 20.0         # units per second per second
LEAP_SPEED = 3.5            # a jump flicked up-right / up-left carries you this fast that way (units / s) until you land:
                            # about 2.3 units further (on top of any walking)
JUMP_RISE_SPEED = math.sqrt(2 * JUMP_GRAVITY * JUMP_HEIGHT)   # about 6.5 units per second, 0.65 s in the air

# ---------------- the traps (MAPS "traps": each map mixes a few) ----------------
TRAPS = True                # False: no traps at all
TRAP_ON = {"pads": True, "lift": True, "boulder": True, "erupt": True,   # switch one kind of trap off: False
           "spikes": True, "pillar": True, "wind": True, "rocks": True}
PAD_W = 0.7                 # jump pads (MAPS "pads"): this wide; stand on one and it throws you this high (a jump goes 1)
PAD_HEIGHT = 2.6
PAD_SPEED = math.sqrt(2 * JUMP_GRAVITY * PAD_HEIGHT)
PAD_HOLD = 1.0              # ... but only after standing on it this long (it fills up meanwhile; step off and it starts again)
LIFT_RISE = 1.2             # SKY: the middle platform goes up this much and back down (whoever stands on it rides) ...
LIFT_PERIOD = 7.0           # ... once every this many seconds
BOULDER_EVERY = 12.0        # HILL: a big stone rolls across the map every 12 s (from the left, then from the right ...)
BOULDER_WARN = 1.5          # ... dust and arrows at the side it comes from, this long before
BOULDER_SPEED = 5.0         # units / s (fast: it's under you only a moment, so a jump clears it)
BOULDER_R = 0.32            # 0.64 tall: jump over it (a dash or the shield also save you)
BOULDER_DMG = 10
BOULDER_PUSH = 0.8          # ... and it shoves you this far its way
ERUPT_EVERY = 7.0           # LAVA: a lava pool erupts every 7 s, the two take turns ...
ERUPT_WARN = 1.4            # ... it bubbles and glows this long before ...
ERUPT_TIME = 1.0            # ... then a column of fire this long ...
ERUPT_H = 3.2               # ... this high: don't be over that pool then
ERUPT_DMG = 8
SPIKE_EVERY = 8.0           # ARENA floor spikes: every 8 s one spot (they take turns) ...
SPIKE_WARN = 1.2            # ... glows red and rattles this long before ...
SPIKE_TIME = 0.9            # ... then the spikes are up this long ...
SPIKE_H = 0.6               # ... this tall: jump over them (a dash or the shield also save you)
SPIKE_DMG = 6
PILLAR_EVERY = 14.0         # ARENA stone pillars: every 14 s one falls over (they take turns; the 1st at 19 s) ...
PILLAR_PHASE = 5.0
PILLAR_WARN = 1.6           # ... it shakes and the floor where it will land turns red this long before ...
PILLAR_FALL = 0.6           # ... it takes this long to fall ...
PILLAR_LIE = 1.2            # ... lies there this long, then sinks into the floor and a new one rises (this long)
PILLAR_BACK = 1.2
PILLAR_H = 2.0              # it lands 2 units long its way (standing behind it is safe); street lamp: twice a player
PILLAR_W = 0.4
PILLAR_DMG = 10
WIND_EVERY = 10.0           # SKY wind: every 10 s (the 1st at 13 s; from the left, then from the right ...) ...
WIND_PHASE = 3.0
WIND_WARN = 1.5             # ... a few streaks and arrows first ...
WIND_TIME = 3.0             # ... then it blows this long ...
WIND_SPEED = 1.6            # ... pushing everyone this fast (units / s; you can still walk against it)
ROCK_COUNT = 3              # HILL falling rocks / LAVA lava bombs (MAPS "rocks" says how often): 3 at a time,
ROCK_GAP = 0.35             # ... one after another: one where 1P stands, one where 2P stands, one anywhere ...
ROCK_WARN = 1.3             # ... its shadow (and a ring) shows where it lands this long before ...
ROCK_FALL = 0.45            # ... for the last 0.45 s you see it falling (from the top of the screen)
ROCK_TOP = 6.0
ROCK_R = 0.26
ROCK_DMG = 7
LEVELS = True               # False: the maps without their extra platforms up high (MAPS "levels")


MAPS = [
    {"name": "街頭", "en": "STREET", "start": (3.0, 8.0), "scene": "street",
     "traps": {"pads": [(2.5, 0.0), (5.5, 0.0), (8.5, 0.0)],         # jump pads: (its middle, the ground it's on)
               # (no floor spikes and no falling street lamps any more)
               "lift": True},                                        # the moving platforms move
     "desc": "兩塊 1 格高的平台（站在底下往上跳就上得去）。彈跳板站 1 秒會彈起，兩端能彈上陽台。高處有平台左右滑動。",
     "desc_en": "Two ledges 1 high (jump up through them from below). Stand on a pad 1 s to fly up: the end ones reach the balconies. A platform slides across up high.",
     "terrain": [],
     "levels": [("platform", 3.55, 4.45, 1.0), ("platform", 6.55, 7.45, 1.0),      # ledges (you fit under them)
                ("platform", 0.2, 1.6, 2.0), ("platform", 9.4, 10.8, 2.0),         # balconies (the pads beside them)
                ("platform", 3.4, 4.6, 2.4, {"dx": 3.0, "period": 9.0})]},         # slides across up high
    {"name": "空中平台", "en": "SKY PLATFORMS", "start": (1.5, 9.5), "scene": "temple",
     "traps": {"lift": True, "pads": [(3.75, 0.0), (7.25, 0.0)], "wind": True},
     "desc": "1、2.3、2.6 格高的平台，中間那塊會升降。彈跳板站 1 秒會彈起，能上 2.3 格的平台。每 10 秒刮一次強風。",
     "desc_en": "Platforms 1, 2.3 and 2.6 high; the middle one rises and falls. Stand on a pad 1 s to fly up onto the 2.3 ones. Wind every 10 s.",
     "terrain": [("platform", 1.0, 3.0, 1.0), ("platform", 4.5, 6.5, 1.0, {"dy": LIFT_RISE, "period": LIFT_PERIOD}),
                 ("platform", 8.0, 10.0, 1.0)],
     "levels": [("platform", 2.0, 2.9, 2.3), ("platform", 8.1, 9.0, 2.3),          # beside the pads (fly up, then step on)
                ("platform", 0.2, 1.0, 2.6), ("platform", 10.0, 10.8, 2.6)]},      # the far corners (a jump from the 2.3 ones)
    {"name": "山丘", "en": "HILL", "start": (0.8, 10.2), "scene": "falls",
     "traps": {"boulder": True, "rocks": {"skin": "rock", "every": 9.0, "phase": 1.5}, "pads": [(1.75, 0.0), (9.25, 0.0)],
               "lift": True},
     "desc": "彈跳板站 1 秒會彈起，能上兩端樹枝。台階上方平台會升降。滾石在地上滾，天上會掉落石。",
     "desc_en": "Stand on a pad 1 s to fly up onto the branches. Two platforms rise and fall over the steps, one more over the high ground. Stones roll, rocks fall.",
     "terrain": [("block", 2.5, 4.5, 0.3), ("block", 4.5, 6.5, 0.6), ("block", 6.5, 8.5, 0.3)],
     "levels": [("platform", 0.2, 0.9, 2.0), ("platform", 10.1, 10.8, 2.0),        # branches beside the jump pads
                ("platform", 4.95, 6.05, 1.8),                                     # over the high ground
                ("platform", 3.0, 3.9, 1.5, {"dy": 1.1, "period": 8.0}),           # up and down over the steps
                ("platform", 7.1, 8.0, 1.5, {"dy": 1.1, "period": 8.0, "phase": 0.5})]},
    {"name": "熔岩", "en": "LAVA", "start": (1.0, 10.0), "scene": "forge",
     "traps": {"erupt": True, "rocks": {"skin": "lava", "every": 14.0, "phase": 3.5}, "pads": [(2.05, 0.0), (8.95, 0.0)], "lift": True},
     "desc": "熔岩池上方的平台會升降（噴發時會燒到）。彈跳板站 1 秒會彈起，能上兩端高台。小心火山彈。",
     "desc_en": "A platform rises and falls over each lava pool (the eruption reaches it). Stand on a pad 1 s to fly up to the end ledges. Lava bombs.",
     "terrain": [("lava", 2.8, 3.9, 0.0), ("lava", 7.1, 8.2, 0.0), ("block", 4.7, 6.3, 0.3),
                 ("platform", 4.5, 6.5, 1.0)],      # (nothing over the lava, no walls beside it: open ground all round)
     "levels": [("platform", 4.9, 6.1, 2.2),                                       # up high in the middle
                ("platform", 0.2, 1.2, 1.8), ("platform", 9.8, 10.8, 1.8),         # ledges at the ends (the pads beside)
                ("platform", 2.95, 3.85, 1.2, {"dy": 1.2, "period": 6.0}),         # over the lava pools, up and down
                ("platform", 7.15, 8.05, 1.2, {"dy": 1.2, "period": 6.0, "phase": 0.5})]},     # (step off onto the middle)
]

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


THEMES = {        # art styles (T in the game). Colours are BGR. 1P stays yellow and 2P blue in every style.
    "classic": {"zh": "經典", "en": "CLASSIC", "ink": (225, 235, 245), "head_fill": (20, 18, 30), "head_shadow": True,
                "body": 1.0, "glow": False,
                "block": (72, 62, 92), "block_line": (58, 50, 76), "block_edge": (120, 104, 150), "block_top": (185, 170, 215),
                "plat": (98, 82, 132), "plat_top": (210, 198, 240), "plat_end": (190, 170, 255),
                "lava": (20, 75, 230), "lava_top": (90, 205, 255), "bubble": (60, 170, 255),
                "shadow": (18, 18, 28), "edge": (90, 75, 120), "panel": (22, 16, 30)},
    "neon": {"zh": "霓虹", "en": "NEON", "ink": (255, 250, 245), "head_fill": (12, 4, 16), "head_shadow": False,
             "body": 0.8, "glow": True,
             "block": (26, 8, 30), "block_line": (70, 20, 80), "block_edge": (255, 220, 40), "block_top": (255, 255, 140),
             "plat": (40, 10, 44), "plat_top": (255, 90, 255), "plat_end": (255, 255, 60),
             "lava": (60, 20, 255), "lava_top": (170, 120, 255), "bubble": (200, 150, 255),
             "shadow": (60, 0, 70), "edge": (255, 40, 200), "panel": (10, 4, 14)},
    "ink": {"zh": "水墨", "en": "INK", "ink": (30, 30, 36), "head_fill": (212, 226, 234), "head_shadow": False,
            "body": 1.15, "glow": False,
            "block": (128, 132, 136), "block_line": (100, 104, 108), "block_edge": (45, 45, 50), "block_top": (25, 25, 30),
            "plat": (70, 96, 122), "plat_top": (32, 42, 52), "plat_end": (45, 45, 190),
            "lava": (45, 65, 200), "lava_top": (70, 120, 235), "bubble": (95, 150, 240),
            "shadow": (150, 158, 164), "edge": (120, 124, 130), "panel": (58, 58, 64)},
    "sunset": {"zh": "夕陽剪影", "en": "SUNSET", "ink": (28, 12, 32), "head_fill": (28, 12, 32), "head_shadow": False,
               "body": 1.6, "glow": False,
               "block": (30, 13, 34), "block_line": (30, 13, 34), "block_edge": (30, 13, 34), "block_top": (90, 155, 255),
               "plat": (30, 13, 34), "plat_top": (90, 155, 255), "plat_end": (70, 120, 255),
               "lava": (30, 60, 235), "lava_top": (90, 185, 255), "bubble": (120, 215, 255),
               "shadow": (22, 8, 26), "edge": (50, 25, 60), "panel": (30, 13, 34)},
}
THEME_ORDER = ("classic", "neon", "ink", "sunset")
THEME = dict(THEMES["classic"], name="classic")


def set_theme(name):
    """Switch the art style (the background must be made again: make_background)."""
    THEME.clear()
    THEME.update(THEMES.get(name, THEMES["classic"]), name=name if name in THEMES else "classic")


def _gradient(height, width, stops):
    """A top-to-bottom colour gradient. stops = [(0..1, BGR), ...]."""
    ys = np.linspace(0.0, 1.0, height)
    col = np.zeros((height, 3), np.float32)
    for c in range(3):
        col[:, c] = np.interp(ys, [s for s, _ in stops], [rgb[c] for _, rgb in stops])
    return np.repeat(col[:, None, :], width, axis=1).astype(np.uint8)


def _ridge(width, base, amp, seed, waves=4):
    """A wavy hill / mountain line: y for every x."""
    rnd = np.random.default_rng(seed)
    xs = np.arange(width) / width
    y = np.full(width, float(base))
    for k in range(1, waves + 1):
        y += amp / k * np.sin(xs * math.pi * (k * 1.7 + rnd.random()) + rnd.random() * 6.28)
    return y


def _fill_below(frame, ys, color, until=None):
    h, w = frame.shape[:2]
    pts = [(x, int(ys[x])) for x in range(0, w, 4)] + [(w - 1, int(ys[-1])), (w - 1, until or h), (0, until or h)]
    cv2.fillPoly(frame, [np.array(pts, np.int32)], color)


def make_themed_background(width, height):
    """The background for the neon / ink / sunset styles (None = the classic one)."""
    name, W, H = THEME["name"], width, height
    floor_y = int(H * .82)
    s = H / 480
    if name == "neon":
        frame = _gradient(H, W, [(0, (14, 4, 18)), (0.6, (40, 8, 46)), (1, (10, 2, 14))])
        rnd = np.random.default_rng(3)
        for _ in range(int(W * H / 9000)):                                  # stars
            x, y = int(rnd.random() * W), int(rnd.random() * H * 0.6)
            cv2.circle(frame, (x, y), 1, (200, 200, 255) if rnd.random() < .5 else (255, 230, 200), -1)
        tile = max(12, int(24 * s))
        for i in range(0, W, tile * 3):                                     # outlined skyline
            bh = int(H * (0.12 + ((i // max(1, tile * 3)) * 7 % 5) * 0.03))
            cv2.rectangle(frame, (i, floor_y - bh), (i + tile * 2, floor_y), (30, 6, 36), -1)
            cv2.rectangle(frame, (i, floor_y - bh), (i + tile * 2, floor_y), (180, 40, 160), max(1, int(s)))
        cv2.rectangle(frame, (0, floor_y), (W, H), (12, 2, 16), -1)
        for x in range(-W, W * 2, tile * 3):                                # glowing floor grid
            cv2.line(frame, (W // 2, floor_y), (x, H), (150, 30, 140), max(1, int(s)))
        y, gap = floor_y, max(3, int(4 * s))
        while y < H:
            cv2.line(frame, (0, y), (W, y), (150, 30, 140), max(1, int(s)))
            gap = int(gap * 1.45) + 1
            y += gap
        cv2.line(frame, (0, floor_y), (W, floor_y), (255, 120, 255), max(2, int(3 * s)))
        return frame
    if name == "ink":
        frame = _gradient(H, W, [(0, (45, 45, 50)), (0.13, (70, 70, 76)), (0.22, (212, 226, 234)), (1, (212, 226, 234))])   # paper, dark top for the HUD
        noise = np.random.default_rng(5).normal(0, 4, (H, W, 1)).astype(np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        cv2.circle(frame, (int(W * 0.78), int(H * 0.30)), int(H * 0.06), (60, 60, 185), -1)   # red sun
        for k, (base, amp, col) in enumerate(((0.52, 0.10, (178, 186, 190)), (0.62, 0.08, (140, 148, 152)), (0.72, 0.06, (100, 106, 110)))):
            layer = frame.copy()
            _fill_below(layer, _ridge(W, H * base, H * amp, 10 + k), col)
            layer = cv2.GaussianBlur(layer, (0, 0), max(1.0, 3.0 * s * (3 - k)))   # ink wash
            frame = cv2.addWeighted(frame, 0.25, layer, 0.75, 0)
        cv2.rectangle(frame, (0, floor_y), (W, H), (48, 48, 54), -1)       # dark ink ground (the HUD text below is white)
        rnd = np.random.default_rng(7)
        for _ in range(40):                                                 # brush strokes
            y = int(floor_y + rnd.random() * (H - floor_y))
            x = int(rnd.random() * W)
            cv2.line(frame, (x, y), (x + int(rnd.random() * W * 0.2), y + int(rnd.random() * 3)), (70, 70, 76), max(1, int(2 * s)))
        cv2.line(frame, (0, floor_y), (W, floor_y), (25, 25, 30), max(2, int(4 * s)))
        return frame
    if name == "sunset":
        frame = _gradient(H, W, [(0, (70, 22, 60)), (0.4, (95, 70, 205)), (0.75, (110, 165, 255)), (1, (120, 190, 255))])
        cv2.circle(frame, (W // 2, int(H * 0.66)), int(H * 0.16), (150, 220, 255), -1)          # the sun
        glow = np.zeros_like(frame)
        cv2.circle(glow, (W // 2, int(H * 0.66)), int(H * 0.24), (60, 120, 160), -1)
        frame = cv2.add(frame, cv2.GaussianBlur(glow, (0, 0), H * 0.05))
        _fill_below(frame, _ridge(W, H * 0.70, H * 0.05, 21), (60, 28, 70))  # far hills
        _fill_below(frame, _ridge(W, H * 0.77, H * 0.03, 22), (40, 18, 48))  # near hills
        cv2.rectangle(frame, (0, floor_y), (W, H), (20, 8, 24), -1)
        cv2.line(frame, (0, floor_y), (W, floor_y), (90, 155, 255), max(1, int(2 * s)))   # rim of light
        return frame
    return None


def make_background(width: int, height: int):
    custom = load_custom_background(width, height) if THEME["name"] == "classic" else None   # background.png: classic style only
    if custom is not None:
        return custom
    themed = make_themed_background(width, height)
    if themed is not None:
        return themed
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


def hand_sign(lm):
    """'point' (only the index finger stretched), 'v' (index + middle stretched) or None."""
    wrist = lm[0]

    def dist(a, b):
        return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)

    ext = [dist(lm[t], wrist) > SIGN_OPEN * dist(lm[k], wrist) for t, k in ((8, 5), (12, 9), (16, 13), (20, 17))]
    cur = [dist(lm[t], wrist) < SIGN_CURL * dist(lm[k], wrist) for t, k in ((8, 5), (12, 9), (16, 13), (20, 17))]
    if ext[0] and cur[1] and cur[2] and cur[3]:
        return "point"
    if ext[0] and ext[1] and cur[2] and cur[3]:
        return "v"
    return None


def see_hand_shape(slot, lm, now, signs=True):
    """Update when this hand was last seen open / as a fist / as ☝ / as ✌ (signs: the left hand only)."""
    sign = hand_sign(lm) if signs and USE_SIGNS else None
    if sign == "point":
        slot.point_seen = now
    elif sign == "v":
        slot.v_seen = now
    elif hand_is_open(lm):
        slot.open_seen = now
    elif hand_is_fist(lm):
        slot.fist_seen = now
    return sign


def hand_shape(slot, now):
    """'open', 'fist', 'point', 'v' or None, from whichever shape was seen last (and recently enough)."""
    seen = max((slot.open_seen, "open"), (slot.fist_seen, "fist"), (getattr(slot, "point_seen", -10.0), "point"),
               (getattr(slot, "v_seen", -10.0), "v"))
    keep = OPEN_KEEP if seen[1] == "open" else FIST_KEEP
    return seen[1] if now - seen[0] < keep else None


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


def _palm_turn(lm, a, b):
    """(wrist -> point a) x (wrist -> point b), -1..1, in the camera picture (not mirrored; it is 4:3)."""
    ax, ay = (lm[a].x - lm[0].x) * 4 / 3, lm[a].y - lm[0].y
    bx, by = (lm[b].x - lm[0].x) * 4 / 3, lm[b].y - lm[0].y
    n = math.hypot(ax, ay) * math.hypot(bx, by)
    return 0.0 if n < 1e-9 else (ax * by - ay * bx) / n


def thumb_hand(lm):
    """Which hand this is from where its thumb is (THUMB_RULE): 'right' (thumb on the left on the screen),
    'left' (thumb on the right), or None: can't tell (edge-on, a fist, or the thumb and the knuckles disagree)."""
    if not THUMB_RULE or hand_is_fist(lm):
        return None
    knuckles = _palm_turn(lm, 5, 17)            # index knuckle -> little-finger knuckle (same as hand_side)
    thumb = _palm_turn(lm, 2, 17)               # the thumb's own knuckle -> little-finger knuckle
    if knuckles < -THUMB_MIN and thumb < -THUMB_MIN / 2:
        return "right"
    if knuckles > THUMB_MIN and thumb > THUMB_MIN / 2:
        return "left"
    return None


SWING_ARCS = {"normal": (-135, 40), "jump": (-170, 80), "low": (-15, 70)}   # sword angle from -> to (degrees)
SWING_FAST = 0.13           # a slash: the sword goes through its arc in 0.13 s (fast at first, slowing down) ...
SWING_BACK = 0.22           # ... then comes back to the guard in 0.22 s (no jumps at the start or the end)
GUARD_DEG = -65             # the sword angle when not slashing


def swing_pose(phase, kind):
    """(sword angle in degrees, how much of the arc is done 0..1, how strong the trail is 0..1)
    at `phase` seconds into a slash (ATTACK_SECONDS long; slower / faster weapons scale it)."""
    a0, a1 = SWING_ARCS.get(kind, SWING_ARCS["normal"])
    phase = max(0.0, phase)
    if phase < SWING_FAST:
        x = phase / SWING_FAST
        k = 1.0 - (1.0 - x) ** 3
        return a0 + (a1 - a0) * k, k, 1.0
    b = min(1.0, (phase - SWING_FAST) / SWING_BACK)
    return a1 + (GUARD_DEG - a1) * b * b * (3.0 - 2.0 * b), 1.0, max(0.0, 1.0 - 2.5 * b)


def swing_lunge(phase):
    """How far the body leans into a slash (0..1): out and back again by the time the sword is back."""
    return math.sin(math.pi * min(1.0, max(0.0, phase) / (SWING_FAST + SWING_BACK)))


def draw_stick_fighter(frame, x, ground_y, scale, phase, attacking, facing=1, crouch=0.0,
                       airborne=False, accent=P1_ACCENT, flash=False, kind="normal", _glow=False, weapon="longsword",
                       cls="knight") -> None:
    """Draw one fighter. facing +1 looks right, -1 looks left. crouch 0 standing ~ 1 ducking.
    Colours and line width come from the art style (THEME); the neon style draws a glow under it first."""
    if THEME["glow"] and not _glow:
        draw_stick_fighter(frame, x, ground_y, scale, phase, attacking, facing, crouch, airborne, accent, flash, kind,
                           _glow=True, weapon=weapon, cls=cls)
    f = 1 if facing >= 0 else -1
    ink = (90, 90, 255) if flash else THEME["ink"]
    acc = (80, 80, 255) if flash else accent
    if _glow:
        ink = acc = tuple(int(c * 0.45) for c in acc)
    body = max(2, int(7 * scale * THEME["body"] * (2.8 if _glow else 1.0) * {"heavy": 1.5, "ninja": 0.85}.get(cls, 1.0)))
    sy = scale * (1.0 - 0.38 * crouch)          # ducking squashes the body

    lunge = int(18 * scale * swing_lunge(phase)) if attacking else 0
    x += f * lunge
    run, rph = run_pose(0.0, False, airborne, crouch)
    if attacking:
        run *= 0.5
    swing = math.sin(rph) * (0.6 + 0.6 * run) if run > 0 else 0.0
    bob = int(7 * scale * run * abs(math.sin(rph)))
    lean = f * int(11 * scale * run)
    head_r = max(4, int(22 * scale))
    head = (x + lean, ground_y - int(190 * sy) - bob)
    if not _glow:
        off = (4 * f, 5) if THEME["head_shadow"] else (0, 0)
        cv2.circle(frame, (head[0] + off[0], head[1] + off[1]), head_r, THEME["head_fill"], -1)
    cv2.circle(frame, head, head_r, ink, body)
    ex0, ex1 = head[0] + f * int(7 * scale), head[0] + f * int(11 * scale)
    cv2.rectangle(frame, (min(ex0, ex1), head[1] - int(3 * scale)), (max(ex0, ex1), head[1] + int(2 * scale)), acc, -1)
    look = CLASS_LOOKS.get(cls)
    if look and not _glow:                      # the other characters: their headgear on the stick figure too
        k = 1.0 if THEME["name"] == "classic" else 0.4
        _class_head(frame, cls, head, head_r, f, scale * 0.95, _mix(THEME["head_fill"], look["armor"], k),
                    _mix(THEME["head_fill"], look["armor_dark"], k), acc, ink, max(1, body // 2), time.monotonic())

    shoulder = (x + lean, ground_y - int(155 * sy) - bob)
    hip = (x + lean // 3, ground_y - int(82 * sy) - bob)
    cv2.line(frame, shoulder, hip, ink, body)
    cv2.rectangle(frame, (shoulder[0] - int(17 * scale), shoulder[1] - int(5 * scale)),
                  (shoulder[0] + int(17 * scale), shoulder[1] + int(5 * scale)), acc, -1)
    cv2.rectangle(frame, (hip[0] - int(14 * scale), hip[1] - int(6 * scale)),
                  (hip[0] + int(14 * scale), hip[1] + int(6 * scale)), ink, -1)

    spread = 1.0 + 0.45 * crouch                # wider stance when ducking
    lift = int(26 * scale) if airborne else 0   # legs tucked in the air
    kneel = 9 + 14 * run
    up_b = int(kneel * scale * max(0.0, -swing))
    up_f = int(kneel * scale * max(0.0, swing))
    back_knee = (x - f * int((25 - 14 * swing) * scale * spread), ground_y - int(40 * sy) - lift - up_b - bob // 2)
    front_knee = (x + f * int((32 + 14 * swing) * scale * spread), ground_y - int(42 * sy) - lift - up_f - bob // 2)
    cv2.line(frame, hip, back_knee, ink, body)
    cv2.line(frame, back_knee, (x - f * int((49 - 30 * swing) * scale * spread), ground_y - lift // 2 - up_b), ink, body)
    cv2.line(frame, hip, front_knee, ink, body)
    cv2.line(frame, front_knee, (x + f * int((55 + 30 * swing) * scale * spread), ground_y - lift // 2 - up_f), ink, body)

    arm = int(16 * scale * run * math.sin(rph))
    elbow = (x + lean + f * int(28 * scale) - f * arm, ground_y - int(120 * sy) - bob)
    guard_hand = (x + lean + f * int(47 * scale) - f * int(arm * 1.4), ground_y - int(130 * sy) - bob + abs(arm) // 3)
    cv2.line(frame, shoulder, elbow, ink, body)
    cv2.line(frame, elbow, guard_hand, ink, body)
    sword_shoulder = (x + lean + f * int(4 * scale), ground_y - int(153 * sy) - bob)
    hilt = (x + lean + f * int(40 * scale) + f * arm // 3, ground_y - int(140 * sy) - bob)
    blade_length = int(140 * scale * WEAPONS.get(weapon, WEAPONS["longsword"])["blade"])
    if attacking:
        deg, done, strong = swing_pose(phase, kind)
        angle = math.radians(deg)
        a0, a1 = SWING_ARCS.get(kind, SWING_ARCS["normal"])
        if strong > 0:                          # the path the sword tip has swept (fading once the swing is done)
            arc = [(hilt[0] + f * int(blade_length * math.cos(math.radians(a0 + (a1 - a0) * done * k / 12))),
                    hilt[1] + int(blade_length * math.sin(math.radians(a0 + (a1 - a0) * done * k / 12))))
                   for k in range(13)]
            if FX_ON and not _glow:             # a glowing crescent in the weapon's style
                draw_swing_fx(frame, hilt, f, blade_length, a0, a1, done, strong, weapon, acc, scale, time.monotonic(), cls)
            else:
                trail = weapon_trail(weapon, acc) if kind == "normal" else acc
                cv2.polylines(frame, [np.array(arc, np.int32)], False, trail,
                              max(2, int((5 if kind != "normal" else 3) * scale * strong)))
    else:
        angle = math.radians(GUARD_DEG)
    sheathed = FIGHTER.get("sheathed") and cls != "mage"
    if sheathed:                                # SHEATHE: the hand on the grip at the hip
        hilt = sheath_hilt(x, ground_y, f, scale, sy)
        angle = math.radians(SHEATH_DEG)
    tip = (hilt[0] + f * int(blade_length * math.cos(angle)), hilt[1] + int(blade_length * math.sin(angle)))
    cv2.line(frame, sword_shoulder, hilt, ink, body)
    if _glow:                                   # (neon: just a glow under the sword)
        cv2.line(frame, hilt, tip, acc, max(3, int(13 * scale)))
        return
    pal = KNIGHT_PALETTES.get(THEME["name"], KNIGHT_PALETTES["classic"])
    if sheathed:
        draw_sheathed(frame, hilt, f, blade_length, scale, acc, pal["outline"] or acc)
        cv2.line(frame, sword_shoulder, hilt, ink, body)
    else:
        draw_weapon(frame, hilt, angle, f, blade_length, scale, acc, pal["outline"] or acc, weapon, cls=cls)
    cv2.circle(frame, hilt, max(2, int(7 * scale)), (75, 65, 100), -1)


FIGHTER = {"style": "knight"}   # how the fighters look: "knight" or "stick" (S window: 角色)
RUN_ANIM = True             # running: legs striding, arms swinging, the body bobbing and leaning in (False: as before)
RUN_FULL = 3.0              # ... at this speed (units / s) the full run; slower = a walk


def run_pose(stride, moving, airborne, crouch):
    """The running pose now: (amount 0..1, leg phase in radians). FIGHTER["run"] (set by the game each frame from
    how fast the fighter really moves) wins; else the old walk from stride / moving (menus)."""
    r = FIGHTER.get("run")
    if r is not None:
        amt, ph = r
    else:
        amt, ph = (0.6 if moving else 0.0), stride * 4.5
    if airborne or crouch >= 0.3 or not RUN_ANIM and r is not None:
        amt = 0.0
    return amt, ph
FIGHTER_STYLES = ("stick", "knight")
FIGHTER_NAMES = {"stick": ("火柴人", "STICK"), "knight": ("盔甲", "ARMOUR")}
KNIGHT_PALETTES = {    # per art style (BGR): armour, darker armour, outline, cloth / boots, blade. Team colour = accent.
    "classic": {"armor": (200, 196, 190), "armor_dark": (140, 132, 128), "outline": (38, 28, 34), "cloth": (50, 72, 105),
                "blade": (242, 246, 250)},
    "neon": {"armor": (70, 22, 78), "armor_dark": (44, 12, 52), "outline": None, "cloth": (30, 8, 36), "blade": (255, 255, 225)},
    "ink": {"armor": (228, 234, 238), "armor_dark": (168, 174, 180), "outline": (28, 28, 34), "cloth": (60, 60, 66),
            "blade": (250, 250, 250)},
    "sunset": {"armor": (28, 12, 32), "armor_dark": (28, 12, 32), "outline": (28, 12, 32), "cloth": (28, 12, 32),
               "blade": (60, 40, 70)},
}


def _limb(frame, a, b, width, fill, outline):
    """A thick, rounded, outlined limb from a to b."""
    o = max(1, width // 6)
    cv2.line(frame, a, b, outline, width + 2 * o, cv2.LINE_AA)
    cv2.line(frame, a, b, fill, width, cv2.LINE_AA)


def _shape(frame, pts, fill, outline, width):
    poly = np.array(pts, np.int32)
    cv2.fillPoly(frame, [poly], fill, cv2.LINE_AA)
    cv2.polylines(frame, [poly], True, outline, width, cv2.LINE_AA)


def weapon_trail(weapon, accent):
    """Colour of the line the sword tip leaves when slashing."""
    return {"longsword": (255, 255, 255), "katana": (255, 255, 255), "flame": (40, 150, 255),
            "frost": (255, 232, 185)}.get(weapon, accent)


def draw_knife(frame, cx, cy, d, U, fs, accent, outline=(40, 36, 48)):
    """A throwing knife (kunai) flying point first: steel leaf blade, wrapped grip, ring at the end, a streak behind.
    (cx, cy) = the middle of the knife, d = +1 flying right / -1 left."""
    k = 1.15 * U

    def at(x, y):
        return (int(cx + d * x * k), int(cy + y * k))
    for i, (a, b) in enumerate(((0.75, 0.30), (0.62, 0.30), (0.48, 0.30))):      # speed streak (the owner's colour)
        y = (i - 1) * 0.035
        cv2.line(frame, at(-a, y), at(-b, y), tuple(int(c * (0.35 + 0.2 * i)) for c in accent),
                 max(1, int(2 * fs)), cv2.LINE_AA)
    cv2.line(frame, at(-0.05, 0), at(-0.22, 0), outline, max(3, int(0.075 * k)), cv2.LINE_AA)   # grip
    for x in (-0.09, -0.14, -0.19):                                                 # wrapping
        cv2.line(frame, at(x - 0.015, -0.03), at(x + 0.015, 0.03), accent, max(1, int(2 * fs)), cv2.LINE_AA)
    cv2.circle(frame, at(-0.265, 0), max(2, int(0.045 * k)), (205, 210, 220), max(1, int(2 * fs)), cv2.LINE_AA)  # ring
    blade = np.array([at(0.33, 0), at(0.08, -0.085), at(-0.04, -0.03), at(-0.04, 0.03), at(0.08, 0.085)], np.int32)
    cv2.fillPoly(frame, [blade], (205, 210, 220), cv2.LINE_AA)                     # steel
    cv2.polylines(frame, [blade], True, outline, max(1, int(1.5 * fs)), cv2.LINE_AA)
    cv2.line(frame, at(-0.02, 0), at(0.29, 0), (255, 255, 255), max(1, int(1.5 * fs)), cv2.LINE_AA)   # the edge shining


MAGE_STAFFS = {   # the mage holds a staff, not a sword: same moves, its own look (name zh, name en, orb colour BGR)
    "longsword": ("橡木法杖", "OAK STAFF", (215, 240, 250)),
    "katana": ("疾風短杖", "WIND ROD", (190, 235, 150)),
    "flame": ("火焰法杖", "FIRE STAFF", (40, 130, 255)),
    "frost": ("冰霜法杖", "FROST STAFF", (255, 225, 160)),
    "energy": ("能量法杖", "ENERGY STAFF", (255, 110, 200)),
}


def weapon_name(weapon, cls="knight", en=False):
    """What a weapon is called for this class (the mage's are staffs)."""
    if cls == "mage" and weapon in MAGE_STAFFS:
        return MAGE_STAFFS[weapon][1 if en else 0]
    return WEAPONS.get(weapon, WEAPONS["longsword"])["en" if en else "zh"]


def draw_staff(frame, at, s, accent, outline, weapon, now):
    """A mage's staff along the same line a sword would be (at(t): 0 = the hand, 1 = the tip)."""
    aa = cv2.LINE_AA
    lw = max(1, int(2 * s))
    wood, wood_dk = (45, 85, 125), (30, 55, 85)
    orb_col = MAGE_STAFFS.get(weapon, MAGE_STAFFS["longsword"])[2]
    thin = 0.7 if weapon == "katana" else 1.0
    cv2.line(frame, at(-0.32), at(0.84), outline, max(3, int(9 * s * thin)) + 2 * lw, aa)
    cv2.line(frame, at(-0.32), at(0.84), wood, max(3, int(9 * s * thin)), aa)
    for t in (-0.2, 0.15, 0.5):                                            # wraps along the shaft
        cv2.line(frame, at(t, -5 * s), at(t, 5 * s), wood_dk, max(1, int(3 * s)), aa)
    cv2.line(frame, at(0.62, -5 * s), at(0.62, 5 * s), accent, max(2, int(4 * s)), aa)   # a band in the team colour
    orb = at(0.97)
    r = max(3, int(13 * s))
    pulse = 0.5 + 0.5 * math.sin(now * 5.0)
    if weapon == "katana":                                                 # a crescent holding a small orb
        cv2.ellipse(frame, at(0.93), (int(14 * s), int(14 * s)), 0, 0, 360, wood_dk, max(2, int(4 * s)), aa)
        r = max(3, int(9 * s))
    elif weapon == "frost":                                                # an ice crystal
        pts = [at(0.84, 0), at(0.95, -9 * s), at(1.12, 0), at(0.95, 9 * s)]
        _blend_ellipse(frame, orb, (int((18 + 6 * pulse) * s), int((18 + 6 * pulse) * s)), orb_col, 0.25)
        _shape(frame, pts, orb_col, outline, lw)
        cv2.line(frame, at(0.86), at(1.08), (255, 255, 255), max(1, int(2 * s)), aa)
        return
    elif weapon == "flame":                                                # flames licking up around the orb
        for k in range(3):
            fl = 0.5 + 0.5 * math.sin(now * 12 + k * 2.1)
            _shape(frame, [at(0.9, (k - 1) * 8 * s), at(1.1 + 0.08 * fl, (k - 1) * 5 * s), at(0.95, (k - 1) * 8 * s + 5 * s)],
                   (30, 90 + 60 * k, 255), (30, 60, 200), 1)
    else:                                                                  # a claw of wood around the orb
        for side in (-1, 1):
            cv2.line(frame, at(0.84), at(0.98, side * 12 * s), wood_dk, max(2, int(4 * s)), aa)
    _blend_ellipse(frame, orb, (int((r * 2.0 + 6 * pulse * s)), int((r * 2.0 + 6 * pulse * s))), orb_col, 0.28)
    cv2.circle(frame, orb, r, orb_col, -1, aa)
    cv2.circle(frame, orb, r, outline, lw, aa)
    cv2.circle(frame, (orb[0] - r // 3, orb[1] - r // 3), max(1, r // 3), (255, 255, 255), -1, aa)
    if weapon == "energy":                                                 # a little ring going round it
        a = now * 4.0
        cv2.ellipse(frame, orb, (int(r * 1.8), int(r * 0.6)), math.degrees(a) % 180, 0, 360, orb_col, max(1, int(2 * s)), aa)


SHEATH_DEG = 145            # SHEATHE (samurai): the sword in its scabbard at the hip, pointing back and down this much
                            # (0 = straight ahead, 90 = straight down, 180 = straight back): slanted, not lying flat


def sheath_hilt(x, ground_y, f, s, sy):
    """Where the hand holds the sheathed sword: at the front of the hip."""
    return x + f * int(16 * s), ground_y - int(100 * sy)


def draw_sheathed(frame, hilt, f, length, s, accent, outline, now=None):
    """SHEATHE: the sword in its scabbard, the hand on the grip ready to draw: the scabbard slants back and down from
    the hip (SHEATH_DEG), the grip points forward and up out of it, the guard between; the grip glows (next cut x2)."""
    if now is None:
        now = time.monotonic()
    a = math.radians(SHEATH_DEG)
    dx, dy = f * math.cos(a), math.sin(a)                                # (along the scabbard, from the hand)
    hx, hy = hilt
    lw = max(3, int(11 * s))
    guard = (int(hx - dx * 8 * s), int(hy - dy * 8 * s))
    end = (int(hx + dx * length * 0.95), int(hy + dy * length * 0.95))
    grip = (int(hx - dx * length * 0.26), int(hy - dy * length * 0.26))
    cv2.line(frame, guard, end, (205, 200, 215), lw + max(2, int(4 * s)), cv2.LINE_AA)   # the scabbard: a light edge,
    cv2.line(frame, guard, end, (40, 38, 140), lw, cv2.LINE_AA)                     # dark red lacquer
    cv2.line(frame, (int(hx + dx * length * 0.15), int(hy + dy * length * 0.15)),
             (int(hx + dx * length * 0.22), int(hy + dy * length * 0.22)), accent, max(2, int(4 * s)), cv2.LINE_AA)  # (a band)
    glow = 0.5 + 0.5 * math.sin(now * 12)
    cv2.line(frame, guard, grip, _mix((70, 120, 170), (120, 245, 255), glow), max(2, lw - 2), cv2.LINE_AA)   # the grip
    nx, ny = -dy, dx                                                     # (across: the guard)
    g = int(13 * s)
    cv2.line(frame, (int(guard[0] - nx * g), int(guard[1] - ny * g)), (int(guard[0] + nx * g), int(guard[1] + ny * g)),
             (60, 140, 200), max(2, int(5 * s)), cv2.LINE_AA)


def draw_weapon(frame, hilt, angle, f, length, s, accent, outline, weapon="longsword", now=None, cls="knight"):
    """The sword in a fighter's hand. hilt = where the hand holds it, angle = which way the blade points
    (radians, as the fighter facing right sees it), f = facing (+1 right / -1 left), length = blade (pixels).
    cls "mage": a staff instead."""
    if now is None:
        now = time.monotonic()
    ca, sa = math.cos(angle), math.sin(angle)
    dx, dy = f * ca, sa                         # along the blade (on the screen)
    nx, ny = f * sa, -ca                        # across the blade (toward its back edge)
    hx, hy = hilt

    def at(t, side=0.0):                        # t = 0 at the hand .. 1 at the tip; side = pixels across the blade
        return (int(hx + dx * length * t + nx * side), int(hy + dy * length * t + ny * side))

    if cls == "mage":
        draw_staff(frame, at, s, accent, outline, weapon, now)
        return
    if FX_ON:
        draw_blade_glow(frame, at, weapon, s, now, accent)               # (its light, under the blade)

    lw = max(1, int(2 * s))
    aa = cv2.LINE_AA
    gold, gold_dk, gold_lt = (40, 160, 215), (20, 95, 150), (150, 230, 255)

    def fill(pts, col):
        cv2.fillPoly(frame, [np.array(pts, np.int32)], col, aa)

    def gem(p, r, col):                         # a round gem: dark rim, colour, a white glint
        r = max(2, int(r))
        cv2.circle(frame, p, r + max(1, int(s)), outline, -1, aa)
        cv2.circle(frame, p, r, col, -1, aa)
        cv2.circle(frame, p, max(1, int(r * 0.6)), _mix(col, (255, 255, 255), 0.35), -1, aa)
        cv2.circle(frame, (p[0] - int(r * 0.35), p[1] - int(r * 0.35)), max(1, int(r * 0.3)), (255, 255, 255), -1, aa)

    def grip(t0, t1, w, base, wrap, n):         # a wrapped grip: base colour with diagonal wraps
        _limb(frame, at(t0), at(t1), max(3, int(w * s)), base, outline)
        for k in range(n):
            t = t0 + (t1 - t0) * (k + 0.5) / n
            cv2.line(frame, at(t - 0.018, -w * 0.45 * s), at(t + 0.018, w * 0.45 * s), wrap, max(1, int(1.6 * s)), aa)

    def guard_wings(t, reach, sweep, thick, col, dk, edge):  # a crossguard swept toward the blade, both sides
        for side in (-1, 1):
            pts = [at(t - 0.02, side * 3 * s), at(t + 0.035, side * 4 * s),
                   at(t + 0.035 + sweep * 0.5, side * reach * 0.7 * s), at(t + sweep, side * reach * s),
                   at(t + sweep * 0.2, side * reach * 0.82 * s), at(t - 0.03, side * thick * s)]
            _shape(frame, pts, col, outline, lw)
            fill([at(t - 0.02, side * 3 * s), at(t + 0.035 + sweep * 0.5, side * reach * 0.7 * s),
                  at(t + sweep, side * reach * s), at(t + sweep * 0.2, side * reach * 0.82 * s),
                  at(t - 0.03, side * thick * s)], dk)
            cv2.line(frame, at(t + 0.03, side * 4.5 * s), at(t + sweep * 0.9, side * reach * 0.95 * s), edge,
                     max(1, int(1.4 * s)), aa)

    if weapon == "katana":                      # curved blade: dark spine, bright wavy edge, black-gold mounts
        sori = 10 * s                           # the curve

        def c(t, side=0.0):
            return at(t, side + sori * t * t)
        grip(-0.26, -0.02, 8, (25, 22, 30), (40, 40, 150), 6)              # black grip, crimson wrap
        cv2.circle(frame, at(-0.27), max(2, int(4.5 * s)), gold, -1, aa)   # kashira (end cap)
        ts = [0.04 + 0.08 * k for k in range(12)]
        back = [c(t, 4.6 * s * (1 - 0.45 * t)) for t in ts]
        front = [c(t, -3.8 * s * (1 - 0.45 * t)) for t in ts]
        tip = c(1.03, -1.5 * s)
        _shape(frame, back + [tip] + front[::-1], (70, 66, 74), outline, lw)          # the dark spine steel
        hamon = [c(t, -0.4 * s + math.sin(t * 30) * 1.3 * s) for t in ts]
        fill(hamon + [tip] + front[::-1], (245, 243, 248))                            # the polished edge
        cv2.polylines(frame, [np.array(front + [tip], np.int32)], False, (255, 255, 255), max(1, int(1.4 * s)), aa)
        cv2.line(frame, c(0.12, 2.2 * s), c(0.8, 1.4 * s), (150, 145, 160), max(1, int(1.2 * s)), aa)  # bo-hi groove
        _shape(frame, [c(0.0, 5.5 * s), c(0.06, 5.5 * s), c(0.06, -4.5 * s), c(0.0, -4.5 * s)], gold, outline,
               max(1, lw // 2))                                                     # habaki (gold collar)
        ang = math.degrees(math.atan2(ny, nx))
        r1, r2 = max(3, int(5 * s)), max(4, int(12 * s))
        cv2.ellipse(frame, at(-0.01), (r1 + 1, r2 + 1), ang, 0, 360, outline, -1, aa)          # tsuba
        cv2.ellipse(frame, at(-0.01), (r1, r2), ang, 0, 360, (35, 35, 45), -1, aa)
        cv2.ellipse(frame, at(-0.01), (r1, r2), ang, 0, 360, gold, max(1, int(1.5 * s)), aa)
        for side in (-1, 1):
            cv2.circle(frame, at(-0.01, side * 7 * s), max(1, int(1.8 * s)), gold, -1, aa)
    elif weapon == "flame":                     # obsidian blade cracked with lava, burning edges, dragon-horn guard
        grip(-0.2, -0.01, 8, (30, 25, 60), (20, 60, 170), 5)
        spike = [at(-0.2, 4 * s), at(-0.3), at(-0.2, -4 * s)]
        _shape(frame, spike, (30, 30, 40), outline, max(1, lw // 2))
        ts = [0.04 + 0.075 * k for k in range(13)]

        def wv(t, k):
            return 8.0 * s * (1 - 0.55 * t) * (1 + 0.25 * math.sin(t * 24 + k))
        up = [at(t, wv(t, 0)) for t in ts]
        dn = [at(t, -wv(t, 1.5)) for t in ts]
        tip = at(1.08)
        for k in range(1, len(ts) - 1, 2):      # serrations: teeth pointing back toward the hand
            up[k] = at(ts[k] - 0.03, wv(ts[k], 0) + 3.5 * s)
            dn[k] = at(ts[k] - 0.03, -wv(ts[k], 1.5) - 3.5 * s)
        for k in range(6):                      # flames licking off both edges (behind the blade)
            t = 0.14 + 0.14 * k
            for side in (-1, 1):
                fl = (7 + 7 * abs(math.sin(now * 13 + k * 1.9 + side))) * s
                base = wv(t, 0 if side > 0 else 1.5) * side
                tri = [at(t - 0.05, base), at(t + 0.03, base), at(t - 0.04 + 0.02 * math.sin(now * 9 + k), base + side * fl)]
                fill(tri, (20, 110, 255))
                fill([at(t - 0.035, base), at(t + 0.015, base), at(t - 0.025, base + side * fl * 0.55)], (60, 200, 255))
        _shape(frame, up + [tip] + dn[::-1], (40, 30, 38), outline, lw)               # obsidian
        core = [at(t, wv(t, 0) * 0.38) for t in ts] + [at(1.0)] + [at(t, -wv(t, 1.5) * 0.38) for t in reversed(ts)]
        pulse = 0.8 + 0.2 * math.sin(now * 7)
        fill(core, (0, int(80 * pulse), int(230 * pulse)))                            # molten core
        cv2.line(frame, at(0.06), at(0.95), (110, 235, 255), max(1, int(2.2 * s)), aa)
        rnd = random.Random(7)
        for k in range(6):                      # lava cracks branching to the edges
            t = 0.12 + 0.13 * k
            side = 1 if k % 2 else -1
            p0, p1 = at(t), at(t + 0.04, side * wv(t, 0) * 0.55)
            p2 = at(t + 0.07 + rnd.uniform(0, 0.03), side * wv(t, 0) * 0.85)
            cv2.polylines(frame, [np.array([p0, p1, p2], np.int32)], False, (40, 170, 255), max(1, int(1.4 * s)), aa)
        for side in (-1, 1):                    # dragon horns: a guard curling back toward the hand
            pts = [at(-0.01, side * 3 * s), at(0.05, side * 6 * s), at(0.02, side * 14 * s), at(-0.08, side * 22 * s),
                   at(-0.03, side * 13 * s), at(-0.04, side * 5 * s)]
            _shape(frame, pts, (35, 25, 120), outline, lw)
            cv2.line(frame, at(0.03, side * 7 * s), at(-0.06, side * 19 * s), gold, max(1, int(1.4 * s)), aa)
        gem(at(0.0), 4.2 * s, (30, 40, 235))
        for k in range(3):                      # embers floating up off the blade
            ph = (now * 0.9 + k / 3.0) % 1.0
            ex, ey = at(0.25 + 0.25 * k, (k - 1) * 6 * s)
            cv2.circle(frame, (ex + int(4 * s * math.sin(now * 5 + k)), ey - int(28 * s * ph)),
                       max(1, int(2.5 * s * (1 - ph))), (90, 210, 255), -1, aa)
    elif weapon == "frost":                     # faceted crystal blade with ice spikes, snowflake guard
        grip(-0.2, -0.01, 7.5, (120, 80, 50), (240, 225, 200), 5)
        _shape(frame, [at(-0.2, 4 * s), at(-0.3), at(-0.2, -4 * s), at(-0.17)], (255, 235, 200), outline,
               max(1, lw // 2))                 # crystal pommel
        ts = [0.04 + 0.08 * k for k in range(12)]
        up = [at(t, 7.0 * s * (1 - 0.5 * t)) for t in ts]
        dn = [at(t, -7.0 * s * (1 - 0.5 * t)) for t in ts]
        tip = at(1.1)
        for k in (2, 5, 8):                     # ice spikes jutting forward off both edges
            for side, edge in ((1, up), (-1, dn)):
                t = ts[k]
                b = 7.0 * s * (1 - 0.5 * t)
                _shape(frame, [at(t - 0.03, side * b * 0.8), at(t + 0.09, side * (b + 7 * s)), at(t + 0.04, side * b * 0.8)],
                       (250, 225, 180), outline, max(1, lw // 2))
        _shape(frame, up + [tip] + dn[::-1], (250, 215, 160), outline, lw)
        fill([at(t) for t in ts] + [tip] + dn[::-1], (215, 160, 95))                   # dark facet
        for k in range(0, 11, 2):               # light facets: triangles along the top half
            fill([at(ts[k]), up[k], up[k + 1]], (255, 245, 225))
        cv2.line(frame, at(0.05), at(1.05), (255, 255, 255), max(1, int(1.6 * s)), aa)  # the ridge
        for k in range(3):                      # sparkles
            sp = (2 + 3 * max(0.0, math.sin(now * 5 + k * 2.1))) * s
            px, py = at(0.3 + 0.25 * k, (3 if k % 2 else -3) * s)
            cv2.line(frame, (int(px - sp), py), (int(px + sp), py), (255, 255, 255), max(1, int(1.2 * s)), aa)
            cv2.line(frame, (px, int(py - sp)), (px, int(py + sp)), (255, 255, 255), max(1, int(1.2 * s)), aa)
        for side in (-1, 1):                    # snowflake guard: an arm each side with little branches
            a0, a1 = at(0.0, side * 3 * s), at(0.0, side * 19 * s)
            _limb(frame, a0, a1, max(2, int(3.5 * s)), (255, 238, 205), outline)
            for d in (9, 14):
                m = at(0.0, side * d * s)
                for dt in (-0.045, 0.045):
                    cv2.line(frame, m, at(dt, side * (d + 4) * s), (255, 238, 205), max(1, int(2 * s)), aa)
        gem(at(0.0), 4.2 * s, (255, 190, 90))
    elif weapon == "energy":                    # detailed hilt (rings, emitter, lights) and a tapered beam
        glow = max(4, int((15 + 2 * math.sin(now * 23)) * s))
        mid = tuple(int(c + (255 - c) * 0.55) for c in accent)
        bs = [at(0.06, glow * 0.5), at(0.95, glow * 0.36), at(1.04), at(0.95, -glow * 0.36), at(0.06, -glow * 0.5)]
        fill(bs, accent)                                                          # outer beam
        fill([at(0.06, glow * 0.32), at(0.96, glow * 0.2), at(1.02), at(0.96, -glow * 0.2), at(0.06, -glow * 0.32)], mid)
        cv2.line(frame, at(0.06), at(0.99), (255, 255, 255), max(2, int(3.2 * s)), aa)  # white core
        if math.sin(now * 31) > 0.3:            # a crackle running along the beam now and then
            rnd = random.Random(int(now * 20))
            pts = [at(0.1 + 0.11 * k, rnd.uniform(-1, 1) * glow * 0.4) for k in range(8)]
            cv2.polylines(frame, [np.array(pts, np.int32)], False, (255, 255, 255), max(1, int(1.2 * s)), aa)
        _limb(frame, at(-0.2), at(0.0), max(4, int(9 * s)), (175, 175, 185), outline)  # the tube
        for t in (-0.15, -0.11, -0.07):         # black grip ridges
            cv2.line(frame, at(t, -4.5 * s), at(t, 4.5 * s), (30, 30, 35), max(1, int(2.2 * s)), aa)
        _shape(frame, [at(-0.02, 6.5 * s), at(0.06, 5 * s), at(0.06, -5 * s), at(-0.02, -6.5 * s)], (110, 110, 125),
               outline, max(1, lw // 2))        # emitter shroud
        cv2.line(frame, at(0.0, 5 * s), at(0.0, -5 * s), accent, max(1, int(2 * s)), aa)
        cv2.circle(frame, at(-0.04, 5.5 * s), max(1, int(2.2 * s)), (40, 40, 230), -1, aa)  # the switch
        _shape(frame, [at(-0.2, 5.5 * s), at(-0.2, -5.5 * s), at(-0.235, -4 * s), at(-0.235, 4 * s)], (90, 90, 100),
               outline, max(1, lw // 2))        # pommel cap
    else:                                       # longsword: two-tone steel, glowing rune fuller, winged gold guard
        grip(-0.19, -0.01, 7.5, (40, 50, 80), gold, 5)
        _shape(frame, [at(-0.19, 5 * s), at(-0.25, 0), at(-0.19, -5 * s), at(-0.15, 0)], gold, outline,
               max(1, lw // 2))                 # diamond pommel
        gem(at(-0.195), 2.4 * s, accent)
        w = 6.2 * s
        up = [at(0.03, w), at(0.82, w * 0.72)]
        dn = [at(0.03, -w), at(0.82, -w * 0.72)]
        tip = at(1.0)
        _shape(frame, up + [tip] + dn[::-1], (235, 235, 238), outline, lw)        # light half
        fill([at(0.03), at(1.0)] + dn[::-1], (160, 155, 158))                     # shaded half
        cv2.line(frame, at(0.04), at(0.98), (255, 255, 255), max(1, int(1.2 * s)), aa)  # ridge
        cv2.line(frame, at(0.08, w * 0.9), at(0.8, w * 0.65), (255, 255, 255), max(1, int(1.2 * s)), aa)  # edge glint
        _limb(frame, at(0.09), at(0.62), max(2, int(3.4 * s)), (60, 55, 60), outline)    # fuller (groove)
        k = 0.75 + 0.25 * math.sin(now * 4)
        cv2.line(frame, at(0.1), at(0.61), tuple(int(c * k + 255 * (1 - k) * 0.3) for c in accent),
                 max(1, int(2.2 * s)), aa)      # rune line glowing in the team colour
        for t in (0.2, 0.33, 0.46):             # rune marks
            cv2.circle(frame, at(t), max(1, int(1.4 * s)), (255, 255, 255), -1, aa)
        _shape(frame, [at(0.0, 5 * s), at(0.05, 5 * s), at(0.05, -5 * s), at(0.0, -5 * s)], gold_dk, outline,
               max(1, lw // 2))                 # ricasso collar
        guard_wings(0.0, 19, 0.09, 5, gold, gold_dk, gold_lt)
        gem(at(0.005), 4 * s, accent)


# --------------------------------- WEAPON EFFECTS: glowing trails, blade glows, hit bursts ---------------------------------
FX_ON = True                # the showy weapon effects (False: the plain thin trail of before)
FX_SIZE = 1.6               # how big and bright the effects are (1 = the first version; the S window's 特效大小 sets it)
WEAPON_FX = {   # each sword's trail: (its colour, its bright edge) BGR; energy uses the owner's colour
    "longsword": ((210, 200, 190), (255, 255, 255)),
    "katana": ((240, 225, 235), (255, 255, 255)),
    "flame": ((10, 90, 255), (110, 225, 255)),
    "frost": ((255, 200, 130), (255, 250, 235)),
}


def _fx_layer(frame, pts, pad):
    """A black picture just big enough for pts (+ pad) to draw glowing things on; (layer, x0, y0) or None."""
    h, w = frame.shape[:2]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, y0 = max(0, int(min(xs) - pad)), max(0, int(min(ys) - pad))
    x1, y1 = min(w, int(max(xs) + pad)), min(h, int(max(ys) + pad))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    return np.zeros((y1 - y0, x1 - x0, 3), np.uint8), x0, y0


def _fx_add(frame, layer, x0, y0, blur=0):
    """Light the layer onto the picture (added: it glows), softened by blur pixels."""
    if blur > 1:
        k = int(blur) | 1
        layer = cv2.addWeighted(layer, 0.8, cv2.GaussianBlur(layer, (k, k), 0), 0.7, 0)
    h, w = layer.shape[:2]
    frame[y0:y0 + h, x0:x0 + w] = cv2.add(frame[y0:y0 + h, x0:x0 + w], layer)


def _fx_colors(weapon, accent, cls="knight"):
    if cls == "mage":                                   # a staff's slash: its orb's colour
        orb = MAGE_STAFFS.get(weapon, MAGE_STAFFS["longsword"])[2]
        return orb, _mix(orb, (255, 255, 255), 0.6)
    if weapon in WEAPON_FX:
        return WEAPON_FX[weapon]
    return accent, _mix(accent, (255, 255, 255), 0.6)


def draw_swing_fx(frame, hilt, f, length, a0, a1, done, strong, weapon, accent, s, now, cls="knight"):
    """A slash's trail: a glowing crescent where the blade swept (wide at the blade, thin and fading at the tail),
    with each sword's own extras: steel star, katana afterimages, flame tongues and embers, ice shards, lightning."""
    if strong <= 0 or done <= 0.01:
        return
    col, edge = _fx_colors(weapon, accent, cls)
    n = 18
    angs = [math.radians(a0 + (a1 - a0) * done * k / n) for k in range(n + 1)]

    def P(a, r):
        return (int(hilt[0] + f * r * math.cos(a)), int(hilt[1] + r * math.sin(a)))
    outer = [P(a, length * 1.04) for a in angs]
    inner = [P(a, length * (1.0 - 0.62 * (k / n) ** 1.4)) for k, a in enumerate(angs)]
    got = _fx_layer(frame, outer + inner, 0.45 * length)
    if got is None:
        return
    layer, x0, y0 = got
    o = lambda p: (p[0] - x0, p[1] - y0)
    for k in range(n):                                  # the crescent: brighter toward the blade
        lit = strong * (0.25 + 0.75 * (k + 1) / n)
        quad = np.array([o(outer[k]), o(outer[k + 1]), o(inner[k + 1]), o(inner[k])], np.int32)
        cv2.fillPoly(layer, [quad], tuple(min(255, int(c * 0.3 * lit * min(2.2, FX_SIZE))) for c in col), cv2.LINE_AA)
    lw = max(2, int(4 * s * FX_SIZE ** 0.7))
    for k in range(n):                                  # the bright outer edge
        lit = strong * (0.2 + 0.8 * (k + 1) / n)
        cv2.line(layer, o(outer[k]), o(outer[k + 1]), tuple(int(c * lit) for c in edge), lw, cv2.LINE_AA)
    head = angs[-1]
    rnd = random.Random(int(now * 40) + int(a0))
    if weapon == "katana" and cls != "mage":            # two afterimages
        for r, lit in ((0.82, 0.55), (0.64, 0.35)):
            pts = [o(P(a, length * r)) for a in angs[n // 3:]]
            cv2.polylines(layer, [np.array(pts, np.int32)], False, tuple(int(c * lit * strong) for c in edge),
                          max(1, int(2 * s)), cv2.LINE_AA)
    elif weapon == "flame" and cls != "mage":           # flame tongues off the edge, embers flying
        for k in range(2, n + 1, 2):
            a = angs[k]
            base = P(a, length * 1.02)
            tl = (10 + 9 * abs(math.sin(now * 23 + k * 1.7))) * s * strong
            tip = (int(base[0] + f * math.cos(a) * tl), int(base[1] + math.sin(a) * tl - 4 * s))
            side = (-math.sin(a) * f, math.cos(a))
            b1 = (int(base[0] + side[0] * 5 * s), int(base[1] + side[1] * 5 * s))
            b2 = (int(base[0] - side[0] * 5 * s), int(base[1] - side[1] * 5 * s))
            cv2.fillPoly(layer, [np.array([o(b1), o(tip), o(b2)], np.int32)], (20, 130, 255), cv2.LINE_AA)
        for k in range(10):
            a = angs[rnd.randrange(n + 1)]
            p = P(a, length * (0.75 + 0.4 * rnd.random()))
            p = (p[0] + int(rnd.uniform(-8, 8) * s), p[1] - int(rnd.uniform(0, 18) * s))
            cv2.circle(layer, o(p), max(1, int(rnd.uniform(1.5, 3.5) * s)), (90, 220, 255), -1, cv2.LINE_AA)
    elif weapon == "frost" and cls != "mage":           # ice shards and sparkles
        for k in (5, 9, 13, 17):
            if k > n:
                continue
            c = P(angs[k], length * 1.1)
            r = (5 + 2 * math.sin(k)) * s
            dia = [(c[0], int(c[1] - r * 1.6)), (int(c[0] + r), c[1]), (c[0], int(c[1] + r * 1.6)), (int(c[0] - r), c[1])]
            cv2.fillPoly(layer, [np.array([o(q) for q in dia], np.int32)], (255, 225, 170), cv2.LINE_AA)
        for k in range(5):
            c = o(P(angs[rnd.randrange(n + 1)], length * (0.8 + 0.25 * rnd.random())))
            sp = int((3 + 4 * rnd.random()) * s)
            cv2.line(layer, (c[0] - sp, c[1]), (c[0] + sp, c[1]), (255, 255, 255), max(1, int(1.5 * s)), cv2.LINE_AA)
            cv2.line(layer, (c[0], c[1] - sp), (c[0], c[1] + sp), (255, 255, 255), max(1, int(1.5 * s)), cv2.LINE_AA)
    _fx_add(frame, layer, x0, y0, blur=max(3, int(9 * s)))
    if weapon == "energy" or cls == "mage":             # forked lightning crackling along the edge
        ec = _mix(ELECTRIC, col, 0.3)
        U_ = length / 1.2
        for k in range(0, n - 5, 6):
            draw_lightning(frame, P(angs[k], length * 1.02), P(angs[k + 6], length * 1.02), U_, ec, width=0.6 * strong,
                           seed=(k, int(now * 30)), branches=1, fade=strong, glow=False)
    if weapon in ("longsword", "katana") and cls != "mage":   # a star where the tip is now
        tip = P(head, length * 1.02)
        sp = int((9 + 5 * math.sin(now * 30)) * s * strong)
        for (dx, dy) in ((1, 0), (0, 1), (0.6, 0.6), (0.6, -0.6)):
            k2 = 1.0 if dx * dy == 0 else 0.55
            cv2.line(frame, (int(tip[0] - dx * sp * k2), int(tip[1] - dy * sp * k2)),
                     (int(tip[0] + dx * sp * k2), int(tip[1] + dy * sp * k2)), (255, 255, 255), max(1, int(1.5 * s)),
                     cv2.LINE_AA)


def draw_blade_glow(frame, at, weapon, s, now, accent):
    """A held sword's own light: steel glints running up the blade now and then, the flame's heat, the frost's
    cold mist and falling snow, the energy blade's bloom. at(t, side) = a point on the blade (0 hand .. 1 tip)."""
    if weapon in ("longsword", "katana"):
        ph = (now % 2.6) / 0.4                          # a glint once every 2.6 s, 0.4 s long
        if ph < 1.0:
            c = at(0.1 + 0.9 * ph)
            sp = int(7 * s * math.sin(math.pi * ph))
            if sp > 0:
                cv2.line(frame, (c[0] - sp, c[1]), (c[0] + sp, c[1]), (255, 255, 255), max(1, int(1.5 * s)), cv2.LINE_AA)
                cv2.line(frame, (c[0], c[1] - sp), (c[0], c[1] + sp), (255, 255, 255), max(1, int(1.5 * s)), cv2.LINE_AA)
        return
    tip, base = at(1.0), at(0.05)
    got = _fx_layer(frame, [tip, base], 26 * s)
    if got is None:
        return
    layer, x0, y0 = got
    o = lambda p: (p[0] - x0, p[1] - y0)
    if weapon == "flame":
        k = 0.75 + 0.25 * math.sin(now * 17)
        cv2.line(layer, o(base), o(tip), (0, int(55 * k), int(150 * k)), max(4, int(16 * s)), cv2.LINE_AA)
        _fx_add(frame, layer, x0, y0, blur=max(5, int(17 * s)))
    elif weapon == "frost":
        cv2.line(layer, o(base), o(tip), (110, 70, 25), max(4, int(14 * s)), cv2.LINE_AA)
        _fx_add(frame, layer, x0, y0, blur=max(5, int(15 * s)))
        for k in range(4):                              # snow drifting down off the blade
            ph = (now * 0.7 + k / 4.0) % 1.0
            c = at(0.25 + 0.22 * k)
            cv2.circle(frame, (c[0] + int(5 * s * math.sin(now * 3 + k)), c[1] + int(30 * s * ph)),
                       max(1, int(2.2 * s * (1 - ph))), (255, 245, 230), -1, cv2.LINE_AA)
    elif weapon == "energy":
        k = 0.7 + 0.3 * math.sin(now * 9)
        cv2.line(layer, o(base), o(tip), tuple(int(c * 0.6 * k) for c in accent), max(5, int(22 * s)), cv2.LINE_AA)
        _fx_add(frame, layer, x0, y0, blur=max(5, int(21 * s)))


def draw_hit_burst(frame, x, y, U, weapon, accent, k, cls="knight"):
    """Struck: a burst of sparks at (x, y) in the striker's weapon's style; k = 0 (just hit) .. 1 (gone)."""
    if k >= 1.0:
        return
    col, edge = _fx_colors(weapon, accent, cls)
    r_out = (0.18 + 0.4 * k) * U
    got = _fx_layer(frame, [(x - r_out, y - r_out), (x + r_out, y + r_out)], 0.15 * U)
    if got is None:
        return
    layer, x0, y0 = got
    cx, cy = x - x0, y - y0
    fade = 1.0 - k
    rnd = random.Random(int(x) * 7 + int(y))
    for j in range(12):                                 # rays
        a = j * math.pi / 6 + rnd.uniform(-0.2, 0.2)
        r0, r1 = r_out * 0.35, r_out * rnd.uniform(0.7, 1.0)
        cv2.line(layer, (int(cx + math.cos(a) * r0), int(cy + math.sin(a) * r0)),
                 (int(cx + math.cos(a) * r1), int(cy + math.sin(a) * r1)), tuple(int(c * fade * 0.85) for c in edge),
                 max(1, int(0.022 * U * fade + 1)), cv2.LINE_AA)
    cv2.circle(layer, (int(cx), int(cy)), max(2, int(0.09 * U * fade)), tuple(int(c * fade * 0.8) for c in col), -1, cv2.LINE_AA)
    if weapon == "flame" and cls != "mage":
        for j in range(8):
            a = rnd.uniform(0, 2 * math.pi)
            r = r_out * rnd.uniform(0.4, 1.1)
            cv2.circle(layer, (int(cx + math.cos(a) * r), int(cy + math.sin(a) * r - 0.2 * U * k)),
                       max(1, int(0.04 * U * fade + 1)), (60, 190, 255), -1, cv2.LINE_AA)
    elif weapon == "frost" and cls != "mage":
        for j in range(6):
            a = j * math.pi / 3 + 0.3
            c = (int(cx + math.cos(a) * r_out * 0.8), int(cy + math.sin(a) * r_out * 0.8))
            r = 0.05 * U * fade + 1
            dia = [(c[0], int(c[1] - r * 1.6)), (int(c[0] + r), c[1]), (c[0], int(c[1] + r * 1.6)), (int(c[0] - r), c[1])]
            cv2.fillPoly(layer, [np.array(dia, np.int32)], (255, 230, 180), cv2.LINE_AA)
    _fx_add(frame, layer, x0, y0, blur=max(3, int(0.08 * U)))


# --------------------------------- COMBAT EFFECTS: sparks, shock rings, cut flashes, dust, shake, afterimages -------------
# All of it is worked out while drawing, from what each computer already knows (a hit = a fighter starts flashing,
# a landing = feet back on the floor ...), so both computers show the same show and nothing new goes over the network.
FX_SHAKE = True             # the screen shakes on hits, quakes and the knockout (False: it stays still)
FX_KO_FLASH = True          # the knockout: the whole screen flashes white for a moment


def _fx_add_part(game, **kw):
    if "dur" in kw:
        kw["dur"] *= 0.7 + 0.3 * FX_SIZE                                 # (bigger effects last a little longer)
    parts = game.__dict__.setdefault("fx_parts", [])
    if len(parts) < 400:
        parts.append(kw)


def _fx_shake(game, amp, dur, now):
    """Shake the screen amp units for dur seconds (a stronger shake replaces a weaker one)."""
    left = getattr(game, "shake_until", 0.0) - now
    cur = getattr(game, "shake_amp", 0.0) * max(0.0, left) / max(1e-6, getattr(game, "shake_dur", 1.0))
    amp *= 0.6 + 0.4 * FX_SIZE
    if amp >= cur:
        game.shake_amp, game.shake_dur, game.shake_until = amp, dur, now + dur


def _fx_burst(game, x, y, d, col, edge, now, n=16, speed=6.0, big=False):
    """Sparks flying out of (x, y) (units), mostly in direction d (+1 right / -1 left), a shock ring, a cut flash."""
    rnd = random.Random()
    for k in range(n):
        a = rnd.uniform(-1.1, 1.1) + (0 if d > 0 else math.pi) if rnd.random() < 0.75 else rnd.uniform(0, 2 * math.pi)
        v = speed * rnd.uniform(0.4, 1.0)
        _fx_add_part(game, kind="spark", x=x, y=y, vx=math.cos(a) * v, vy=math.sin(a) * v + 1.5, t0=now,
                     dur=rnd.uniform(0.25, 0.45) * (1.5 if big else 1.0), col=col if k % 3 else edge,
                     w=rnd.uniform(0.025, 0.045) * (1.4 if big else 1.0) * FX_SIZE ** 0.6)
    _fx_add_part(game, kind="ring", x=x, y=y, t0=now, dur=0.3 if not big else 0.55, r0=0.15,
                 r1=(0.9 if not big else 2.6) * FX_SIZE, col=edge)
    ang = rnd.uniform(-0.6, 0.6) + (math.pi / 4 if rnd.random() < 0.5 else -math.pi / 4)
    _fx_add_part(game, kind="cut", x=x, y=y, t0=now, dur=0.16, ang=ang, ln=1.1 if not big else 2.2, col=edge)
    _fx_add_part(game, kind="star", x=x, y=y, t0=now, dur=0.18 if not big else 0.35, r=0.45 if not big else 0.9,
                 col=(255, 255, 255))


def _fx_dust(game, x, y, now, n=6, spread=1.0, col=(165, 165, 172)):
    rnd = random.Random()
    for k in range(n):
        d = 1 if k % 2 else -1
        _fx_add_part(game, kind="dust", x=x + d * rnd.uniform(0.05, 0.2), y=y + 0.05, vx=d * rnd.uniform(1.0, 2.6) * spread,
                     vy=rnd.uniform(0.2, 0.9), t0=now, dur=rnd.uniform(0.3, 0.5), r=rnd.uniform(0.07, 0.13), col=col)


HIT_FX_KIND = {             # which hit effect each attack makes (the rest: by how it hit)
    "slash_normal": "cut", "slash_jump": "dive", "slash_low": "sweep", "spin": "whirl", "combo": "whirl",
    "iaido": "iai", "counter": "iai", "parry": "iai", "wave": "shock", "knife": "knives", "fireball": "fire",
    "meteor": "fire", "burn": "embers", "blaze": "embers", "icicle": "ice", "laser": "bolt", "chain": "bolt",
    "quake": "rocks", "smash": "rocks", "launch": "rocks", "shove": "pow", "hook": "pow", "throw": "pow",
    "drain": "drain", "thorns": "thorns", "trap": "pow",
}


# --------------------------------- EFFECT PICTURES (Kenney Particle Pack, CC0) in the fx folder -------------------------------
FX_TEXTURES = True          # use the effect pictures in the fx folder next to the game (False / no folder: drawn effects only)
_FX_TEX = {}                # name -> 0..1 float picture (its brightness = how much it shows); None = missing
_FX_TEX_SIZED = {}          # (name, size) -> the picture at that size (kept, so it isn't resized every frame)


def fx_folder():
    """Where the fx folder is: next to this file (or in the folder you started it from, or one level up / down);
    None if it is nowhere."""
    try:
        here = Path(__file__).resolve().parent
    except NameError:
        here = Path.cwd()
    for d in (here / "fx", Path.cwd() / "fx", here.parent / "fx", here / "hand_fighter" / "fx"):
        try:
            if d.is_dir() and any(d.glob("*.png")):
                return d
        except OSError:
            pass
    return None


_FX_DIR = []                # (found once)


def fx_tex(name):
    """An effect picture from the fx folder (256 x 256 grey: white = shows), or None if it isn't there."""
    if not FX_TEXTURES:
        return None
    if not _FX_DIR:
        _FX_DIR.append(fx_folder())
    if name not in _FX_TEX:
        img = None
        try:
            path = _FX_DIR[0] / (name + ".png") if _FX_DIR[0] else None
            if path is not None and path.exists():
                img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        except (NameError, OSError):
            img = None
        if img is not None:
            if img.ndim == 3:
                img = img[..., 3] if img.shape[2] == 4 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = img.astype(np.float32) / 255.0
        _FX_TEX[name] = img
    return _FX_TEX[name]


def have_fx_tex():
    return fx_tex("star_01") is not None


GAME_VERSION = "2026-12-23 鏡頭原畫面版"   # (shown in the black window: which version is running)


def report_fx():
    """Say in the black window which version this is and whether the effect pictures were found."""
    print(f"遊戲版本：{GAME_VERSION}　特效：{'開' if FX_ON else '關 (FX_ON = False)'}")
    d = fx_folder()
    if not FX_TEXTURES:
        print("特效圖：關掉了 (FX_TEXTURES = False)")
    elif d is None:
        try:
            here = Path(__file__).resolve().parent
        except NameError:
            here = Path.cwd()
        print(f"特效圖：找不到 fx 資料夾！要把 fx 資料夾放在這裡：{here / 'fx'}\n"
              f"        （現在先用程式畫的特效）")
    else:
        n = len(list(d.glob("*.png")))
        ok = fx_tex("star_01") is not None
        print(f"特效圖：找到 {n} 張，在 {d}" + ("" if ok else "（但讀不到 star_01.png，檔案可能壞了）"))


def draw_tex(frame, name, cx, cy, size, col, alpha=1.0, rot=0.0, stretch=1.0, mode="add"):
    """Draw effect picture name centred on (cx, cy), size pixels wide (stretch: taller / flatter), turned rot
    degrees, in colour col: mode "add" = glowing light, "over" = solid (smoke, dust, scorch). False: no picture."""
    tex = fx_tex(name)
    if tex is None:
        return False
    w = max(4, int(size) // 4 * 4)
    h = max(4, int(size * stretch) // 4 * 4)
    key = (name, w, h)
    pic = _FX_TEX_SIZED.get(key)
    if pic is None:
        pic = cv2.resize(tex, (w, h), interpolation=cv2.INTER_AREA if w < 256 else cv2.INTER_LINEAR)
        if len(_FX_TEX_SIZED) > 600:
            _FX_TEX_SIZED.clear()
        _FX_TEX_SIZED[key] = pic
    if rot:
        d = int(math.hypot(w, h)) + 2
        M = cv2.getRotationMatrix2D((w / 2, h / 2), rot, 1.0)
        M[0, 2] += (d - w) / 2
        M[1, 2] += (d - h) / 2
        pic = cv2.warpAffine(pic, M, (d, d))
    ph, pw = pic.shape[:2]
    x0, y0 = int(cx - pw / 2), int(cy - ph / 2)
    H, W = frame.shape[:2]
    ax0, ay0, ax1, ay1 = max(0, x0), max(0, y0), min(W, x0 + pw), min(H, y0 + ph)
    if ax1 <= ax0 or ay1 <= ay0:
        return True
    a = pic[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] * float(max(0.0, min(1.0, alpha)))
    spot = frame[ay0:ay1, ax0:ax1]
    if mode == "add":
        light = (a[..., None] * np.array(col, np.float32)[None, None, :]).astype(np.uint8)
        cv2.add(spot, light, dst=spot)
    else:
        a3 = a[..., None]
        spot[:] = (spot.astype(np.float32) * (1.0 - a3) + np.array(col, np.float32) * a3).astype(np.uint8)
    return True


def _tex_part(game, tex, x, y, now, dur, s0, s1, col, rot=0.0, spin=0.0, stretch=1.0, mode="add", vx=0.0, vy=0.0,
              delay=0.0, alpha=1.0, grav=0.0):
    """An effect picture as a particle: grows from s0 to s1 units across, fades out over dur."""
    _fx_add_part(game, kind="tex", tex=tex, x=x, y=y, t0=now + delay, dur=dur, s0=s0, s1=s1, col=col, rot=rot, spin=spin,
                 stretch=stretch, mode=mode, vx=vx, vy=vy, alpha=alpha, grav=grav)


def _tex_hit(game, style, x, y, d, col, edge, now, big):
    """The effect pictures on top of a hit (when the fx folder is there)."""
    if not have_fx_tex():
        return
    rnd = random.Random()
    s = (1.5 if big else 1.0) * FX_SIZE
    deg = lambda r: -math.degrees(r)
    if style == "cut":
        ang = rnd.choice((35, -35, 145, -145)) + rnd.uniform(-15, 15)
        _tex_part(game, "slash_03", x, y, now, 0.22, 1.2 * s, 1.7 * s, edge, rot=ang)
        _tex_part(game, "star_08", x, y, now, 0.2, 0.6 * s, 1.1 * s, (255, 255, 255))
        _tex_part(game, "scratch_01", x, y, now, 0.3, 0.9 * s, 1.0 * s, col, rot=ang + 90, alpha=0.8)
    elif style == "dive":
        _tex_part(game, "trace_01", x, y + 0.2, now, 0.25, 2.0 * s, 2.0 * s, edge, stretch=1.0)
        _tex_part(game, "scorch_02", x, y - 0.45, now, 0.9, 1.4 * s, 1.6 * s, (30, 30, 40), stretch=0.25, mode="over", alpha=0.7)
        _tex_part(game, "smoke_07", x, y - 0.35, now, 0.6, 0.6, 1.6 * s, (170, 170, 178), stretch=0.5, mode="over", alpha=0.5)
        _tex_part(game, "star_09", x, y - 0.4, now, 0.2, 0.8 * s, 1.4 * s, edge)
    elif style == "sweep":
        _tex_part(game, "slash_04", x, y - 0.3, now, 0.2, 1.6 * s, 2.0 * s, edge, rot=180 if d < 0 else 0, stretch=0.5)
        _tex_part(game, "smoke_07", x, y - 0.4, now, 0.5, 0.5, 1.3, (165, 165, 172), stretch=0.5, mode="over", alpha=0.45)
    elif style == "whirl":
        _tex_part(game, "twirl_01", x, y, now, 0.35, 1.2 * s, 1.9 * s, edge, spin=900 * d)
        _tex_part(game, "twirl_03", x, y, now, 0.35, 1.0 * s, 1.6 * s, col, rot=120, spin=-700 * d)
    elif style == "iai":
        _tex_part(game, "trace_03", x, y + 0.05, now, 0.32, 3.2 * s, 3.2 * s, (255, 255, 255), rot=90 + rnd.uniform(-6, 6),
                  stretch=1.0)
        _tex_part(game, "star_09", x, y, now, 0.3, 0.4, 1.6 * s, edge, delay=0.12)
    elif style == "shock":
        for k, dl in enumerate((0.0, 0.07, 0.14)):
            _tex_part(game, "light_01", x, y, now, 0.35, 0.3, (1.0 + 0.35 * k) * s, col if k % 2 else edge, delay=dl,
                      alpha=0.7)
        _tex_part(game, "light_01", x, y, now, 0.3, 0.8, 1.4 * s, col, alpha=0.7)
    elif style == "knives":
        for k in range(3):
            _tex_part(game, "star_06", x + rnd.uniform(-0.15, 0.15), y + rnd.uniform(-0.25, 0.25), now, 0.18, 0.35, 0.6,
                      (255, 255, 255), delay=0.04 * k)
    elif style in ("fire", "embers"):
        n = 4 if style == "fire" else 2
        for k in range(n):
            _tex_part(game, rnd.choice(("fire_01", "fire_02")), x + rnd.uniform(-0.2, 0.2), y + rnd.uniform(-0.2, 0.2), now,
                      0.5, 0.6 * s, (1.4 if style == "fire" else 0.8) * s, (40, 140, 255), rot=rnd.uniform(0, 360),
                      vy=1.2, delay=0.03 * k)
        if style == "fire":
            _tex_part(game, "smoke_04", x, y + 0.3, now, 0.9, 0.6, 1.6 * s, (60, 60, 70), mode="over", vy=1.2, alpha=0.6,
                      delay=0.12)
            _tex_part(game, "flare_01", x, y, now, 0.25, 1.0, 2.2 * s, (120, 220, 255))
    elif style == "ice":
        _tex_part(game, "star_05", x, y, now, 0.3, 0.6, 1.5 * s, (255, 230, 190))
        _tex_part(game, "magic_05", x, y, now, 0.4, 0.5, 1.2 * s, (255, 245, 225), rot=45)
    elif style == "bolt":
        _tex_part(game, "flare_01", x, y, now, 0.22, 1.0, 2.6 * s, ELECTRIC_HOT)
        _tex_part(game, "light_01", x, y, now, 0.4, 0.8, 1.8 * s, ELECTRIC, alpha=0.6)
    elif style == "rocks":
        _tex_part(game, "dirt_02", x, y - 0.3, now, 0.5, 0.8, 1.6 * s, (60, 80, 100), mode="over", vy=1.5, grav=4.0)
        _tex_part(game, "smoke_07", x, y - 0.4, now, 0.7, 0.8, 2.0 * s, (165, 165, 172), stretch=0.55, mode="over", alpha=0.5)
    elif style == "pow":
        _tex_part(game, "muzzle_02", x, y, now, 0.2, 0.9 * s, 1.5 * s, edge, rot=-90 if d > 0 else 90)
        _tex_part(game, "star_08", x, y, now, 0.2, 0.8 * s, 1.3 * s, (255, 255, 255))
    elif style == "drain":
        _tex_part(game, "magic_02", x, y, now, 0.5, 0.6, 1.4, (230, 100, 210), spin=200)
    elif style == "thorns":
        _tex_part(game, "magic_03", x, y, now, 0.25, 0.6, 1.2, (80, 230, 110), rot=rnd.uniform(0, 90))


def _fx_hit(game, what, x, y, d, col, edge, now, big=False):
    """The burst on a struck fighter, different for each kind of attack:
    cut (a diagonal slash), dive (a jump slash: straight down, the floor cracks), sweep (a low slash along the legs),
    whirl (two crossed cuts in a ring), iai (one long thin line, then the burst), shock (energy rings),
    knives (little stars), fire (a ball of flame), embers (sparks of fire rising), ice (shards), bolt (lightning),
    rocks (stones and dust thrown up), pow (impact lines), drain (motes pulled away), thorns (green spikes)."""
    rnd = random.Random()
    style = HIT_FX_KIND.get(what, what)
    _tex_hit(game, style, x, y, d, col, edge, now, big)                # (the effect pictures, if the fx folder is there)
    s = (1.6 if big else 1.0) * FX_SIZE
    star = lambda r, dur=0.18: _fx_add_part(game, kind="star", x=x, y=y, t0=now, dur=dur * s, r=r * s, col=(255, 255, 255))
    tex = have_fx_tex()

    def ring(r1, dur, c, r0=0.15, flat=0.8, dy=0.0, delay=0.0):
        if tex:                                                          # (a soft ring of light from the pictures)
            if flat < 0.35:                                              # (on the floor: dust rolling out, no circle)
                _tex_part(game, "smoke_07", x, y + dy, now, dur * 1.6, r0 * 2, r1 * s * 2.0, (175, 175, 182), stretch=0.35,
                          mode="over", alpha=0.5, delay=delay)
            else:                                                        # (in the air: a soft flash, no circle)
                _tex_part(game, "light_01", x, y + dy, now, dur * 1.2, r0 * 2, r1 * s * 1.8, c, stretch=flat,
                          alpha=0.8, delay=delay)
        else:
            _fx_add_part(game, kind="ring", x=x, y=y + dy, t0=now + delay, dur=dur, r0=r0, r1=r1 * s, col=c, flat=flat)

    def sparks(n, speed, a0, a1, c=None, life=(0.25, 0.45), w=(0.025, 0.045), up=1.5, delay=0.0):
        for k in range(int(n * s)):
            a = rnd.uniform(a0, a1)
            v = speed * s * rnd.uniform(0.4, 1.0)
            _fx_add_part(game, kind="spark", x=x, y=y, vx=math.cos(a) * v, vy=math.sin(a) * v + up, t0=now + delay,
                         dur=rnd.uniform(*life), col=c or (col if k % 3 else edge), w=rnd.uniform(*w) * FX_SIZE ** 0.6)

    fwd = 0.0 if d > 0 else math.pi
    if style == "cut":
        ang = rnd.choice((math.pi / 4, -math.pi / 4)) + rnd.uniform(-0.3, 0.3)
        _fx_add_part(game, kind="cut", x=x, y=y, t0=now, dur=0.16, ang=ang, ln=1.1 * s, col=edge)
        sparks(16, 6.0, fwd - 1.0, fwd + 1.0)
        ring(0.9, 0.3, edge)
        star(0.45)
    elif style == "dive":                                                 # from above: down, and the floor cracks
        _fx_add_part(game, kind="cut", x=x, y=y + 0.2, t0=now, dur=0.18, ang=math.pi / 2 + rnd.uniform(-0.15, 0.15),
                     ln=1.5 * s, col=edge)
        sparks(18, 7.0, -math.pi + 0.3, -0.3, up=-1.0)
        feet = y - 0.45
        _fx_add_part(game, kind="ring", x=x, y=feet, t0=now, dur=0.4, r0=0.2, r1=1.6 * s, col=edge, flat=0.18)
        _fx_add_part(game, kind="crack", x=x, y=feet, t0=now, dur=0.7, ln=0.9 * s, col=edge, seed=rnd.random())
        _fx_dust(game, x, feet, now, n=8, spread=1.5)
        star(0.6)
    elif style == "sweep":                                                # low: a flat line along the legs, dust
        ly = y - 0.3
        _fx_add_part(game, kind="cut", x=x, y=ly, t0=now, dur=0.15, ang=rnd.uniform(-0.1, 0.1), ln=1.3 * s, col=edge)
        for k in range(int(12 * s)):
            a = fwd + rnd.uniform(-0.5, 0.5)
            v = 6.0 * rnd.uniform(0.5, 1.0)
            _fx_add_part(game, kind="spark", x=x, y=ly, vx=math.cos(a) * v, vy=abs(math.sin(a)) * v + 1.0, t0=now,
                         dur=rnd.uniform(0.2, 0.35), col=col if k % 3 else edge, w=rnd.uniform(0.02, 0.04))
        _fx_dust(game, x, y - 0.45, now, n=6, spread=1.2)
    elif style == "whirl":                                                # two crossed cuts and a ring
        a = rnd.uniform(0.5, 0.9)
        _fx_add_part(game, kind="cut", x=x, y=y, t0=now, dur=0.16, ang=a, ln=1.0 * s, col=edge)
        _fx_add_part(game, kind="cut", x=x, y=y, t0=now + 0.06, dur=0.16, ang=-a, ln=1.0 * s, col=edge)
        ring(0.75, 0.35, col, r0=0.6, flat=0.9)
        ring(1.1, 0.4, edge, r0=0.2, flat=0.9, delay=0.06)
        sparks(20, 5.5, 0, 2 * math.pi)
    elif style == "iai":                                                  # one long thin line... then it bursts
        _fx_add_part(game, kind="cut", x=x, y=y + 0.05, t0=now, dur=0.3, ang=rnd.uniform(-0.12, 0.12), ln=2.8 * s,
                     col=(255, 255, 255), thin=True)
        sparks(22, 8.0, 0, 2 * math.pi, delay=0.12)
        ring(1.3, 0.3, edge, delay=0.12)
        _fx_add_part(game, kind="star", x=x, y=y, t0=now + 0.12, dur=0.25, r=0.8 * s, col=(255, 255, 255))
    elif style == "shock":                                                # energy: rings going out, no cut
        for k, dl in enumerate((0.0, 0.07, 0.14)):
            ring(0.7 + 0.35 * k, 0.32, col if k % 2 else edge, r0=0.1, flat=0.95, delay=dl)
        sparks(10, 4.0, 0, 2 * math.pi, life=(0.2, 0.35))
        star(0.5)
    elif style == "knives":                                               # small sharp stars where they stuck
        for k in range(3):
            _fx_add_part(game, kind="star", x=x + rnd.uniform(-0.15, 0.15), y=y + rnd.uniform(-0.25, 0.25),
                         t0=now + 0.04 * k, dur=0.16, r=0.28 * s, col=(255, 255, 255))
        sparks(8, 5.0, fwd - 0.6, fwd + 0.6, c=(230, 230, 240), w=(0.015, 0.025))
    elif style in ("fire", "embers"):                                     # flames
        n = 14 if style == "fire" else 6
        for k in range(int(n * s)):
            _fx_add_part(game, kind="flame", x=x + rnd.uniform(-0.25, 0.25), y=y + rnd.uniform(-0.3, 0.2),
                         vx=rnd.uniform(-1.2, 1.2), vy=rnd.uniform(1.0, 3.0), t0=now, dur=rnd.uniform(0.35, 0.6),
                         r=rnd.uniform(0.08, 0.16) * (1.0 if style == "fire" else 0.6))
        if style == "fire":
            ring(1.0, 0.3, (40, 150, 255))
            star(0.5)
        sparks(8 if style == "fire" else 5, 4.0, -0.3, math.pi + 0.3, c=(80, 210, 255), up=2.5)
    elif style == "ice":                                                  # ice shards bursting out
        for k in range(int(10 * s)):
            a = rnd.uniform(0, 2 * math.pi)
            v = rnd.uniform(2.0, 5.0)
            _fx_add_part(game, kind="shard", x=x, y=y, vx=math.cos(a) * v, vy=math.sin(a) * v + 1.0, t0=now,
                         dur=rnd.uniform(0.35, 0.55), r=rnd.uniform(0.05, 0.1) * s, spin=rnd.uniform(-12, 12),
                         col=(255, 225, 170))
        ring(0.8, 0.3, (255, 240, 210))
        star(0.4)
    elif style == "bolt":                                                 # lightning forking out, the body shocked
        ec = _mix(ELECTRIC, col, 0.25)                                    # (electric, a touch of their colour)
        for k in range(4):
            _fx_add_part(game, kind="bolt", x=x, y=y, t0=now + 0.03 * k, dur=0.22, ang=rnd.uniform(0, 2 * math.pi),
                         ln=rnd.uniform(0.9, 1.5) * s, col=ec)
        _fx_add_part(game, kind="bolt", x=x + rnd.uniform(-0.3, 0.3), y=y + 2.2, t0=now, dur=0.18, ang=math.pi / 2,
                     ln=2.3, col=ec)                                       # (one strike down from above)
        _fx_add_part(game, kind="zap", x=x, y=y - 0.45, t0=now, dur=0.6, col=ec)
        star(0.6)
    elif style == "rocks":                                                # stones and dust thrown up
        feet = y - 0.45
        for k in range(int(10 * s)):
            _fx_add_part(game, kind="rock", x=x + rnd.uniform(-0.3, 0.3), y=feet + 0.05, vx=rnd.uniform(-2.0, 2.0),
                         vy=rnd.uniform(3.0, 6.0), t0=now, dur=0.6, r=rnd.uniform(0.04, 0.08), col=(70, 90, 115))
        _fx_dust(game, x, feet, now, n=10, spread=1.6)
        _fx_add_part(game, kind="ring", x=x, y=feet, t0=now, dur=0.35, r0=0.2, r1=1.4 * s, col=(200, 200, 210), flat=0.2)
        star(0.5)
    elif style == "pow":                                                  # a heavy blow: comic impact lines
        _fx_add_part(game, kind="pow", x=x, y=y, t0=now, dur=0.22, r=1.0 * s, col=edge, seed=rnd.random())
        star(0.7)
        sparks(8, 4.0, fwd - 0.8, fwd + 0.8)
    elif style == "drain":                                                # motes pulled out, toward the caster
        for k in range(10):
            _fx_add_part(game, kind="flame", x=x + rnd.uniform(-0.3, 0.3), y=y + rnd.uniform(-0.4, 0.4),
                         vx=-d * rnd.uniform(1.5, 3.0), vy=rnd.uniform(-0.3, 0.6), t0=now, dur=rnd.uniform(0.35, 0.55),
                         r=rnd.uniform(0.04, 0.08), tint=(230, 90, 200))
    elif style == "thorns":                                               # green spikes jab out
        for k in range(7):
            _fx_add_part(game, kind="cut", x=x, y=y, t0=now + 0.02 * k, dur=0.14, ang=rnd.uniform(0, 2 * math.pi),
                         ln=0.45, col=(60, 220, 90), ray=True)
    else:                                                                 # (anything else: the plain burst)
        _fx_burst(game, x, y, d, col, edge, now, n=16, speed=6.0, big=big)
        return
    if big:                                                               # the knockout: the big burst on top
        _fx_burst(game, x, y, d, col, edge, now, n=30, speed=9.0, big=True)


def combat_fx_events(game, now):
    """Look at what changed since the last picture and start the effects for it."""
    st = game.__dict__.setdefault("fx_seen", {})
    for p in (game.p1, game.p2):
        other = game.players[3 - p.pid]
        old = st.get(p.pid)
        air = p.jump_offset > 0.05
        flashing = now < p.flash_until
        age = now - p.attack_started
        qf = now - p.quake_fx
        dash = now < p.dash_until
        wj = p.action[1] if p.action[0] == "WALL JUMP" else None
        if old is not None and wj is not None and abs(wj - old.get("wj", -99.0)) > 0.15:   # kicked off a wall: a puff
            wx = p.x - p.facing * PLAYER_W / 2
            wy = p.ground + p.jump_offset + 0.3
            for k in range(6):
                _fx_add_part(game, kind="dust", x=wx, y=wy + random.uniform(-0.2, 0.3), vx=p.facing * random.uniform(0.5, 1.8),
                             vy=random.uniform(-0.3, 0.6), t0=now, dur=random.uniform(0.3, 0.45), r=random.uniform(0.06, 0.11),
                             col=(185, 185, 195))
            _fx_add_part(game, kind="ring", x=wx, y=wy, t0=now, dur=0.22, r0=0.1, r1=0.55, col=(230, 230, 240))
        new = {"wj": wj if wj is not None else (old or {}).get("wj", -99.0), "flash": flashing, "hp": p.hp, "air": air, "air_t": (old or {}).get("air_t", now), "age": age,
               "qf": qf, "dash": dash, "clash": (old or {}).get("clash", -10.0)}
        if air and not (old or {}).get("air", False):
            new["air_t"] = now
        if old is not None:
            cx, cy = p.x, p.ground + p.jump_offset + 0.5 * PLAYER_H / 0.7
            if flashing and not old["flash"]:                       # struck
                col, edge = _fx_colors(other.weapon, other.accent, getattr(other, "cls", "knight"))
                d = 1 if p.x >= other.x else -1
                ko = p.hp <= 0 < old["hp"]
                _fx_hit(game, getattr(p, "hit_fx", "slash_normal"), cx, cy, d, col, edge, now, big=ko)
                _fx_shake(game, 0.16 if ko else 0.07, 0.5 if ko else 0.2, now)
                if ko:
                    game.ko_flash = now
            elif p.hp <= 0 < old["hp"]:                               # knocked out by something else (a trap ...)
                _fx_burst(game, cx, cy, 1, p.accent, (255, 255, 255), now, n=40, speed=9.0, big=True)
                _fx_shake(game, 0.16, 0.5, now)
                game.ko_flash = now
            if old["air"] and not air and now - old["air_t"] > 0.25:   # landed from a jump: dust
                _fx_dust(game, p.x, p.ground, now)
            if air and not old["air"]:                                # took off: a puff
                _fx_dust(game, p.x, p.ground, now, n=4, spread=0.6)
            if qf < 0.1 and old["qf"] > qf + 0.05 and p.quake_move != "blaze":   # the floor quakes: rocks fly, shake
                rnd = random.Random()
                for k in range(14):
                    side = 1 if k % 2 else -1
                    _fx_add_part(game, kind="rock", x=p.x + side * rnd.uniform(0.2, p.quake_range), y=p.ground + 0.02,
                                 vx=side * rnd.uniform(0.3, 1.5), vy=rnd.uniform(3.0, 6.0), t0=now, dur=0.7,
                                 r=rnd.uniform(0.04, 0.08), col=(70, 90, 115))
                _fx_dust(game, p.x, p.ground, now, n=10, spread=1.6)
                _fx_shake(game, 0.12, 0.35, now)
            if dash and not old["dash"]:                              # dash start: a kick of dust
                _fx_dust(game, p.x, p.ground + p.jump_offset, now, n=5, spread=0.8)
        st[p.pid] = new
    a, b = game.p1, game.p2                                          # blades meeting: both cut at once, close together
    if (0 <= now - a.attack_started < 0.2 and 0 <= now - b.attack_started < 0.2 and abs(a.x - b.x) < 1.8
            and now - st[1]["clash"] > 0.4):
        st[1]["clash"] = now
        mx, my = (a.x + b.x) / 2, (a.ground + a.jump_offset + b.ground + b.jump_offset) / 2 + 0.6
        _fx_burst(game, mx, my, 1, (120, 230, 255), (255, 255, 255), now, n=10, speed=5.0)
        _fx_burst(game, mx, my, -1, (120, 230, 255), (255, 255, 255), now, n=10, speed=5.0)
        _fx_shake(game, 0.06, 0.15, now)


def draw_combat_fx(game, frame, now):
    """Move and draw the sparks, rings, cut flashes, dust and rocks."""
    parts = game.__dict__.setdefault("fx_parts", [])
    dt = min(0.05, max(0.0, now - getattr(game, "fx_t", now)))
    game.fx_t = now
    U = game.U
    aa = cv2.LINE_AA
    keep = []
    glow = []                                                        # (bright bits: drawn again, blurred, to glow)
    for q in parts:
        a = (now - q["t0"]) / q["dur"]
        if a >= 1.0:
            continue
        keep.append(q)
        if a < 0:                                                        # (starts a moment later)
            continue
        k = q["kind"]
        if k == "tex":                                                   # an effect picture: grows, turns, fades
            q["vy"] -= q.get("grav", 0.0) * dt
            q["x"] += q.get("vx", 0.0) * dt
            q["y"] += q.get("vy", 0.0) * dt
            ease = 1.0 - (1.0 - a) ** 3
            size = (q["s0"] + (q["s1"] - q["s0"]) * ease) * U
            fade = (1.0 - a) ** 1.3 * q.get("alpha", 1.0)
            draw_tex(frame, q["tex"], game.sx(q["x"]), game.sy(q["y"]), size, q["col"], fade,
                     rot=q.get("rot", 0.0) + q.get("spin", 0.0) * (now - q["t0"]), stretch=q.get("stretch", 1.0),
                     mode=q.get("mode", "add"))
            continue
        if k in ("spark", "dust", "rock", "shard", "flame"):
            q["vy"] -= {"dust": 0.0, "flame": -2.0, "shard": 6.0}.get(k, 9.0) * dt   # (flames rise)
            if k in ("dust", "flame"):
                q["vx"] *= max(0.0, 1.0 - 4.0 * dt)
                q["vy"] *= max(0.0, 1.0 - 3.0 * dt)
            q["x"] += q["vx"] * dt
            q["y"] += q["vy"] * dt
        X, Y = game.sx(q["x"]), game.sy(q["y"])
        if k == "spark":
            tail = (game.sx(q["x"] - q["vx"] * 0.035), game.sy(q["y"] - q["vy"] * 0.035))
            w = max(1, int(q["w"] * U * (1.0 - a)))
            col = tuple(int(c * (1.0 - 0.5 * a)) for c in q["col"])
            cv2.line(frame, tail, (X, Y), col, w + 1, aa)
            cv2.line(frame, tail, (X, Y), (255, 255, 255), max(1, w // 2), aa)
            glow.append(("line", tail, (X, Y), col, w * 3))
        elif k == "ring":                                                # a shock: no outlined circle any more -
            r = int((q["r0"] + (q["r1"] - q["r0"]) * (1 - (1 - a) ** 3)) * U)
            fl = q.get("flat", 0.8)
            fade = (1.0 - a) ** 1.5
            if fl < 0.35:                                                # on the floor: dust and air rolling outwards
                for side in (-1, 1):
                    for j in range(3):
                        dx = int(r * (0.55 + 0.22 * j))
                        rr = max(2, int((0.06 + 0.05 * j) * U * (0.6 + a)))
                        _blend_ellipse(frame, (X + side * dx, Y - rr // 2), (rr, max(2, int(rr * 0.6))), (170, 170, 178),
                                       0.45 * fade)
                g = _glow_roi(frame, X, Y, r, max(4, int(0.12 * U)), U)
                if g is not None:                                        # (a low flash along the ground)
                    layer, x0, y0, o = g
                    cv2.ellipse(layer, o((X, Y)), (r, max(2, int(0.06 * U))), 0, 0, 360, _sc((235, 235, 245), 0.5 * fade),
                                -1, aa)
                    _fx_add(frame, layer, x0, y0, blur=max(5, int(0.12 * U)))
            else:                                                        # in the air: a soft flash of light swelling
                g = _glow_roi(frame, X, Y, r, max(2, int(r * fl)), U)
                if g is not None:
                    layer, x0, y0, o = g
                    cv2.ellipse(layer, o((X, Y)), (r, max(2, int(r * fl))), 0, 0, 360, _sc(q["col"], 0.35 * fade), -1, aa)
                    cv2.ellipse(layer, o((X, Y)), (max(1, r // 2), max(1, int(r * fl) // 2)), 0, 0, 360,
                                _sc((255, 255, 255), 0.35 * fade), -1, aa)
                    _fx_add(frame, layer, x0, y0, blur=max(5, int(0.25 * U)))
        elif k == "cut":
            grow = min(1.0, a * 4)
            ln = q["ln"] * U * grow
            dx, dy = math.cos(q["ang"]) * ln, math.sin(q["ang"]) * ln
            p0, p1 = (int(X - dx), int(Y - dy)), (int(X + dx), int(Y + dy))
            if q.get("ray"):                                             # (a spike out of the middle)
                p0 = (X, Y)
            w = max(1, int((0.02 if q.get("thin") else 0.05) * U * (1.0 - a)))
            if q.get("thin"):                                            # (the iai line: thin, sharp, tapered ends)
                cv2.line(frame, p0, p1, q["col"], w, aa)
                glow.append(("line", p0, p1, (255, 235, 200), w * 6))
            else:
                cv2.line(frame, p0, p1, q["col"], w + 2, aa)
                cv2.line(frame, p0, p1, (255, 255, 255), max(1, w), aa)
                glow.append(("line", p0, p1, q["col"], w * 4))
        elif k == "crack":                                               # the floor cracking under a jump slash
            rr = random.Random(int(q["seed"] * 1e6))
            fade = 1.0 - a
            for side in (-1, 1):
                for br in range(2):
                    px, py = X, Y
                    ln = q["ln"] * U * (0.6 + 0.4 * rr.random())
                    for seg in range(4):
                        nx = px + side * ln / 4
                        ny = py + int(rr.uniform(-0.05, 0.05) * U) + (br * 2 - 1) * int(0.02 * U)
                        cv2.line(frame, (int(px), int(py)), (int(nx), int(ny)),
                                 tuple(int(c * fade + 20 * (1 - fade)) for c in q["col"]), max(1, int(0.025 * U * fade)), aa)
                        px, py = nx, ny
        elif k == "bolt":                                                # forked lightning, a new shape every 2 frames
            r = q["ln"] * U * min(1.0, a * 5 + 0.3)
            end = (X + math.cos(q["ang"]) * r, Y + math.sin(q["ang"]) * r)
            draw_lightning(frame, (X, Y), end, U, q["col"], width=1.2, seed=(id(q), int(now * 30)), branches=2,
                           fade=(1.0 - a) ** 0.7)
        elif k == "zap":                                                 # shocked: arcs crawling over the body
            draw_electrocuted(frame, X, Y, U, now, (1.0 - a) ** 0.8, q["col"])
        elif k == "shard":                                               # a spinning ice shard
            r = q["r"] * U * (1.0 - 0.4 * a)
            ang = q["spin"] * (now - q["t0"])
            ca, sa = math.cos(ang), math.sin(ang)
            dia = [(0, -1.7), (0.6, 0), (0, 1.7), (-0.6, 0)]
            pts = np.array([(int(X + (u * ca - v * sa) * r), int(Y + (u * sa + v * ca) * r)) for u, v in dia], np.int32)
            cv2.fillPoly(frame, [pts], q["col"], aa)
            cv2.polylines(frame, [pts], True, (255, 255, 255), 1, aa)
        elif k == "flame":                                               # a flame lick: yellow -> orange -> red, rising
            r = max(1, int(q["r"] * U * (1.0 - 0.7 * a)))
            if "tint" in q:
                col = tuple(int(c * (1.0 - 0.5 * a)) for c in q["tint"])
            else:
                col = (int(40 + 60 * (1 - a)), int(220 - 170 * a), 255)
            cv2.circle(frame, (X, Y), r, col, -1, aa)
            cv2.circle(frame, (X, Y), max(1, r // 2), (180, 245, 255) if "tint" not in q else (255, 220, 255), -1, aa)
            glow.append(("ring", (X, Y), r, col, r * 2, 1.0))
        elif k == "pow":                                                 # impact lines all around
            rr = random.Random(int(q["seed"] * 1e6))
            r0 = q["r"] * U * (0.25 + 0.3 * a)
            for j in range(14):
                ang = j * 2 * math.pi / 14 + rr.uniform(-0.1, 0.1)
                ln = q["r"] * U * rr.uniform(0.35, 0.6) * (1.0 - a)
                p0 = (int(X + math.cos(ang) * r0), int(Y + math.sin(ang) * r0))
                p1 = (int(X + math.cos(ang) * (r0 + ln)), int(Y + math.sin(ang) * (r0 + ln)))
                cv2.line(frame, p0, p1, q["col"] if j % 2 else (255, 255, 255), max(1, int(0.03 * U * (1 - a))), aa)
        elif k == "star":
            r = q["r"] * U * (1.0 - a) ** 0.7
            for ang in (0, math.pi / 2, math.pi / 4, -math.pi / 4):
                ln = r if ang in (0, math.pi / 2) else r * 0.5
                dx, dy = math.cos(ang) * ln, math.sin(ang) * ln
                cv2.line(frame, (int(X - dx), int(Y - dy)), (int(X + dx), int(Y + dy)), q["col"],
                         max(1, int(0.03 * U * (1.0 - a))), aa)
            cv2.circle(frame, (X, Y), max(1, int(r * 0.18)), (255, 255, 255), -1, aa)
        elif k == "dust":
            r = max(1, int(q["r"] * U * (0.6 + 0.8 * a) * (1.0 - a * 0.6)))
            col = tuple(int(c * (1.0 - 0.45 * a)) for c in q["col"])
            cv2.circle(frame, (X, Y), r, col, -1, aa)
        elif k == "rock":
            r = max(1, int(q["r"] * U))
            pts = np.array([(X - r, Y), (X - r // 3, Y - r), (X + r, Y - r // 2), (X + r // 2, Y + r)], np.int32)
            cv2.fillPoly(frame, [pts], q["col"], aa)
            cv2.polylines(frame, [pts], True, (30, 35, 45), 1, aa)
    game.fx_parts = keep
    if glow:                                                         # the glow: one layer over the busy area, blurred
        xs, ys = [], []
        for g in glow:
            if g[0] == "line":
                xs += [g[1][0], g[2][0]]
                ys += [g[1][1], g[2][1]]
            else:
                xs += [g[1][0] - g[2], g[1][0] + g[2]]
                ys += [g[1][1] - g[2], g[1][1] + g[2]]
        got = _fx_layer(frame, list(zip(xs, ys)), 0.3 * U)
        if got is not None:
            layer, x0, y0 = got
            for g in glow:
                col = tuple(int(c * 0.6) for c in g[3])
                if g[0] == "line":
                    cv2.line(layer, (g[1][0] - x0, g[1][1] - y0), (g[2][0] - x0, g[2][1] - y0), col, max(2, g[4]), aa)
                else:
                    fl = g[5] if len(g) > 5 else 0.8
                    cv2.ellipse(layer, (g[1][0] - x0, g[1][1] - y0), (g[2], max(1, int(g[2] * fl))), 0, 0, 360, col,
                                max(2, g[4]), aa)
            h, w = layer.shape[:2]                                   # (blurred at half size: quick)
            small = cv2.resize(layer, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
            kk = max(3, int(0.12 * U)) | 1
            small = cv2.GaussianBlur(small, (kk, kk), 0)
            frame[y0:y0 + h, x0:x0 + w] = cv2.add(frame[y0:y0 + h, x0:x0 + w], cv2.resize(small, (w, h)))


def apply_combat_shake(game, frame, now):
    """The screen shake (and the knockout's white flash) on everything drawn so far."""
    if FX_KO_FLASH and 0 <= now - getattr(game, "ko_flash", -10.0) < 0.12:
        k = 1.0 - (now - game.ko_flash) / 0.12
        cv2.convertScaleAbs(frame, dst=frame, alpha=1.0 - 0.55 * k, beta=255 * 0.55 * k)
    left = getattr(game, "shake_until", 0.0) - now
    if not FX_SHAKE or left <= 0:
        return
    amp = game.shake_amp * game.U * left / max(1e-6, game.shake_dur)
    dx, dy = int(round(random.uniform(-1, 1) * amp)), int(round(random.uniform(-1, 1) * amp * 0.7))
    if dx or dy:
        h, w = frame.shape[:2]
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        frame[:] = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def draw_afterimages(game, frame, p, X, feet, fs, now):
    """Dashing: three see-through copies of the fighter in their colour, trailing behind."""
    h, w = frame.shape[:2]
    U = game.U
    for k in (3, 2, 1):
        gx = X - p.dash_dir * int(k * 0.32 * U)
        x0, x1 = max(0, gx - int(1.7 * U)), min(w, gx + int(1.7 * U))
        y0, y1 = max(0, feet - int(2.3 * U)), min(h, feet + int(0.3 * U))
        if x1 <= x0 or y1 <= y0:
            continue
        under = frame[y0:y1, x0:x1].copy()
        draw_fighter(frame, gx, feet, fs, 0.0, False, p.facing, p.crouch_amt, not p.on_ground, p.accent, False,
                     p.attack_kind, stride=p.x - p.dash_dir * k * 0.3, moving=True, weapon=p.weapon,
                     cls=getattr(p, "cls", "knight"))
        spot = frame[y0:y1, x0:x1]
        mask = np.any(spot != under, axis=2)
        tint = np.empty_like(spot)
        tint[:] = p.accent
        ghost = cv2.addWeighted(spot, 0.35, tint, 0.65, 0)
        a = 0.55 - 0.13 * k
        mix = cv2.addWeighted(ghost, a, under, 1.0 - a, 0)
        spot[:] = under
        spot[mask] = mix[mask]


def draw_special_projectile(frame, game, wv, now):
    """The flying moves that don't just fly: a fireball's BURST, the ICE spikes along the floor, the LASER (its thin
    aiming line, then the beam)."""
    U, sx, sy = game.U, game.sx, game.sy
    aa = cv2.LINE_AA
    kind, d = wv["kind"], wv["dir"]
    level = wv.get("level", 0.0)
    col = game.players[wv["owner"]].accent
    if kind == "boom":                                                   # a ball of fire swelling and fading
        a = min(1.0, (now - wv["born"]) / 0.45)
        cx, cy = sx(wv["x"]), sy(level + wv.get("h", 0.0) + 0.3)
        if have_fx_tex():                                                # (pictures: fire, a flash, smoke rising)
            R = PROJECTILES["fireball"]["boom"] * U
            draw_tex(frame, "smoke_09", cx, cy - int(a * 0.5 * U), R * (1.2 + 1.2 * a), (50, 50, 60), 0.6 * (1 - a), mode="over")
            draw_tex(frame, "fire_01", cx, cy, R * (1.0 + 1.4 * a), (30, 120, 255), 1.0 - a, rot=a * 90)
            draw_tex(frame, "fire_02", cx, cy, R * (0.8 + 1.0 * a), (60, 200, 255), 1.0 - a, rot=-a * 120)
            draw_tex(frame, "flare_01", cx, cy, R * 2.5 * (1 - a * 0.5), (160, 235, 255), max(0.0, 1 - 2 * a))
            return
        r = int(PROJECTILES["fireball"]["boom"] * U * (0.35 + 0.75 * (1 - (1 - a) ** 3)))
        got = _fx_layer(frame, [(cx - r, cy - r), (cx + r, cy + r)], 0.2 * U)
        if got is not None:
            layer, x0, y0 = got
            fade = 1.0 - a
            c = (cx - x0, cy - y0)
            cv2.circle(layer, c, r, (0, int(70 * fade), int(200 * fade)), -1, aa)
            cv2.circle(layer, c, int(r * 0.7), (int(30 * fade), int(150 * fade), int(255 * fade)), -1, aa)
            cv2.circle(layer, c, int(r * 0.4 * fade + 1), (int(170 * fade), int(240 * fade), int(255 * fade)), -1, aa)
            cv2.ellipse(layer, (c[0], c[1] + int(0.3 * U)), (int(r * 1.2), max(1, int(r * 0.22))), 0, 0, 360,
                        (int(40 * fade), int(160 * fade), int(255 * fade)), max(1, int(0.05 * U)), aa)
            _fx_add(frame, layer, x0, y0, blur=max(3, int(0.15 * U)))
        rnd = random.Random(int(wv["x"] * 1000))
        for k in range(10):                                              # flying embers
            ang = rnd.uniform(-math.pi, 0)
            dist = r * (0.6 + 0.9 * a) * rnd.uniform(0.7, 1.2)
            p = (int(cx + math.cos(ang) * dist), int(cy + math.sin(ang) * dist + a * a * 0.4 * U))
            cv2.circle(frame, p, max(1, int(0.035 * U * (1 - a))), (90, 220, 255), -1, aa)
        return
    if kind == "icicle":                                                 # spikes bursting up along the floor
        spec = PROJECTILES["icicle"]
        step = 0.28
        dist = abs(wv["x"] - wv["x0"])
        stop = wv.get("stop")
        n = int(dist / step) + 1
        for k in range(n):
            dd = k * step
            erupt = wv["born"] + dd / spec["speed"]
            age = now - erupt
            if age < 0:
                continue
            up = min(1.0, age / 0.07)
            down = max(0.0, (age - 0.3) / 0.25)
            if stop is not None:
                down = max(down, (now - stop) / 0.4)
            hgt = ICE_SPIKE_H * up * max(0.0, 1.0 - down) * (0.8 + 0.4 * ((k * 37) % 7) / 7)
            if hgt <= 0.02:
                continue
            x = wv["x0"] + d * dd
            bx, by = sx(x), sy(level)
            w = int(0.11 * U)
            lean = int(d * 0.06 * U)
            tip = (bx + lean, sy(level + hgt))
            pts = np.array([(bx - w, by), tip, (bx + w, by)], np.int32)
            cv2.fillPoly(frame, [pts], (250, 215, 160), aa)
            cv2.fillPoly(frame, [np.array([(bx, by), tip, (bx + w, by)], np.int32)], (215, 160, 95), aa)
            cv2.polylines(frame, [pts], True, (255, 245, 230), max(1, int(0.012 * U)), aa)
        return
    if kind == "laser":                                                  # aim, then the beam
        spec = PROJECTILES["laser"]
        y = sy(level + wv.get("h", 0.0) + 0.17)
        x0 = sx(wv["x0"])
        ec = _mix(ELECTRIC, col, 0.35)
        fired = wv.get("fired")
        if fired is None:                                                # AIMING: sparks spiral in, a crackling line
            a = min(1.0, (now - wv["born"]) / spec["charge"])
            x1 = sx(wv["x0"] + d * spec["range"])
            if int(now * 30) % 2 == 0 or a > 0.6:
                cv2.line(frame, (x0, y), (x1, y), _sc(ec, 0.5 + 0.5 * a), max(1, int(0.012 * U)), aa)
            for j in range(10):                                          # sparks drawn in toward the muzzle
                ang = j * 0.63 + now * 9
                r = (1.0 - ((now * 2.5 + j / 10) % 1.0)) * 0.6 * U
                cv2.circle(frame, (x0 + int(math.cos(ang) * r), y + int(math.sin(ang) * r)), max(1, int(0.03 * U)),
                           ELECTRIC_HOT, -1, aa)
            draw_tex(frame, "flare_01", x0, y, (0.6 + 1.2 * a) * U, ec, 0.5 + 0.5 * a)
            if a > 0.3:                                                  # little arcs at the muzzle
                ang = random.Random(int(now * 30)).uniform(0, 2 * math.pi)
                draw_lightning(frame, (x0, y), (x0 + math.cos(ang) * 0.35 * U, y + math.sin(ang) * 0.35 * U), U, ec,
                               width=0.5, seed=int(now * 30), branches=0, glow=False)
            return
        a = min(1.0, (now - fired) / spec["beam"])                       # THE BEAM
        x1 = sx(wv["x"])
        fade = 1.0 - a
        th = max(3, int(0.24 * U * (1.0 - 0.5 * a) * (0.9 + 0.1 * math.sin(now * 90))))
        xs = np.linspace(x0, x1, 24)
        wob = [y + int(math.sin(i * 1.3 + now * 70) * 0.025 * U) for i in range(24)]
        pts = np.array(list(zip(xs.astype(int), wob)), np.int32)
        got = _fx_layer(frame, [(min(x0, x1), y - th * 3), (max(x0, x1), y + th * 3)], 0.3 * U)
        if got is not None:
            layer, lx, ly = got
            cv2.polylines(layer, [pts - np.array([lx, ly], np.int32)], False, _sc(ec, 0.9 * fade), th * 3, aa)
            _fx_add(frame, layer, lx, ly, blur=max(5, int(0.35 * U)))
        cv2.polylines(frame, [pts], False, _sc(ec, fade), th, aa)
        cv2.polylines(frame, [pts], False, _sc(ELECTRIC_HOT, fade), max(2, th // 2), aa)
        cv2.polylines(frame, [pts], False, (255, 255, 255), max(1, th // 5), aa)
        rnd = random.Random(int(now * 30))
        for j in range(3):                                               # lightning twisting along the beam
            s0 = rnd.uniform(0.0, 0.6)
            p0 = (x0 + (x1 - x0) * s0, y + rnd.uniform(-1, 1) * th)
            p1 = (x0 + (x1 - x0) * min(1.0, s0 + rnd.uniform(0.2, 0.4)), y + rnd.uniform(-1, 1) * th * 1.5)
            draw_lightning(frame, p0, p1, U, ec, width=0.5, seed=rnd.random(), branches=1, fade=fade, glow=False)
        draw_tex(frame, "flare_01", x0, y, 1.6 * U, ec, fade)            # muzzle flash and the far end burning
        draw_tex(frame, "star_09", x1, y, 1.3 * U * (1 + a), ELECTRIC_HOT, fade)


# --------------------------------- SKILL EFFECTS: glowing shapes instead of plain coloured lines ---------------------------
def _glow_roi(frame, cx, cy, rx, ry, U):
    """A black layer over (cx, cy) +- (rx, ry) to draw glowing things on: (layer, x0, y0, offset fn) or None."""
    got = _fx_layer(frame, [(cx - rx, cy - ry), (cx + rx, cy + ry)], 0.25 * U)
    if got is None:
        return None
    layer, x0, y0 = got
    return layer, x0, y0, (lambda p: (int(p[0]) - x0, int(p[1]) - y0))


def _sc(col, k):
    return tuple(int(max(0, min(255, c * k))) for c in col)


# --------------------------------- LIGHTNING: real forked bolts, not zigzag lines ------------------------------------------
ELECTRIC = (255, 190, 120)      # the electric colour (blue-white; BGR) - lightning is mostly this whatever the weapon
ELECTRIC_HOT = (255, 235, 210)  # its hot core


def _bolt_path(p0, p1, rnd, rough=0.22, depth=6):
    """A lightning path from p0 to p1: split in the middle again and again, each middle pushed sideways a little
    (less each time) - the jagged, natural look."""
    pts = [p0, p1]
    off = math.hypot(p1[0] - p0[0], p1[1] - p0[1]) * rough
    for _ in range(depth):
        new = [pts[0]]
        for a, b in zip(pts, pts[1:]):
            mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            dx, dy = b[0] - a[0], b[1] - a[1]
            ln = math.hypot(dx, dy) or 1.0
            k = rnd.uniform(-off, off)
            new += [(mx - dy / ln * k, my + dx / ln * k), b]
        pts = new
        off *= 0.55
    return pts


def draw_lightning(frame, p0, p1, U, col=ELECTRIC, width=1.0, seed=None, branches=3, fade=1.0, glow=True):
    """A forked lightning bolt from p0 to p1 (pixels): a wide blurred glow, the coloured bolt, a white-hot core,
    and thinner branches forking off it. seed: the same shape while it stays the same (change it to flicker)."""
    rnd = random.Random(hash(seed) if isinstance(seed, tuple) else seed)
    main = _bolt_path(p0, p1, rnd)
    paths = [(main, 1.0)]
    for _ in range(branches):                                            # forks off the main bolt
        i = rnd.randrange(len(main) // 5, max(len(main) // 5 + 1, len(main) * 4 // 5))
        a = main[i]
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        ang = math.atan2(dy, dx) + rnd.choice((-1, 1)) * rnd.uniform(0.4, 1.1)
        ln = math.hypot(dx, dy) * rnd.uniform(0.2, 0.45)
        paths.append((_bolt_path(a, (a[0] + math.cos(ang) * ln, a[1] + math.sin(ang) * ln), rnd, depth=4), 0.5))
    w = max(1.0, 0.03 * U * width) * fade
    if glow:
        xs = [p[0] for pth, _ in paths for p in pth]
        ys = [p[1] for pth, _ in paths for p in pth]
        got = _fx_layer(frame, list(zip(xs, ys)), 0.35 * U)
        if got is not None:
            layer, x0, y0 = got
            for pth, k in paths:
                arr = np.array([(int(x) - x0, int(y) - y0) for x, y in pth], np.int32)
                cv2.polylines(layer, [arr], False, _sc(col, 0.55 * fade), max(2, int(w * 6 * k)), cv2.LINE_AA)
            h, ww = layer.shape[:2]                                      # (a wide soft glow, blurred at half size)
            small = cv2.resize(layer, (max(1, ww // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
            kk = max(3, int(0.18 * U)) | 1
            small = cv2.GaussianBlur(small, (kk, kk), 0)
            layer = cv2.add(cv2.resize(small, (ww, h)), cv2.GaussianBlur(layer, (5, 5), 0))
            frame[y0:y0 + h, x0:x0 + ww] = cv2.add(frame[y0:y0 + h, x0:x0 + ww], layer)
    for pth, k in paths:
        arr = np.array([(int(x), int(y)) for x, y in pth], np.int32)
        cv2.polylines(frame, [arr], False, _sc(col, fade), max(1, int(w * 2 * k)), cv2.LINE_AA)
        cv2.polylines(frame, [arr], False, _sc(ELECTRIC_HOT, fade), max(1, int(w * k)), cv2.LINE_AA)


def draw_electrocuted(frame, X, feet, U, now, k=1.0, col=ELECTRIC):
    """Little arcs crawling over a body (shocked): short bolts between points on it, new ones every frame."""
    rnd = random.Random(int(now * 40))
    for _ in range(3):
        a = (X + rnd.uniform(-0.3, 0.3) * U, feet - rnd.uniform(0.05, 0.75) * U)
        ang = rnd.uniform(0, 2 * math.pi)
        ln = rnd.uniform(0.2, 0.45) * U
        b = (a[0] + math.cos(ang) * ln, a[1] + math.sin(ang) * ln)
        draw_lightning(frame, a, b, U, col, width=0.6, seed=rnd.random(), branches=1, fade=k, glow=False)
    g = _glow_roi(frame, X, feet - int(0.4 * U), int(0.5 * U), int(0.6 * U), U)
    if g is not None:
        layer, x0, y0, o = g
        cv2.ellipse(layer, o((X, feet - int(0.4 * U))), (int(0.35 * U), int(0.5 * U)), 0, 0, 360,
                    _sc(col, 0.35 * k * (0.6 + 0.4 * rnd.random())), -1, cv2.LINE_AA)
        _fx_add(frame, layer, x0, y0, blur=max(5, int(0.3 * U)))


def fx_shield_dome(frame, X, cy, U, col, now, left):
    """SHIELD: a dome of light: a faint filled bubble, a honeycomb on it, a bright rim, a shine turning round."""
    blink = 1.0 if left > 0.4 else (0.35 if int(now * 14) % 2 else 1.0)
    rx, ry = int(0.62 * U), int(0.7 * U)
    got = _glow_roi(frame, X, cy, rx, ry, U)
    if got is None:
        return
    layer, x0, y0, o = got
    c = o((X, cy))
    cv2.ellipse(layer, c, (rx, ry), 0, 0, 360, _sc(col, 0.22 * blink), -1, cv2.LINE_AA)
    mask = np.zeros(layer.shape[:2], np.uint8)
    cv2.ellipse(mask, c, (rx - 2, ry - 2), 0, 0, 360, 255, -1)
    grid = np.zeros_like(layer)
    hs = max(4, int(0.16 * U))                                           # the honeycomb
    for j in range(-6, 7):
        for i in range(-6, 7):
            hx = c[0] + int(i * hs * 1.5)
            hy = c[1] + int((j + (0.5 if i % 2 else 0)) * hs * 1.73)
            pts = np.array([(hx + int(math.cos(a) * hs), hy + int(math.sin(a) * hs)) for a in np.arange(6) * math.pi / 3],
                           np.int32)
            cv2.polylines(grid, [pts], True, _sc(col, 0.45 * blink), 1, cv2.LINE_AA)
    grid[mask == 0] = 0
    cv2.add(layer, grid, dst=layer)
    cv2.ellipse(layer, c, (rx, ry), 0, 0, 360, _sc(col, blink), max(2, int(0.05 * U)), cv2.LINE_AA)
    a0 = (now * 160) % 360                                               # the shine going round
    cv2.ellipse(layer, c, (rx, ry), 0, a0, a0 + 70, _sc((255, 255, 255), blink), max(2, int(0.04 * U)), cv2.LINE_AA)
    cv2.ellipse(layer, (c[0] - rx // 3, c[1] - ry // 2), (rx // 4, ry // 8), -30, 0, 360, _sc((255, 255, 255), 0.5 * blink),
                -1, cv2.LINE_AA)
    _fx_add(frame, layer, x0, y0, blur=max(3, int(0.1 * U)))
    draw_tex(frame, "circle_03", X, cy, 1.6 * U, _sc(col, blink), 0.7, stretch=1.12)


def fx_fire_aura(frame, X, feet, U, now):
    """Flame AURA: tongues of fire licking up all round the body, embers flying off."""
    rx, top = int(0.6 * U), feet - int(1.35 * U)
    got = _glow_roi(frame, X, (feet + top) // 2, rx + int(0.2 * U), (feet - top) // 2 + int(0.3 * U), U)
    if got is None:
        return
    layer, x0, y0, o = got
    for ring, (col, hk, wk) in enumerate((((0, 50, 200), 1.0, 1.0), ((0, 130, 255), 0.75, 0.75), ((90, 220, 255), 0.45, 0.5))):
        for k in range(14):
            ph = now * (7 + ring) + k * 1.7
            bx = X + int((k / 13 - 0.5) * 2 * rx * 0.95)
            base = feet - int(0.05 * U)
            h = int((0.6 + 0.55 * (1 - abs(k / 13 - 0.5) * 2)) * U * hk * (0.75 + 0.25 * math.sin(ph)))
            w = int(0.13 * U * wk)
            sway = int(math.sin(ph * 1.3) * 0.08 * U)
            pts = np.array([o((bx - w, base)), o((bx + sway, base - h)), o((bx + w, base))], np.int32)
            cv2.fillPoly(layer, [pts], col, cv2.LINE_AA)
    _fx_add(frame, layer, x0, y0, blur=max(3, int(0.12 * U)))
    if have_fx_tex():                                                    # (pictures: flames rising all round)
        for k in range(7):
            ph = (now * 1.8 + k / 7) % 1.0
            fx_ = X + int((k / 6 - 0.5) * 1.1 * U)
            draw_tex(frame, "flame_05" if k % 2 else "flame_06", fx_, feet - int((0.35 + 0.6 * ph) * U), 0.55 * U,
                     (30, 140, 255), (1 - ph) * 0.9, stretch=1.6)
    rnd = random.Random(int(now * 8))
    for k in range(6):                                                   # embers
        ph = (now * 1.5 + k / 6) % 1.0
        ex = X + int(math.sin(k * 2.3 + now) * rx)
        ey = feet - int((0.3 + 1.4 * ph) * U)
        cv2.circle(frame, (ex, ey), max(1, int(0.035 * U * (1 - ph))), (120, 230, 255), -1, cv2.LINE_AA)


def fx_mirror_prism(frame, X, cy, U, col, now):
    """Energy MIRROR: a big crystal turning round you (two points, a ring of six facets), glassy faces lit as they
    turn towards you, bright edges and sparkles."""
    r, h = 0.66 * U, 0.95 * U
    got = _glow_roi(frame, X, cy, int(r) + 6, int(h) + 6, U)
    if got is None:
        return
    layer, x0, y0, o = got
    angs = [now * 1.4 + k * math.pi / 3 for k in range(6)]
    ring = [(X + math.cos(a) * r, cy - 0.15 * U + math.sin(a) * 0.12 * U) for a in angs]   # (tilted a little)
    top, bot = (X, cy - h), (X, cy + h * 0.85)
    faces = []
    for k in range(6):
        a, b = angs[k], angs[(k + 1) % 6]
        lit = math.sin((a + b) / 2)                                     # > 0: turned towards you
        for apex in (top, bot):
            faces.append((lit, (ring[k], ring[(k + 1) % 6], apex), apex is top))
    for lit, tri, up in sorted(faces, key=lambda f: f[0]):
        pts = np.array([o(p) for p in tri], np.int32)
        k = (0.1 + 0.35 * max(0.0, lit)) * (1.0 if up else 0.75)
        cv2.fillPoly(layer, [pts], _sc(col, k), cv2.LINE_AA)
        if lit > -0.2:
            cv2.polylines(layer, [pts], True, _sc(col, 0.4 + 0.6 * max(0.0, lit)), max(1, int(0.02 * U)), cv2.LINE_AA)
    for k in range(6):                                                   # sparkles on the facets in front
        if math.sin(angs[k]) > 0.3:
            px, py = o(ring[k])
            s = max(2, int(0.09 * U * (0.5 + 0.5 * math.sin(now * 9 + k))))
            cv2.line(layer, (px - s, py), (px + s, py), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.line(layer, (px, py - s), (px, py + s), (255, 255, 255), 1, cv2.LINE_AA)
    _fx_add(frame, layer, x0, y0, blur=max(3, int(0.08 * U)))


def fx_parry(frame, X, feet, facing, U, now):
    """Katana PARRY: the blade held ready - a crescent of cold light in front, petals drifting, a glint."""
    cx, cy = X + facing * int(0.35 * U), feet - int(0.7 * U)
    got = _glow_roi(frame, cx, cy, int(0.6 * U), int(0.8 * U), U)
    if got is None:
        return
    layer, x0, y0, o = got
    a0, a1 = (-75, 75) if facing > 0 else (105, 255)
    pulse = 0.7 + 0.3 * math.sin(now * 12)
    cv2.ellipse(layer, o((cx, cy)), (int(0.4 * U), int(0.7 * U)), 0, a0, a1, _sc((255, 240, 230), pulse),
                max(3, int(0.07 * U)), cv2.LINE_AA)
    cv2.ellipse(layer, o((cx, cy)), (int(0.32 * U), int(0.62 * U)), 0, a0, a1, _sc((255, 200, 160), 0.5 * pulse),
                max(2, int(0.04 * U)), cv2.LINE_AA)
    _fx_add(frame, layer, x0, y0, blur=max(3, int(0.12 * U)))
    for k in range(5):                                                   # petals drifting down slowly
        ph = (now * 0.6 + k / 5) % 1.0
        px = cx + int(math.sin(now * 2 + k * 1.9) * 0.5 * U)
        py = feet - int((1.4 - 1.3 * ph) * U)
        ang = (now * 200 + k * 70) % 360
        cv2.ellipse(frame, (px, py), (max(2, int(0.05 * U)), max(1, int(0.025 * U))), ang, 0, 360, (200, 170, 255), -1, cv2.LINE_AA)
    tw = int((0.07 + 0.07 * abs(math.sin(now * 16))) * U)
    gx, gy = cx + facing * int(0.38 * U), cy - int(0.3 * U)
    cv2.line(frame, (gx - tw, gy), (gx + tw, gy), (255, 255, 255), max(1, int(0.02 * U)), cv2.LINE_AA)
    cv2.line(frame, (gx, gy - tw), (gx, gy + tw), (255, 255, 255), max(1, int(0.02 * U)), cv2.LINE_AA)


def fx_magic_circle(frame, X, feet, U, col, now, k=1.0):
    """Mage WARD: a magic circle turning on the floor under you (rings, runes, a six-pointed star), glowing."""
    rx, ry = int(0.75 * U), int(0.2 * U)
    got = _glow_roi(frame, X, feet, rx + 4, ry + 4, U)
    if got is None:
        return
    layer, x0, y0, o = got
    c = o((X, feet))
    br = 0.45 + 0.55 * k
    for rr, w in ((1.0, 2), (0.82, 1), (0.5, 1)):
        cv2.ellipse(layer, c, (int(rx * rr), max(1, int(ry * rr))), 0, 0, 360, _sc(col, br), max(1, int(w * 0.02 * U)), cv2.LINE_AA)
    for j in range(16):                                                  # runes between the rings
        a = now * 0.8 + j * math.pi / 8
        p0 = (c[0] + int(math.cos(a) * rx * 0.86), c[1] + int(math.sin(a) * ry * 0.86))
        p1 = (c[0] + int(math.cos(a + 0.12) * rx * 0.96), c[1] + int(math.sin(a + 0.12) * ry * 0.96))
        cv2.line(layer, p0, p1, _sc(col, br), max(1, int(0.02 * U)), cv2.LINE_AA)
    for tri in (0, 1):                                                   # the star
        pts = [(c[0] + int(math.cos(-now * 1.2 + tri * math.pi / 3 + j * 2 * math.pi / 3) * rx * 0.8),
                c[1] + int(math.sin(-now * 1.2 + tri * math.pi / 3 + j * 2 * math.pi / 3) * ry * 0.8)) for j in range(3)]
        cv2.polylines(layer, [np.array(pts, np.int32)], True, _sc(col, br), max(1, int(0.02 * U)), cv2.LINE_AA)
    _fx_add(frame, layer, x0, y0, blur=max(3, int(0.06 * U)))
    draw_tex(frame, "magic_02", X, feet, 1.7 * U, _sc(col, br), 0.8, rot=now * 40, stretch=0.27)
    for j in range(4):                                                   # motes rising from it
        ph = (now * 0.7 + j / 4) % 1.0
        a = j * 1.6 + now * 0.5
        cv2.circle(frame, (X + int(math.cos(a) * rx * 0.7), feet - int(ph * 1.3 * U)), max(1, int(0.03 * U * (1 - ph))),
                   _sc(col, 1.0), -1, cv2.LINE_AA)


def fx_shove_wave(frame, X, feet, facing, U, a):
    """Heavy SHOVE: a wall of pushed air: a glowing curved front, rings behind it, dust and speed lines."""
    cx = X + facing * int((0.5 + 1.4 * a) * U)
    cy = feet - int(0.55 * U)
    got = _glow_roi(frame, cx, cy, int(0.8 * U), int(0.9 * U), U)
    if got is not None:
        layer, x0, y0, o = got
        fade = 1.0 - a
        a0, a1 = (-80, 80) if facing > 0 else (100, 260)
        for j, (rk, kk) in enumerate(((1.0, 1.0), (0.75, 0.55), (0.5, 0.3))):
            cc = o((cx - facing * int(j * 0.18 * U), cy))
            cv2.ellipse(layer, cc, (int((0.25 + 0.2 * a) * U * rk), int((0.6 + 0.3 * a) * U * rk)), 0, a0, a1,
                        _sc((235, 240, 255), fade * kk), max(2, int(0.09 * U * fade)), cv2.LINE_AA)
        for j in range(5):                                               # speed lines
            ly = cy + int((j - 2) * 0.2 * U)
            p0 = o((cx - facing * int((0.4 + 0.1 * j % 2) * U), ly))
            p1 = o((cx - facing * int(1.0 * U), ly))
            cv2.line(layer, p0, p1, _sc((220, 220, 235), 0.6 * fade), max(1, int(0.02 * U)), cv2.LINE_AA)
        _fx_add(frame, layer, x0, y0, blur=max(3, int(0.1 * U)))
    for j in range(4):                                                   # dust kicked up along the floor
        dx = cx - facing * int((0.2 + 0.25 * j) * U)
        r = max(2, int((0.1 + 0.12 * a) * U))
        _blend_ellipse(frame, (dx, feet - r // 2), (r, max(2, r // 2)), (165, 165, 172), 0.5 * (1.0 - a))


def fx_glow_path(frame, pts, col, width, U, core=True):
    """A glowing line along pts (a blurred halo under a bright core)."""
    if len(pts) < 2:
        return
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    got = _fx_layer(frame, list(zip(xs, ys)), width * 2 + 0.2 * U)
    if got is None:
        return
    layer, x0, y0 = got
    arr = np.array([(int(x) - x0, int(y) - y0) for x, y in pts], np.int32)
    cv2.polylines(layer, [arr], False, _sc(col, 0.8), max(2, int(width * 2.2)), cv2.LINE_AA)
    _fx_add(frame, layer, x0, y0, blur=max(3, int(width * 3)))
    arr2 = np.array([(int(x), int(y)) for x, y in pts], np.int32)
    cv2.polylines(frame, [arr2], False, col, max(1, int(width)), cv2.LINE_AA)
    if core:
        cv2.polylines(frame, [arr2], False, (255, 255, 255), max(1, int(width * 0.4)), cv2.LINE_AA)


def fx_wave_glow(frame, cx, cy, d, U, col):
    """The sword wave: a glowing filled crescent under the drawn one."""
    got = _glow_roi(frame, cx, cy, int(0.5 * U), int(0.5 * U), U)
    if got is None:
        return
    layer, x0, y0, o = got
    a0, a1 = (-80, 80) if d > 0 else (100, 260)
    c = o((cx, cy))
    cv2.ellipse(layer, c, (int(0.2 * U), int(WAVE_H / 2 * U * 1.1)), 0, a0, a1, _sc(col, 0.9), -1, cv2.LINE_AA)
    cv2.ellipse(layer, (c[0] - d * int(0.08 * U), c[1]), (int(0.16 * U), int(WAVE_H / 2 * U)), 0, a0, a1, (0, 0, 0), -1,
                cv2.LINE_AA)
    for k in range(1, 4):                                                # a trail of light behind it
        cv2.ellipse(layer, (c[0] - d * int(k * 0.14 * U), c[1]), (int(0.16 * U), int(WAVE_H / 2 * U * (1 - 0.15 * k))), 0,
                    a0, a1, _sc(col, 0.45 / k), max(2, int(0.05 * U)), cv2.LINE_AA)
    _fx_add(frame, layer, x0, y0, blur=max(3, int(0.12 * U)))


def draw_status(frame, x, feet, U, now, burning=False, frozen=False):
    """Burning (flame sword) / frozen (frost sword) around a fighter. U = 1 unit in pixels."""
    if burning:
        for k in range(6):
            ph = (now * 2.0 + k / 6.0) % 1.0
            px = x + int((k - 2.5) * 0.12 * U + math.sin(now * 9 + k) * 0.04 * U)
            py = feet - int((0.1 + 1.4 * ph) * U)
            r = max(2, int((1 - ph) * 0.07 * U))
            cv2.circle(frame, (px, py), r, (20, 110 + int(120 * (1 - ph)), 255), -1, cv2.LINE_AA)
    if frozen:
        cv2.ellipse(frame, (x, feet), (max(4, int(0.5 * U)), max(2, int(0.1 * U))), 0, 0, 360,
                    (255, 225, 165), max(2, int(U / 40)), cv2.LINE_AA)
        for k in range(4):                      # snowflakes going round
            a = now * 2.2 + k * math.pi / 2
            px, py = x + int(math.cos(a) * 0.45 * U), feet - int((0.7 + 0.35 * math.sin(a)) * U)
            r = max(2, int(0.06 * U))
            for d in range(3):
                b = d * math.pi / 3
                cv2.line(frame, (px - int(r * math.cos(b)), py - int(r * math.sin(b))),
                         (px + int(r * math.cos(b)), py + int(r * math.sin(b))), (255, 240, 210), max(1, int(U / 60)), cv2.LINE_AA)


CLASS_LOOKS = {   # colours (BGR) and build of each character; the knight uses the art style's own colours
    "ninja": {"armor": (70, 48, 40), "armor_dark": (46, 30, 26), "cloth": (38, 32, 32), "bulk": 0.82},
    "samurai": {"armor": (52, 48, 168), "armor_dark": (34, 32, 112), "cloth": (32, 30, 36), "bulk": 0.95},
    "heavy": {"armor": (128, 122, 116), "armor_dark": (82, 78, 74), "cloth": (50, 46, 44), "bulk": 1.35},
    "mage": {"armor": (128, 52, 92), "armor_dark": (92, 36, 66), "cloth": (60, 40, 50), "bulk": 0.9},
}


def draw_spell(frame, game, sp, now):
    """A mage METEOR (a red ring where it will land, the rock falling, then a blast) or a CHAIN bolt."""
    aa = cv2.LINE_AA
    U = game.U
    X, Y = game.sx(sp["x"]), game.sy(sp["level"])
    if sp["kind"] == "meteor":
        if now < sp["at"]:
            k = 1.0 - (sp["at"] - now) / METEOR_DELAY
            rx = int((METEOR_R + PLAYER_W / 2) * U)
            pulse = 0.5 + 0.5 * math.sin(now * (10 + 20 * k))
            _blend_ellipse(frame, (X, Y), (rx, max(3, int(0.12 * U))), _danger_col(), 0.2 + 0.35 * k * pulse)
            if FX_ON:                                                    # a burning magic circle where it will land
                fx_magic_circle(frame, X, Y, U, (40, 80, 255), now * 2, 0.4 + 0.6 * k)
            else:
                cv2.ellipse(frame, (X, Y), (rx, max(3, int(0.12 * U))), 0, 0, 360, _danger_col(), max(1, int(0.03 * U)), aa)
            if k > 0.45:                                                 # the rock coming down
                f = (k - 0.45) / 0.55
                cy = int(-0.6 * U + (Y + 0.6 * U) * f * f)
                cx = X - int((1.0 - f) * 1.5 * U)
                for j in range(5, 0, -1):
                    cv2.circle(frame, (cx - int(j * 0.14 * U), cy - int(j * 0.2 * U)), max(2, int((0.22 - j * 0.03) * U)),
                               (40, 120 + j * 20, 255), -1, aa)
                cv2.circle(frame, (cx, cy), max(3, int(0.25 * U)), (60, 70, 90), -1, aa)
                cv2.circle(frame, (cx, cy), max(3, int(0.25 * U)), (40, 140, 255), max(1, int(0.04 * U)), aa)
        else:
            a = (now - sp["at"]) / 0.45
            _blend_ellipse(frame, (X, Y - int(0.3 * U)), (int((0.6 + 0.9 * a) * U), int((0.4 + 0.5 * a) * U)),
                           (40, 150, 255), 0.6 * (1.0 - a))
            for j in range(8):
                ang = j * math.pi / 7
                r = (0.4 + 1.0 * a) * U
                cv2.circle(frame, (X + int(math.cos(ang) * r), Y - int(math.sin(ang) * r * 0.7)), max(1, int(0.06 * U * (1 - a))),
                           (60, 200, 255), -1, aa)
    else:                                                                # a lightning bolt from the top of the screen
        if now < sp["at"]:
            k = 1.0 - (sp["at"] - now) / (sp["at"] - sp["born"] + 1e-6)
            cv2.ellipse(frame, (X, Y), (int(CHAIN_R * U), max(2, int(0.08 * U))), 0, 0, 360, (90, 235, 255),
                        max(1, int(0.025 * U)), aa)
            _blend_ellipse(frame, (X, Y), (int(CHAIN_R * U), max(2, int(0.08 * U))), (90, 235, 255), 0.15 + 0.3 * k)
        else:
            a = (now - sp["at"]) / 0.45
            if a < 0.6:
                pts, y = [], 0
                rnd = random.Random(int(sp["x"] * 1000) + int(now * 30))
                while y < Y:
                    pts.append((X + rnd.randint(-int(0.18 * U), int(0.18 * U)), y))
                    y += int(0.35 * U)
                pts.append((X, Y))
                arr = np.array(pts, np.int32)
                cv2.polylines(frame, [arr], False, (90, 235, 255), max(3, int(0.14 * U * (1 - a))), aa)
                cv2.polylines(frame, [arr], False, (255, 255, 255), max(1, int(0.05 * U)), aa)
            _blend_ellipse(frame, (X, Y), (int((0.4 + 0.5 * a) * U), int(0.15 * U)), (90, 235, 255), 0.5 * (1 - a))


def draw_smoke(frame, game, p, now):
    """The ninja's SMOKE: thick grey cloud, drawn in front of the fighters (you can't see who is in it)."""
    if now >= p.smoke_until:
        return
    U = game.U
    grow = min(1.0, (now - (p.smoke_until - SMOKE_TIME)) / 0.25)        # (puffs out quickly)
    fade = min(1.0, (p.smoke_until - now) / 0.5)                         # (thins out at the end)
    sx, sy = game.sx(p.smoke_x), game.sy(p.ground)
    _blend_ellipse(frame, (sx, sy - int(0.75 * U)), (int(SMOKE_R * U * grow), int(0.95 * U * grow)), (150, 145, 145), 0.55 * fade)
    rnd = random.Random(int(p.smoke_x * 100))
    for k in range(18):
        ox = rnd.uniform(-1.0, 1.0) * SMOKE_R * 0.9
        oy = rnd.uniform(0.1, 1.5)
        r = rnd.uniform(0.4, 0.7) * grow
        cx = sx + int((ox + 0.12 * math.sin(now * 1.3 + k)) * U)
        cy = sy - int((oy + 0.06 * math.sin(now * 1.7 + k)) * U)
        shade = 160 + (k % 3) * 18
        _blend_ellipse(frame, (cx, cy), (int(r * U), int(r * 0.8 * U)), (shade, shade - 4, shade - 6), 0.42 * fade)


def in_smoke(p, now):
    """Is this ninja inside their own SMOKE (hidden)?"""
    return now < getattr(p, "smoke_until", -10.0) and abs(p.x - p.smoke_x) < SMOKE_R - 0.1


SMOKE_SEEN = {"own": 0.45, "other": 0.0, "shared": 0.18}   # how much of a ninja in smoke you see: on the ninja's own
                                                           # screen / the other player's / one screen for both


def draw_class_fx(frame, game, p, X, feet, U, fs, now):
    """The ninja's, samurai's and heavy's skills on screen."""
    aa = cv2.LINE_AA
    gy = lambda x: game.sy(game.support(x, p.ground + p.jump_offset + 0.05))
    if 0 <= now - p.decoy_fx < 0.6:                                     # DECOY: a log where you were, a puff
        a = (now - p.decoy_fx) / 0.6
        lx, ly = game.sx(p.decoy_from), feet - int(0.35 * U)
        cv2.ellipse(frame, (lx, ly), (int(0.3 * U), int(0.13 * U)), 15, 0, 360, (40, 80, 120), -1, aa)
        cv2.ellipse(frame, (lx + int(0.25 * U), ly - int(0.06 * U)), (int(0.07 * U), int(0.12 * U)), 15, 0, 360, (90, 150, 200), -1, aa)
        _blend_ellipse(frame, (lx, ly - int(0.2 * U)), (int((0.4 + 0.5 * a) * U), int((0.5 + 0.4 * a) * U)), (235, 235, 235),
                       0.55 * (1 - a))
    if now < p.decoy_until:                                             # DECOY ready: a faint copy beside you
        off = int(0.12 * U * (1 if int(now * 8) % 2 else -1))
        cv2.ellipse(frame, (X + off, feet - int(0.55 * U)), (int(0.35 * U), int(0.62 * U)), 0, 0, 360, p.accent, 1, aa)
    if now < p.haste_until:                                             # HASTE: green streaks at the feet
        for k in range(3):
            y = feet - int((0.1 + 0.25 * k) * U)
            ln = int((0.3 + 0.2 * math.sin(now * 20 + k)) * U)
            cv2.line(frame, (X - p.facing * int(0.3 * U), y), (X - p.facing * (int(0.3 * U) + ln), y), (150, 235, 160),
                     max(1, int(3 * fs)), aa)
    if now < p.counter_until:                                           # COUNTER: a calm blue ring
        cv2.ellipse(frame, (X, feet - int(0.55 * U)), (int(0.55 * U), int(0.7 * U)), 0, 0, 360, (255, 220, 150),
                    max(1, int(3 * fs)), aa)
    if 0 <= now - p.slash_fx < 0.3:                                     # IAIDO / COUNTER: one white cut
        a = (now - p.slash_fx) / 0.3
        x0 = game.sx(p.slash_from) if abs(p.slash_from - p.x) > 0.2 else X - p.facing * int(0.8 * U)
        x1 = X + p.facing * int(0.6 * U)
        y = feet - int(0.6 * U)
        if FX_ON:                                                       # a glowing cut and the wind of it
            fx_glow_path(frame, [(x0, y + int(0.1 * U)), (x1, y - int(0.1 * U))], p.accent, max(2, int(0.08 * U * (1 - a))), U)
            for j in range(3):
                ly = y + int((j - 1) * 0.22 * U)
                cv2.line(frame, (x0 + p.facing * int(0.3 * U * j), ly), (x1 - p.facing * int(0.4 * U), ly),
                         _sc((255, 255, 255), 0.6 * (1 - a)), 1, aa)
        else:
            cv2.line(frame, (x0, y + int(0.1 * U)), (x1, y - int(0.1 * U)), p.accent, max(2, int(10 * fs * (1 - a))), aa)
            cv2.line(frame, (x0, y + int(0.1 * U)), (x1, y - int(0.1 * U)), (255, 255, 255), max(1, int(4 * fs * (1 - a))), aa)
    if now < p.focus_until:                                           # FOCUS: a red flicker round you
        k = 0.5 + 0.5 * math.sin(now * 10)
        _blend_ellipse(frame, (X, feet - int(0.55 * U)), (int(0.5 * U), int(0.75 * U)), (60, 60, 230), 0.12 + 0.1 * k)
    if 0 <= now - p.hook_fx < 0.3:                                      # HOOK: a chain to them
        a = (now - p.hook_fx) / 0.3
        opp = game.opponent(p)
        ox = game.sx(opp.x)
        y0, y1 = feet - int(0.6 * U), game.sy(opp.ground + opp.jump_offset) - int(0.6 * U)
        n = 12
        if FX_ON:                                                       # a glowing wind trail under the chain
            fx_glow_path(frame, [(X, y0), (ox, y1)], (150, 235, 160), max(2, int(0.05 * U * (1 - a))), U, core=False)
        for k in range(n):
            t = k / (n - 1)
            px, py = int(X + (ox - X) * t), int(y0 + (y1 - y0) * t + math.sin(t * math.pi) * 0.12 * U)
            cv2.ellipse(frame, (px, py), (max(2, int(0.07 * U)), max(1, int(0.035 * U))), 90 * (k % 2), 0, 360,
                        (200, 200, 215), max(1, int(0.02 * U)), aa)
        cv2.fillPoly(frame, [np.array([(ox, y1 - int(0.12 * U)), (ox + int(0.1 * U), y1), (ox, y1 + int(0.12 * U)),
                                       (ox - int(0.04 * U), y1)], np.int32)], (220, 225, 235), aa)   # the hook
    if 0 <= now - p.puff_fx < 0.45:                                     # SHADOW: black smoke where you were and are
        a = (now - p.puff_fx) / 0.45
        for x0 in (game.sx(p.puff_from), X):
            _blend_ellipse(frame, (x0, feet - int(0.5 * U)), (int(0.4 * U * (1 + a)), int(0.6 * U * (1 + 0.3 * a))),
                           (40, 30, 45), 0.6 * (1 - a))
    if 0 <= now - p.break_fx < 0.3:                                     # BREAK: a big overhead arc
        a = (now - p.break_fx) / 0.3
        c = (X + p.facing * int(0.5 * U), feet - int(0.6 * U))
        a0, a1 = (-100, 40) if p.facing > 0 else (140, 280)
        cv2.ellipse(frame, c, (int(0.9 * U), int(0.9 * U)), 0, a0, a1, (255, 255, 255), max(2, int(12 * fs * (1 - a))), aa)
        cv2.ellipse(frame, c, (int(0.9 * U), int(0.9 * U)), 0, a0, a1, p.accent, max(1, int(5 * fs * (1 - a))), aa)
    if FX_ON and 0 <= now - p.shove_fx < 0.35:
        fx_shove_wave(frame, X, feet, p.facing, U, (now - p.shove_fx) / 0.35)
    elif 0 <= now - p.shove_fx < 0.35:                                  # SHOVE: a ring of air pushed out
        a = (now - p.shove_fx) / 0.35
        c = (X + p.facing * int((0.5 + 1.3 * a) * U), feet - int(0.55 * U))
        cv2.ellipse(frame, c, (int((0.15 + 0.2 * a) * U), int((0.5 + 0.3 * a) * U)), 0, 0, 360, (230, 230, 240),
                    max(2, int(8 * fs * (1 - a))), aa)
    if now < p.thorns_until:                                            # THORNS: spikes all round
        for k in range(10):
            ang = k * math.pi / 5 + now
            cx, cy = X + int(math.cos(ang) * 0.5 * U), feet - int(0.55 * U) + int(math.sin(ang) * 0.65 * U)
            tx, ty = X + int(math.cos(ang) * 0.72 * U), feet - int(0.55 * U) + int(math.sin(ang) * 0.88 * U)
            cv2.line(frame, (cx, cy), (tx, ty), (150, 170, 190), max(2, int(4 * fs)), aa)
    if 0 <= now - p.launch_fx < 0.6:                                    # LAUNCH: a rock pillar shoots up
        a = (now - p.launch_fx) / 0.6
        lx, ly = game.sx(p.launch_x), game.sy(game.support(p.launch_x, MAP_H))
        h = int(1.3 * U * min(1.0, a * 4) * (1 - max(0.0, a - 0.6) / 0.4))
        if h > 2:
            pts = np.array([(lx - int(0.3 * U), ly), (lx - int(0.18 * U), ly - h), (lx, ly - h - int(0.2 * U)),
                            (lx + int(0.18 * U), ly - h), (lx + int(0.3 * U), ly)], np.int32)
            cv2.fillPoly(frame, [pts], (85, 100, 115), aa)
            cv2.polylines(frame, [pts], True, (45, 55, 65), max(1, int(3 * fs)), aa)
    if 0 <= now - p.throw_fx < 0.4:                                     # THROW: the arc they flew
        a = (now - p.throw_fx) / 0.4
        opp = game.opponent(p)
        x0, x1 = game.sx(p.throw_from), game.sx(opp.x)
        pts = [(int(x0 + (x1 - x0) * t), int(feet - 0.6 * U - math.sin(t * math.pi) * 1.2 * U)) for t in np.linspace(0, 1, 12)]
        if FX_ON:                                                       # a glowing arc, dust where they land
            fx_glow_path(frame, pts, p.accent, max(2, int(0.07 * U * (1 - a))), U)
            for j in range(3):
                r = max(2, int((0.12 + 0.2 * a) * U))
                _blend_ellipse(frame, (x1 + (j - 1) * r, feet - r // 3), (r, max(2, r // 2)), (165, 165, 172), 0.5 * (1 - a))
        else:
            cv2.polylines(frame, [np.array(pts, np.int32)], False, (200, 220, 240), max(1, int(5 * fs * (1 - a))), aa)


def draw_mage_fx(frame, game, p, X, feet, U, fs, now):
    """The mage's WARD bubble, BLINK flash and DRAIN beam (and the other classes' skills: draw_class_fx)."""
    draw_class_fx(frame, game, p, X, feet, U, fs, now)
    aa = cv2.LINE_AA
    if now < p.ward_until and p.ward_hp > 0:                            # WARD: a pink bubble, thinner as it soaks up
        k = p.ward_hp / WARD_HP
        if FX_ON:
            fx_magic_circle(frame, X, feet, U, (255, 150, 235), now, k)
        c = (X, feet - int(0.55 * U))
        ax = (int(0.62 * U), int(0.72 * U))
        _blend_ellipse(frame, c, ax, (255, 150, 230), 0.12 + 0.12 * k)
        cv2.ellipse(frame, c, ax, (now * 60) % 360, 0, 360, (255, 170, 240), max(1, int(4 * fs * k + 1)), aa)
        for j in range(3):                                               # little runes going round it
            a = now * 2.0 + j * 2.09
            cv2.circle(frame, (c[0] + int(math.cos(a) * ax[0]), c[1] + int(math.sin(a) * ax[1])), max(2, int(0.05 * U)),
                       (255, 230, 255), -1, aa)
    if 0 <= now - p.blink_fx < 0.35:                                     # BLINK: sparkles where you were and are
        a = (now - p.blink_fx) / 0.35
        for x0 in (game.sx(p.blink_from), X):
            _blend_ellipse(frame, (x0, feet - int(0.5 * U)), (int(0.4 * U * (1 + a)), int(0.6 * U * (1 + a * 0.3))),
                           (255, 140, 220), 0.45 * (1 - a))
            for j in range(6):
                ang = j * 1.05 + a * 3
                cv2.circle(frame, (x0 + int(math.cos(ang) * 0.45 * U * (0.5 + a)), feet - int(0.5 * U) + int(math.sin(ang) * 0.6 * U * (0.5 + a))),
                           max(1, int(0.05 * U * (1 - a))), (255, 235, 255), -1, aa)
    if 0 <= now - p.drain_fx < 0.5:                                      # DRAIN: a green beam from them to you
        a = (now - p.drain_fx) / 0.5
        opp = game.opponent(p)
        ox, oy = game.sx(opp.x), game.sy(opp.ground + opp.jump_offset) - int(0.55 * U)
        pts = []
        for j in range(13):
            t = j / 12
            pts.append((int(ox + (X - ox) * t), int(oy + (feet - int(0.55 * U) - oy) * t + math.sin(t * 9 + now * 20) * 0.12 * U)))
        cv2.polylines(frame, [np.array(pts, np.int32)], False, (120, 255, 140), max(2, int(5 * fs * (1 - a))), aa)
        t = min(1.0, a * 1.4)
        cv2.circle(frame, (int(ox + (X - ox) * t), int(oy + (feet - int(0.55 * U) - oy) * t)), max(2, int(0.1 * U)),
                   (200, 255, 210), -1, aa)


def draw_stun(frame, x, y, U, now):
    """Little yellow sparks going round over a stunned player's head."""
    for k in range(3):
        a = now * 7.0 + k * 2.09
        cx, cy = int(x + math.cos(a) * 0.32 * U), int(y + math.sin(a) * 0.08 * U)
        r = max(2, int(0.07 * U))
        pts = np.array([(cx - r, cy - r), (cx + r // 3, cy - r // 4), (cx - r // 3, cy + r // 4), (cx + r, cy + r)], np.int32)
        cv2.polylines(frame, [pts], False, (90, 235, 255), max(1, int(0.03 * U)), cv2.LINE_AA)


def _class_head(frame, cls, head, hr, f, s, armor, armor_dk, team, ol, lw, t):
    """The head of the ninja / samurai / heavy / mage (the knight's helmet is drawn in draw_knight)."""
    hx, hy = head
    if cls == "ninja":                     # hood and mask, two scarf tails flying behind
        for k, dy in enumerate((-2, 5)):
            wave = 5 * s * math.sin(t * 9 + k)
            _shape(frame, [(hx - f * int(10 * s), hy + int(dy * s)), (hx - f * int(46 * s), hy + int((dy + 8) * s + wave)),
                           (hx - f * int(52 * s), hy + int((dy + 14) * s + wave)), (hx - f * int(12 * s), hy + int((dy + 7) * s))],
                   team, ol, lw)
        cv2.circle(frame, head, hr, armor, -1, cv2.LINE_AA)
        cv2.circle(frame, head, hr, ol, lw, cv2.LINE_AA)
        cv2.rectangle(frame, (hx - hr + int(2 * s), hy - int(7 * s)), (hx + hr - int(2 * s), hy + int(1 * s)), team, -1)
        ex = hx + f * int(hr * 0.45)
        cv2.ellipse(frame, (ex, hy - int(3 * s)), (max(2, int(6 * s)), max(1, int(2 * s))), 0, 0, 360, (235, 240, 250), -1, cv2.LINE_AA)
    elif cls == "samurai":                 # kabuto: wide neck guard, crest of gold horns
        _shape(frame, [(hx - int(hr * 1.45), hy + int(hr * 0.55)), (hx - int(hr * 0.9), hy - int(hr * 0.2)),
                       (hx + int(hr * 0.9), hy - int(hr * 0.2)), (hx + int(hr * 1.45), hy + int(hr * 0.55))], armor_dk, ol, lw)
        cv2.circle(frame, head, hr, (40, 40, 44), -1, cv2.LINE_AA)
        cv2.circle(frame, head, hr, ol, lw, cv2.LINE_AA)
        cv2.ellipse(frame, (hx, hy - int(hr * 0.15)), (hr, int(hr * 0.95)), 0, 180, 360, armor, -1, cv2.LINE_AA)
        cv2.ellipse(frame, (hx, hy - int(hr * 0.15)), (hr, int(hr * 0.95)), 0, 180, 360, ol, lw, cv2.LINE_AA)
        gold = (60, 190, 235)
        for side in (-1, 1):
            cv2.ellipse(frame, (hx + side * int(hr * 0.55), hy - int(hr * 1.05)), (int(hr * 0.75), int(hr * 0.9)),
                        0, 180 if side < 0 else 270, 270 if side < 0 else 360, gold, max(2, int(4 * s)), cv2.LINE_AA)
        cv2.circle(frame, (hx, hy - int(hr * 0.95)), max(2, int(5 * s)), team, -1, cv2.LINE_AA)
        mx = hx + f * int(hr * 0.35)       # face mask
        cv2.rectangle(frame, (min(mx, hx + f * hr), hy - int(2 * s)), (max(mx, hx + f * hr), hy + int(hr * 0.6)), (30, 30, 34), -1)
    elif cls == "heavy":                   # great helm: a box with a cross slit and two small horns
        for side in (-1, 1):
            _shape(frame, [(hx + side * int(hr * 0.7), hy - int(hr * 0.8)), (hx + side * int(hr * 1.35), hy - int(hr * 1.6)),
                           (hx + side * int(hr * 1.0), hy - int(hr * 0.6))], (215, 225, 235), ol, lw)
        cv2.rectangle(frame, (hx - hr, hy - hr), (hx + hr, hy + int(hr * 1.05)), armor, -1)
        cv2.rectangle(frame, (hx - hr, hy - hr), (hx + hr, hy + int(hr * 1.05)), ol, lw)
        cx0 = hx + f * int(hr * 0.15)
        cv2.rectangle(frame, (min(cx0, hx + f * (hr - 3)), hy - int(4 * s)), (max(cx0, hx + f * (hr - 3)), hy + int(1 * s)),
                      (20, 16, 24), -1)
        vx = hx + f * int(hr * 0.55)
        cv2.rectangle(frame, (vx - int(2 * s), hy - int(hr * 0.6)), (vx + int(2 * s), hy + int(hr * 0.6)), (20, 16, 24), -1)
        cv2.rectangle(frame, (hx - hr, hy + int(hr * 0.75)), (hx + hr, hy + int(hr * 1.05)), team, -1)
    elif cls == "mage":                    # face under a tall pointed hat
        cv2.circle(frame, head, hr, (150, 182, 222), -1, cv2.LINE_AA)
        cv2.circle(frame, head, hr, ol, lw, cv2.LINE_AA)
        cv2.circle(frame, (hx + f * int(hr * 0.45), hy - int(1 * s)), max(1, int(3 * s)), (30, 24, 30), -1, cv2.LINE_AA)
        tip = (hx - f * int(hr * 1.3), hy - int(hr * 3.0))
        _shape(frame, [(hx - int(hr * 0.95), hy - int(hr * 0.55)), (hx + int(hr * 0.95), hy - int(hr * 0.55)),
                       (hx - f * int(hr * 0.2), hy - int(hr * 1.9)), tip], armor, ol, lw)
        cv2.ellipse(frame, (hx, hy - int(hr * 0.55)), (int(hr * 1.6), max(2, int(hr * 0.32))), 0, 0, 360, armor_dk, -1, cv2.LINE_AA)
        cv2.ellipse(frame, (hx, hy - int(hr * 0.55)), (int(hr * 1.6), max(2, int(hr * 0.32))), 0, 0, 360, ol, lw, cv2.LINE_AA)
        cv2.line(frame, (hx - int(hr * 0.85), hy - int(hr * 0.85)), (hx + int(hr * 0.85), hy - int(hr * 0.85)), team,
                 max(2, int(5 * s)), cv2.LINE_AA)
        glow = 0.5 + 0.5 * math.sin(t * 5)
        cv2.circle(frame, tip, max(2, int((4 + 2 * glow) * s)), _mix(team, (255, 255, 255), 0.5), -1, cv2.LINE_AA)


def draw_knight(frame, x, ground_y, scale, phase, attacking, facing=1, crouch=0.0, airborne=False,
                accent=P1_ACCENT, flash=False, kind="normal", stride=0.0, moving=False, weapon="longsword", cls="knight"):
    """Draw one fighter as an armoured knight: the same skeleton and poses as the stick figure (so every move,
    slash and hit box looks the same), with a helmet, armour, a tabard and cape in the team colour, boots and a sword."""
    f = 1 if facing >= 0 else -1
    pal = KNIGHT_PALETTES.get(THEME["name"], KNIGHT_PALETTES["classic"])
    armor, armor_dk, cloth, blade = pal["armor"], pal["armor_dark"], pal["cloth"], pal["blade"]
    look = CLASS_LOOKS.get(cls)
    bulk = 1.0
    if look:                                             # another character: its own colours (mixed in other art styles)
        k = 1.0 if THEME["name"] == "classic" else 0.4
        armor, armor_dk, cloth = (_mix(armor, look["armor"], k), _mix(armor_dk, look["armor_dark"], k),
                                  _mix(cloth, look["cloth"], k))
        bulk = look["bulk"]
    ol = pal["outline"] or accent                        # (neon: glowing team-colour outlines)
    team = accent
    team_dk = tuple(int(c * 0.55) for c in accent)
    if flash:                                            # hit: flashes red
        armor, armor_dk, team, team_dk = (110, 110, 255), (70, 70, 220), (90, 90, 255), (60, 60, 200)
    lw = max(1, int(2.2 * scale))                        # outline width
    s = scale
    sy = scale * (1.0 - 0.38 * crouch)                   # ducking squashes the body
    lunge = int(18 * s * swing_lunge(phase)) if attacking else 0
    x += f * lunge

    run, rph = run_pose(stride, moving, airborne, crouch)
    if attacking:
        run *= 0.5                                       # (cutting while running: a calmer stride)
    swing = math.sin(rph) * (0.6 + 0.6 * run) if run > 0 else 0.0                       # legs
    bob = int(7 * s * run * abs(math.sin(rph)))          # the body rises mid-stride, drops as a foot lands
    lean = f * int(11 * s * run)                         # leaning into the run
    head = (x + lean, ground_y - int(190 * sy) - bob)
    shoulder = (x + lean, ground_y - int(155 * sy) - bob)
    hip = (x + lean // 3, ground_y - int(82 * sy) - bob)
    spread = 1.0 + 0.45 * crouch
    lift = int(26 * s) if airborne else 0
    kneel = 9 + 14 * run                                 # the leg swinging forward lifts its knee (higher when running)
    up_b = int(kneel * s * max(0.0, -swing))
    up_f = int(kneel * s * max(0.0, swing))
    back_knee = (x - f * int((25 - 14 * swing) * s * spread), ground_y - int(40 * sy) - lift - up_b - bob // 2)
    back_foot = (x - f * int((47 - 30 * swing) * s * spread), ground_y - lift // 2 - up_b)
    front_knee = (x + f * int((30 + 14 * swing) * s * spread), ground_y - int(42 * sy) - lift - up_f - bob // 2)
    front_foot = (x + f * int((50 + 30 * swing) * s * spread), ground_y - lift // 2 - up_f)
    arm = int(16 * s * run * math.sin(rph))              # the free arm swings against the front leg
    elbow = (x + lean + f * int(26 * s) - f * arm, ground_y - int(118 * sy) - bob)
    guard_hand = (x + lean + f * int(44 * s) - f * int(arm * 1.4), ground_y - int(130 * sy) - bob + abs(arm) // 3)
    sword_shoulder = (x + lean + f * int(6 * s), ground_y - int(150 * sy) - bob)
    hilt = (x + lean + f * int(40 * s) + f * arm // 3, ground_y - int(140 * sy) - bob)

    # cape (behind everything), flowing back (knight and heavy only)
    flap = (6 + 14 * run) * s * math.sin(rph + 1.0) if run > 0 else 0.0   # (the cape streams out behind a runner)
    if cls in ("knight", "heavy") or cls not in CLASSES:
        _shape(frame, [(x - f * int(10 * s), shoulder[1] - int(6 * s)), (x + f * int(8 * s), shoulder[1] - int(2 * s)),
                   (x - f * int(16 * s), hip[1] + int(34 * sy)), (x - f * int((44 + flap) * s), hip[1] + int(26 * sy))],
               team_dk, ol, lw)
    # back leg and the guard arm (darker: further away)
    _limb(frame, hip, back_knee, max(3, int(17 * s * bulk)), armor_dk, ol)
    _limb(frame, back_knee, back_foot, max(3, int(14 * s * bulk)), armor_dk, ol)
    cv2.ellipse(frame, (back_foot[0] + f * int(6 * s), back_foot[1] - int(4 * s)), (max(2, int(13 * s)), max(2, int(7 * s))),
                0, 0, 360, cloth, -1, cv2.LINE_AA)
    _limb(frame, shoulder, elbow, max(3, int(12 * s * bulk)), armor_dk, ol)
    _limb(frame, elbow, guard_hand, max(3, int(11 * s * bulk)), armor_dk, ol)
    cv2.circle(frame, guard_hand, max(2, int(8 * s)), armor_dk, -1, cv2.LINE_AA)
    # body: breastplate, tabard in the team colour, belt
    sw, hw = int(21 * s * bulk), int(15 * s * bulk)
    _shape(frame, [(x - sw, shoulder[1] - int(6 * s)), (x + sw, shoulder[1] - int(6 * s)),
                   (x + hw, hip[1] + int(4 * s)), (x - hw, hip[1] + int(4 * s))], armor, ol, lw)
    tw = int(9 * s)
    _shape(frame, [(x - tw, shoulder[1] + int(4 * s)), (x + tw, shoulder[1] + int(4 * s)),
                   (x + tw, hip[1] + int(20 * sy)), (x, hip[1] + int(26 * sy)), (x - tw, hip[1] + int(20 * sy))], team, ol, lw)
    cv2.rectangle(frame, (x - hw - int(2 * s), hip[1] - int(4 * s)), (x + hw + int(2 * s), hip[1] + int(4 * s)), cloth, -1)
    cv2.rectangle(frame, (x - int(4 * s), hip[1] - int(4 * s)), (x + int(4 * s), hip[1] + int(4 * s)), (60, 175, 215), -1)
    cv2.ellipse(frame, (x - f * int(4 * s), shoulder[1] - int(2 * s)), (max(2, int(15 * s)), max(2, int(9 * s))),
                0, 180, 360, armor, -1, cv2.LINE_AA)    # shoulder plate
    cv2.ellipse(frame, (x - f * int(4 * s), shoulder[1] - int(2 * s)), (max(2, int(15 * s)), max(2, int(9 * s))),
                0, 180, 360, ol, lw, cv2.LINE_AA)
    # front leg (knee plate, boot)
    _limb(frame, hip, front_knee, max(3, int(17 * s * bulk)), armor, ol)
    _limb(frame, front_knee, front_foot, max(3, int(14 * s * bulk)), armor, ol)
    cv2.circle(frame, front_knee, max(2, int(7 * s)), armor_dk, -1, cv2.LINE_AA)
    cv2.ellipse(frame, (front_foot[0] + f * int(6 * s), front_foot[1] - int(4 * s)), (max(2, int(14 * s)), max(2, int(7 * s))),
                0, 0, 360, cloth, -1, cv2.LINE_AA)
    if cls == "mage":                                    # mage: a long robe over the legs
        rb = ground_y - lift - int(10 * s)
        _shape(frame, [(x - hw, hip[1] - int(6 * s)), (x + hw, hip[1] - int(6 * s)),
                       (x + int((hw + 22 * s) * spread), rb), (x - int((hw + 22 * s) * spread), rb)], armor, ol, lw)
        cv2.line(frame, (x - int((hw + 20 * s) * spread), rb - int(5 * s)), (x + int((hw + 20 * s) * spread), rb - int(5 * s)),
                 team, max(2, int(4 * s)), cv2.LINE_AA)
    # helmet: dome, visor slit on the side it faces, plume in the team colour
    hr = max(4, int(23 * s * (1.1 if cls == "heavy" else 1.0)))
    if look:
        _class_head(frame, cls, head, hr, f, s, armor, armor_dk, team, ol, lw, time.monotonic())
    else:
        plume = [(head[0] - f * int(2 * s), head[1] - hr + int(2 * s)), (head[0] - f * int(14 * s), head[1] - hr - int(10 * s)),
                 (head[0] - f * int(34 * s), head[1] - hr + int(4 * s)), (head[0] - f * int(20 * s), head[1] - int(4 * s))]
        _shape(frame, plume, team, ol, lw)
        cv2.circle(frame, head, hr, armor, -1, cv2.LINE_AA)
        cv2.circle(frame, head, hr, ol, lw, cv2.LINE_AA)
        vx0, vx1 = head[0] + f * int(2 * s), head[0] + f * int(hr - 2)
        cv2.rectangle(frame, (min(vx0, vx1), head[1] - int(4 * s)), (max(vx0, vx1), head[1] + int(2 * s)), (20, 16, 24), -1)
        cv2.line(frame, (head[0] - f * int(3 * s), head[1] - hr + int(3 * s)), (head[0] - f * int(3 * s), head[1] + hr - int(4 * s)),
                 armor_dk, max(1, int(2 * s)), cv2.LINE_AA)   # helmet ridge

    # sword arm and the sword (in front of everything)
    blade_length = int(140 * s * WEAPONS.get(weapon, WEAPONS["longsword"])["blade"])
    if attacking:
        deg, done, strong = swing_pose(phase, kind)
        angle = math.radians(deg)
        a0, a1 = SWING_ARCS.get(kind, SWING_ARCS["normal"])
        if strong > 0:                          # the path the sword tip has swept (fading once the swing is done)
            arc = [(hilt[0] + f * int(blade_length * math.cos(math.radians(a0 + (a1 - a0) * done * k / 12))),
                    hilt[1] + int(blade_length * math.sin(math.radians(a0 + (a1 - a0) * done * k / 12))))
                   for k in range(13)]
            if FX_ON:                           # a glowing crescent in the weapon's style
                draw_swing_fx(frame, hilt, f, blade_length, a0, a1, done, strong, weapon, accent, s, time.monotonic(), cls)
            else:
                trail = weapon_trail(weapon, accent) if kind == "normal" else accent
                cv2.polylines(frame, [np.array(arc, np.int32)], False, trail,
                              max(2, int((5 if kind != "normal" else 3) * s * strong)), cv2.LINE_AA)
    else:
        angle = math.radians(GUARD_DEG)
    if FIGHTER.get("sheathed") and cls != "mage":                        # SHEATHE: the hand on the grip at the hip
        hilt = sheath_hilt(x, ground_y, f, s, sy)
        draw_sheathed(frame, hilt, f, blade_length, s, accent, ol)
        _limb(frame, sword_shoulder, hilt, max(3, int(12 * s * bulk)), armor, ol)
    else:
        _limb(frame, sword_shoulder, hilt, max(3, int(12 * s * bulk)), armor, ol)
        draw_weapon(frame, hilt, angle, f, blade_length, s, accent, ol, weapon, cls=cls)
    cv2.circle(frame, hilt, max(2, int(8 * s)), armor_dk, -1, cv2.LINE_AA)       # gauntlet


def draw_fighter(frame, x, ground_y, scale, phase, attacking, facing=1, crouch=0.0, airborne=False,
                 accent=P1_ACCENT, flash=False, kind="normal", stride=0.0, moving=False, weapon="longsword", cls="knight",
                 sheathed=False):
    """The fighter in the chosen look (FIGHTER["style"]: knight or stick figure), holding its weapon
    (sheathed: the samurai's sword in its scabbard at the hip, the hand on the grip)."""
    FIGHTER["sheathed"] = sheathed and not attacking
    if FIGHTER["style"] == "stick":
        draw_stick_fighter(frame, x, ground_y, scale, phase, attacking, facing, crouch, airborne, accent, flash, kind,
                           weapon=weapon, cls=cls)
    else:
        draw_knight(frame, x, ground_y, scale, phase, attacking, facing, crouch, airborne, accent, flash, kind,
                    stride, moving, weapon, cls)


def _tone(c, k):
    """A colour k times as bright (k above 1 goes toward white)."""
    if k >= 1.0:
        return tuple(int(v + (255 - v) * min(1.0, k - 1.0)) for v in c)
    return tuple(int(v * max(0.0, k)) for v in c)


def _mix(a, b, t):
    return tuple(int(x + (y - x) * t) for x, y in zip(a, b))


def _blend_rect(frame, x0, y0, x1, y1, col, alpha):
    """See-through rectangle (glow, shade)."""
    h, w = frame.shape[:2]
    x0, x1, y0, y1 = max(0, x0), min(w, x1), max(0, y0), min(h, y1)
    if x1 > x0 and y1 > y0 and alpha > 0:
        roi = frame[y0:y1, x0:x1]
        roi[:] = (roi * (1.0 - alpha) + np.array(col, np.float32) * alpha).astype(np.uint8)


def _blend_ellipse(frame, center, axes, col, alpha):
    """See-through ellipse (a shadow on the floor)."""
    h, w = frame.shape[:2]
    x0, y0 = max(0, center[0] - axes[0]), max(0, center[1] - axes[1])
    x1, y1 = min(w, center[0] + axes[0] + 1), min(h, center[1] + axes[1] + 1)
    if x1 <= x0 or y1 <= y0:
        return
    roi = frame[y0:y1, x0:x1]
    mask = np.zeros(roi.shape[:2], np.uint8)
    cv2.ellipse(mask, (center[0] - x0, center[1] - y0), axes, 0, 0, 360, 255, -1, cv2.LINE_AA)
    a = (mask.astype(np.float32) / 255.0 * alpha)[..., None]
    roi[:] = (roi * (1.0 - a) + np.array(col, np.float32) * a).astype(np.uint8)


def _glow_line(frame, a, b, col, w):
    """A neon line: a wide dim glow under a thin bright line."""
    cv2.line(frame, a, b, _tone(col, 0.3), w * 4, cv2.LINE_AA)
    cv2.line(frame, a, b, _tone(col, 0.55), w * 2, cv2.LINE_AA)
    cv2.line(frame, a, b, col, w, cv2.LINE_AA)


def _block_still(frame, t, sx, sy, U, rnd):
    """A stone block in detail: stones in rows with lit and shaded edges, cracks, a cap on top, moss / neon / ink /
    a silhouette with grass, depending on the art style."""
    name, aa = THEME["name"], cv2.LINE_AA
    base, mortar, edge, cap = THEME["block"], THEME["block_line"], THEME["block_edge"], THEME["block_top"]
    x0, x1, top, floor = sx(t["x0"]), sx(t["x1"]), sy(t["top"]), sy(t.get("bottom", 0.0))
    if floor - top < 2 or x1 - x0 < 2:
        return
    m = max(1, int(0.014 * U))
    if name == "sunset":                                       # a dark silhouette: rough top, rim light, grass blades
        cv2.rectangle(frame, (x0, top), (x1, floor), base, -1)
        pts, x = [(x0, top)], x0
        while x < x1:
            x = min(x1, x + rnd.randint(max(3, int(0.07 * U)), max(4, int(0.18 * U))))
            pts.append((x, top - rnd.randint(0, max(1, int(0.05 * U)))))
        cv2.fillPoly(frame, [np.array(pts + [(x1, top + 3), (x0, top + 3)], np.int32)], base, aa)
        cv2.polylines(frame, [np.array(pts, np.int32)], False, cap, max(2, int(0.03 * U)), aa)
        for _ in range(max(2, int((x1 - x0) / max(3, 0.07 * U)))):
            gx, gh = rnd.randint(x0, x1), rnd.uniform(0.05, 0.17) * U
            cv2.line(frame, (gx, top), (gx + rnd.randint(-int(0.04 * U) - 1, int(0.04 * U) + 1), int(top - gh)),
                     base, max(1, int(0.016 * U)), aa)
        return
    cv2.rectangle(frame, (x0, top), (x1, floor), mortar, -1)  # the mortar between the stones
    capw = max(3, int(0.07 * U))
    rh = max(6, int(0.15 * U))
    y, row = top + capw, 0
    while y < floor - 1:
        yb = min(floor, y + rh)
        x = x0 - (int(rnd.uniform(0.08, 0.2) * U) if row % 2 else 0)
        while x < x1:
            sw = max(6, int(rnd.uniform(0.2, 0.4) * U))
            a, b = max(x0, x), min(x1, x + sw)
            if b - a > 2 * m + 2 and yb - y > 2 * m + 2:
                col = _tone(base, rnd.uniform(0.86, 1.14)) if name != "neon" else _mix(base, mortar, rnd.uniform(0.0, 0.45))
                cv2.rectangle(frame, (a + m, y + m), (b - m, yb - m), col, -1)
                if name == "ink":                              # ink: a light wash, a brush line round each stone
                    cv2.rectangle(frame, (a + m, y + m), (b - m, yb - m), _tone(mortar, 0.8), max(1, m), aa)
                    if rnd.random() < 0.5:
                        cv2.line(frame, (a + 2 * m, y + 2 * m), (a + (b - a) // 2, y + 2 * m), _tone(col, 1.15), max(1, m), aa)
                else:
                    cv2.line(frame, (a + m, y + m), (b - m - 1, y + m), _tone(col, 1.22), m)       # lit top edge
                    cv2.line(frame, (b - m, y + m), (b - m, yb - m), _tone(col, 0.7), m)           # shaded side
                    cv2.line(frame, (a + m, yb - m), (b - m, yb - m), _tone(col, 0.7), m)          # shaded bottom
                r = rnd.random()
                if r < 0.17:                                    # a crack
                    cx, cy = rnd.randint(a + 2 * m, max(a + 2 * m + 1, b - 2 * m)), y + m + 1
                    pts = [(cx, cy)]
                    for _ in range(3):
                        cx = min(max(cx + rnd.randint(-int(0.04 * U) - 1, int(0.04 * U) + 1), a + m), b - m)
                        cy = min(cy + max(1, int((yb - y) / 3.3)), yb - m)
                        pts.append((cx, cy))
                    cv2.polylines(frame, [np.array(pts, np.int32)], False, _tone(col, 0.5), max(1, m), aa)
                elif r < 0.55:                                  # little specks
                    for _ in range(3):
                        cv2.circle(frame, (rnd.randint(a + 2 * m, max(a + 2 * m + 1, b - 2 * m)),
                                           rnd.randint(y + 2 * m, max(y + 2 * m + 1, yb - 2 * m))), max(1, m), _tone(col, 0.78), -1)
            x += sw
        y, row = yb, row + 1
    ao = max(2, int(0.05 * U))                                  # darker where it meets the floor
    for k in range(4):
        _blend_rect(frame, x0, floor - (k + 1) * ao, x1, floor - k * ao, (0, 0, 0), 0.07 * (4 - k))
    cv2.rectangle(frame, (x0, top), (x1, top + capw), _tone(base, 1.18 if name != "ink" else 1.06), -1)   # cap stones
    for k in range(1, max(2, int((x1 - x0) / max(6, 0.45 * U)))):
        cx = x0 + (x1 - x0) * k // max(2, int((x1 - x0) / max(6, 0.45 * U)))
        cv2.line(frame, (cx, top), (cx, top + capw), mortar, max(1, m))
    if name == "neon":                                          # glowing outline and lights
        for a, b in (((x0, top), (x1, top)), ((x0, top), (x0, floor)), ((x1, top), (x1, floor))):
            _glow_line(frame, a, b, edge, max(1, int(0.025 * U)))
        cv2.line(frame, (x0, top), (x1, top), cap, max(1, int(0.02 * U)), aa)
        for k in range(max(1, int((x1 - x0) / max(6, 0.22 * U)))):
            lx = x0 + int((k + 0.5) * 0.22 * U)
            if lx < x1 - 2:
                cv2.circle(frame, (lx, top + capw // 2), max(1, int(0.015 * U)), cap, -1, aa)
        return
    if name == "ink":                                           # thick, uneven ink lines
        pts, x = [], x0
        while x <= x1:
            pts.append((x, top + rnd.randint(-1, 1)))
            x += max(3, int(0.12 * U))
        pts.append((x1, top))
        cv2.polylines(frame, [np.array(pts, np.int32)], False, cap, max(3, int(0.05 * U)), aa)
        for xx in (x0, x1):
            cv2.line(frame, (xx, top), (xx + rnd.randint(-1, 1), floor), edge, max(2, int(0.03 * U)), aa)
        for _ in range(max(1, int((x1 - x0) / max(6, 0.4 * U)))):    # ink splashes
            cv2.circle(frame, (rnd.randint(x0, x1), top - rnd.randint(0, max(1, int(0.06 * U)))), max(1, int(rnd.uniform(0.008, 0.02) * U)),
                       cap, -1, aa)
        return
    cv2.rectangle(frame, (x0, top), (x1, floor), edge, max(1, int(0.02 * U)))                         # classic
    cv2.line(frame, (x0, top), (x1, top), cap, max(2, int(0.04 * U)), aa)
    moss, moss_dk = (78, 128, 74), (52, 92, 50)
    for _ in range(max(1, int((x1 - x0) / max(6, 0.3 * U)))):    # moss on top, dripping down a little
        mx, mw = rnd.randint(x0, x1), int(rnd.uniform(0.06, 0.16) * U)
        cv2.ellipse(frame, (mx, top), (max(2, mw), max(1, int(0.025 * U))), 0, 0, 360, moss, -1, aa)
        for _ in range(rnd.randint(0, 2)):
            dx = mx + rnd.randint(-mw, mw)
            cv2.line(frame, (dx, top), (dx, top + int(rnd.uniform(0.03, 0.1) * U)), moss_dk, max(1, int(0.015 * U)), aa)
        for _ in range(rnd.randint(1, 3)):                     # grass blades
            gx = mx + rnd.randint(-mw, mw)
            cv2.line(frame, (gx, top), (gx + rnd.randint(-int(0.02 * U) - 1, int(0.02 * U) + 1), top - int(rnd.uniform(0.04, 0.1) * U)),
                     (96, 160, 90), max(1, int(0.012 * U)), aa)


def _platform_still(frame, t, sx, sy, U, rnd):
    """A floating platform in detail: a slab with seams and rivets, rock hanging under it, glowing ends, a shadow
    on the floor, and vines / neon strips / ink drips / a silhouette, depending on the art style."""
    name, aa = THEME["name"], cv2.LINE_AA
    base, topc, endc = THEME["plat"], THEME["plat_top"], THEME["plat_end"]
    x0, x1, top = sx(t["x0"]), sx(t["x1"]), sy(t["top"])
    thp = max(3, int(PLATFORM_T * U))
    bot, floor = top + thp, sy(0.0)
    if x1 - x0 < 4:
        return
    if name != "neon" and floor - bot > 4:                      # its shadow on the floor
        _blend_ellipse(frame, ((x0 + x1) // 2, floor), ((x1 - x0) // 2, max(2, int(0.06 * U))), THEME["shadow"], 0.45)
    hang = max(3, int(0.14 * U))                                # rock hanging under the slab (just to look at)
    pts, x = [(x0 + thp // 2, bot)], x0 + thp // 2
    while x < x1 - thp // 2:
        x = min(x1 - thp // 2, x + rnd.randint(max(3, int(0.08 * U)), max(4, int(0.18 * U))))
        mid = 1.0 - abs((x - x0) / max(1, x1 - x0) - 0.5) * 1.6
        pts.append((x, bot + int(rnd.uniform(0.3, 1.0) * hang * max(0.25, mid))))
    pts.append((x1 - thp // 2, bot))
    under = base if name == "sunset" else _tone(base, 0.6)
    cv2.fillPoly(frame, [np.array(pts, np.int32)], under, aa)
    if name not in ("sunset", "neon"):
        for _ in range(max(1, (x1 - x0) // max(6, int(0.2 * U)))):
            cv2.circle(frame, (rnd.randint(x0 + thp, x1 - thp), bot + rnd.randint(1, max(2, hang // 2))), max(1, int(0.015 * U)),
                       _tone(under, 0.7), -1)
    cv2.rectangle(frame, (x0, top), (x1, bot), base, -1)       # the slab
    if name != "sunset":
        cv2.rectangle(frame, (x0, top), (x1, top + max(1, thp // 3)), _tone(base, 1.2), -1)
        cv2.line(frame, (x0, bot), (x1, bot), _tone(base, 0.7), max(1, int(0.015 * U)))
        n = max(1, int((t["x1"] - t["x0"]) / 0.45))
        for k in range(1, n):                                   # seams and rivets
            sxk = x0 + (x1 - x0) * k // n
            cv2.line(frame, (sxk, top + 1), (sxk, bot - 1), _tone(base, 0.65), max(1, int(0.015 * U)))
            cv2.line(frame, (sxk + max(1, int(0.015 * U)), top + 1), (sxk + max(1, int(0.015 * U)), bot - 1), _tone(base, 1.25), 1)
            if name != "neon":
                for rx in (sxk - int(0.06 * U), sxk + int(0.06 * U)):
                    cv2.circle(frame, (rx, (top + bot) // 2), max(1, int(0.016 * U)), _tone(base, 1.45), -1, aa)
    if name == "neon":                                          # a light strip along the slab, glow underneath
        _glow_line(frame, (x0, top), (x1, top), topc, max(1, int(0.025 * U)))
        for k in range(max(1, int((x1 - x0) / max(6, 0.18 * U)))):
            a = x0 + int(k * 0.18 * U) + int(0.04 * U)
            if a + int(0.1 * U) < x1 - thp:
                cv2.line(frame, (a, (top + bot) // 2), (a + int(0.1 * U), (top + bot) // 2), _tone(topc, 0.8), max(1, int(0.015 * U)))
        for k in range(1, 5):
            _blend_rect(frame, x0 + k * int(0.05 * U), bot + hang + (k - 1) * int(0.04 * U), x1 - k * int(0.05 * U),
                        bot + hang + k * int(0.04 * U), topc, 0.10 / k)
    elif name == "ink":                                         # ink outline and drips
        cv2.rectangle(frame, (x0, top), (x1, bot), THEME["block_edge"], max(1, int(0.02 * U)), aa)
        cv2.line(frame, (x0, top), (x1, top), topc, max(2, int(0.04 * U)), aa)
        for _ in range(max(1, (x1 - x0) // max(6, int(0.3 * U)))):
            dx = rnd.randint(x0 + thp, x1 - thp)
            cv2.line(frame, (dx, bot), (dx, bot + int(rnd.uniform(0.05, 0.18) * U)), THEME["block_edge"], max(1, int(0.015 * U)), aa)
    else:
        cv2.line(frame, (x0, top), (x1, top), topc, max(2, int(0.04 * U)), aa)
        vine = (70, 120, 66) if name == "classic" else base
        for _ in range(rnd.randint(1, 3)):                     # vines hanging down
            vx, ln = rnd.randint(x0 + thp, x1 - thp), rnd.uniform(0.18, 0.4) * U
            pts = [(vx + int(math.sin(k * 0.9) * 0.025 * U), bot + int(ln * k / 6)) for k in range(7)]
            cv2.polylines(frame, [np.array(pts, np.int32)], False, vine, max(1, int(0.014 * U)), aa)
            for px, py in pts[1::2]:
                cv2.ellipse(frame, (px + int(0.02 * U), py), (max(1, int(0.025 * U)), max(1, int(0.012 * U))), 30, 0, 360,
                            (96, 160, 90) if name == "classic" else base, -1, aa)
    for xx in (x0 + thp, x1 - thp):                             # glowing crystals at the ends
        cy = top + thp // 2
        r = max(2, int(thp * 0.42))
        gem = np.array([(xx, cy - int(r * 1.5)), (xx + r, cy), (xx, cy + int(r * 1.5)), (xx - r, cy)], np.int32)
        cv2.circle(frame, (xx, cy), max(3, int(thp * 0.7)), _tone(endc, 0.4), -1, aa)
        cv2.fillPoly(frame, [gem], endc, aa)
        cv2.line(frame, (xx, cy - int(r * 1.5)), (xx, cy + int(r * 1.5)), _tone(endc, 1.4), 1, aa)
        cv2.circle(frame, (xx - max(1, r // 3), cy - max(1, r // 2)), max(1, r // 3), (255, 255, 255), -1, aa)


def _lava_still(frame, t, sx, sy, U, rnd):
    """The still part of a lava pool: deep dark lava and rocks on its banks (the moving surface is drawn every frame)."""
    x0, x1, floor = sx(t["x0"]), sx(t["x1"]), sy(0.0)
    for k in range(5):                                          # soft heat glow over the pool (it doesn't move)
        _blend_ellipse(frame, ((x0 + x1) // 2, floor), ((x1 - x0) // 2 + int((0.04 + 0.06 * k) * U), int((0.15 + 0.12 * k) * U)),
                       THEME["lava_top"], 0.055)
    cv2.rectangle(frame, (x0, floor - max(2, int(0.02 * U))), (x1, floor + max(3, int(0.14 * U))), _tone(THEME["lava"], 0.45), -1)
    rock = THEME["block"] if THEME["name"] != "neon" else _tone(THEME["block"], 1.6)
    for side in (x0, x1):                                       # rocks on the banks
        for k in range(3):
            rx = side + int((k - 1) * 0.08 * U) + rnd.randint(-2, 2)
            ry = floor + int(rnd.uniform(-0.03, 0.04) * U)
            axes = (max(2, int(rnd.uniform(0.05, 0.09) * U)), max(2, int(rnd.uniform(0.035, 0.06) * U)))
            cv2.ellipse(frame, (rx, ry), axes, rnd.uniform(-20, 20), 0, 360, _tone(rock, rnd.uniform(0.8, 1.15)), -1, cv2.LINE_AA)
            cv2.ellipse(frame, (rx, ry), axes, 0, 190, 340, _tone(rock, 1.35), max(1, int(0.012 * U)), cv2.LINE_AA)


def _lava_live(frame, t, sx, sy, U, now):
    """A lava pool's moving surface: waves, glowing streaks, crust drifting, bubbles that pop, sparks and heat glow."""
    aa = cv2.LINE_AA
    lava, hot, bub = THEME["lava"], THEME["lava_top"], THEME["bubble"]
    x0, x1, floor = sx(t["x0"]), sx(t["x1"]), sy(0.0)
    w = x1 - x0
    if w < 4:
        return
    n = max(6, w // max(4, int(0.1 * U)))

    def surface(x):
        return floor - int(0.07 * U + 0.022 * U * math.sin(now * 2.6 + x * 0.09 / max(1.0, U / 60))
                           + 0.012 * U * math.sin(now * 4.3 + x * 0.21 / max(1.0, U / 60)))
    surf = [(x0 + w * i // n, surface(x0 + w * i // n)) for i in range(n + 1)]
    body = surf + [(x1, floor + int(0.14 * U)), (x0, floor + int(0.14 * U))]
    cv2.fillPoly(frame, [np.array(body, np.int32)], lava, aa)
    for k in range(3):                                          # glowing streaks flowing inside
        yy = floor - int(0.02 * U) + k * int(0.045 * U)
        pts = [(x0 + w * i // n, yy + int(0.012 * U * math.sin(now * (1.3 + 0.4 * k) + i * 0.8 + k))) for i in range(n + 1)]
        cv2.polylines(frame, [np.array(pts, np.int32)], False, _mix(lava, hot, 0.55 - 0.15 * k), max(1, int(0.018 * U)), aa)
    for k in range(max(1, int(w / max(8, 0.55 * U)))):          # dark crust drifting on top
        px = x0 + int((k * 0.37 * w + now * 0.22 * U) % w)
        cv2.ellipse(frame, (px, surface(px) + max(1, int(0.015 * U))), (max(2, int(0.07 * U)), max(1, int(0.018 * U))), 0, 0, 360,
                    _tone(lava, 0.5), -1, aa)
    cv2.polylines(frame, [np.array(surf, np.int32)], False, hot, max(2, int(0.035 * U)), aa)
    nb = max(2, int((t["x1"] - t["x0"]) * 3))
    for k in range(nb):                                         # bubbles: grow, then pop
        ph = (now * 0.9 + k * 0.37) % 1.0
        bx = x0 + int((k + 0.5) / nb * w + math.sin(k * 7.1) * 0.05 * U)
        by = surface(bx)
        if ph < 0.75:
            r = max(1, int((0.015 + 0.045 * ph / 0.75) * U))
            cv2.circle(frame, (bx, by - r // 2), r, bub, -1, aa)
            cv2.circle(frame, (bx - r // 3, by - r // 2 - r // 3), max(1, r // 3), _tone(bub, 1.5), -1, aa)
        else:
            r = max(2, int((0.06 + 0.12 * (ph - 0.75) / 0.25) * U))
            cv2.ellipse(frame, (bx, by), (r, max(1, r // 3)), 0, 180, 360, hot, max(1, int(0.012 * U)), aa)
    for k in range(nb * 2):                                     # sparks rising
        ph = (now * 0.55 + k * 0.173) % 1.0
        ex = x0 + int(((k * 0.618) % 1.0) * w + math.sin(now * 2 + k) * 0.06 * U)
        ey = floor - int((0.1 + 0.95 * ph) * U)
        cv2.circle(frame, (ex, ey), max(1, int((1 - ph) * 0.022 * U)), _tone(hot, 1.3), -1, aa)


def _ice_live(frame, t, sx, sy, U, now):
    """The frost sword's ice wall (melts after a while)."""
    x0, x1 = sx(t["x0"]), sx(t["x1"])
    top, bottom = sy(t["top"]), sy(t.get("bottom", 0.0))
    left = t.get("until", now + 9) - now
    if left < 0.6 and int(now * 10) % 2:                        # blinks before it melts
        return
    aa = cv2.LINE_AA
    cv2.rectangle(frame, (x0, top), (x1, bottom), (245, 215, 160), -1)
    mid = (x0 + x1) // 2
    facets = [(x0, top), (mid, top + int(0.12 * U)), (x1, top), (x1, bottom), (mid, bottom - int(0.2 * U)), (x0, bottom)]
    cv2.fillPoly(frame, [np.array([facets[0], facets[1], facets[4], facets[5]], np.int32)], (255, 232, 190), aa)
    cv2.line(frame, facets[1], facets[4], (255, 250, 235), max(1, int(0.015 * U)), aa)
    cv2.rectangle(frame, (x0 + max(2, (x1 - x0) // 5), top + max(2, int(0.1 * U))),
                  (x0 + max(3, (x1 - x0) // 3), bottom - max(2, int(0.15 * U))), (255, 245, 225), -1)   # shine
    for k in range(1, 4):                                       # cracks
        yy = top + (bottom - top) * k // 4
        cv2.line(frame, (x0, yy), (x0 + (x1 - x0) * (1 + k % 2) // 3, yy + int(0.05 * U)), (230, 180, 120), max(1, int(0.02 * U)), aa)
    for k in range(5):                                          # icicles at the top, frost at the foot
        ix = x0 + (x1 - x0) * (k + 0.5) / 5
        cv2.fillPoly(frame, [np.array([(int(ix - 0.03 * U), top), (int(ix + 0.03 * U), top), (int(ix), top - int((0.05 + 0.04 * (k % 2)) * U))],
                                      np.int32)], (255, 240, 210), aa)
    cv2.ellipse(frame, (mid, bottom), (max(3, int((x1 - x0) * 0.9)), max(2, int(0.04 * U))), 0, 180, 360, (255, 240, 215), -1, aa)
    cv2.rectangle(frame, (x0, top), (x1, bottom), (255, 250, 235), max(1, int(0.03 * U)))
    sp = int((0.03 + 0.03 * abs(math.sin(now * 5))) * U)       # a sparkle
    px, py = x0 + (x1 - x0) * 2 // 3, top + int(0.3 * U)
    cv2.line(frame, (px - sp, py), (px + sp, py), (255, 255, 255), max(1, int(0.012 * U)), aa)
    cv2.line(frame, (px, py - sp), (px, py + sp), (255, 255, 255), max(1, int(0.012 * U)), aa)


def _terrain_rng(t):
    import random
    return random.Random(int(t["x0"] * 1000) * 7919 + int(t["top"] * 1000) * 31 + len(t["kind"]))


def draw_terrain_still(frame, terrain, sx, sy, U):
    """The parts of the terrain that don't move (stone, platforms, lava banks), drawn in detail. The game draws
    them once per map and art style (Game.draw keeps the picture), so the detail costs nothing while playing."""
    for t in terrain:
        rnd = _terrain_rng(t)
        if t["kind"] == "block":
            _block_still(frame, t, sx, sy, U, rnd)
        elif t["kind"] == "platform":
            _platform_still(frame, t, sx, sy, U, rnd)
        elif t["kind"] == "lava":
            _lava_still(frame, t, sx, sy, U, rnd)


def draw_terrain_live(frame, terrain, sx, sy, U, now):
    """The parts of the terrain that move, drawn every frame: the lava's surface and the frost sword's ice walls."""
    for t in terrain:
        if t["kind"] == "lava":
            _lava_live(frame, t, sx, sy, U, now)
        elif t["kind"] == "ice":
            _ice_live(frame, t, sx, sy, U, now)


def terrain_boxes(terrain, sx, sy, U, width, height):
    """Where draw_terrain_still draws (pixel boxes, with room for moss, hanging rock, vines and shadows)."""
    boxes, floor = [], sy(0.0)
    for t in terrain:
        if t["kind"] == "ice":
            continue
        x0, x1 = sx(t["x0"]), sx(t["x1"])
        if t["kind"] == "block":
            box = (sy(t["top"]) - int(0.25 * U), floor + int(0.05 * U), x0 - int(0.12 * U), x1 + int(0.12 * U))
        elif t["kind"] == "platform":
            box = (sy(t["top"]) - int(0.1 * U), sy(t["top"]) + int((PLATFORM_T + 0.6) * U), x0 - int(0.1 * U), x1 + int(0.1 * U))
            boxes.append((floor - int(0.1 * U), floor + int(0.1 * U), x0 - 2, x1 + 2))          # (its shadow)
        else:
            box = (floor - int(0.7 * U), floor + int(0.7 * U), x0 - int(0.4 * U), x1 + int(0.4 * U))   # (+ its glow)
        boxes.append(box)
    out = []
    for y0, y1, x0, x1 in boxes:
        y0, y1, x0, x1 = max(0, y0), min(height, y1), max(0, x0), min(width, x1)
        if y1 > y0 and x1 > x0:
            out.append((y0, y1, x0, x1))
    return out


def draw_terrain(frame, terrain, sx, sy, U, now):
    """Stone blocks, floating platforms, lava and ice walls, all at once (the map select pictures).
    sx / sy turn units into pixels."""
    draw_terrain_still(frame, terrain, sx, sy, U)
    draw_terrain_live(frame, terrain, sx, sy, U, now)


# =========================== map scenery: every map has its own background ===========================
# Fighting-game stages, no crowd: STREET a night street (neon signs, a wet road), SKY a temple on a mountain top
# above a sea of clouds, HILL a waterfall in a bamboo forest, LAVA an old forge inside a volcano. Each has a floor
# that goes back into the distance. The still parts are drawn once per map / art style / screen size (Game.scene)
# in full colour, then turned into the art style (neon outlines, ink wash, sunset silhouettes: _style_scene).
# What moves (neon flicker, steam, clouds, petals, the waterfall, lava falls, embers) is drawn every frame, small
# and cheap, and never over the terrain. Nothing in the scenery stops a player or a move.
MAP_SCENES = True           # False: every map uses the plain background of the art style
SCENE_BRIGHT = 1.0          # how bright the backgrounds are (kept dark so the fighters stand out): 1.3 brighter, 0.7 darker
SCENE_CALM = {"classic": 46, "neon": 30}    # how bright the fighting area of a stage is on average (0..255) at SCENE_BRIGHT 1

SCENE_PAL = {               # per art style (BGR): the sky, and the colours the art styles turn a stage into
    "classic": {"sky": [(0, (26, 13, 13)), (0.45, (46, 24, 26)), (0.82, (72, 44, 58))],
                "far": (60, 40, 62), "mid": (46, 32, 52), "near": (34, 25, 42), "dark": (20, 14, 26),
                "light": (120, 100, 150), "floor": (24, 30, 40), "floor_top": (78, 58, 100),
                "glow": (60, 150, 255), "cloud": (110, 86, 112), "line": None, "tint": 0.45},
    "neon": {"sky": [(0, (14, 4, 18)), (0.6, (40, 8, 46)), (0.82, (52, 10, 58))],
             "far": (34, 8, 40), "mid": (26, 6, 32), "near": (18, 4, 24), "dark": (10, 2, 14),
             "light": (255, 90, 255), "floor": (12, 2, 16), "floor_top": (255, 120, 255),
             "glow": (255, 120, 255), "cloud": (70, 24, 80), "line": (180, 40, 160), "tint": 0.25},
    "ink": {"sky": [(0, (45, 45, 50)), (0.13, (70, 70, 76)), (0.22, (212, 226, 234)), (1, (212, 226, 234))],
            "far": (178, 186, 190), "mid": (140, 148, 152), "near": (104, 110, 114), "dark": (62, 62, 68),
            "light": (232, 240, 244), "floor": (48, 48, 54), "floor_top": (25, 25, 30),
            "glow": (60, 60, 185), "cloud": (232, 238, 242), "line": None, "tint": 0.1},
    "sunset": {"sky": [(0, (70, 22, 60)), (0.4, (95, 70, 205)), (0.75, (110, 165, 255)), (0.82, (120, 190, 255))],
               "far": (70, 34, 84), "mid": (48, 22, 58), "near": (32, 14, 38), "dark": (22, 8, 26),
               "light": (90, 155, 255), "floor": (20, 8, 24), "floor_top": (90, 155, 255),
               "glow": (110, 200, 255), "cloud": (120, 120, 225), "line": None, "tint": 0.18},
}
SCENE_HUE = {"street": (90, 60, 160), "temple": (150, 140, 220), "falls": (120, 170, 110), "forge": (40, 90, 230)}
_SCENE_ANIM = {}            # what moves on each stage (filled when the stage is drawn): neon signs, steam, falls ...


def _rgb(r, g, b):
    """A colour written as red, green, blue (the screen wants blue, green, red)."""
    return (int(b), int(g), int(r))


def _sc_pal():
    return SCENE_PAL.get(THEME["name"], SCENE_PAL["classic"])


def _sc_tint(col, hue, k):
    """col moved k of the way toward the map's own colour (kept about as bright)."""
    lum, hl = sum(col) / 3.0, max(1.0, sum(hue) / 3.0)
    return _mix(col, tuple(min(255, int(v * lum / hl)) for v in hue), k)


class _SceneGeo:
    """Where things are on the screen: the floor line G, 1 unit = U pixels, the map from left to right;
    B = the back edge of the floor (the floor goes back into the distance up to there)."""

    def __init__(self, W, H, left, U, floor):
        self.W, self.H, self.left, self.U, self.G = W, H, left, U, floor
        self.right = left + MAP_W * U
        self.s = H / 480
        self.B = int(floor - 0.55 * U)

    def X(self, u):
        return int(self.left + u * self.U)

    def Y(self, h):
        return int(self.G - h * self.U)


def _sc_glow(img, center, radius, col, strength=1.0):
    """A soft glow (added light)."""
    H, W = img.shape[:2]
    r = max(2, int(radius))
    x0, y0, x1, y1 = max(0, center[0] - 2 * r), max(0, center[1] - 2 * r), min(W, center[0] + 2 * r), min(H, center[1] + 2 * r)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    f = 4 if r > 16 else 1                                                # (a wide glow is blurred at quarter size)
    small = np.zeros(((y1 - y0 + f - 1) // f, (x1 - x0 + f - 1) // f, 3), np.uint8)
    cv2.circle(small, ((center[0] - x0) // f, (center[1] - y0) // f), max(1, r // f), tuple(int(c * strength) for c in col), -1)
    small = cv2.GaussianBlur(small, (0, 0), max(1.0, r * 0.45 / f))
    glow = small if f == 1 else cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    roi[:] = cv2.add(roi, glow)


def _sc_ridge(W, base, amp, seed, waves=4, sharp=False):
    """A ridge line (y for every x); sharp = mountain peaks."""
    y = _ridge(W, base, amp, seed, waves)
    if sharp:
        xs = np.arange(W) / W
        rnd = np.random.default_rng(seed + 100)
        for _ in range(6):
            c, wdt, hgt = rnd.random(), 0.05 + rnd.random() * 0.06, amp * (1.0 + rnd.random())
            y -= hgt * np.clip(1.0 - np.abs(xs - c) / wdt, 0.0, None)
    return y


class _Paint:
    """Draws a stage in full colour and keeps, for every pixel, whether something solid is there (not sky), how
    far away it is (depth: 0 near .. 255 far) and whether it gives light. The art styles are made from these."""

    def __init__(self, img):
        h, w = img.shape[:2]
        self.img = img
        self.solid = np.zeros((h, w), np.uint8)
        self.depth = np.full((h, w), 255, np.uint8)
        self.lit = np.zeros((h, w), np.uint8)
        self.glows = []
        self.anim = {}
        self.d = 128

    def layer(self, d):
        """What is drawn next is this far away (0 near .. 255 far)."""
        self.d = int(d)

    def _marks(self, draw, solid, lit):
        if solid:
            draw(self.solid, 255)
            draw(self.depth, self.d)
            if not lit:
                draw(self.lit, 0)
        if lit:
            draw(self.lit, 255)

    def poly(self, pts, col, solid=True, lit=False):
        pts = np.array(pts, np.int32).reshape(-1, 2)
        cv2.fillPoly(self.img, [pts], col, cv2.LINE_AA)
        self._marks(lambda m, v: cv2.fillPoly(m, [pts], v), solid, lit)

    def rect(self, x0, y0, x1, y1, col, solid=True, lit=False):
        a, b = (int(x0), int(y0)), (int(x1), int(y1))
        cv2.rectangle(self.img, a, b, col, -1)
        self._marks(lambda m, v: cv2.rectangle(m, a, b, v, -1), solid, lit)

    def line(self, a, b, col, t=1, solid=True, lit=False):
        a, b, t = (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), max(1, int(round(t)))
        cv2.line(self.img, a, b, col, t, cv2.LINE_AA)
        self._marks(lambda m, v: cv2.line(m, a, b, v, t), solid, lit)

    def lines(self, pts, col, t=1, solid=True, lit=False, closed=False):
        pts, t = np.array(pts, np.int32).reshape(-1, 2), max(1, int(round(t)))
        cv2.polylines(self.img, [pts], closed, col, t, cv2.LINE_AA)
        self._marks(lambda m, v: cv2.polylines(m, [pts], closed, v, t), solid, lit)

    def circle(self, c, r, col, solid=True, lit=False, t=-1):
        c, r = (int(c[0]), int(c[1])), max(1, int(r))
        cv2.circle(self.img, c, r, col, t, cv2.LINE_AA)
        self._marks(lambda m, v: cv2.circle(m, c, r, v, t), solid, lit)

    def ellipse(self, c, axes, col, angle=0, a0=0, a1=360, solid=True, lit=False, t=-1):
        c, axes = (int(c[0]), int(c[1])), (max(1, int(axes[0])), max(1, int(axes[1])))
        cv2.ellipse(self.img, c, axes, angle, a0, a1, col, t, cv2.LINE_AA)
        self._marks(lambda m, v: cv2.ellipse(m, c, axes, angle, a0, a1, v, t), solid, lit)

    def grad(self, y0, y1, stops, solid=True):
        """A band from y0 to y1 filled with a top-to-bottom colour gradient."""
        y0, y1 = max(0, int(y0)), min(self.img.shape[0], int(y1))
        if y1 > y0:
            self.img[y0:y1] = _gradient(y1 - y0, self.img.shape[1], stops)
            if solid:
                self.solid[y0:y1] = 255
                self.depth[y0:y1] = self.d
                self.lit[y0:y1] = 0

    def shade(self, pts, col, alpha):
        """See-through colour over what is there (haze, light on the floor, shadows): changes no mask."""
        pts = np.array(pts, np.int32).reshape(-1, 2)
        x0, y0 = np.maximum(pts.min(axis=0), 0)
        x1, y1 = np.minimum(pts.max(axis=0) + 1, (self.img.shape[1], self.img.shape[0]))
        if x1 <= x0 or y1 <= y0:
            return
        roi = self.img[y0:y1, x0:x1]
        over = roi.copy()
        cv2.fillPoly(over, [pts - (x0, y0)], col, cv2.LINE_AA)
        roi[:] = cv2.addWeighted(over, alpha, roi, 1.0 - alpha, 0)

    def soft(self, blobs, col, blur, alpha=1.0, solid_at=0.5, lit=False):
        """Soft shapes (clouds, mist, leaves): ellipses ((cx, cy), (ax, ay)) blurred together, then painted in."""
        h, w = self.img.shape[:2]
        m = np.zeros((h, w), np.uint8)
        for (cx, cy), (ax, ay) in blobs:
            cv2.ellipse(m, (int(cx), int(cy)), (max(1, int(ax)), max(1, int(ay))), 0, 0, 360, 255, -1)
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            return
        pad = int(blur * 3) + 2
        x0, x1, y0, y1 = max(0, xs.min() - pad), min(w, xs.max() + pad + 1), max(0, ys.min() - pad), min(h, ys.max() + pad + 1)
        a = cv2.GaussianBlur(m[y0:y1, x0:x1], (0, 0), max(0.6, blur)).astype(np.float32) / 255.0 * alpha
        roi = self.img[y0:y1, x0:x1]
        roi[:] = (roi * (1.0 - a[..., None]) + np.array(col, np.float32) * a[..., None]).astype(np.uint8)
        if solid_at is not None:
            on = a >= solid_at
            self.solid[y0:y1, x0:x1][on] = 255
            self.depth[y0:y1, x0:x1][on] = self.d
            self.lit[y0:y1, x0:x1][on] = 255 if lit else 0

    def glow(self, c, r, col, k=1.0):
        """A glow of light, added at the very end (in the art style's colour)."""
        self.glows.append(((int(c[0]), int(c[1])), r, col, k))


def _persp_floor(P, g, far_col, near_col, top=None):
    """The floor from its back edge (top) down to the bottom of the screen; returns the vanishing point."""
    top = g.B if top is None else top
    P.grad(top, g.H, [(0, far_col), (1, near_col)])
    return (g.W // 2, int(top - 2.6 * g.U))


def _floor_rays(P, g, vp, top, col, step, t=1, x_from=None, x_to=None, lit=False):
    """Lines going back into the distance (towards vp), one every `step` pixels along the bottom edge."""
    x = (x_from if x_from is not None else -g.W) + 0.0
    end = x_to if x_to is not None else 2 * g.W
    while x <= end:
        k = (top - vp[1]) / max(1.0, g.H - vp[1])
        xt = vp[0] + (x - vp[0]) * k
        P.line((xt, top), (x, g.H), col, t, lit=lit)
        x += step


def _floor_rows(P, g, top, col, n, t=1):
    """Lines across the floor, closer together far away."""
    for i in range(1, n):
        y = top + (g.H - top) * (i / n) ** 1.7
        P.line((0, y), (g.W, y), col, t)


def _hud_shade(img, g):
    """Darker at the top, so the health bars and names stay easy to read."""
    top = int(g.H * 0.17)
    k = np.linspace(0.55, 1.0, top, dtype=np.float32)[:, None, None]
    img[:top] = (img[:top] * k).astype(np.uint8)


# ---- STREET: a street at night ----
def _stage_street(P, g, rnd):
    W, H, U, s, B = g.W, g.H, g.U, g.s, g.B
    P.grad(0, H, [(0, _rgb(6, 8, 22)), (0.3, _rgb(14, 15, 40)), (0.55, _rgb(40, 28, 66)), (0.75, _rgb(70, 40, 80)),
                  (1, _rgb(70, 40, 80))], solid=False)
    for _ in range(int(70 * W / 1280)):                                   # a few stars
        P.circle((rnd.integers(0, W), rnd.integers(0, int(H * 0.4))), max(1, int(s * 0.6)),
                 _rgb(*([rnd.integers(120, 200)] * 3)), solid=False)
    P.layer(235)                                                          # far towers with lit windows
    x = -int(rnd.integers(0, int(U)))
    while x < W:
        bw, bh = int(rnd.uniform(0.55, 1.4) * U), int(rnd.uniform(2.9, 5.4) * U)
        top, col = B - bh, _tone(_rgb(30, 30, 60), rnd.uniform(0.8, 1.15))
        P.rect(x, top, x + bw, B, col)
        if rnd.random() < 0.3:                                            # an antenna with a red light
            ax = x + bw // 2
            P.line((ax, top), (ax, top - int(0.45 * U)), _tone(col, 0.8), max(1, s))
            P.circle((ax, top - int(0.45 * U)), max(2, int(1.5 * s)), _rgb(255, 60, 60), lit=True)
            P.glow((ax, top - int(0.45 * U)), 0.12 * U, _rgb(150, 30, 30))
        wy = top + int(0.15 * U)
        while wy < B - int(0.3 * U):
            wx = x + int(0.08 * U)
            while wx < x + bw - int(0.12 * U):
                if rnd.random() < 0.3:
                    c = _mix(col, _rgb(255, 214, 140) if rnd.random() < 0.8 else _rgb(150, 220, 255), rnd.uniform(0.35, 0.7))
                    P.rect(wx, wy, wx + int(0.06 * U), wy + int(0.08 * U), c, lit=True)
                wx += int(0.15 * U)
            wy += int(0.2 * U)
        x += bw + int(rnd.integers(0, max(2, int(0.12 * U))))
    P.shade([(0, B - int(2.2 * U)), (W, B - int(2.2 * U)), (W, B), (0, B)], _rgb(120, 60, 110), 0.18)   # city glow
    # ---- the shops along the street
    P.layer(120)
    facades = [_rgb(110, 52, 46), _rgb(84, 86, 104), _rgb(118, 92, 66), _rgb(70, 96, 92), _rgb(98, 70, 98)]
    neon_cols = [_rgb(255, 70, 160), _rgb(60, 230, 255), _rgb(255, 200, 60), _rgb(120, 255, 120), _rgb(255, 120, 60)]
    signs = []
    x, i = -int(0.4 * U), 0
    gf = B - int(1.3 * U)                                                 # where the ground floor ends
    while x < W:
        bw, bh = int(rnd.uniform(2.0, 2.8) * U), int(rnd.uniform(3.1, 3.9) * U)
        x0, x1, top = x, x + bw, B - bh
        fac = facades[i % len(facades)]
        P.rect(x0, top, x1, B, fac)
        for yy in range(top + int(0.25 * U), gf, max(3, int(0.09 * U))):   # brick / panel lines
            P.line((x0, yy), (x1, yy), _tone(fac, 0.88), max(1, int(0.5 * s)))
        P.rect(x0 - int(0.05 * U), top, x1 + int(0.05 * U), top + int(0.12 * U), _tone(fac, 0.65))   # top edge
        P.rect(x0, gf - int(0.07 * U), x1, gf, _tone(fac, 0.6))
        if rnd.random() < 0.55:                                           # a water tank or an AC box on the roof
            tx = x0 + int(rnd.uniform(0.2, 0.6) * bw)
            P.rect(tx, top - int(0.4 * U), tx + int(0.45 * U), top, _rgb(60, 62, 74))
            P.line((tx, top - int(0.4 * U)), (tx + int(0.45 * U), top - int(0.4 * U)), _rgb(100, 100, 120), max(1, s))
        n = max(2, int(bw / (0.8 * U)))                                   # windows upstairs
        for k in range(n):
            wx0 = x0 + int((k + 0.25) * bw / n)
            wx1 = wx0 + int(0.42 * bw / n)
            wy0, wy1 = top + int(0.45 * U), top + int(0.45 * U) + int(0.75 * U)
            if wy1 > gf - int(0.55 * U):
                wy1 = gf - int(0.55 * U)
            if wy1 - wy0 < int(0.25 * U):
                continue
            on = rnd.random() < 0.6
            glass = _rgb(255, 205, 130) if on else _rgb(36, 40, 60)
            P.rect(wx0, wy0, wx1, wy1, glass, lit=on)
            if on and rnd.random() < 0.6:                                 # blinds
                for yy in range(wy0 + 3, wy1, max(3, int(0.06 * U))):
                    P.line((wx0, yy), (wx1, yy), _tone(glass, 0.82), 1, lit=True)
            P.lines([(wx0, wy0), (wx1, wy0), (wx1, wy1), (wx0, wy1)], _tone(fac, 0.55), max(1, int(0.03 * U)), closed=True)
            P.line(((wx0 + wx1) // 2, wy0), ((wx0 + wx1) // 2, wy1), _tone(fac, 0.55), max(1, int(0.025 * U)))
            if rnd.random() < 0.35:                                       # an AC box under it
                P.rect(wx0, wy1 + int(0.05 * U), wx0 + int(0.32 * U), wy1 + int(0.27 * U), _rgb(170, 172, 180))
                P.circle((wx0 + int(0.16 * U), wy1 + int(0.16 * U)), int(0.07 * U), _rgb(110, 112, 122))
        sx0, sx1 = x0 + int(0.12 * U), x1 - int(0.12 * U)                 # the shop on the ground floor
        kind = i % 3
        if kind == 1:                                                     # lit shop window
            P.rect(sx0, gf + int(0.32 * U), sx1, B, _rgb(255, 228, 170), lit=True)
            for k in range(3):                                            # shelves
                yy = gf + int((0.55 + 0.22 * k) * U)
                P.line((sx0, yy), (sx1, yy), _rgb(150, 110, 70), max(1, int(0.03 * U)), lit=True)
                for b in range(int((sx1 - sx0) / (0.12 * U))):
                    if rnd.random() < 0.7:
                        bx = sx0 + int((b + 0.2) * 0.12 * U)
                        P.rect(bx, yy - int(rnd.uniform(0.06, 0.15) * U), bx + int(0.07 * U), yy,
                               neon_cols[int(rnd.integers(0, len(neon_cols)))], lit=True)
            P.lines([(sx0, B), (sx0, gf + int(0.32 * U)), (sx1, gf + int(0.32 * U)), (sx1, B)], _tone(fac, 0.5), max(2, int(0.05 * U)))
        else:                                                             # a rolling shutter (half up: light under it)
            P.rect(sx0, gf + int(0.32 * U), sx1, B, _rgb(96, 98, 110))
            for yy in range(gf + int(0.32 * U), B, max(3, int(0.07 * U))):
                P.line((sx0, yy), (sx1, yy), _rgb(70, 72, 84), 1)
            if kind == 2:
                P.rect(sx0, B - int(0.22 * U), sx1, B, _rgb(255, 210, 140), lit=True)
        aw = neon_cols[(i + 2) % len(neon_cols)]                          # a striped awning
        ay0, ay1 = gf + int(0.08 * U), gf + int(0.36 * U)
        P.poly([(x0 + int(0.05 * U), ay0), (x1 - int(0.05 * U), ay0), (x1 + int(0.05 * U), ay1), (x0 - int(0.05 * U), ay1)],
               _tone(aw, 0.55))
        stripes = max(4, int(bw / (0.22 * U)))
        for k in range(0, stripes, 2):
            a = x0 + int(k * bw / stripes)
            b = x0 + int((k + 1) * bw / stripes)
            P.poly([(a, ay0), (b, ay0), (b + int(0.03 * U), ay1), (a + int(0.03 * U), ay1)], _rgb(225, 225, 230))
        # neon signs: a tall one on the front, a wide one over the shop (shapes only, no writing)
        col = neon_cols[i % len(neon_cols)]
        vx0 = x1 - int(0.55 * U) if i % 2 else x0 + int(0.15 * U)
        vx1, vy0, vy1 = vx0 + int(0.36 * U), top + int(0.35 * U), gf - int(0.2 * U)
        P.rect(vx0, vy0, vx1, vy1, _rgb(18, 14, 26))
        P.lines([(vx0 + 3, vy0 + 3), (vx1 - 3, vy0 + 3), (vx1 - 3, vy1 - 3), (vx0 + 3, vy1 - 3)], col, max(2, int(0.035 * U)),
                lit=True, closed=True)
        cy = vy0 + int(0.18 * U)
        while cy < vy1 - int(0.22 * U):                                   # little shapes down the sign
            sh = int(rnd.integers(0, 3))
            cx, r = (vx0 + vx1) // 2, int(0.09 * U)
            if sh == 0:
                P.circle((cx, cy), r, col, lit=True, t=max(1, int(0.03 * U)))
            elif sh == 1:
                P.rect(cx - r, cy - r // 2, cx + r, cy + r // 2, col, lit=True)
            else:
                P.lines([(cx - r, cy + r), (cx, cy - r), (cx + r, cy + r)], col, max(1, int(0.03 * U)), lit=True)
            cy += int(0.27 * U)
        P.glow(((vx0 + vx1) // 2, (vy0 + vy1) // 2), 0.35 * U, _tone(col, 0.45))
        signs.append(((vx0, vy0, vx1, vy1), col))
        col2 = neon_cols[(i + 3) % len(neon_cols)]
        hx0, hx1 = x0 + int(0.55 * U), min(x1 - int(0.7 * U), x0 + int(1.9 * U))
        if hx1 - hx0 > int(0.5 * U):
            hy0, hy1 = gf - int(0.5 * U), gf - int(0.14 * U)
            P.rect(hx0, hy0, hx1, hy1, _rgb(20, 16, 30))
            P.lines([(hx0 + 3, hy0 + 3), (hx1 - 3, hy0 + 3), (hx1 - 3, hy1 - 3), (hx0 + 3, hy1 - 3)], col2, max(2, int(0.03 * U)),
                    lit=True, closed=True)
            for k in range(int((hx1 - hx0) / (0.22 * U))):
                bx = hx0 + int((k + 0.35) * 0.22 * U)
                P.line((bx, hy0 + int(0.1 * U)), (bx + int(0.1 * U), hy1 - int(0.1 * U)), col2, max(1, int(0.03 * U)), lit=True)
            P.glow(((hx0 + hx1) // 2, (hy0 + hy1) // 2), 0.3 * U, _tone(col2, 0.4))
            signs.append(((hx0, hy0, hx1, hy1), col2))
        x, i = x1, i + 1
    # power lines between poles
    P.layer(100)
    poles = [int(W * f) for f in (0.03, 0.36, 0.66, 0.97)]
    ptop = B - int(4.1 * U)
    for px in poles:
        P.rect(px - int(0.05 * U), ptop, px + int(0.05 * U), B, _rgb(40, 36, 46))
        P.rect(px - int(0.3 * U), ptop + int(0.15 * U), px + int(0.3 * U), ptop + int(0.21 * U), _rgb(40, 36, 46))
    for a, b in zip(poles, poles[1:]):
        for k, off in enumerate((-0.25, 0.0, 0.25)):
            pts = []
            for j in range(21):
                t = j / 20
                xx = a + (b - a) * t + int(off * U)
                yy = ptop + int(0.18 * U) + int((0.5 + 0.12 * k) * U * 4 * t * (1 - t))
                pts.append((xx, yy))
            P.lines(pts, _rgb(24, 22, 30), max(1, int(0.6 * s)))
    # the pavement and the things on it
    P.layer(80)
    side = B + int(0.16 * U)
    P.rect(0, B, W, side, _rgb(78, 76, 92))
    for xx in range(0, W, max(8, int(0.7 * U))):
        P.line((xx, B), (xx - int(0.05 * U), side), _rgb(60, 58, 72), 1)
    P.rect(0, side, W, side + int(0.05 * U), _rgb(150, 148, 160))
    for lx in (int(W * 0.24), int(W * 0.78)):                             # street lamps (glowing)
        P.rect(lx - int(0.04 * U), B - int(2.9 * U), lx + int(0.04 * U), B, _rgb(46, 46, 56))
        P.line((lx, B - int(2.9 * U)), (lx + int(0.35 * U), B - int(2.95 * U)), _rgb(46, 46, 56), max(2, int(0.06 * U)))
        P.ellipse((lx + int(0.38 * U), B - int(2.88 * U)), (int(0.13 * U), int(0.06 * U)), _rgb(255, 236, 190), lit=True)
        P.glow((lx + int(0.38 * U), B - int(2.85 * U)), 0.4 * U, _rgb(120, 100, 60))
        P.shade([(lx + int(0.3 * U), B - int(2.85 * U)), (lx + int(0.46 * U), B - int(2.85 * U)),
                 (lx + int(1.2 * U), side), (lx - int(0.45 * U), side)], _rgb(255, 230, 170), 0.12)
    for k in range(7):                                                    # bins, boxes, bags, cones
        px = int(W * (0.06 + 0.135 * k + rnd.uniform(-0.03, 0.03)))
        kind = k % 4
        if kind == 0:
            P.ellipse((px, B + int(0.02 * U)), (int(0.2 * U), int(0.16 * U)), _rgb(30, 34, 36), a0=180, a1=360)
            P.ellipse((px + int(0.17 * U), B + int(0.03 * U)), (int(0.15 * U), int(0.12 * U)), _rgb(26, 30, 32), a0=180, a1=360)
        elif kind == 1:
            P.rect(px, B - int(0.3 * U), px + int(0.36 * U), B + int(0.02 * U), _rgb(150, 110, 70))
            P.line((px, B - int(0.22 * U)), (px + int(0.36 * U), B - int(0.22 * U)), _rgb(120, 86, 52), 1)
        elif kind == 2:
            P.poly([(px - int(0.09 * U), B + int(0.03 * U)), (px + int(0.09 * U), B + int(0.03 * U)), (px, B - int(0.32 * U))],
                   _rgb(240, 110, 40))
            P.line((px - int(0.05 * U), B - int(0.12 * U)), (px + int(0.05 * U), B - int(0.12 * U)), _rgb(240, 240, 240), max(1, int(0.03 * U)))
        else:                                                             # a drinks machine
            P.rect(px, B - int(0.95 * U), px + int(0.5 * U), B + int(0.02 * U), _rgb(200, 40, 50))
            P.rect(px + int(0.06 * U), B - int(0.86 * U), px + int(0.44 * U), B - int(0.42 * U), _rgb(230, 240, 255), lit=True)
            for b in range(4):
                P.rect(px + int((0.09 + 0.085 * b) * U), B - int(0.78 * U), px + int((0.15 + 0.085 * b) * U), B - int(0.6 * U),
                       neon_cols[b], lit=True)
            P.glow((px + int(0.25 * U), B - int(0.64 * U)), 0.35 * U, _rgb(70, 80, 100))
    # the road: dark, wet, a crossing, the lights shining in it
    P.layer(30)
    road = side + int(0.05 * U)
    vp = _persp_floor(P, g, _rgb(46, 44, 60), _rgb(18, 18, 26), top=road)
    cx0, cx1 = int(W * 0.5 - 1.2 * U), int(W * 0.5 + 1.2 * U)             # the zebra crossing
    k0 = lambda x, y: int(vp[0] + (x - vp[0]) * (y - vp[1]) / max(1, H - vp[1]))
    rows = 7
    for k in range(rows):
        ya = road + (H - road) * (k / rows) ** 1.25
        yb = road + (H - road) * ((k + 0.55) / rows) ** 1.25
        P.poly([(k0(cx0, ya), ya), (k0(cx1, ya), ya), (k0(cx1, yb), yb), (k0(cx0, yb), yb)], _rgb(150, 150, 162))
    for k in range(int(W / 6)):                                           # wear on the paint and the road
        x, y = int(rnd.integers(0, W)), int(rnd.uniform(road, H))
        P.ellipse((x, y), (int(rnd.uniform(0.05, 0.25) * U), max(1, int(rnd.uniform(0.01, 0.04) * U))),
                  _tone(_rgb(30, 30, 40), rnd.uniform(0.8, 1.3)))
    for k in range(4):                                                    # puddles
        x, y = int(rnd.uniform(0.05, 0.95) * W), int(rnd.uniform(road + 0.3 * U, H - 0.1 * U))
        P.ellipse((x, y), (int(rnd.uniform(0.5, 1.1) * U), int(rnd.uniform(0.05, 0.1) * U)), _rgb(14, 14, 22))
    refl = np.zeros_like(P.img)                                           # the signs and lamps shine in the wet road
    for (a, b, c_, d_), col in signs:
        cv2.rectangle(refl, (a, road), (c_, H), tuple(int(v * 0.5) for v in col), -1)
    for lx in (int(W * 0.24), int(W * 0.78)):
        cv2.rectangle(refl, (lx + int(0.25 * U), road), (lx + int(0.5 * U), H), (110, 130, 150), -1)
    ramp = np.linspace(1.0, 0.25, H - road, dtype=np.float32)[:, None, None]
    refl[road:] = (refl[road:] * ramp).astype(np.uint8)
    refl = cv2.GaussianBlur(refl, (0, 0), sigmaX=max(1.0, 0.05 * U), sigmaY=max(2.0, 0.25 * U))
    P.img[road:] = cv2.add(P.img[road:], (refl[road:] * 0.55).astype(np.uint8))
    mx, my = g.X(2.4), g.G + int(0.75 * U)                                # a manhole (steam comes out of it)
    P.ellipse((mx, my), (int(0.42 * U), int(0.1 * U)), _rgb(36, 36, 44))
    P.ellipse((mx, my), (int(0.42 * U), int(0.1 * U)), _rgb(70, 70, 84), t=max(1, int(0.03 * U)))
    for k in range(-2, 3):
        P.line((mx + int(k * 0.12 * U), my - int(0.08 * U)), (mx + int(k * 0.12 * U), my + int(0.08 * U)), _rgb(60, 60, 72), 1)
    P.anim = {"signs": signs, "steam": (mx, my)}


# ---- SKY: a temple on a mountain top above a sea of clouds, at dawn ----
def _stage_temple(P, g, rnd):
    W, H, U, s, B = g.W, g.H, g.U, g.s, g.B
    P.grad(0, H, [(0, _rgb(24, 28, 70)), (0.3, _rgb(80, 66, 128)), (0.52, _rgb(205, 125, 140)), (0.66, _rgb(250, 185, 145)),
                  (1, _rgb(250, 200, 160))], solid=False)
    sun = (int(W * 0.72), B - int(2.3 * U))                               # the sun coming up behind the clouds
    P.glow(sun, 1.6 * U, _rgb(120, 70, 40))
    P.circle(sun, int(0.55 * U), _rgb(255, 238, 205), solid=False)
    P.layer(245)                                                          # far peaks
    for cx, hh, ww in ((0.12, 3.6, 1.6), (0.3, 4.4, 2.0), (0.52, 3.2, 1.4), (0.88, 4.0, 1.8)):
        px, base = int(W * cx), B - int(1.6 * U)
        top = base - int(hh * U)
        lft, rgt = px - int(ww * U), px + int(ww * U)
        P.poly([(lft, base), (px - int(0.15 * U), top + int(0.1 * U)), (px, top), (px + int(0.2 * U), top + int(0.15 * U)),
                (rgt, base)], _rgb(96, 92, 150))
        P.poly([(px - int(0.15 * U), top + int(0.1 * U)), (px, top), (px + int(0.2 * U), top + int(0.15 * U)),
                (px + int(0.42 * U), top + int(0.55 * U)), (px + int(0.1 * U), top + int(0.42 * U)), (px - int(0.4 * U), top + int(0.6 * U))],
               _rgb(225, 215, 240))
        P.poly([(px, top), (rgt, base), (px + int(0.2 * U), base)], _rgb(76, 72, 130))     # the shaded side
    P.layer(215)                                                          # the sea of clouds
    for row, (y, col, n) in enumerate(((B - int(1.7 * U), _rgb(235, 190, 200), 18), (B - int(1.15 * U), _rgb(250, 215, 215), 16),
                                       (B - int(0.6 * U), _rgb(255, 232, 225), 14))):
        blobs = []
        for k in range(n + 2):
            cx = int((k - 1) * W / n + rnd.uniform(-0.2, 0.2) * U)
            blobs.append(((cx, y), (rnd.uniform(0.6, 1.1) * U, rnd.uniform(0.3, 0.5) * U)))
        blobs.append(((W // 2, y + int(0.5 * U)), (W, 0.4 * U)))
        P.soft(blobs, col, blur=0.12 * U)
    P.layer(160)                                                          # a pagoda far right
    px = int(W * 0.86)
    base = B - int(0.15 * U)
    for k in range(4):
        w_ = (0.75 - 0.13 * k) * U
        y = base - int(k * 0.62 * U)
        P.rect(px - int(w_ * 0.55), y - int(0.5 * U), px + int(w_ * 0.55), y, _rgb(150, 60, 55))
        P.poly([(px - int(w_ * 1.25), y - int(0.42 * U)), (px - int(w_ * 0.9), y - int(0.6 * U)), (px + int(w_ * 0.9), y - int(0.6 * U)),
                (px + int(w_ * 1.25), y - int(0.42 * U)), (px + int(w_ * 0.8), y - int(0.5 * U)), (px - int(w_ * 0.8), y - int(0.5 * U))],
               _rgb(44, 46, 70))
    P.line((px, base - int(2.6 * U)), (px, base - int(3.3 * U)), _rgb(160, 140, 80), max(2, int(0.04 * U)))
    P.layer(115)                                                          # the temple hall on the left
    hx0, hx1 = int(W * 0.0), int(W * 0.3)
    top = B - int(2.2 * U)
    P.rect(hx0, B - int(0.3 * U), hx1, B, _rgb(140, 130, 128))            # stone base
    P.rect(hx0 + int(0.2 * U), top, hx1 - int(0.2 * U), B - int(0.3 * U), _rgb(235, 225, 210))      # walls
    for k in range(6):                                                    # red pillars and lattice windows
        xx = hx0 + int(0.2 * U) + int(k * (hx1 - hx0 - 0.4 * U) / 5)
        P.rect(xx - int(0.07 * U), top, xx + int(0.07 * U), B - int(0.3 * U), _rgb(175, 45, 40))
        if k < 5:
            wx0, wx1 = xx + int(0.18 * U), xx + int((hx1 - hx0 - 0.4 * U) / 5) - int(0.18 * U)
            P.rect(wx0, top + int(0.5 * U), wx1, B - int(0.7 * U), _rgb(120, 70, 50))
            for yy in range(top + int(0.5 * U), B - int(0.7 * U), max(3, int(0.12 * U))):
                P.line((wx0, yy), (wx1, yy), _rgb(200, 160, 110), 1)
            for xx2 in range(wx0, wx1, max(3, int(0.12 * U))):
                P.line((xx2, top + int(0.5 * U)), (xx2, B - int(0.7 * U)), _rgb(200, 160, 110), 1)
    ry = top - int(0.05 * U)                                              # the roof, its ends turned up
    P.poly([(hx0 - int(0.3 * U), ry), (hx0 - int(0.55 * U), ry - int(0.35 * U)), (hx0 + int(0.3 * U), ry - int(0.2 * U)),
            (hx0 + int(0.9 * U), ry - int(1.0 * U)), (hx1 - int(0.9 * U), ry - int(1.0 * U)), (hx1 - int(0.3 * U), ry - int(0.2 * U)),
            (hx1 + int(0.55 * U), ry - int(0.35 * U)), (hx1 + int(0.3 * U), ry)], _rgb(46, 50, 78))
    for xx in range(hx0, hx1, max(3, int(0.09 * U))):
        P.line((xx, ry - int(0.15 * U)), (xx + int(0.04 * U), ry - int(0.85 * U)), _rgb(36, 38, 62), 1)
    P.rect(hx0 + int(0.9 * U), ry - int(1.08 * U), hx1 - int(0.9 * U), ry - int(0.98 * U), _rgb(60, 62, 92))
    for k in range(4):                                                    # red lanterns under the roof
        lx = hx0 + int((0.6 + k * 0.95) * U)
        P.line((lx, ry), (lx, ry + int(0.2 * U)), _rgb(40, 30, 30), 1)
        P.ellipse((lx, ry + int(0.33 * U)), (int(0.13 * U), int(0.16 * U)), _rgb(230, 60, 40), lit=True)
        P.glow((lx, ry + int(0.33 * U)), 0.3 * U, _rgb(120, 50, 20))
    P.layer(100)                                                          # trees: a cherry tree and a pine
    tx = int(W * 0.4)
    trunk = [(tx, B), (tx - int(0.1 * U), B - int(1.0 * U)), (tx + int(0.15 * U), B - int(1.8 * U)), (tx - int(0.05 * U), B - int(2.6 * U))]
    P.lines(trunk, _rgb(70, 45, 45), max(3, int(0.16 * U)))
    P.line(trunk[2], (tx + int(0.9 * U), B - int(2.4 * U)), _rgb(70, 45, 45), max(2, int(0.09 * U)))
    P.line(trunk[1], (tx - int(0.8 * U), B - int(1.9 * U)), _rgb(70, 45, 45), max(2, int(0.08 * U)))
    blobs = [((tx + int(rnd.uniform(-1.3, 1.3) * U), B - int(rnd.uniform(1.9, 3.1) * U)), (rnd.uniform(0.25, 0.5) * U, rnd.uniform(0.2, 0.35) * U))
             for _ in range(22)]
    P.soft(blobs, _rgb(245, 170, 195), blur=0.05 * U)
    P.soft([((x + int(0.05 * U), y + int(0.08 * U)), (a * 0.6, b * 0.5)) for (x, y), (a, b) in blobs[::2]],
           _rgb(215, 130, 165), blur=0.05 * U)
    px = int(W * 0.63)
    P.lines([(px, B), (px + int(0.15 * U), B - int(1.2 * U)), (px - int(0.1 * U), B - int(2.2 * U))], _rgb(64, 48, 40), max(3, int(0.13 * U)))
    for k, (dx, dy, w_) in enumerate(((-0.6, 1.4, 0.8), (0.55, 1.75, 0.7), (-0.2, 2.3, 0.75), (0.3, 2.7, 0.55))):
        cx, cy = px + int(dx * U), B - int(dy * U)
        P.soft([((cx + int(j * 0.25 * U), cy - int(abs(j) * 0.05 * U)), (0.28 * U, 0.14 * U)) for j in (-1, 0, 1)],
               _rgb(40, 80, 60), blur=0.03 * U)
        P.soft([((cx, cy - int(0.06 * U)), (w_ * 0.6 * U, 0.06 * U))], _rgb(70, 120, 80), blur=0.03 * U)
    P.layer(85)                                                           # stone railing and stone lanterns at the back
    P.rect(0, B - int(0.42 * U), W, B - int(0.34 * U), _rgb(160, 150, 150))
    P.rect(0, B - int(0.12 * U), W, B, _rgb(130, 120, 122))
    for xx in range(int(0.1 * U), W, max(6, int(0.55 * U))):
        P.rect(xx, B - int(0.46 * U), xx + int(0.1 * U), B, _rgb(150, 140, 142))
        P.rect(xx - int(0.02 * U), B - int(0.5 * U), xx + int(0.12 * U), B - int(0.45 * U), _rgb(175, 165, 165))
    for lx in (int(W * 0.17), int(W * 0.52), int(W * 0.94)):
        c = _rgb(150, 145, 140)
        P.rect(lx - int(0.12 * U), B - int(0.12 * U), lx + int(0.12 * U), B, c)
        P.rect(lx - int(0.05 * U), B - int(0.62 * U), lx + int(0.05 * U), B - int(0.12 * U), c)
        P.rect(lx - int(0.16 * U), B - int(0.68 * U), lx + int(0.16 * U), B - int(0.62 * U), c)
        P.rect(lx - int(0.11 * U), B - int(0.95 * U), lx + int(0.11 * U), B - int(0.68 * U), c)
        P.rect(lx - int(0.06 * U), B - int(0.9 * U), lx + int(0.06 * U), B - int(0.74 * U), _rgb(255, 210, 140), lit=True)
        P.glow((lx, B - int(0.82 * U)), 0.25 * U, _rgb(110, 80, 40))
        P.poly([(lx - int(0.24 * U), B - int(0.95 * U)), (lx, B - int(1.15 * U)), (lx + int(0.24 * U), B - int(0.95 * U))], _tone(c, 0.8))
        P.circle((lx, B - int(1.18 * U)), int(0.04 * U), _tone(c, 0.8))
    P.layer(35)                                                           # the stone courtyard
    vp = _persp_floor(P, g, _rgb(176, 160, 160), _rgb(104, 92, 98))
    rows = 7
    ys = [B + (H - B) * (k / rows) ** 1.6 for k in range(rows + 1)]
    step = 0.85 * U
    for k in range(rows):                                                 # slabs, each a slightly different stone
        ya, yb = ys[k], ys[k + 1]
        x = -W
        j = 0
        while x < 2 * W:
            f = lambda xx, yy: vp[0] + (xx - vp[0]) * (yy - vp[1]) / max(1, H - vp[1])
            off = step * 0.5 if k % 2 else 0.0
            a, b = x + off, x + off + step
            pts = [(f(a, ya), ya), (f(b, ya), ya), (f(b, yb), yb), (f(a, yb), yb)]
            if max(p[0] for p in pts) > 0 and min(p[0] for p in pts) < W:
                P.poly(pts, _tone(_mix(_rgb(176, 160, 160), _rgb(104, 92, 98), (ya - B) / max(1, H - B)), rnd.uniform(0.92, 1.06)))
                P.lines(pts, _rgb(90, 80, 86), 1, closed=True)
            x += step
            j += 1
    for _ in range(int(W / 20)):                                          # fallen petals
        P.ellipse((int(rnd.uniform(0, W)), int(rnd.uniform(B, H))), (max(1, int(0.03 * U)), max(1, int(0.018 * U))), _rgb(245, 175, 200),
                  angle=float(rnd.uniform(0, 180)))
    P.anim = {"petals": True, "clouds": True}


# ---- HILL: a waterfall in a bamboo forest ----
def _stage_falls(P, g, rnd):
    W, H, U, s, B = g.W, g.H, g.U, g.s, g.B
    P.grad(0, H, [(0, _rgb(40, 70, 118)), (0.4, _rgb(110, 160, 200)), (0.65, _rgb(185, 212, 215)), (1, _rgb(190, 215, 215))], solid=False)
    P.layer(245)                                                          # far mountains in the haze
    ys = _sc_ridge(W, B - int(2.6 * U), 0.7 * U, 31, 3, sharp=True)
    P.poly([(x, int(ys[min(x, W - 1)])) for x in range(0, W + 4, 4)] + [(W, B), (0, B)], _rgb(130, 160, 175))
    P.layer(175)                                                          # the cliffs, with the waterfall between
    fx0, fx1 = int(W * 0.45), int(W * 0.55)
    ctop = B - int(4.7 * U)                                               # (where the water comes over)
    def cliff(edge_x, out_x, seed):
        r = np.random.default_rng(seed)
        side = 1 if out_x > edge_x else -1
        pts = [(edge_x, ctop)]
        n = 9
        for k in range(1, n + 1):                                         # the top edge drops away from the waterfall
            xx = edge_x + (out_x - edge_x) * k / n
            yy = ctop + (B - int(2.6 * U) - ctop) * (k / n) ** 1.4 + r.uniform(-0.25, 0.25) * U
            pts.append((int(xx), int(yy)))
        pts += [(out_x, B), (edge_x - side * int(0.25 * U), B)]
        P.poly(pts, _rgb(104, 112, 104))
        for k in range(len(pts) - 3):                                     # light on the top edge, grass on it
            P.line(pts[k], pts[k + 1], _rgb(150, 160, 140), max(2, int(0.05 * U)))
            P.line((pts[k][0], pts[k][1] + int(0.02 * U)), (pts[k + 1][0], pts[k + 1][1] + int(0.02 * U)), _rgb(90, 140, 70), max(2, int(0.06 * U)))
        P.shade(pts, _rgb(40, 48, 46), 0.0)
        for _ in range(16):                                               # cracks running down the rock
            x = int(r.uniform(min(edge_x, out_x), max(edge_x, out_x)))
            y = int(np.interp(x, sorted([p_[0] for p_ in pts[:n + 1]]),
                              [p_[1] for p_ in sorted(pts[:n + 1])])) + int(0.2 * U)
            cpts = [(x, y)]
            for _ in range(int(r.integers(3, 7))):
                x += int(r.uniform(-0.12, 0.12) * U)
                y += int(r.uniform(0.25, 0.5) * U)
                cpts.append((x, min(y, B)))
            P.lines(cpts, _rgb(72, 80, 74), max(1, int(0.03 * U)))
        for _ in range(12):                                               # ledges with moss
            x = int(r.uniform(min(edge_x, out_x), max(edge_x, out_x)))
            y = int(r.uniform(ctop + 1.2 * U, B - 0.4 * U))
            P.ellipse((x, y), (int(r.uniform(0.2, 0.5) * U), int(r.uniform(0.04, 0.08) * U)), _rgb(86, 126, 70))
        P.shade([(min(edge_x, out_x), B - int(1.6 * U)), (max(edge_x, out_x), B - int(1.6 * U)), (max(edge_x, out_x), B),
                 (min(edge_x, out_x), B)], _rgb(50, 60, 56), 0.35)        # darker low down
    P.rect(fx0 - int(0.2 * U), ctop + int(0.1 * U), fx1 + int(0.2 * U), B, _rgb(60, 68, 66))   # dark rock behind the water
    cliff(fx0, -int(0.2 * U), 41)
    cliff(fx1, W + int(0.2 * U), 43)
    P.layer(150)                                                          # the waterfall (catches the light: lit)
    P.rect(fx0, ctop, fx1, B - int(0.3 * U), _rgb(215, 232, 238), lit=True)
    for k in range(int((fx1 - fx0) / max(2, 0.05 * U))):
        xx = fx0 + int(k * 0.05 * U)
        P.line((xx, ctop), (xx, B - int(0.3 * U)), _rgb(170, 205, 218) if k % 3 else _rgb(240, 248, 250), 1, lit=True)
    P.layer(135)                                                          # the river at the back, mist where the water lands
    P.grad(B - int(0.45 * U), B, [(0, _rgb(90, 140, 150)), (1, _rgb(70, 115, 125))])
    for _ in range(int(W / 12)):
        x, y = int(rnd.uniform(0, W)), int(rnd.uniform(B - 0.42 * U, B - 0.03 * U))
        P.line((x, y), (x + int(rnd.uniform(0.1, 0.4) * U), y), _rgb(170, 210, 215), 1, lit=True)
    P.soft([((int(rnd.uniform(fx0 - 0.8 * U, fx1 + 0.8 * U)), B - int(rnd.uniform(0.2, 0.7) * U)), (rnd.uniform(0.3, 0.6) * U, 0.25 * U))
            for _ in range(10)], _rgb(235, 242, 245), blur=0.15 * U, alpha=0.85, solid_at=None)
    P.layer(95)                                                           # bamboo: two rows on each side
    for row, (tone, n, w_) in enumerate(((0.75, 9, 0.09), (1.0, 7, 0.12))):
        for side in (0, 1):
            for k in range(n):
                f = rnd.uniform(0.0, 0.34)
                x = int(W * (f if side == 0 else 1.0 - f))
                if fx0 - 0.6 * U < x < fx1 + 0.6 * U:
                    continue
                col = _tone(_rgb(96, 150, 84), tone * rnd.uniform(0.85, 1.1))
                bw = max(2, int(w_ * U))
                top = -int(0.1 * U)
                P.rect(x - bw // 2, top, x + bw // 2, B, col)
                P.line((x - bw // 2 + 1, top), (x - bw // 2 + 1, B), _tone(col, 1.25), max(1, bw // 4))
                y = B - int(rnd.uniform(0.2, 0.6) * U)
                while y > top:                                            # the joints
                    P.rect(x - bw // 2 - 1, y - max(1, int(0.02 * U)), x + bw // 2 + 1, y + max(1, int(0.02 * U)), _tone(col, 0.7))
                    y -= int(rnd.uniform(0.45, 0.65) * U)
                for _ in range(4):                                        # leaves
                    ly = int(rnd.uniform(0.05, 0.6) * H)
                    for j in range(4):
                        ang = rnd.uniform(-35, 35) + (180 if rnd.random() < 0.5 else 0)
                        L = int(rnd.uniform(0.2, 0.35) * U)
                        P.ellipse((x + int(math.cos(math.radians(ang)) * L * 0.6), ly + j * int(0.06 * U)),
                                  (L, max(1, int(0.035 * U))), _tone(_rgb(60, 120, 60), tone), angle=float(ang))
        P.layer(70)
    P.layer(80)                                                           # mossy rocks along the river bank
    for _ in range(9):
        x = int(rnd.uniform(0, W))
        if fx0 - 0.3 * U < x < fx1 + 0.3 * U:
            continue
        r_ = rnd.uniform(0.2, 0.42) * U
        P.ellipse((x, B), (int(r_ * 1.3), int(r_)), _rgb(105, 110, 100), a0=180, a1=360)
        P.ellipse((x - int(r_ * 0.2), B - int(r_ * 0.75)), (int(r_ * 0.8), int(r_ * 0.25)), _rgb(90, 140, 70))
    P.layer(30)                                                           # the ground: grass and a stone path
    vp = _persp_floor(P, g, _rgb(128, 148, 88), _rgb(70, 92, 48))
    f = lambda xx, yy: int(vp[0] + (xx - vp[0]) * (yy - vp[1]) / max(1, H - vp[1]))
    a, b = int(W * 0.5 - 2.3 * U), int(W * 0.5 + 2.3 * U)
    P.poly([(f(a, B), B), (f(b, B), B), (b, H), (a, H)], _rgb(160, 150, 120))
    rows = 6
    for k in range(rows):
        ya = B + (H - B) * (k / rows) ** 1.5
        yb = B + (H - B) * ((k + 1) / rows) ** 1.5
        n = 4
        for j in range(n):
            xa, xb = a + (b - a) * j / n, a + (b - a) * (j + 1) / n
            pts = [(f(xa, ya) + 2, ya + 1), (f(xb, ya) - 2, ya + 1), (f(xb, yb) - 2, yb - 1), (f(xa, yb) + 2, yb - 1)]
            P.poly(pts, _tone(_rgb(176, 166, 136), rnd.uniform(0.85, 1.08)))
    for _ in range(int(W / 4)):                                           # grass
        x, y = int(rnd.uniform(0, W)), int(rnd.uniform(B, H))
        if a - 0.2 * U < x < b + 0.2 * U and rnd.random() < 0.8:
            continue
        hgt = int((0.05 + 0.12 * (y - B) / max(1, H - B)) * U)
        P.line((x, y), (x + int(rnd.uniform(-0.04, 0.04) * U), y - hgt), _tone(_rgb(90, 130, 60), rnd.uniform(0.8, 1.2)), 1)
    P.anim = {"falls": (fx0, ctop, fx1, B - int(0.3 * U)), "clouds": True}       # (x0, y0, x1, y1)


# ---- LAVA: an old forge deep inside a volcano ----
def _stage_forge(P, g, rnd):
    W, H, U, s, B = g.W, g.H, g.U, g.s, g.B
    P.layer(255)
    P.grad(0, H, [(0, _rgb(14, 8, 10)), (0.4, _rgb(40, 18, 16)), (0.7, _rgb(96, 36, 20)), (1, _rgb(120, 46, 22))])
    P.layer(240)                                                          # the far cave wall, cracks glowing
    ys = _sc_ridge(W, B - int(3.6 * U), 0.6 * U, 51, 5)
    P.poly([(x, int(ys[min(x, W - 1)])) for x in range(0, W + 4, 4)] + [(W, B), (0, B)], _rgb(52, 30, 28))
    for _ in range(14):
        x, y = int(rnd.uniform(0, W)), int(rnd.uniform(B - 3.2 * U, B - 0.5 * U))
        pts = [(x, y)]
        for _ in range(5):
            x += int(rnd.uniform(-0.25, 0.25) * U)
            y += int(rnd.uniform(0.1, 0.3) * U)
            pts.append((x, y))
        P.lines(pts, _rgb(255, 120, 40), max(1, int(0.03 * U)), lit=True)
        P.glow(pts[len(pts) // 2], 0.25 * U, _rgb(90, 30, 10))
    falls = []
    for fx in (0.08, 0.31, 0.7, 0.93):                                    # lava falling from openings up high
        x = int(W * fx)
        w_ = int(rnd.uniform(0.22, 0.36) * U)
        top = int(ys[min(max(x, 0), W - 1)]) - int(0.2 * U)
        n = 14
        lft = [(x - w_ // 2 + int(0.05 * U * math.sin(k * 1.3 + x)), top + (B - top) * k // n) for k in range(n + 1)]
        rgt = [(x + w_ // 2 + int(0.05 * U * math.sin(k * 1.7 + x * 0.5)), top + (B - top) * k // n) for k in range(n + 1)]
        P.poly(lft + rgt[::-1], _rgb(255, 130, 40), lit=True)
        P.poly([(px_ + (x - px_) * 3 // 5, py_) for px_, py_ in lft] + [(px_ + (x - px_) * 3 // 5, py_) for px_, py_ in rgt[::-1]],
               _rgb(255, 215, 120), lit=True)
        P.ellipse((x, B - int(0.05 * U)), (int(w_ * 1.1), int(0.1 * U)), _rgb(255, 180, 80), lit=True)
        P.glow((x, (top + B) // 2), 0.6 * U, _rgb(120, 50, 10))
        falls.append((x - w_ // 2, top, x + w_ // 2, B))                    # (x0, y0, x1, y1)
    P.layer(220)                                                          # rock hanging from the cave roof
    for _ in range(int(W / (0.35 * U))):
        x = int(rnd.uniform(0, W))
        ln, wd = rnd.uniform(0.4, 1.4) * U, rnd.uniform(0.12, 0.3) * U
        P.poly([(x - int(wd), -2), (x + int(wd), -2), (x + int(wd * 0.15), int(ln))], _rgb(34, 20, 20))
    P.layer(150)                                                          # giant chains
    for cx in (int(W * 0.2), int(W * 0.82)):
        y = 0
        k = 0
        while y < B - int(1.6 * U):
            if k % 2 == 0:
                P.ellipse((cx, y), (int(0.11 * U), int(0.2 * U)), _rgb(60, 48, 46), t=max(2, int(0.05 * U)))
            else:
                P.rect(cx - int(0.025 * U), y - int(0.18 * U), cx + int(0.025 * U), y + int(0.18 * U), _rgb(60, 48, 46))
            y += int(0.3 * U)
            k += 1
        P.rect(cx - int(0.5 * U), y, cx + int(0.5 * U), y + int(0.35 * U), _rgb(70, 52, 48))      # a hook / weight
        P.line((cx - int(0.5 * U), y + int(0.35 * U)), (cx + int(0.5 * U), y + int(0.35 * U)), _rgb(255, 120, 50), max(1, int(0.025 * U)), lit=True)
    P.layer(115)                                                          # the forge: a great stone furnace
    fx = int(W * 0.5)
    fw, fh = int(2.6 * U), int(2.7 * U)
    P.poly([(fx - fw, B), (fx - int(fw * 0.7), B - fh), (fx + int(fw * 0.7), B - fh), (fx + fw, B)], _rgb(70, 52, 50))
    for yy in range(B - fh + int(0.25 * U), B, max(4, int(0.22 * U))):     # its stones
        P.line((fx - fw, yy), (fx + fw, yy), _rgb(52, 38, 38), max(1, int(0.03 * U)))
    P.rect(fx - int(0.55 * U), B - fh - int(1.6 * U), fx + int(0.55 * U), B - fh, _rgb(62, 46, 44))   # chimney
    P.ellipse((fx, B - int(0.05 * U)), (int(1.0 * U), int(1.25 * U)), _rgb(255, 150, 50), a0=180, a1=360, lit=True)   # its mouth
    P.ellipse((fx, B - int(0.05 * U)), (int(0.75 * U), int(0.95 * U)), _rgb(255, 230, 150), a0=180, a1=360, lit=True)
    P.glow((fx, B - int(0.6 * U)), 1.3 * U, _rgb(140, 60, 10))
    for bx in (int(W * 0.13), int(W * 0.87)):                             # fire bowls on stands
        P.rect(bx - int(0.06 * U), B - int(1.3 * U), bx + int(0.06 * U), B, _rgb(50, 40, 40))
        P.ellipse((bx, B - int(1.3 * U)), (int(0.35 * U), int(0.16 * U)), _rgb(70, 54, 50), a0=0, a1=180)
        P.soft([((bx, B - int(1.55 * U)), (0.22 * U, 0.3 * U)), ((bx + int(0.08 * U), B - int(1.75 * U)), (0.12 * U, 0.2 * U))],
               _rgb(255, 160, 50), blur=0.06 * U, lit=True)
        P.glow((bx, B - int(1.6 * U)), 0.7 * U, _rgb(140, 70, 20))
    P.layer(95)                                                           # a lava channel at the back of the floor
    P.grad(B - int(0.22 * U), B, [(0, _rgb(255, 150, 50)), (1, _rgb(230, 80, 20))])
    P.lit[B - int(0.22 * U):B] = 255
    for _ in range(int(W / 25)):
        x = int(rnd.uniform(0, W))
        P.ellipse((x, B - int(0.11 * U)), (int(rnd.uniform(0.1, 0.4) * U), int(0.05 * U)), _rgb(90, 40, 30))
    P.layer(30)                                                           # the floor: black stone slabs, hot cracks
    vp = _persp_floor(P, g, _rgb(66, 46, 44), _rgb(30, 22, 24))
    rows = 6
    ys = [B + (H - B) * (k / rows) ** 1.6 for k in range(rows + 1)]
    step = 1.05 * U
    f = lambda xx, yy: vp[0] + (xx - vp[0]) * (yy - vp[1]) / max(1, H - vp[1])
    for k in range(rows):
        ya, yb = ys[k], ys[k + 1]
        x = -W
        while x < 2 * W:
            off = step * 0.5 if k % 2 else 0.0
            a, b = x + off, x + off + step
            pts = [(f(a, ya), ya), (f(b, ya), ya), (f(b, yb), yb), (f(a, yb), yb)]
            if max(p_[0] for p_ in pts) > 0 and min(p_[0] for p_ in pts) < W:
                base = _mix(_rgb(66, 46, 44), _rgb(30, 22, 24), (ya - B) / max(1, H - B))
                P.poly(pts, _tone(base, rnd.uniform(0.85, 1.12)))
                P.lines(pts, _rgb(90, 40, 30), max(1, int(0.02 * U)), closed=True)
            x += step
    for _ in range(int(W / 70)):                                          # a few glowing cracks
        x, y = int(rnd.uniform(0, W)), int(rnd.uniform(B + 0.1 * U, H))
        pts = [(x, y)]
        for _ in range(4):
            x += int(rnd.uniform(-0.3, 0.3) * U)
            y += int(rnd.uniform(-0.05, 0.1) * U)
            pts.append((x, y))
        P.lines(pts, _rgb(255, 120, 40), max(1, int(0.025 * U)), lit=True)
    P.anim = {"lavafalls": falls}


SCENE_DRAW = {"street": _stage_street, "temple": _stage_temple, "falls": _stage_falls, "forge": _stage_forge}


def _style_scene(P, g):
    """Turn the full-colour stage into the art style: classic as it is, neon outlines, ink wash, sunset silhouettes."""
    name, img = THEME["name"], P.img
    if name == "classic":
        out = img
    else:
        pal = _sc_pal()
        solid = (P.solid > 127)[..., None]
        lit = P.lit > 127
        far = P.depth.astype(np.float32) / 255.0
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        L = gray.astype(np.float32) / 255.0
        sky = _gradient(g.H, g.W, pal["sky"]).astype(np.float32)
        if name == "sunset":                                             # dark shapes against the evening sky
            dark, haze = np.array(pal["dark"], np.float32), np.array(pal["far"], np.float32)
            k = np.clip(far ** 1.4 * 0.95 + L * 0.12, 0.0, 1.0)[..., None]
            out = np.where(solid, dark + (haze - dark) * k, sky)
            edge = cv2.Canny(P.solid, 50, 150) > 0                       # a warm rim where they meet the sky
            out[edge & (np.arange(g.H)[:, None] < g.B)] = pal["light"]
            out[lit] = np.array((110, 200, 255), np.float32) * 0.6 + out[lit] * 0.4
            out = out.astype(np.uint8)
        elif name == "ink":                                              # washes of ink on rice paper
            paper, ink = np.array((212, 226, 234), np.float32), np.array((30, 30, 36), np.float32)
            wash = np.clip(0.18 + far * 0.62 + (L - 0.3) * 0.5, 0.0, 1.0)[..., None]
            out = np.where(solid, ink + (paper - ink) * wash, sky)
            edges = cv2.Canny(gray, 50, 130) > 0
            out[edges] = out[edges] * 0.45 + ink * 0.55
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            red = lit & ((hsv[..., 0] < 14) | (hsv[..., 0] > 165)) & (hsv[..., 1] > 110)
            out[lit] = paper * 0.9 + out[lit] * 0.1
            out[red] = (60, 60, 185)
            out = out.astype(np.uint8)
            blur = cv2.GaussianBlur(out, (0, 0), max(1.0, 1.4 * g.s))
            out = cv2.addWeighted(out, 0.55, blur, 0.45, 0)
            noise = np.random.default_rng(5).normal(0, 4, (g.H, g.W, 1)).astype(np.int16)
            out = np.clip(out.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        else:                                                            # neon: dark shapes, bright outlines
            body = np.array((22, 5, 28), np.float32) + img.astype(np.float32) * 0.1
            out = np.where(solid, body, sky)
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            hsv[..., 1] = np.maximum(hsv[..., 1], 200)
            hsv[..., 2] = 255
            vivid = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).astype(np.float32)
            grayish = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1] < 70
            vivid[grayish] = np.where((far[grayish] > 0.6)[..., None], (255, 90, 255), (255, 255, 60))
            vivid *= (1.0 - far * 0.55)[..., None]
            edges = cv2.Canny(gray, 40, 110) > 0
            lines = np.zeros_like(out)
            lines[edges] = vivid[edges]
            glow = cv2.GaussianBlur(lines, (0, 0), max(1.0, 2.2 * g.s))
            out = out + glow * 1.4 + lines
            out[lit] = np.maximum(out[lit], vivid[lit] * 0.85)
            out = np.clip(out, 0, 255).astype(np.uint8)
    for c, r, col, k in P.glows:                                         # lights, in the art style's colour
        if name == "ink":
            continue
        if name == "neon":
            col = tuple(int(v) for v in np.clip(np.array(col) * 1.6, 0, 255))
        elif name == "sunset":
            col = (40, 90, 140)
        _sc_glow(out, c, r, col, k)
    out = _calm_scene(out, P, g, name)
    if name == "classic" and SCENE_REAL > 0:
        out = _real_finish(out, P, g)
    if name == "ink":
        top = int(g.H * 0.13)
        out[:top] = _gradient(top, g.W, [(0, (45, 45, 50)), (1, (70, 70, 76))])   # dark top for the HUD
    else:
        _hud_shade(out, g)
    return out


SCENE_REAL = 1.0            # the drawn maps' "real" look 0..1: haze and blur far away, light glow, surface texture,
                            # shading, a lens vignette (0 = flat cartoon colours as before)
MAP_PHOTOS = {"street": "street", "temple": "sky", "falls": "hill", "forge": "lava"}   # backgrounds/<name>.jpg per map
MAP_PHOTO_DIM = 0.78        # a map's photo is darkened this much so the fighters stand out (1.0 = as it is)
MAP_PHOTO_BLUR = 1.2        # ... and softened a little (like a camera focused on the fighters; 0 = sharp)


def _real_finish(out, P, g):
    """Make the drawn stage look less flat: far things hazy and soft (depth), lights glowing, a grain of texture on
    every surface, light from above, a gentle S-curve and a lens vignette. Done once per map (not every frame)."""
    k = float(SCENE_REAL)
    H, W = out.shape[:2]
    img = out.astype(np.float32)
    far = (P.depth.astype(np.float32) / 255.0)[..., None]
    soft = cv2.GaussianBlur(out, (0, 0), max(1.0, 2.6 * g.s)).astype(np.float32)   # depth of field: far = soft
    img = img + (soft - img) * np.clip(far * 1.1, 0, 0.85) * k
    top = out[: max(2, int(H * 0.25))].reshape(-1, 3).astype(np.float32).mean(axis=0)
    haze = top * 0.6 + np.array((150, 140, 130), np.float32) * 0.4                 # air between you and far things
    img = img + (haze - img) * (far ** 1.5 * 0.32 * k)
    rng = np.random.default_rng(11)                                       # texture: big soft blotches + fine grain
    blot = cv2.resize(rng.normal(0, 1, (max(2, H // 24), max(2, W // 24))).astype(np.float32), (W, H),
                      interpolation=cv2.INTER_CUBIC)
    near = 1.0 - far
    img *= (1.0 + blot[..., None] * 0.07 * near * k)
    img += rng.normal(0, 4.0 * k, (H, W, 1)).astype(np.float32)
    ys = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]         # light from above: a bit brighter up top
    img *= (1.0 + (0.5 - ys) * 0.14 * k)
    lit = P.lit > 127                                                     # lights bloom
    if lit.any():
        glow = np.zeros_like(out)
        glow[lit] = out[lit]
        small = cv2.resize(glow, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), max(1.0, 3.0 * g.s))
        img += cv2.resize(small, (W, H)).astype(np.float32) * 0.45 * k
    img = np.clip(img, 0, 255)
    x = img / 255.0                                                       # a gentle S-curve (contrast)
    img = (x + (x * x * (3 - 2 * x) - x) * 0.35 * k) * 255.0
    yy, xx = np.ogrid[:H, :W]                                             # vignette: the corners a bit darker
    r = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
    img *= (1.0 - np.clip(r - 0.35, 0, 1.5) * 0.22 * k)[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


def load_map_photo(scene_kind, W, H):
    """A picture of this map in backgrounds/ next to the game (street.jpg, sky.jpg, hill.jpg, lava.jpg; .png / .webp
    too), filled to the screen with its floor where the fighters stand, darkened and softened a little; or None."""
    name = MAP_PHOTOS.get(scene_kind)
    if not name:
        return None
    try:
        folder = Path(__file__).resolve().parent / "backgrounds"
    except NameError:
        return None
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        path = folder / (name + ext)
        if not path.exists():
            continue
        img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)   # (works in Chinese folders)
        if img is None:
            continue
        ih, iw = img.shape[:2]
        k = max(W / iw, H / ih)
        img = cv2.resize(img, (max(W, int(round(iw * k))), max(H, int(round(ih * k)))),
                         interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        ih, iw = img.shape[:2]
        x0 = (iw - W) // 2
        y0 = min(ih - H, max(0, int(ih * 0.82 - H * 0.82)))               # its floor where the fighters stand
        img = img[y0:y0 + H, x0:x0 + W]
        if MAP_PHOTO_BLUR > 0:
            img = cv2.GaussianBlur(img, (0, 0), MAP_PHOTO_BLUR * H / 1080)
        img = (img.astype(np.float32) * MAP_PHOTO_DIM).astype(np.uint8)
        _hud_shade(img, _SceneGeo(W, H, 0, 1.0, int(H * 0.82)))
        return np.ascontiguousarray(img)
    return None


def _calm_scene(out, P, g, name):
    """A stage must not be so bright or busy that the fighters get lost in it: classic and neon are made darker
    and a little greyer (bright spots pressed down) until the fighting area is about as bright as SCENE_CALM;
    ink (dark fighters) gets lighter, more paper; sunset (dark silhouettes) a little lighter.
    P.anim["dim"] tells the moving parts how much darker to be."""
    y0, y1 = max(0, g.Y(4.2)), min(g.H, g.G + int(0.3 * g.U))
    x0, x1 = max(0, g.X(0.0)), min(g.W, g.X(MAP_W))
    mean = float(cv2.cvtColor(out[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).mean()) if y1 > y0 and x1 > x0 else 100.0
    f = out.astype(np.float32)
    bright = max(0.3, SCENE_BRIGHT)
    if name in ("classic", "neon"):
        k = min(1.0, max(0.2, SCENE_CALM[name] * bright / max(1.0, mean)))
        calm = f * 0.78 + f.mean(axis=2, keepdims=True) * 0.22 if name == "classic" else f    # a little greyer
        calm *= k
        top = 115.0 * min(1.6, bright)
        calm = np.where(calm > top, top + (calm - top) * 0.35, calm)       # bright spots pressed down
        mx = f.max(axis=2)                                                 # lights keep their colour, less bright:
        sat = (mx - f.min(axis=2)) / np.maximum(mx, 1.0)                   # white ones at most 120, coloured 190
        cap = (120.0 + 70.0 * sat) * min(1.6, bright)
        lights = f * np.minimum(k ** 0.5, cap / np.maximum(mx, 1.0))[..., None]
        f = np.where((P.lit > 127)[..., None], lights, calm)
        P.anim["dim"] = k
    elif name == "ink":
        paper = np.array((212, 226, 234), np.float32)
        f = paper - (paper - f) * min(1.0, 0.6 / bright)                   # lighter ink, more paper
        P.anim["dim"] = 1.0
    else:                                                                  # sunset: lift the dark shapes a little
        f = 255.0 * (f / 255.0) ** min(1.0, 0.8 / bright)
        P.anim["dim"] = 1.0
    return np.clip(f, 0, 255).astype(np.uint8)


def make_map_scene(W, H, map_id, left, U, floor):
    """The still background of a map in the current art style (see MAP_SCENES)."""
    kind = MAPS[map_id % len(MAPS)].get("scene", "street")
    g = _SceneGeo(W, H, left, U, floor)
    P = _Paint(np.zeros((H, W, 3), np.uint8))
    SCENE_DRAW.get(kind, _stage_street)(P, g, np.random.default_rng(17 + map_id))
    _SCENE_ANIM[(kind, W, H, round(U, 3), round(left, 1))] = P.anim
    return _style_scene(P, g)


# ---- the moving parts (every frame: kept small, never over the terrain) ----
def _cloud_sprite(w, h, col, seed):
    """A soft cloud: (colour picture, see-through 0..1), drawn once."""
    rnd = np.random.default_rng(seed)
    mask = np.zeros((h, w), np.uint8)
    for _ in range(7):
        cx, cy = int(w * (0.2 + rnd.random() * 0.6)), int(h * (0.45 + rnd.random() * 0.25))
        cv2.ellipse(mask, (cx, cy), (int(w * (0.15 + rnd.random() * 0.15)), int(h * (0.25 + rnd.random() * 0.15))), 0, 0, 360, 255, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, h * 0.12)).astype(np.float32) / 255.0 * 0.75
    pic = np.empty((h, w, 3), np.float32)
    pic[:] = col
    return pic, mask[..., None]


def _blit_alpha(frame, pic, a, x, y):
    """Put a see-through picture with its top left at (x, y) (clipped at the screen edges)."""
    H, W = frame.shape[:2]
    h, w = a.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    roi = frame[y0:y1, x0:x1]
    aa = a[y0 - y:y1 - y, x0 - x:x1 - x]
    roi[:] = (roi * (1.0 - aa) + pic[y0 - y:y1 - y, x0 - x:x1 - x] * aa).astype(np.uint8)


def _free_rects(game, rects, W, H):
    """Of these pixel boxes (x0, y0, x1, y1), the parts above any still terrain (moving things must not be drawn
    over it: the terrain picture is kept): each box cut off above the highest terrain under it, or dropped."""
    key = (game.map_id, W, H, len(game.terrain), tuple(rects))
    if getattr(game, "_free_key", None) != key:
        still = [t for t in game.terrain if "move" not in t and t["kind"] != "ice"]
        boxes = terrain_boxes(still, game.sx, game.sy, game.U, W, H)
        out = []
        for x0, y0, x1, y1 in rects:
            lim = y1
            for by0, by1, bx0, bx1 in boxes:
                if bx0 < x1 and bx1 > x0 and by1 > y0:
                    lim = min(lim, by0)
            if lim - y0 > 4:
                out.append((x0, y0, x1, lim))
            else:
                out.append(None)
        game._free_key, game._free_val = key, out
    return game._free_val


def draw_scene_back(frame, game, now):
    """The scenery that moves, behind the fighters: neon signs flickering and steam (street), clouds (temple,
    waterfall), the falling water, lava falls."""
    if not MAP_SCENES or getattr(game, "_scene_custom", False):         # (a picture: its moving parts would not fit)
        return
    kind = MAPS[game.map_id].get("scene", "street")
    anim = _SCENE_ANIM.get((kind, frame.shape[1], frame.shape[0], round(game.U, 3), round(game.map_left, 1)))
    if anim is None or getattr(game, "_scene_img", None) is None:
        return
    pal, U, W, H, name = _sc_pal(), game.U, frame.shape[1], frame.shape[0], THEME["name"]
    kd = anim.get("dim", 1.0)                                            # (as dark as the stage was made)
    if anim.get("clouds"):                                               # clouds drifting high up
        key = (name, W, H, kind, kd)
        if getattr(game, "_cloud_key", None) != key:
            col = {"classic": (245, 235, 240), "neon": (90, 30, 100), "ink": (232, 238, 242), "sunset": (120, 120, 225)}[name] \
                if name in ("classic", "neon", "ink", "sunset") else pal["cloud"]
            game._clouds = [_cloud_sprite(int((1.2 + 0.5 * (i % 3)) * U), int(0.45 * U), _tone(col, kd), 70 + i) for i in range(3)]
            game._cloud_key = key
        span = W + 3 * U
        for i, (pic, a) in enumerate(game._clouds):
            x = int((i * span / 3 + now * (0.1 + 0.04 * i) * U) % span - 1.5 * U)
            _blit_alpha(frame, pic, a * 0.6, x, int(H * (0.17 + 0.05 * (i % 2))))
    if "signs" in anim:                                                  # STREET: a couple of signs flicker
        rects = [r for r, _ in anim["signs"]]
        free = _free_rects(game, rects, W, H)
        for i, ((r, col), f) in enumerate(zip(anim["signs"], free)):
            if f is None or i % 3:
                continue
            off = math.sin(now * 11.0 + i * 1.7) * math.sin(now * 4.3 + i) > 0.55 or (now + i * 1.3) % 7.0 < 0.25
            if off:
                _blend_rect(frame, f[0], f[1], f[2], f[3], (16, 12, 20) if name != "ink" else (200, 214, 222), 0.7)
        mx, my = anim["steam"]                                           # steam from the manhole
        steam = (200, 200, 210) if name not in ("neon", "sunset") else ((150, 70, 160) if name == "neon" else (60, 40, 90))
        steam = _tone(steam, kd)
        for i in range(6):
            age = (now * 0.35 + i / 6.0) % 1.0
            r_ = int((0.15 + 0.4 * age) * U)
            _blend_ellipse(frame, (mx + int((0.25 * math.sin(now * 1.3 + i) + 0.3 * age) * U), my - int(age * 1.3 * U)),
                           (r_, int(r_ * 0.7)), steam, 0.28 * (1.0 - age))
    if "falls" in anim:                                                  # HILL: the falling water
        x0, y0, x1, y1 = anim["falls"]
        f = _free_rects(game, [(x0, y0, x1, y1)], W, H)[0]
        if f is not None:
            water = (250, 250, 245) if name not in ("neon", "sunset") else ((255, 255, 120) if name == "neon" else (110, 190, 255))
            if name == "ink":
                water = (240, 244, 246)
            water = _tone(water, min(1.0, kd * 1.4))
            n = max(4, int((x1 - x0) / max(2, 0.06 * U)))
            for k in range(n):
                xx = x0 + int((k + 0.5) * (x1 - x0) / n)
                seg = int(0.35 * U)
                off = int((now * (2.2 + 0.3 * (k % 3)) * U + k * 37) % seg)
                y = f[1] - seg + off
                while y < f[3]:
                    a, b = max(f[1], y), min(f[3], y + int(seg * 0.45))
                    if b > a:
                        cv2.line(frame, (xx, a), (xx, b), water, 1)
                    y += seg
    if "lavafalls" in anim:                                              # LAVA: the lava falls flow
        rects = anim["lavafalls"]
        free = _free_rects(game, rects, W, H)
        hot = (120, 230, 255) if name not in ("ink", "neon") else ((60, 60, 185) if name == "ink" else (255, 140, 255))
        hot = _tone(hot, min(1.0, kd * 1.6))
        for (x0, y0, x1, y1), f in zip(rects, free):
            if f is None:
                continue
            seg = int(0.5 * U)
            off = int((now * 1.6 * U) % seg)
            xc = (x0 + x1) // 2
            y = f[1] - seg + off
            while y < f[3]:
                a, b = max(f[1], y), min(f[3], y + int(seg * 0.3))
                if b > a:
                    cv2.line(frame, (xc + int(0.03 * U * math.sin(y * 0.05)), a), (xc, b), hot, max(1, int(0.04 * U)))
                y += seg


def draw_scene_front(frame, game, now):
    """In front of everything, small: embers rising (lava), cherry petals falling (temple)."""
    if not MAP_SCENES:
        return
    kind = MAPS[game.map_id].get("scene")
    U = game.U
    if kind == "forge":
        hot = [(t["x0"], t["x1"]) for t in game.terrain if t["kind"] == "lava"] or [(0.0, MAP_W)]
        for i in range(28):
            a, b = hot[i % len(hot)] if i % 3 else (0.0, MAP_W)
            age = (now * (0.22 + 0.05 * (i % 4)) + i * 0.137) % 1.0
            x = a + (b - a) * ((i * 0.618) % 1.0) + 0.25 * math.sin(now * 2 + i)
            y = age * 3.2
            k = 1.0 - age
            col = (int(40 * k), int(150 * k + 40 * k * k), int(255 * k))
            cv2.circle(frame, (game.sx(x), game.sy(y)), max(1, int(0.022 * U * (1.5 - age))), col, -1, cv2.LINE_AA)
    elif kind == "temple":
        col = {"neon": (255, 120, 255), "ink": (60, 60, 185), "sunset": (90, 155, 255)}.get(THEME["name"], (200, 175, 245))
        anim = _SCENE_ANIM.get((kind, frame.shape[1], frame.shape[0], round(U, 3), round(game.map_left, 1))) or {}
        col = _tone(col, min(1.0, anim.get("dim", 1.0) * 1.5))
        for i in range(16):
            age = (now * (0.07 + 0.015 * (i % 4)) + i * 0.173) % 1.0
            x = (i * 0.618 * MAP_W + now * 0.35) % (MAP_W + 2) - 1 + 0.4 * math.sin(now * 1.5 + i)
            y = 4.6 - age * 5.0
            cv2.ellipse(frame, (game.sx(x), game.sy(y)), (max(2, int(0.04 * U)), max(1, int(0.022 * U))),
                        (now * 120 + i * 40) % 360, 0, 360, col, -1, cv2.LINE_AA)


# ---- the traps (MAPS "traps"), drawn every frame ----
def draw_jump_pad(frame, X, Y, U, since, now, charge=0.0):
    """A jump pad on the floor. since = how long ago it last threw someone up (it springs up, then settles);
    charge = 0..1 how long someone has stood on it (the springs squeeze down, a light fills up along its base)."""
    aa, w = cv2.LINE_AA, int(PAD_W * U / 2)
    ext = 0.0
    if since < 0.45:                                                     # springs up, then back down
        ext = 0.22 * math.sin(math.pi * min(1.0, since / 0.45))
    if charge > 0.0:                                                     # being stood on: squeezed, shaking near the end
        ext -= 0.07 * charge
        X += int(0.02 * U * math.sin(now * 60.0)) if charge > 0.7 else 0
    base_c, edge, top_c = THEME["block"], THEME["block_edge"], THEME["plat_end"]
    cv2.rectangle(frame, (X - w, Y - int(0.07 * U)), (X + w, Y), base_c, -1)
    if charge > 0.0:                                                     # the light filling up along the base
        fill = _tone(top_c, 1.35) if THEME["name"] != "sunset" else (110, 200, 255)
        cv2.rectangle(frame, (X - w + 2, Y - int(0.06 * U)), (X - w + 2 + int((2 * w - 4) * min(1.0, charge)), Y - 2), fill, -1)
    cv2.rectangle(frame, (X - w, Y - int(0.07 * U)), (X + w, Y), edge, max(1, int(0.02 * U)), aa)
    plate = Y - int((0.16 + ext) * U)
    for sxo in (-0.55, 0.55):                                            # two springs
        xs = X + int(sxo * w)
        pts = []
        n = 6
        for i in range(n + 1):
            yy = Y - int(0.07 * U) + int((plate - (Y - int(0.07 * U))) * i / n)
            pts.append((xs + (int(0.06 * U) if i % 2 else -int(0.06 * U)) if 0 < i < n else xs, yy))
        cv2.polylines(frame, [np.array(pts, np.int32)], False, edge, max(1, int(0.025 * U)), aa)
    cv2.rectangle(frame, (X - w, plate - int(0.05 * U)), (X + w, plate), top_c, -1)
    cv2.rectangle(frame, (X - w, plate - int(0.05 * U)), (X + w, plate), _tone(top_c, 0.6), 1, aa)
    pulse = 0.5 + 0.5 * math.sin(now * (5.0 + 15.0 * charge))           # arrows pointing up (faster, brighter when full)
    for j in range(2):
        yy = plate - int((0.15 + 0.14 * j + 0.05 * pulse) * U)
        c = _mix(_tone(top_c, 0.35), top_c, pulse if j == 0 else 1.0 - pulse)
        if charge > 0.0:
            c = _mix(c, _tone(top_c, 1.4), min(1.0, charge))
        cv2.polylines(frame, [np.array([(X - int(0.13 * U), yy + int(0.08 * U)), (X, yy), (X + int(0.13 * U), yy + int(0.08 * U))], np.int32)],
                      False, c, max(1, int(0.035 * U)), aa)


def draw_boulder(frame, X, Y, U, angle, radius=BOULDER_R):
    """HILL: the rolling stone (or a falling rock), centre (X, Y) in pixels, turned by angle (radians)."""
    aa, r = cv2.LINE_AA, max(3, int(radius * U))
    rock, edge = _tone(THEME["block"], 1.1), THEME["block_edge"]
    if THEME["name"] == "sunset":
        rock = edge = THEME["block"]
    cv2.circle(frame, (X, Y), r, rock, -1, aa)
    for j in range(3):                                                    # cracks turning with it
        a = angle + j * 2.1
        p0 = (X + int(math.cos(a) * r * 0.15), Y + int(math.sin(a) * r * 0.15))
        p1 = (X + int(math.cos(a + 0.3) * r * 0.85), Y + int(math.sin(a + 0.3) * r * 0.85))
        cv2.line(frame, p0, p1, _tone(rock, 0.6), max(1, int(0.03 * U)), aa)
    cv2.ellipse(frame, (X, Y), (r, r), 0, 200, 290, _tone(rock, 1.45) if THEME["name"] != "sunset" else THEME["block_top"],
                max(1, int(0.04 * U)), aa)                                # lit from the top left
    cv2.circle(frame, (X, Y), r, edge, max(1, int(0.025 * U)), aa)


def draw_boulder_warning(frame, sx, sy, U, d, k, now):
    """HILL: dust and arrows at the side the stone will come from. d = the way it will roll, k = 0..1 how soon."""
    aa = cv2.LINE_AA
    edge_x = 0.35 if d > 0 else MAP_W - 0.35
    dust = (150, 160, 170) if THEME["name"] != "neon" else (200, 120, 220)
    for j in range(4):                                                    # dust rising
        a = (now * 1.6 + j * 0.25) % 1.0
        _blend_ellipse(frame, (sx(edge_x - d * 0.1 * j), sy(0.12 + a * 0.4)), (int((0.12 + 0.18 * a) * U), int((0.08 + 0.1 * a) * U)),
                       dust, 0.35 * k * (1.0 - a))
    col = THEME["plat_end"] if THEME["name"] != "sunset" else THEME["block_top"]
    for j in range(3):                                                    # arrows pointing the way it will roll
        on = (now * 4.0 - j) % 3.0 < 1.5
        x = sx(edge_x + d * (0.3 + 0.28 * j))
        y = sy(0.35)
        tip = (x + d * int(0.12 * U), y)
        cv2.polylines(frame, [np.array([(x - d * int(0.02 * U), y - int(0.12 * U)), tip, (x - d * int(0.02 * U), y + int(0.12 * U))], np.int32)],
                      False, col if on else _tone(col, 0.35), max(2, int(0.045 * U)), aa)


def draw_eruption(frame, t, sx, sy, U, phase, k, now):
    """LAVA: a pool about to erupt (phase "warn": it bubbles and glows) or erupting ("blast": a column of fire)."""
    aa = cv2.LINE_AA
    x0, x1, floor = sx(t["x0"]), sx(t["x1"]), sy(0.0)
    hot, core = THEME["lava"], THEME["lava_top"]
    if phase == "warn":
        flick = 0.6 + 0.4 * math.sin(now * 18)
        top_w = ERUPT_H * 0.6 * k                                         # a glow rising over the pool, fading upward
        for j in range(8):
            y_lo, y_hi = sy(top_w * j / 8), sy(top_w * (j + 1) / 8)
            _blend_rect(frame, x0, y_hi, x1, y_lo, hot, (0.08 + 0.22 * k * flick) * (1.0 - j / 8))
        for j in range(5):                                                # big bubbles jumping up
            a = (now * (1.2 + 0.2 * j) + j * 0.31) % 1.0
            bx = x0 + int((x1 - x0) * (0.15 + 0.7 * ((j * 0.37) % 1.0)))
            cv2.circle(frame, (bx, floor - int(a * k * 0.6 * U)), max(2, int(0.05 * U * (1 + k))), core, -1, aa)
        return
    hgt = ERUPT_H * min(1.0, k / 0.15) * (1.0 if k < 0.75 else max(0.0, 1.0 - (k - 0.75) / 0.25))
    if hgt <= 0.02:
        return
    top = sy(hgt)
    for width, col in ((1.0, hot), (0.55, core), (0.22, (240, 250, 255))):   # outside to inside: hot to white
        pts_l, pts_r = [], []
        mid, half = (x0 + x1) / 2, (x1 - x0) / 2 * width
        for i in range(9):
            y = floor + (top - floor) * i / 8
            wob = 0.06 * U * math.sin(now * 20 + i * 1.3) * width
            narrow = 1.0 - 0.35 * i / 8
            pts_l.append((int(mid - half * narrow + wob), int(y)))
            pts_r.append((int(mid + half * narrow + wob), int(y)))
        cv2.fillPoly(frame, [np.array(pts_l + pts_r[::-1], np.int32)], col, aa)
    for j in range(6):                                                    # drops flying off the top
        a = (now * 2.5 + j / 6.0) % 1.0
        dx = (j - 2.5) * 0.18 * U * a
        cv2.circle(frame, (int((x0 + x1) / 2 + dx), top - int(0.4 * U * a) + int(0.6 * U * a * a)), max(2, int(0.05 * U)), core, -1, aa)


def place_mover(t, tt):
    """Put a moving platform where it is tt seconds into the fight (back and forth, smooth at the ends)."""
    mv = t["move"]
    k = (1.0 - math.cos(2.0 * math.pi * (tt / mv["period"] + mv.get("phase", 0.0)))) / 2.0
    dx, dy = mv.get("dx", 0.0) * k, mv.get("dy", 0.0) * k
    t["x0"], t["x1"] = t["base_x"][0] + dx, t["base_x"][1] + dx
    t["top"] = t["lift_base"] + dy
    t["bottom"] = t["top"] - PLATFORM_T


def lift_sprite(t, U):
    """A moving platform as a see-through picture (drawn once with the platform's own detail):
    (colour, alpha, x offset, y offset from its top)."""
    pad = int(0.15 * U)
    x0, x1 = t["base_x"]
    w = int((x1 - x0) * U) + 2 * pad
    h = int((PLATFORM_T + 0.75) * U) + pad
    top_px = pad
    sxf = lambda x: int(pad + (x - x0) * U)
    syf = lambda y: int(top_px + (t["lift_base"] - y) * U)
    tt = {"kind": "platform", "x0": x0, "x1": x1, "top": t["lift_base"], "bottom": t["lift_base"] - PLATFORM_T}
    shots = []
    for bg in (0, 255):
        canvas = np.full((h, w, 3), bg, np.uint8)
        _platform_still(canvas, tt, sxf, syf, U, _terrain_rng(tt))
        shots.append(canvas.astype(np.float32))
    black, white = shots
    alpha = np.clip(1.0 - (white - black).mean(axis=2, keepdims=True) / 255.0, 0.0, 1.0)
    pic = np.where(alpha > 1e-3, black / np.maximum(alpha, 1e-3), 0.0)
    return np.clip(pic, 0, 255), alpha, -pad, -top_px


def draw_lift(frame, game, t, now, moving=True):
    """A moving platform where it is now, its track (when it moves), and its shadow on the ground below."""
    U = game.U
    key = (THEME["name"], round(U, 3), t["base_x"], t["lift_base"])
    pics = game.__dict__.setdefault("_lift_pics", {})
    if key not in pics:
        pics[key] = lift_sprite(t, U)
    pic, a, ox, oy = pics[key]
    if moving:                                                            # the track it moves along (dotted)
        mv = t["move"]
        track = _tone(THEME["plat_end"], 0.45)
        dx, dy = mv.get("dx", 0.0), mv.get("dy", 0.0)
        ends = (t["base_x"][0] + 0.08, t["base_x"][1] - 0.08) if abs(dy) >= abs(dx) else ((t["base_x"][0] + t["base_x"][1]) / 2,)
        y0 = t["lift_base"] - (0.05 if abs(dy) >= abs(dx) else 0.12)
        for ex in ends:
            a0, a1 = game.sx(ex), game.sy(y0)
            b0, b1 = game.sx(ex + dx), game.sy(y0 + dy + (0.2 if dy > 0 else 0.0))
            n = max(1, int(math.hypot(b0 - a0, b1 - a1) / max(4, int(0.14 * U))))
            for i in range(n):
                p0 = (a0 + (b0 - a0) * i // n, a1 + (b1 - a1) * i // n)
                p1 = (a0 + (b0 - a0) * (2 * i + 1) // (2 * n), a1 + (b1 - a1) * (2 * i + 1) // (2 * n))
                cv2.line(frame, p0, p1, track, max(1, int(0.02 * U)))
    floor = game.sy(game.rock_ground((t["x0"] + t["x1"]) / 2, 0.3))
    hgt = t["top"]
    _blend_ellipse(frame, ((game.sx(t["x0"]) + game.sx(t["x1"])) // 2, floor),
                   (int((t["x1"] - t["x0"]) * U / 2 * max(0.4, 1.0 - 0.12 * hgt)), max(2, int(0.05 * U))),
                   THEME["shadow"], 0.35)
    _blit_alpha(frame, pic, a, game.sx(t["x0"]) + ox, game.sy(t["top"]) + oy)


def trap_event(tt, every, phase=0.0):
    """Trap events come at phase + every, phase + 2 * every, ...: (the number of the last one (below 1: none yet),
    seconds since it)."""
    n = int(math.floor((tt - phase) / every))
    return n, tt - phase - n * every


def spike_height(k):
    """How tall the floor spikes are, k = 0..1 through the time they are up (shoot up, stay, go back down)."""
    return SPIKE_H * max(0.0, min(1.0, k / 0.08, (1.0 - k) / 0.2))


def rock_height(gy, s):
    """The centre height of a falling rock s seconds after it lands (s from -ROCK_FALL to 0: falling faster and faster)."""
    k = max(0.0, min(1.0, 1.0 + s / ROCK_FALL))
    return ROCK_TOP - (ROCK_TOP - gy - ROCK_R) * k * k


def _danger_col():
    return {"neon": (120, 40, 255), "ink": (40, 40, 200)}.get(THEME["name"], (40, 50, 235))


def draw_spike_slot(frame, x0, x1, sx, sy, U, phase, k, now):
    """ARENA: floor spikes from x0 to x1: a grate in the floor; "warn": it glows red and the tips rattle;
    "up": the spikes stand (k = 0..1 how far along)."""
    aa = cv2.LINE_AA
    X0, X1, Y = sx(x0), sx(x1), sy(0.0)
    edge, dark = THEME["block_edge"], _tone(THEME["block"], 0.55)
    metal = THEME["block_top"] if THEME["name"] in ("sunset", "neon") else (205, 208, 215)
    gh = max(2, int(0.05 * U))
    cv2.rectangle(frame, (X0, Y - gh // 2), (X1, Y + gh), dark, -1)
    n = max(3, int(round((x1 - x0) / 0.17)))
    for i in range(1, n):
        xx = X0 + (X1 - X0) * i // n
        cv2.line(frame, (xx, Y - gh // 2), (xx, Y + gh), _tone(edge, 0.7), 1)
    cv2.rectangle(frame, (X0, Y - gh // 2), (X1, Y + gh), edge, max(1, int(0.02 * U)), aa)
    if phase is None:
        return
    if phase == "warn":
        flick = 0.5 + 0.5 * math.sin(now * (10 + 16 * k))
        top = 0.25 + 0.45 * k
        for j in range(6):                                                # a red glow rising from the grate
            _blend_rect(frame, X0, sy(top * (j + 1) / 6), X1, sy(top * j / 6), _danger_col(), (0.08 + 0.3 * k * flick) * (1 - j / 6))
        hgt = (0.04 + 0.08 * k) * (0.6 + 0.4 * flick)                     # the tips poke out and rattle
    else:
        hgt = spike_height(k)
    if hgt <= 0.01:
        return
    bw = max(2, int((X1 - X0) / n * 0.42))
    for i in range(n):
        cx = X0 + int((X1 - X0) * (i + 0.5) / n)
        tip = sy(hgt * (0.82 + 0.18 * ((i * 5) % 3) / 2))
        tri = np.array([(cx - bw, Y), (cx + bw, Y), (cx, tip)], np.int32)
        cv2.fillPoly(frame, [tri], metal, aa)
        cv2.line(frame, (cx, tip), (cx + bw, Y), _tone(metal, 0.6), 1, aa)       # the shaded side


_LOOK = {"pillar": "stone"}     # how the falling pillar looks: "stone" (a stone pillar) or "lamp" (a street lamp)


def draw_pillar(frame, x, d, ang, sx, sy, U, shake=0.0, crack=0.0, sink=0.0):
    """ARENA: a stone pillar, its foot at x, tipped over by ang (0 = standing, pi / 2 = lying) the way d.
    shake: it trembles (units); crack: 0..1 a crack running up it; sink: this far down into the floor (hidden)."""
    aa = cv2.LINE_AA
    floor = sy(0.0)
    if sink > 0.0:                                                        # sinking / rising: only the part above the floor
        frame = frame[:floor]
    ax, ay = d * math.sin(ang), math.cos(ang)                             # along the pillar ...
    nx, ny = math.cos(ang), -d * math.sin(ang)                            # ... and across it
    def P(u, v):
        return (sx(x + shake + u * ax + v * nx), sy(u * ay + v * ny - sink))
    def part(u0, u1, hw, col, line):
        pts = np.array([P(u0, -hw), P(u1, -hw), P(u1, hw), P(u0, hw)], np.int32)
        cv2.fillPoly(frame, [pts], col, aa)
        cv2.polylines(frame, [pts], True, line, max(1, int(0.025 * U)), aa)
    H, W = PILLAR_H, PILLAR_W
    stone = _tone(THEME["block"], 1.15) if THEME["name"] not in ("neon", "sunset") else THEME["block"]
    line = THEME["block_edge"]
    light = THEME["block_top"] if THEME["name"] in ("neon", "sunset") else _tone(stone, 1.35)
    if _LOOK.get("pillar") == "lamp":                                     # STREET: a street lamp
        metal = _rgb(62, 64, 76) if THEME["name"] == "classic" else (stone if THEME["name"] != "ink" else (60, 60, 66))
        rim = _tone(metal, 0.55) if THEME["name"] == "classic" else line
        part(0.0, 0.3, W * 0.5, metal, rim)                               # its foot
        part(0.3, H - 0.08, W * 0.2, metal, rim)                          # the pole
        part(0.8, 0.92, W * 0.3, metal, rim)                              # a ring
        cv2.polylines(frame, [np.array([P(H - 0.1, 0.0), P(H - 0.03, d * 0.25), P(H - 0.1, d * 0.5)], np.int32)], False,
                      metal, max(2, int(0.04 * U)), aa)                   # the arm ...
        head = np.array([P(H - 0.08, d * 0.4), P(H - 0.08, d * 0.64), P(H - 0.21, d * 0.6), P(H - 0.21, d * 0.44)], np.int32)
        cv2.fillPoly(frame, [head], metal, aa)                            # ... and the lamp
        on = crack <= 0.0 or (crack < 1.0 and int(crack * 41) % 3 != 0)    # (it flickers while it shakes; off when down)
        if on:
            bulb = P(H - 0.23, d * 0.52)
            col = {"neon": (255, 255, 120), "ink": (60, 60, 185), "sunset": (110, 200, 255)}.get(THEME["name"], (190, 236, 255))
            _blend_ellipse(frame, bulb, (int(0.18 * U), int(0.13 * U)), col, 0.25)
            cv2.ellipse(frame, bulb, (max(2, int(0.09 * U)), max(1, int(0.035 * U))), 0, 0, 360, col, -1, aa)
        return
    part(0.0, 0.16, W * 0.66, stone, line)                                # foot
    part(0.16, H - 0.3, W * 0.5, stone, line)                             # shaft
    part(H - 0.3, H - 0.12, W * 0.62, stone, line)                        # top
    part(H - 0.12, H, W * 0.74, stone, line)
    hl = np.array([P(0.2, -W * 0.42), P(H - 0.34, -W * 0.42), P(H - 0.34, -W * 0.3), P(0.2, -W * 0.3)], np.int32)
    cv2.fillPoly(frame, [hl], light, aa)                                  # lit side
    for v in (-0.12, 0.08, 0.28):                                         # grooves
        cv2.line(frame, P(0.24, v * W), P(H - 0.36, v * W), _tone(stone, 0.75) if THEME["name"] != "neon" else line, 1, aa)
    if crack > 0.0:                                                       # a crack running up it
        pts, u = [], 0.25
        while u < 0.25 + (H - 0.6) * crack:
            pts.append(P(u, (0.12 if int(u / 0.18) % 2 else -0.08) * W))
            u += 0.18
        if len(pts) > 1:
            cv2.polylines(frame, [np.array(pts, np.int32)], False, _tone(stone, 0.4) if THEME["name"] != "neon" else _danger_col(),
                          max(1, int(0.03 * U)), aa)


def draw_pillar_state(frame, x, d, state, k, sx, sy, U, now):
    """ARENA: a stone pillar in its state (Game.pillars): standing, shaking (and where it will land glows red),
    falling, lying (dust), sinking away while a new one rises."""
    aa = cv2.LINE_AA
    floor = sy(0.0)
    if state == "warn":
        a, b = sorted((x + d * 0.6, x + d * (PILLAR_H + PILLAR_W * 0.7)))
        flick = 0.5 + 0.5 * math.sin(now * (8 + 14 * k))
        top = 0.2 + 0.35 * k
        for j in range(6):                                                # where it will land: a red glow off the floor
            _blend_rect(frame, sx(a), sy(top * (j + 1) / 6), sx(b), sy(top * j / 6), _danger_col(), (0.12 + 0.33 * k * flick) * (1 - j / 6))
        cv2.line(frame, (sx(a), floor), (sx(b), floor), _mix(_tone(_danger_col(), 0.6), _danger_col(), flick), max(2, int(0.05 * U)))
        for j in range(3):                                                # arrows: the way it will fall
            on = (now * 4.0 - j) % 3.0 < 1.5
            xx = sx(x + d * (0.9 + 0.55 * j))
            yy = sy(0.32)
            col = _danger_col() if on else _tone(_danger_col(), 0.45)
            cv2.polylines(frame, [np.array([(xx - d * int(0.03 * U), yy - int(0.1 * U)), (xx + d * int(0.08 * U), yy),
                                            (xx - d * int(0.03 * U), yy + int(0.1 * U))], np.int32)], False, col, max(2, int(0.04 * U)), aa)
        shake = 0.03 * k * math.sin(now * 55)
        draw_pillar(frame, x, d, 0.04 * k * k * (0.5 + 0.5 * math.sin(now * 30)), sx, sy, U, shake, k)
        for j in range(3):                                                # bits falling off its top
            a_ = (now * 1.7 + j * 0.33) % 1.0
            cv2.circle(frame, (sx(x + (j - 1) * 0.12), sy(PILLAR_H - a_ * PILLAR_H)), max(1, int(0.03 * U)),
                       _tone(THEME["block"], 1.2), -1, aa)
    elif state == "fall":
        draw_pillar(frame, x, d, math.pi / 2 * k * k, sx, sy, U, 0.0, 1.0)
    elif state == "lie":
        draw_pillar(frame, x, d, math.pi / 2, sx, sy, U, 0.0, 1.0)
        if k < 0.45:                                                      # dust where it landed
            a_ = k / 0.45
            dust = (170, 175, 185) if THEME["name"] != "neon" else (200, 120, 220)
            for j in range(5):
                cx = sx(x + d * (0.6 + 0.6 * j))
                _blend_ellipse(frame, (cx, floor - int((0.1 + 0.3 * a_) * U)), (int((0.25 + 0.3 * a_) * U), int((0.12 + 0.12 * a_) * U)),
                               dust, 0.45 * (1.0 - a_))
    elif state == "back":
        if k < 0.5:                                                       # the fallen one sinks into the floor ...
            draw_pillar(frame, x, d, math.pi / 2, sx, sy, U, 0.0, 1.0, sink=PILLAR_W * 1.3 * (k / 0.5))
        else:                                                             # ... and a new one rises
            draw_pillar(frame, x, d, 0.0, sx, sy, U, sink=PILLAR_H * (1.0 - (k - 0.5) / 0.5))
            cv2.line(frame, (sx(x - PILLAR_W * 0.7), floor), (sx(x + PILLAR_W * 0.7), floor), THEME["block_edge"], max(1, int(0.03 * U)), aa)
    else:
        draw_pillar(frame, x, d, 0.0, sx, sy, U)


def draw_rock_mark(frame, X, Y, U, k, lava, now):
    """Where a falling rock / lava bomb will land: a shadow growing darker and a ring blinking faster, k = 0..1."""
    r = int((0.18 + 0.22 * k) * U)
    _blend_ellipse(frame, (X, Y), (r, max(2, int(r * 0.32))), THEME["shadow"], 0.2 + 0.5 * k)
    col = _danger_col()
    pulse = 0.5 + 0.5 * math.sin(now * (6 + 22 * k))                     # (pulses faster as it comes)
    cv2.ellipse(frame, (X, Y), (int(r * 1.15), max(2, int(r * 0.38))), 0, 0, 360, _mix(_tone(col, 0.55), col, pulse),
                max(2, int(0.04 * U)), cv2.LINE_AA)


def draw_falling_rock(frame, X, Y, U, lava, s, now):
    """A falling rock (HILL) / lava bomb (LAVA), centre (X, Y) in pixels, s seconds before it lands."""
    aa, r = cv2.LINE_AA, max(3, int(ROCK_R * U))
    if lava:
        for j in range(5, 0, -1):                                         # a trail of fire above it
            rr = max(2, int(r * (1.0 - j * 0.15)))
            cv2.circle(frame, (X + int(0.03 * U * math.sin(now * 30 + j)), Y - int(j * 0.22 * U)), rr,
                       THEME["lava"] if j > 2 else THEME["lava_top"], -1, aa)
        cv2.circle(frame, (X, Y), r, (30, 30, 40) if THEME["name"] != "ink" else (60, 60, 70), -1, aa)
        for j in range(3):                                                # glowing cracks
            a = j * 2.1 + now * 6
            cv2.line(frame, (X + int(math.cos(a) * r * 0.2), Y + int(math.sin(a) * r * 0.2)),
                     (X + int(math.cos(a + 0.4) * r * 0.9), Y + int(math.sin(a + 0.4) * r * 0.9)), THEME["lava_top"], max(1, int(0.04 * U)), aa)
        cv2.circle(frame, (X, Y), r, THEME["lava"], max(1, int(0.03 * U)), aa)
        return
    for j in (1, 2):                                                      # speed lines above it
        cv2.line(frame, (X - int(r * 0.5 * j / 2), Y - r - int(0.15 * U * j)), (X - int(r * 0.5 * j / 2), Y - r - int(0.15 * U * j + 0.25 * U)),
                 _tone(THEME["block_edge"], 0.8), max(1, int(0.025 * U)), aa)
    draw_boulder(frame, X, Y, U, now * 8, ROCK_R)


def draw_rock_smash(frame, X, Y, U, k, lava, rid):
    """A rock / lava bomb just landed: bits flying out and dust (k = 0..1)."""
    aa = cv2.LINE_AA
    col = THEME["lava_top"] if lava else _tone(THEME["block"], 1.1)
    for j in range(7):
        a = math.pi * (0.1 + 0.8 * ((j * 0.37 + rid[1] * 0.13) % 1.0))
        v = 1.2 + 0.8 * ((j * 0.61) % 1.0)
        dx, dy = math.cos(a) * v * k, math.sin(a) * v * k * 1.3 - 3.0 * k * k
        if dy < -0.05:
            continue
        cv2.circle(frame, (X + int(dx * U), Y - int(dy * U)), max(1, int(0.05 * U * (1.0 - k * 0.6))), col, -1, aa)
    dust = (170, 175, 185) if not lava else THEME["lava"]
    _blend_ellipse(frame, (X, Y - int(0.1 * U)), (int((0.3 + 0.35 * k) * U), int((0.12 + 0.1 * k) * U)), dust, 0.5 * (1.0 - k))


_WIND_COL = {"classic": (235, 228, 240), "neon": (255, 150, 255), "ink": (95, 95, 100), "sunset": (190, 220, 255)}


def draw_wind(frame, game, d, phase, k, strength, now):
    """SKY: wind blowing the way d: "warn" a few streaks and arrows, "blow" many streaks and leaves."""
    aa, U = cv2.LINE_AA, game.U
    col = _WIND_COL.get(THEME["name"], _WIND_COL["classic"])
    count = 5 if phase == "warn" else int(6 + 22 * strength)
    speed = 4.0 if phase == "warn" else 9.0
    for i in range(count):
        y = 0.25 + 3.6 * ((i * 0.618) % 1.0)
        length = 0.6 + 0.8 * ((i * 0.37) % 1.0)
        a = (now * speed / (MAP_W + 3) + i * 0.29) % 1.0
        x = -1.5 + a * (MAP_W + 3)
        x = x if d > 0 else MAP_W - x
        pts = [(game.sx(x - d * length * j / 6), game.sy(y + 0.05 * math.sin(now * 6 + i + j * 0.8))) for j in range(7)]
        c = col if phase == "blow" else _mix(_tone(col, 0.6), col, k)
        cv2.polylines(frame, [np.array(pts, np.int32)], False, c, max(1, int(0.025 * U * (1.5 if i % 3 == 0 else 1.0))), aa)
    if phase == "blow":                                                   # leaves tumbling along
        leaf = (70, 150, 90) if THEME["name"] != "neon" else (255, 255, 60)
        for i in range(8):
            a = (now * 6.0 / (MAP_W + 3) + i * 0.41) % 1.0
            x = -1.5 + a * (MAP_W + 3)
            x = x if d > 0 else MAP_W - x
            y = 0.3 + 2.8 * ((i * 0.53) % 1.0) + 0.3 * math.sin(now * 3 + i)
            cv2.ellipse(frame, (game.sx(x), game.sy(y)), (max(2, int(0.07 * U)), max(1, int(0.03 * U))),
                        (now * 400 + i * 50) % 360, 0, 360, leaf, -1, aa)
    else:                                                                 # arrows near the top: the way it will blow
        for j in range(3):
            on = (now * 4.0 - j) % 3.0 < 1.5
            xx = game.sx(MAP_W / 2 + d * (j - 1) * 0.35)
            yy = game.sy(3.6)
            c = col if on else _tone(col, 0.5)
            cv2.polylines(frame, [np.array([(xx - d * int(0.04 * U), yy - int(0.14 * U)), (xx + d * int(0.1 * U), yy),
                                            (xx - d * int(0.04 * U), yy + int(0.14 * U))], np.int32)], False, c, max(2, int(0.05 * U)), aa)


_PREVIEWS = {}


def map_preview(map_id, w, h):
    """A small picture of a map (for the map select screen): its scenery, terrain, traps and where 1P / 2P start."""
    key = (map_id, w, h, THEME["name"], MAP_SCENES, TRAPS, tuple(sorted(TRAP_ON.items())))
    if key in _PREVIEWS:
        return _PREVIEWS[key].copy()
    U = min(w / (MAP_W + 0.6), h * 0.8 / MAP_H)
    left, floor = (w - MAP_W * U) / 2, int(h * 0.88)
    sx = lambda x: int(left + x * U)
    sy = lambda yy: int(floor - yy * U)
    if MAP_SCENES:
        img = make_map_scene(w, h, map_id, left, U, floor)
    else:
        img = np.full((h, w, 3), (46, 34, 60), np.uint8)
        cv2.rectangle(img, (0, floor), (w, h), (38, 30, 46), -1)
        cv2.line(img, (0, floor), (w, floor), (110, 80, 140), max(1, int(0.04 * U)))
    m = MAPS[map_id]
    rows = list(m["terrain"]) + (list(m.get("levels", ())) if LEVELS else [])
    terrain = [{"kind": r[0], "x0": r[1], "x1": r[2], "top": r[3], "bottom": r[3] - PLATFORM_T if r[0] == "platform" else 0.0,
                "move": r[4] if len(r) > 4 else None} for r in rows]
    draw_terrain(img, terrain, sx, sy, U, 0.3)
    tr = {k: v for k, v in m.get("traps", {}).items() if TRAP_ON.get(k, True)} if TRAPS else {}
    for x0, x1 in tr.get("spikes", ()):
        draw_spike_slot(img, x0, x1, sx, sy, U, "up", 0.5, 0.3)
    _LOOK["pillar"] = "lamp" if m.get("scene") == "street" and MAP_SCENES else "stone"
    for j, (x, d) in enumerate(tr.get("pillar", ())):                   # one standing, one falling
        draw_pillar(img, x, d, 0.0 if j == 0 else 0.5, sx, sy, U)
    for px, base in tr.get("pads", ()):
        draw_jump_pad(img, sx(px), sy(base), U, 9.0, 0.3)
    for t in (terrain if "lift" in tr else ()):                       # moving platforms: arrows the ways they go
        mv = t["move"]
        if not mv:
            continue
        col = THEME["plat_end"]
        cx, cy = sx((t["x0"] + t["x1"]) / 2), sy(t["top"] + 0.35)
        vert = abs(mv.get("dy", 0.0)) >= abs(mv.get("dx", 0.0))
        for d in (1, -1):
            a = int(0.22 * U)
            if vert:
                pts = [(cx - int(0.15 * U), cy - d * a + d * int(0.1 * U)), (cx, cy - d * a), (cx + int(0.15 * U), cy - d * a + d * int(0.1 * U))]
            else:
                pts = [(cx + d * a - d * int(0.1 * U), cy - int(0.15 * U)), (cx + d * a, cy), (cx + d * a - d * int(0.1 * U), cy + int(0.15 * U))]
            cv2.polylines(img, [np.array(pts, np.int32)], False, col, max(1, int(0.05 * U)), cv2.LINE_AA)
    if "boulder" in tr:
        draw_boulder(img, sx(0.9), sy(BOULDER_R), U, 0.6)
        for j in range(2):
            x = sx(1.5 + 0.3 * j)
            cv2.polylines(img, [np.array([(x, sy(0.45)), (x + int(0.12 * U), sy(0.33)), (x, sy(0.21))], np.int32)],
                          False, THEME["plat_end"], max(1, int(0.05 * U)), cv2.LINE_AA)
    if "erupt" in tr:
        pools = [t for t in terrain if t["kind"] == "lava"]
        if pools:
            draw_eruption(img, pools[0], sx, sy, U, "blast", 0.4, 0.3)
    if "rocks" in tr:
        lava, x = tr["rocks"].get("skin") == "lava", 8.6
        draw_rock_mark(img, sx(x), sy(0.0), U, 0.8, lava, 0.0)
        draw_falling_rock(img, sx(x), sy(2.6), U, lava, -0.2, 0.3)
    if "wind" in tr:
        for i in range(5):
            y, x = 2.2 + 0.35 * i, 1.0 + 1.7 * i
            cv2.line(img, (sx(x), sy(y)), (sx(x + 1.4), sy(y)), _WIND_COL.get(THEME["name"], (235, 228, 240)), max(1, int(0.04 * U)), cv2.LINE_AA)
    for x, col in zip(m["start"], (P1_ACCENT, P2_ACCENT)):              # where 1P and 2P start
        gy = 0.0
        for row in m["terrain"]:
            k, a, b, c = row[:4]
            if k == "block" and a < x < b:
                gy = max(gy, c)
        cv2.rectangle(img, (sx(x) - int(0.25 * U), sy(gy + 1.0)), (sx(x) + int(0.25 * U), sy(gy)), col, -1)
    _PREVIEWS[key] = img
    return img.copy()

def _menu_text(frame, items):
    """Text on a menu screen: items = (zh, en, size, colour, x, y, align "l" / "c" / "r"[, wrap width]).
    Chinese with Pillow and a Chinese font, else English with OpenCV."""
    try:
        from PIL import Image, ImageDraw
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img)
        for item in items:
            zh, en, size, col, x, y, align = item[:7]
            font, has_zh = _help_font(max(8, int(size)))
            text = zh if has_zh else en
            rows = _wrap(d, text, font, item[7]) if len(item) > 7 else [text]
            for row in rows:
                tw = d.textlength(row, font=font)
                xx = x - tw / 2 if align == "c" else x - tw if align == "r" else x
                d.text((xx, y), row, font=font, fill=tuple(int(c) for c in col[::-1]))
                y += int(size * 1.4)
        frame[:] = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    except Exception:                                                    # no Pillow: English with OpenCV
        for item in items:
            en, size, col, x, y, align = item[1], item[2], item[3], item[4], item[5], item[6]
            sc = size / 34
            (tw, th), _ = cv2.getTextSize(en, cv2.FONT_HERSHEY_SIMPLEX, sc, 1)
            xx = x - tw // 2 if align == "c" else x - tw if align == "r" else x
            cv2.putText(frame, en[:70], (int(xx), int(y + size)), cv2.FONT_HERSHEY_SIMPLEX, sc, col, max(1, int(size / 17)))


LEFT_KEYS = (2424832, 65361, 63234)             # <- (Windows / Linux / Mac)
RIGHT_KEYS = (2555904, 65363, 63235)            # ->
UP_KEYS = (2490368, 65362, 63232)               # up arrow
DOWN_KEYS = (2621440, 65364, 63233)             # down arrow


def choose_classes(background, picks, who=(1, 2), cancel_ok=False):
    """Step 1 before a fight: each player picks a class (職業). All five are listed with what they're good at.
    1P W / S (or A / D), 2P up / down (or <- ->); one player: either. Enter: on to the weapons.
    Returns True; {} for Esc (only with cancel_ok); None for Q / the window closed."""
    h, w = background.shape[:2]
    u = min(w / 1920, h / 1080)
    csel = {pid: CLASS_ORDER.index(CLASS_PICKS.get(pid, "knight")) if CLASS_PICKS.get(pid) in CLASS_ORDER else 0
            for pid in who}
    both = len(who) == 2
    colw = int(w * (0.42 if both else 0.5))
    centres = {pid: (int(w * (0.27 if pid == who[0] else 0.73)) if both else w // 2) for pid in who}
    accent = {1: P1_ACCENT, 2: P2_ACCENT}
    top = {"hp": 140, "speed": 1.5, "melee": 1.2, "ranged": 1.4}
    cache = {}

    def static(key):
        frame = (background * 0.3).astype(np.uint8)
        items = [("第 1 步：選擇職業", "STEP 1: CHOOSE A CLASS", 60 * u, (255, 255, 255), w // 2, int(40 * u), "c"),
                 ("按 Enter 下一步：選武器" + ("　　Esc 取消" if cancel_ok else "") + "　　Q 離開",
                  "Enter: next, pick a weapon" + ("   Esc: cancel" if cancel_ok else "") + "   Q: quit",
                  30 * u, (190, 185, 215), w // 2, int(1022 * u), "c")]
        for pid in who:
            cx, acc = centres[pid], accent[pid]
            cd = CLASSES[CLASS_ORDER[csel[pid]]]
            x0, x1 = cx - colw // 2, cx + colw // 2
            box = frame[int(130 * u):int(1000 * u), x0:x1]
            box[:] = (box * 0.55 + np.array((34, 22, 28)) * 0.45).astype(np.uint8)
            cv2.rectangle(frame, (x0, int(130 * u)), (x1, int(1000 * u)), acc, max(2, int(3 * u)))
            items.append((f"{pid}P　{cd['zh']}", f"{pid}P  {cd['en']}", 50 * u, acc, cx, int(146 * u), "c"))
            stats = (("血量", "HP", cd["hp"] / top["hp"], f"{cd['hp']}", f"{cd['hp']}"),
                     ("移速", "SPEED", cd["speed"] / top["speed"], f"×{cd['speed']:g}", f"x{cd['speed']:g}"),
                     ("近戰", "MELEE", cd["melee"] / top["melee"], f"×{cd['melee']:g}", f"x{cd['melee']:g}"),
                     ("遠程", "RANGED", cd["ranged"] / top["ranged"], f"×{cd['ranged']:g}", f"x{cd['ranged']:g}"))
            bx0, bx1 = x0 + int(colw * 0.2), x0 + int(colw * 0.7)
            for i, (zh, en, ratio, vz, ve) in enumerate(stats):
                y = int((470 + i * 38) * u)
                items.append((zh, en, 25 * u, (235, 235, 250), x0 + int(colw * 0.06), y - int(18 * u), "l"))
                cv2.rectangle(frame, (bx0, y - int(8 * u)), (bx1, y + int(8 * u)), (70, 60, 85), -1)
                cv2.rectangle(frame, (bx0, y - int(8 * u)), (bx0 + int((bx1 - bx0) * min(1.0, ratio)), y + int(8 * u)), acc, -1)
                items.append((vz, ve, 24 * u, (220, 215, 235), bx1 + int(16 * u), y - int(16 * u), "l"))
            ec = ELEM_COLORS.get(cd["elem"], (200, 195, 220))
            cv2.circle(frame, (x0 + int(colw * 0.08), int(637 * u)), max(4, int(11 * u)), ec, -1, cv2.LINE_AA)
            items.append((cd["tip"], cd["tip_en"], 25 * u, ec, x0 + int(colw * 0.12), int(622 * u), "l", int(colw * 0.84)))
            items.append(("所有職業（騎士的技能看武器，其他職業有自己的 5 招）", "ALL CLASSES (knight: the weapon's skills; others: 5 of their own)",
                          21 * u, (170, 165, 195), x0 + int(colw * 0.06), int(676 * u), "l"))
            for k, cname in enumerate(CLASS_ORDER):                      # the list: all five, the picked one lit up
                c = CLASSES[cname]
                y0, y1 = int((706 + k * 48) * u), int((748 + k * 48) * u)
                on = k == csel[pid]
                if on:
                    cv2.rectangle(frame, (x0 + int(colw * 0.05), y0), (x1 - int(colw * 0.05), y1), acc, -1)
                else:
                    cv2.rectangle(frame, (x0 + int(colw * 0.05), y0), (x1 - int(colw * 0.05), y1), (120, 105, 140), max(1, int(2 * u)))
                col = (30, 25, 40) if on else (225, 220, 240)
                cv2.circle(frame, (x0 + int(colw * 0.09), (y0 + y1) // 2), max(3, int(8 * u)),
                           ELEM_COLORS.get(c["elem"], (200, 195, 220)), -1, cv2.LINE_AA)
                items.append((c["zh"], c["en"], 26 * u, col, x0 + int(colw * 0.13), y0 + int(6 * u), "l"))
                items.append((f"血量 {c['hp']}　移速 ×{c['speed']:g}", f"HP {c['hp']}  speed x{c['speed']:g}", 22 * u, col,
                              x0 + int(colw * 0.42), y0 + int(9 * u), "l"))
            keys = ("W / S 或 A / D 選職業", "W / S or A / D: class") if (both and pid == who[0]) \
                else ("↑ ↓ 或 ← → 選職業", "up / down or <- ->: class") if both \
                else ("↑ ↓ / ← → 或 W / S / A / D 選職業", "arrows or W / A / S / D: class")
            items.append((keys[0], keys[1], 24 * u, (175, 170, 200), cx, int(958 * u), "c"))
        _menu_text(frame, items)
        return frame

    while True:
        key_now = tuple(csel[pid] for pid in who)
        if key_now not in cache:
            cache.clear()
            cache[key_now] = static(key_now)
        frame = cache[key_now].copy()
        now = time.monotonic()
        for pid in who:                                                  # the fighter in this class, walking
            f = 1 if pid == 1 else -1
            t = now % 1.6
            draw_fighter(frame, centres[pid], int(420 * u), 0.82 * u, t * 0.6, t <= 0.3, f, accent=accent[pid],
                         weapon=picks.get(pid, "longsword") if picks.get(pid) in WEAPONS else "longsword",
                         cls=CLASS_ORDER[csel[pid]], stride=now * 1.5, moving=True)
        cv2.imshow(WINDOW, frame)
        key = cv2.waitKeyEx(30)
        try:
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return None
        except cv2.error:
            return None
        if key == -1:
            continue
        low = key & 0xFF
        char = key < 256
        cstep = {}
        if char and low in (ord("w"), ord("W"), ord("a"), ord("A")):
            cstep[who[0]] = -1
        elif char and low in (ord("s"), ord("S"), ord("d"), ord("D"), 9):
            cstep[who[0]] = 1
        elif key in UP_KEYS or key in LEFT_KEYS:
            cstep[who[-1]] = -1
        elif key in DOWN_KEYS or key in RIGHT_KEYS:
            cstep[who[-1]] = 1
        elif char and low in (13, 10, 32):                               # Enter / Space: on to the weapons
            for pid in who:
                CLASS_PICKS[pid] = CLASS_ORDER[csel[pid]]
            return True
        elif char and low == 27 and cancel_ok:
            return {}
        elif char and low in (ord("q"), ord("Q")):
            return None
        for pid, d in cstep.items():
            csel[pid] = (csel[pid] + d) % len(CLASS_ORDER)


def choose_weapons(background, picks, who=(1, 2), cancel_ok=False):
    """Before a fight: step 1 the class (choose_classes), step 2 the weapon (Esc there: back to step 1).
    Returns {pid: weapon} (the classes go to CLASS_PICKS); {} for Esc (only with cancel_ok); None for Q."""
    picks = dict(picks)
    while True:
        got = choose_classes(background, picks, who, cancel_ok)
        if got is not True:
            return got
        got = _choose_weapon_step(background, picks, who)
        if not (isinstance(got, tuple) and got[0] == "back"):
            return got
        picks.update(got[1])                                             # (back: the weapons picked so far are kept)


def _choose_weapon_step(background, picks, who=(1, 2)):
    """Weapon screen before a fight: each player picks a weapon with the keyboard.
    picks = {pid: weapon} chosen at first (the last ones). Both players on one computer: 1P A / D (or Tab),
    2P <- / ->. One player (online, who = (my pid,)): <- / -> or A / D. Enter (or Space) starts the fight.
    Returns {pid: weapon}; ("back", {pid: weapon}) for Esc / Backspace (to the class screen); None for Q / closed."""
    cancel_ok = False
    h, w = background.shape[:2]
    u = min(w / 1920, h / 1080)
    sel = {pid: WEAPON_ORDER.index(picks.get(pid)) if picks.get(pid) in WEAPON_ORDER else 0 for pid in who}
    csel = {pid: CLASS_ORDER.index(CLASS_PICKS.get(pid, "knight")) if CLASS_PICKS.get(pid) in CLASS_ORDER else 0
            for pid in who}                                              # the characters (W / S, up / down)
    both = len(who) == 2
    colw = int(w * (0.42 if both else 0.5))
    centres = {pid: (int(w * (0.27 if pid == who[0] else 0.73)) if both else w // 2) for pid in who}
    accent = {1: P1_ACCENT, 2: P2_ACCENT}
    cache = {}

    def static(key):
        frame = (background * 0.3).astype(np.uint8)
        items = [("第 2 步：選擇武器", "STEP 2: CHOOSE A WEAPON", 60 * u, (255, 255, 255), w // 2, int(40 * u), "c"),
                 ("按 Enter 開打　　Esc 回上一步（選職業）　　Q 離開", "Enter: FIGHT   Esc: back (class)   Q: quit",
                  30 * u, (190, 185, 215), w // 2, int(1022 * u), "c")]
        for pid in who:
            cx, acc = centres[pid], accent[pid]
            name = WEAPON_ORDER[sel[pid]]
            wd = WEAPONS[name]
            x0, x1 = cx - colw // 2, cx + colw // 2
            box = frame[int(130 * u):int(1000 * u), x0:x1]
            box[:] = (box * 0.55 + np.array((34, 22, 28)) * 0.45).astype(np.uint8)
            cv2.rectangle(frame, (x0, int(130 * u)), (x1, int(1000 * u)), acc, max(2, int(3 * u)))
            cd = CLASSES[CLASS_ORDER[csel[pid]]]
            wcls = CLASS_ORDER[csel[pid]]
            items.append((f"{pid}P　{cd['zh']}．{weapon_name(name, wcls)}", f"{pid}P  {cd['en']} / {weapon_name(name, wcls, True)}",
                          46 * u, acc, cx,
                          int(146 * u), "c"))
            items.append((f"移速 ×{cd['speed']:g}　血量 {cd['hp']}　近戰 ×{cd['melee']:g}　遠程 ×{cd['ranged']:g}",
                          f"speed x{cd['speed']:g}  HP {cd['hp']}  melee x{cd['melee']:g}  ranged x{cd['ranged']:g}",
                          23 * u, (225, 220, 240), cx, int(204 * u), "c"))
            items.append((cd["tip"], cd["tip_en"], 23 * u, ELEM_COLORS.get(cd["elem"], (200, 195, 220)), cx, int(236 * u), "c"))
            normal, jump = slash_damage(type("P", (), {"weapon": name})(), "normal"), \
                slash_damage(type("P", (), {"weapon": name})(), "jump")
            stats = (("傷害", "DAMAGE", wd["dmg"] / 1.25, f"{normal}（跳劈 {jump}）", f"{normal} (jump {jump})"),
                     ("速度", "SPEED", 0.30 / wd["gap"], f"每 {wd['gap']:.2f} 秒一刀", f"a slash every {wd['gap']:.2f} s"),
                     ("距離", "REACH", wd["reach"] / 1.4, f"{wd['reach']:.1f} 格", f"{wd['reach']:.1f} units"))
            bx0, bx1 = x0 + int(colw * 0.2), x0 + int(colw * 0.56)
            for i, (zh, en, ratio, vz, ve) in enumerate(stats):
                y = int((566 + i * 40) * u)
                items.append((zh, en, 25 * u, (235, 235, 250), x0 + int(colw * 0.06), y - int(18 * u), "l"))
                cv2.rectangle(frame, (bx0, y - int(8 * u)), (bx1, y + int(8 * u)), (70, 60, 85), -1)
                cv2.rectangle(frame, (bx0, y - int(8 * u)), (bx0 + int((bx1 - bx0) * min(1.0, ratio)), y + int(8 * u)), acc, -1)
                items.append((vz, ve, 23 * u, (220, 215, 235), bx1 + int(16 * u), y - int(16 * u), "l"))
            items.append((wd["tip"], wd["tip_en"], 24 * u, (255, 240, 200), x0 + int(colw * 0.06), int(680 * u), "l",
                          int(colw * 0.88)))
            if wcls in CLASS_MOVES:                                     # five skills of the class, whatever the weapon
                items.append((f"{CLASSES[wcls]['zh']}的左手技能（跟武器無關，武器只影響右手的刀）",
                              f"{CLASSES[wcls]['en']} SKILLS (the same with every weapon: it only changes your cuts)",
                              21 * u, (255, 170, 230), x0 + int(colw * 0.06), int(730 * u), "l"))
                for i, slot in enumerate(("wave", "shield", "quake", "dash", "heal")):
                    mv = MOVES[CLASS_MOVES[wcls][slot]]
                    g_zh = gesture_name(wcls, slot, True, True)
                    g_en = gesture_name(wcls, slot, False, True)
                    items.append((f"{g_zh}　{mv['zh']}：{mv['tip']}", f"{g_en}: {mv['en']} - {mv['tip_en']}", 19 * u,
                                  (240, 215, 255), x0 + int(colw * 0.06), int((756 + i * 28) * u), "l", int(colw * 0.9)))
            else:
                items.append(("左手技能（衝刺、治療大家都一樣）", "LEFT-HAND SKILLS (dash and heal: the same for all)",
                              21 * u, (170, 165, 195), x0 + int(colw * 0.06), int(738 * u), "l"))
                for i, slot in enumerate(("wave", "shield", "quake")):    # this weapon's own three skills
                    mv = MOVES[WEAPON_MOVES[name][slot]]
                    g_zh, g_en = SLOT_GESTURES[slot]
                    items.append((f"{g_zh}　{mv['zh']}：{mv['tip']}", f"{g_en}: {mv['en']} - {mv['tip_en']}", 23 * u,
                                  (205, 235, 255), x0 + int(colw * 0.06), int((770 + i * 38) * u), "l"))
            cw = int(colw * 0.9 / len(WEAPON_ORDER))
            for k, other in enumerate(WEAPON_ORDER):                     # all five, the picked one lit up
                cx0 = x0 + int(colw * 0.05) + k * cw
                y0, y1 = int(905 * u), int(948 * u)
                if k == sel[pid]:
                    cv2.rectangle(frame, (cx0 + 3, y0), (cx0 + cw - 3, y1), acc, -1)
                else:
                    cv2.rectangle(frame, (cx0 + 3, y0), (cx0 + cw - 3, y1), (120, 105, 140), max(1, int(2 * u)))
                items.append((weapon_name(other, wcls), weapon_name(other, wcls, True)[:9], 22 * u,
                              (30, 25, 40) if k == sel[pid] else (220, 215, 235), cx0 + cw // 2, y0 + int(9 * u), "c"))
            keys = ("A / D 或 Tab 換武器", "A / D or Tab: weapon") if (both and pid == who[0]) \
                else ("← → 換武器", "<- ->: weapon") if both else ("← → 或 A / D 換武器", "<- -> or A / D: weapon")
            items.append((keys[0], keys[1], 24 * u, (175, 170, 200), cx, int(958 * u), "c"))
        _menu_text(frame, items)
        return frame

    while True:
        key_now = tuple(sel[pid] for pid in who) + tuple(csel[pid] for pid in who)
        if key_now not in cache:
            cache.clear()
            cache[key_now] = static(key_now)
        frame = cache[key_now].copy()
        now = time.monotonic()
        for pid in who:                                                  # the fighter swinging it, and the sword up close
            cx, name = centres[pid], WEAPON_ORDER[sel[pid]]
            f = 1 if pid == 1 else -1
            gap = WEAPONS[name]["gap"]
            t = now % 1.6
            draw_fighter(frame, cx - f * int(colw * 0.05), int(452 * u), 0.72 * u, t * ATTACK_SECONDS / gap, t <= gap, f,
                         accent=accent[pid], weapon=name, cls=CLASS_ORDER[csel[pid]])
            length = colw * 0.5 * WEAPONS[name]["blade"] / 1.25
            pal = KNIGHT_PALETTES.get(THEME["name"], KNIGHT_PALETTES["classic"])
            draw_weapon(frame, (int(cx - f * length / 2), int(505 * u)), 0.0, f, int(length), length / 190,
                        accent[pid], pal["outline"] or accent[pid], name, now, cls=CLASS_ORDER[csel[pid]])
        cv2.imshow(WINDOW, frame)
        key = cv2.waitKeyEx(30)
        try:
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return None
        except cv2.error:
            return None
        if key == -1:
            continue
        low = key & 0xFF
        char = key < 256
        step, cstep = {}, {}
        if char and low in (ord("a"), ord("A")):
            step[who[0]] = -1
        elif char and low in (ord("d"), ord("D"), 9):                    # D or Tab (Tab: with the Chinese input method on)
            step[who[0]] = 1
        elif key in LEFT_KEYS:
            step[who[-1]] = -1
        elif key in RIGHT_KEYS:
            step[who[-1]] = 1
        elif char and low in (13, 10, 32):                               # Enter / Space: fight
            for pid in who:
                CLASS_PICKS[pid] = CLASS_ORDER[csel[pid]]                 # (use_weapons gives them out)
            return {pid: WEAPON_ORDER[sel[pid]] for pid in who}
        elif char and low in (27, 8):                                    # Esc / Backspace: back to the classes
            return "back", {pid: WEAPON_ORDER[sel[pid]] for pid in who}
        elif char and low in (ord("q"), ord("Q")):
            return None
        for pid, d in step.items():
            sel[pid] = (sel[pid] + d) % len(WEAPON_ORDER)
        for pid, d in cstep.items():
            csel[pid] = (csel[pid] + d) % len(CLASS_ORDER)


def use_weapons(game, picked, settings, help_pid=0):
    """Give the players the weapons picked on the weapon screen (and remember them for next time).
    The how-to-play screen (Esc) is made again now for these weapons (help_pid: whose screen it is)."""
    for pid, name in picked.items():
        if name in WEAPONS and pid in game.players:
            game.players[pid].weapon = name
            settings[f"w{pid}"] = name
            set_class(game.players[pid], CLASS_PICKS.get(pid, "knight"))   # (and the character)
            settings[f"c{pid}"] = game.players[pid].cls
            HELP_WEAPONS[pid] = name
            HELP_CLASSES[pid] = game.players[pid].cls
    save_settings(settings)
    build_help(game.w, game.h, help_pid)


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
                cv2.rectangle(frame, (x0 - 3, y0 - 3), (x0 + cw + 3, y0 + int(ph * 2.2) + 3), col, max(2, int((6 if i == sel else 2) * u)))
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
    camera.set(cv2.CAP_PROP_FPS, 30)                  # (ask for 30: fewer blurred fast swings)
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
        self.want_settings = False      # C: open the camera's settings window (in the camera's thread)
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
                if self.want_settings:
                    self.want_settings = False
                    self._show_settings()
                before = self.count
                if not self._read_once():
                    return
                if self.count == before:
                    time.sleep(0.05)                    # (no picture this time: a moment before trying again)
        finally:
            if self.camera is not None:
                self.camera.release()                   # (closed in the same thread that opened it)

    def open_settings(self):
        """The camera's own settings window (Windows): exposure, backlight compensation, low-light compensation ...
        False if this computer can't show one."""
        if os.name != "nt" or not self.open_ok:
            return False
        if self.threaded:
            self.want_settings = True                   # (opened in the camera's own thread)
            return True
        return self._show_settings()

    def _show_settings(self):
        try:
            return bool(self.camera.set(cv2.CAP_PROP_SETTINGS, 1))
        except cv2.error:
            return False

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


SETTINGS_FILE = Path(__file__).resolve().with_name("hand_fighter_settings.json")
SETTING_ROWS = (    # key, label, label in English, lowest, highest, step, how the value is shown, what it does
    ("camera", "鏡頭亮度", "CAMERA BRIGHTNESS", 0.5, 3.0, 0.1, "{:.1f}x",
     "房間暗、抓不到手時調高：把鏡頭畫面調亮再找手", "Turn up in a dark room: the camera picture is brightened"),
    ("hand", "身體追蹤靈敏度", "BODY TRACKING", 1, 10, 1, "{:.0f}",
     "越高越容易抓到人；太高會把別的東西當成人", "Higher finds you more easily; too high sees people in other things"),
    ("resolution", "辨識解析度", "TRACKING RESOLUTION", 320, 640, 40, "{:.0f}",
     "越高越準，但電腦比較慢；卡的話調低", "Higher is more exact but slower; turn down if the game lags"),
    ("sensitivity", "動作靈敏度", "MOVE SENSITIVITY", 0.2, 2.0, 0.1, "{:.1f}x",
     "越高：手移比較少就全速、跳／揮刀／技能動作小一點也算；太高容易誤觸", "Higher: smaller arm moves walk faster and count as moves"),
    ("shake", "站著的範圍", "STAND ZONE", 0, 10, 1, "{:.0f}",
     "左手腕離左肩多近算站著（越高越不會亂走，但手要移遠一點才會走）", "How close to the left shoulder the left wrist stands still"),
    ("fxsize", "特效大小", "EFFECT SIZE", 0.5, 3.0, 0.25, "{:.2f}",
     "打中、揮刀、技能特效有多大多亮（1＝原本的大小）", "How big and bright the hit / swing / skill effects are (1 = the original)"),
    ("strict", "判斷嚴格度", "STRICTNESS", 0, 10, 1, "{:.0f}",
     "動作要做多明顯才算（3＝原本；越高越不會誤觸發）",
     "How clear a move must be to count (3 = the original; higher = fewer mistakes, bigger moves)"),
    ("steady", "防手抖", "STEADY HAND", 0, 10, 1, "{:.0f}",
     "手會不自主抖動、劍自己揮出去時調高：抖動不算揮劍（0＝關掉；越高越能忍受手抖，但揮劍要揮大一點）",
     "Turn up if a shaking hand swings the sword by itself: shaking doesn't count (0 = off)"),
    ("walk", "走路速度", "WALK SPEED", 1.0, 8.0, 0.5, "{:.1f}",
     "每秒走幾格（地圖寬 11 格；連線時以 1P 的電腦為準）",
     "Walking speed, units a second (the map is 11 wide; online: 1P's computer decides)"),
    ("mirror", "左右相反", "SWAP LEFT / RIGHT", 0, 1, 1, "{:.0f}",
     "動左手人卻不走、或左右顛倒時改成 1（鏡頭畫面本身是鏡像的時候會這樣；遊戲中按 X 也能換）",
     "Set to 1 if your left arm doesn't walk or left / right are swapped (a mirroring camera; X in the game too)"),
    ("style", "畫風", "ART STYLE", 0, 3, 1, "STYLE",
     "經典／霓虹／水墨／夕陽剪影（遊戲中按 T 或 Tab 也能換）", "classic / neon / ink / sunset (T or Tab in the game too)"),
    ("char", "造型", "LOOK", 0, 1, 1, "CHAR", "火柴人／盔甲（遊戲中按 G 也能換）",
     "stick figure / armour (G in the game too)"),
)
DEFAULT_SETTINGS = {"camera": 1.0, "hand": 7, "resolution": 640, "sensitivity": 1.0, "shake": 3, "strict": 6, "fxsize": 1.6, "steady": 4, "walk": 3.0, "mirror": 0, "theme": "classic", "style": 0, "char": 1,
                    "w1": "longsword", "w2": "longsword",   # w1 / w2: the weapons 1P / 2P picked last time
                    "c1": "knight", "c2": "knight"}         # c1 / c2: the characters
TRACKER_SETTINGS = ("hand", "resolution")   # changing these restarts the hand finder


def load_settings():
    """The settings from SETTINGS_FILE (made by the S window), or the defaults."""
    settings = dict(DEFAULT_SETTINGS)
    try:
        saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        saved = {}
    for key, _, _, low, high, step, *_ in SETTING_ROWS:
        value = saved.get(key)
        if isinstance(value, (int, float)):
            settings[key] = min(high, max(low, round(low + round((value - low) / step) * step, 2)))
    if saved.get("theme") in THEMES:
        settings["theme"] = saved["theme"]                 # the art style (T in the game)
    for k in ("w1", "w2"):                                 # the weapons picked last time
        if saved.get(k) in WEAPONS:
            settings[k] = saved[k]
    for pid in (1, 2):                                     # the characters picked last time
        if saved.get(f"c{pid}") in CLASSES:
            settings[f"c{pid}"] = saved[f"c{pid}"]
        CLASS_PICKS[pid] = settings[f"c{pid}"]
    settings["style"] = THEME_ORDER.index(settings["theme"])   # (the same art style as a number for the S window)
    return settings


def sync_fighter(settings):
    """Use the look chosen in the S window (角色: stick figure / knight)."""
    FIGHTER["style"] = FIGHTER_STYLES[int(settings.get("char", 1)) % len(FIGHTER_STYLES)]


def sync_theme(settings):
    """Use the art style chosen in settings["style"] (S window / T / Tab). True if it changed (make the background again)."""
    name = THEME_ORDER[int(settings["style"]) % len(THEME_ORDER)]
    if name == THEME["name"]:
        return False
    set_theme(name)
    settings["theme"] = name
    return True


def save_settings(settings):
    try:
        SETTINGS_FILE.write_text(json.dumps(settings, indent=1), encoding="utf-8")
    except OSError:
        pass


def hand_confidences(level):
    """Hand tracking sensitivity 1..10 -> the hand finder's (detection, presence, tracking) confidences.
    Higher sensitivity = lower confidence needed. 7 = 0.40 / 0.25 / 0.25: a NEW hand needs 0.40 (so other things
    aren't taken for hands), but a hand already being followed is kept down to 0.25 (a fast, blurred hand
    used to be dropped at 0.35, so its knuckles kept vanishing)."""
    detect = round(0.70 - 0.05 * (level - 1), 2)
    keep = round(max(0.1, detect - 0.15), 2)
    return detect, keep, keep


def shake_deadzone(level):
    """Anti-shake 0..10 -> how far the hand must move (part of the picture) before the fighter walks."""
    return 0.005 * level


WIN_ARROWS = {2490368: "up", 2621440: "down", 2424832: "left", 2555904: "right"}
OTHER_ARROWS = {0xFF52: "up", 0xFF54: "down", 0xFF51: "left", 0xFF53: "right",      # Linux
                63232: "up", 63233: "down", 63234: "left", 63235: "right"}           # macOS


def read_key():
    """(key as a character code or 255, arrow "up"/"down"/"left"/"right" or None). Arrow keys never come back as a
    letter (on Linux the Left arrow & 0xFF would be "Q", and quit the game)."""
    raw = cv2.waitKeyEx(1)
    if raw == -1:
        return 255, None
    if raw in WIN_ARROWS:
        return 255, WIN_ARROWS[raw]
    code = raw & 0xFFFF
    if code in OTHER_ARROWS:
        return 255, OTHER_ARROWS[code]
    if code > 255:
        return 255, None
    return code, None


class SettingsPanel:
    """S in the game: camera brightness, hand tracking sensitivity, tracking resolution, move sensitivity and
    anti-shake. Mouse: click / drag a bar. Keys: up / down pick a row, left / right change it.
    It sits in the middle, so the hand windows stay visible while you tune. Saved to SETTINGS_FILE."""

    def __init__(self, settings, width, height, scale):
        self.s = settings
        self.width, self.height = width, height
        self.ui = max(0.8, min(1.3, scale))
        self.visible = False
        self.row = 0
        self.drag = None
        self.dirty = False                              # something changed: save it
        self.tracker_dirty = False                      # hand tracking / resolution changed: restart the hand finder
        self.changed_at = 0.0
        self.pics = {}
        self.zh = None                                  # Chinese font found? (looked up once)

    def layout(self):
        ui = self.ui
        n = len(SETTING_ROWS)                            # (rows closer together if they wouldn't all fit)
        rh = max(30.0, min(48.0, (self.height * 0.94 / ui - 138) / n))
        pw, ph = int(560 * ui), int((92 + n * rh + 46) * ui)
        px, py = self.width // 2 - pw // 2, max(int(0.03 * self.height), min(int(0.13 * self.height), (self.height - ph) // 2))
        bar = (px + int(215 * ui), px + pw - int(95 * ui))
        rows = [py + int((92 + i * rh) * ui) for i in range(n)]
        return px, py, pw, ph, bar, rows

    def set(self, i, value):
        key, _, _, low, high, step, *_ = SETTING_ROWS[i]
        value = min(high, max(low, round(low + round((value - low) / step) * step, 2)))
        if value != self.s[key]:
            self.s[key] = value
            self.dirty = True
            self.tracker_dirty = self.tracker_dirty or key in TRACKER_SETTINGS
            self.changed_at = time.monotonic()

    def arrow(self, which):
        if which in ("up", "down"):
            self.row = (self.row + (1 if which == "down" else -1)) % len(SETTING_ROWS)
        else:
            key, _, _, low, high, step, *_ = SETTING_ROWS[self.row]
            self.set(self.row, self.s[key] + (step if which == "right" else -step))

    def mouse(self, event, x, y, flags, _parameter=None):
        if not self.visible:
            return
        _, _, _, _, (b0, b1), rows = self.layout()
        if event == cv2.EVENT_LBUTTONDOWN:
            for i, ry in enumerate(rows):
                if b0 - 15 <= x <= b1 + 15 and abs(y - ry) <= int(16 * self.ui):
                    self.drag = self.row = i
                    break
        if self.drag is not None and event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP):
            key, _, _, low, high, *_ = SETTING_ROWS[self.drag]
            self.set(self.drag, low + max(0.0, min(1.0, (x - b0) / max(1, b1 - b0))) * (high - low))
            if event == cv2.EVENT_LBUTTONUP:
                self.drag = None

    def settled(self, now):
        """No change for a moment and not dragging: time to save / restart the hand finder."""
        return self.drag is None and time.monotonic() - self.changed_at > 0.5

    def _pic(self, text, size, color):
        """A text picture (Chinese works: the help screen's font), made once."""
        key = (text, size, color)
        if key not in self.pics:
            from PIL import Image, ImageDraw
            font, _ = _help_font(size)
            box = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), text, font=font)
            w, h = box[2] - box[0] + 4, box[3] - box[1] + 6
            mask = Image.new("L", (w, h), 0)
            ImageDraw.Draw(mask).text((2 - box[0], 2 - box[1]), text, font=font, fill=255)
            m = np.asarray(mask, np.float32)[:, :, None] / 255.0
            self.pics[key] = (m, np.array(color, np.float32))
        return self.pics[key]

    def _text(self, frame, text, x, y, size, color, center=False):
        m, col = self._pic(text, size, color)
        h, w = m.shape[:2]
        if center:                                      # (else x is the left end)
            x -= w // 2
        y -= h // 2
        x0, y0, x1, y1 = max(0, x), max(0, y), min(frame.shape[1], x + w), min(frame.shape[0], y + h)
        if x1 <= x0 or y1 <= y0:
            return
        mm = m[y0 - y:y1 - y, x0 - x:x1 - x]
        roi = frame[y0:y1, x0:x1].astype(np.float32)
        frame[y0:y1, x0:x1] = (roi * (1 - mm) + col * mm).astype(np.uint8)

    def draw(self, frame):
        if not self.visible:
            return
        ui = self.ui
        px, py, pw, ph, (b0, b1), rows = self.layout()
        if self.zh is None:
            self.zh = _help_font(10)[1]
        zh = self.zh
        roi = frame[max(0, py):py + ph, max(0, px):px + pw]
        roi[:] = (roi * 0.12 + np.array((40, 26, 30)) * 0.88).astype(roi.dtype)
        cv2.rectangle(frame, (px, py), (px + pw, py + ph), (130, 105, 230), max(2, int(3 * ui)))
        self._text(frame, "設定" if zh else "SETTINGS", px + pw // 2, py + int(30 * ui), int(28 * ui), (245, 245, 255), center=True)
        self._text(frame, "滑鼠拖拉，或 ↑↓ 選擇、←→ 調整　　S 關閉" if zh else "drag with the mouse, or up / down + left / right    S: close",
                   px + pw // 2, py + int(60 * ui), int(16 * ui), (180, 175, 205), center=True)
        for i, ry in enumerate(rows):
            key, label, label_en, low, high, step, fmt, tip, tip_en = SETTING_ROWS[i]
            chosen = i == self.row
            if chosen:
                cv2.rectangle(frame, (px + int(8 * ui), ry - int(20 * ui)), (px + pw - int(8 * ui), ry + int(20 * ui)), (80, 60, 110), -1)
            self._text(frame, label if zh else label_en, px + int(22 * ui), ry, int(20 * ui),
                       (255, 245, 190) if chosen else (235, 235, 255))
            ratio = (self.s[key] - low) / (high - low)
            th = max(5, int(8 * ui))
            cv2.line(frame, (b0, ry), (b1, ry), (95, 90, 125), th)
            knob_x = int(b0 + ratio * (b1 - b0))
            cv2.line(frame, (b0, ry), (knob_x, ry), (130, 105, 230), th)
            k = max(6, int(9 * ui))
            cv2.rectangle(frame, (knob_x - k, ry - k), (knob_x + k, ry + k), (255, 245, 190), -1)
            if fmt == "CHAR":                           # how the fighters look: its name
                nm = FIGHTER_NAMES[FIGHTER_STYLES[int(self.s[key])]]
                self._text(frame, nm[0] if zh else nm[1], b1 + int(12 * ui), ry, int(17 * ui),
                           (255, 245, 190) if chosen else (235, 235, 255))
                continue
            if fmt == "STYLE":                          # art style: its name
                t = THEMES[THEME_ORDER[int(self.s[key])]]
                self._text(frame, t["zh"] if zh else t["en"], b1 + int(12 * ui), ry, int(17 * ui),
                           (255, 245, 190) if chosen else (235, 235, 255))
                continue
            cv2.putText(frame, fmt.format(self.s[key]), (b1 + int(18 * ui), ry + int(7 * ui)), cv2.FONT_HERSHEY_SIMPLEX,
                        .6 * ui, (255, 245, 190) if chosen else (235, 235, 255), max(1, int(2 * ui)))
        tip, tip_en = SETTING_ROWS[self.row][7:9]
        self._text(frame, tip if zh else tip_en, px + pw // 2, py + ph - int(24 * ui), int(17 * ui), (160, 220, 255), center=True)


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
        self.point_seen = -10.0         # ... as ☝ (only the index finger up; the left hand only)
        self.v_seen = -10.0             # ... as ✌ (index and middle finger up; the left hand only)
        self.wrist = None               # wrist position this frame (set in main)
        self.angle = None               # palm angle this frame (set in main)
        self.side = 0                   # -1 palm / +1 back of the hand to the camera / 0 edge-on (set in main)
        self.view, self.view_time = None, -10.0   # the 21 points in the camera picture (0..1, mirrored): hand window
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
        self.slash_sign = 0             # which way the wrist turned for the last slash (+1 / -1)
        self.slash_buffer = -10.0       # a flick seen a bit before the sword was ready (it swings when it is)


class Player:
    def __init__(self, pid, facing, accent, start_x):
        self.pid = pid
        self.start_facing = facing
        self.walk_deadzone = WALK_DEADZONE   # anti-shake (the S window can change it)
        self.facing = facing
        self.accent = accent
        self.start_x = start_x
        self.weapon = "longsword"       # picked on the weapon screen (kept when the fight restarts)
        self.cls = "knight"             # the character (CLASSES), picked on the same screen
        self.reset()

    def reset(self):
        self.turned = False             # turned around with the right hand (faces away from the other player)
        self.face_dir, self.face_until = 1, -10.0   # (arm control: a slash left / right faces that way until then)
        self.arm_buffer = None          # (arm control: a slash waiting for the sword to be ready)
        self.turn_want, self.turn_since = False, -10.0
        self.toward = self.start_facing # the way to the other player
        self.x = self.start_x
        self.prev_x = self.start_x      # where it was last frame (to see what it walked into)
        self.ground = 0.0               # height of the surface under the feet (units)
        self.facing = self.start_facing
        self.lava_next = 0.0            # next time standing in lava hurts
        self.hop_dir, self.hop_until = 0, -10.0   # burned by lava: pushed out this way until then
        self.pad_ready = -10.0          # a jump pad can throw you again from then
        self.pad_on = -1                # the jump pad you stand on (-1: none) ...
        self.pad_t = 0.0                # ... since then
        self.hp = max_hp(self)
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
        self.hit_fx = "slash_normal"          # which hit effect the last hit on you makes (shown on both computers)
        self.jump_at = self.air_jump_at = -10.0   # when it last jumped / jumped in the air (for the sound)
        self.fix_count = 0              # frames in a row MediaPipe says this player's hands are swapped
        self.thumb_count = 0            # frames in a row the thumbs say this player's hands are swapped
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
        self.burn_left = 0              # flame sword: burns this many more times ...
        self.burn_until = -10.0         # ... until about then (drawing) ...
        self.burn_next = 0.0            # ... next -1 then ...
        self.burn_by = 1                # ... from this player's sword
        self.slow_until = -10.0         # frost sword: walking at half speed until then
        self.stun_until = -10.0         # samurai thunder: can't walk until then
        self.quake_move = "quake"       # which QUAKE-gesture move is coming (quake / freeze / blaze / burst) ...
        self.quake_range = QUAKE_RANGE  # ... how far it reaches ...
        self.quake_delay = QUAKE_DELAY  # ... and how long it takes (for the warning on the floor)
        self.parry_until = -10.0        # katana PARRY ready until then
        self.aura_until = -10.0         # flame AURA until then (it also sets shield_until)
        self.mirror_until = -10.0       # energy MIRROR until then (it also sets shield_until)
        self.spin_fx = -10.0            # when the katana SPIN was (for drawing)
        self.ward_hp, self.ward_until = 0, -10.0          # mage WARD: damage it can still soak up, until when
        self.blink_fx, self.blink_from = -10.0, 0.0       # mage BLINK: when, and from where (for drawing)
        self.drain_fx = -10.0                             # mage DRAIN: when (for drawing)
        self.follow_shift, self.follow_prev = 0.0, 0.0    # hand-follow walking: offset after a BLINK
        self.follow_target = None                         # hand-follow walking ("move"): where the fighter is going
        self.follow_last_x = 0.0                          # (... and where it was a look ago: is it stuck?)
        self.decoy_until, self.decoy_fx, self.decoy_from = -10.0, -10.0, 0.0   # ninja DECOY (and the log left behind)
        self.smoke_x, self.smoke_until = 0.0, -10.0       # ninja SMOKE
        self.haste_until = -10.0                          # ninja HASTE
        self.counter_until = -10.0                        # samurai COUNTER
        self.slash_fx, self.slash_from = -10.0, 0.0       # samurai IAIDO (the line it cut)
        self.step_until = -10.0                           # samurai STEP: the next cut is stronger until then
        self.focus_until = -10.0                        # samurai FOCUS
        self.root_until = -10.0                           # heavy FORTRESS: can't walk until then
        self.hook_fx, self.hook_to = -10.0, 0.0           # ninja HOOK (the chain, to where)
        self.puff_fx, self.puff_from = -10.0, 0.0         # ninja SHADOW (a puff where you were)
        self.break_fx = -10.0                             # samurai BREAK
        self.shove_fx = -10.0                             # heavy SHOVE
        self.thorns_until = -10.0                         # heavy THORNS
        self.launch_fx, self.launch_x = -10.0, 0.0        # heavy LAUNCH (the rock pillar)
        self.throw_fx, self.throw_from = -10.0, 0.0       # heavy THROW (the arc)
        self.giant_until = -10.0                          # heavy GIANT
        self.blaze_x, self.blaze_level = 0.0, 0.0   # flame BLAZE: where the fire on the floor is ...
        self.blaze_until, self.blaze_next = -10.0, 0.0   # ... until when, and its next -2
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


def _thumb_role(hand, pid):
    """The job the hand's thumb points to (THUMB_RULE), or None."""
    if len(hand) < 6 or hand[5] is None:
        return None
    left_role, right_role = _roles(pid)
    return right_role if hand[5] == "right" else left_role


def _thumb_vote(m, a, pid):
    """m = the player's "skill" hand, a = the "main" hand (either can be None). +1: the thumbs say they are the right
    way round, -1: the wrong way round, 0: can't tell (no thumb seen clearly, or the two thumbs disagree)."""
    votes = []
    for role, h in (("skill", m), ("main", a)):
        t = None if h is None else _thumb_role(h, pid)
        if t is not None:
            votes.append(1 if t == role else -1)
    if votes and all(v > 0 for v in votes):
        return 1
    if votes and all(v < 0 for v in votes):
        return -1
    return 0


def assign_hands(result, players, now):
    """Give each detected hand to a player and a job ("skill" = left hand, "main" = right hand).
    Returns {(pid, role): (x, y, landmarks), "ignored": [...]}.
    Hands are followed from the last frame; a new hand goes to the half of the screen it is on
    (left = 1P), and with two new hands the one more to the left is the left hand."""
    hands = []   # (x, y, landmarks, label, score, which hand the thumb says)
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
            hands.append((x, y, lm, label, score, thumb_hand(lm)))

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
        th = _thumb_role(h, pid)
        if th is not None and th != role:
            d += THUMB_PENALTY                           # the thumb says it's the other hand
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
    new = sorted((hands[i] for i in range(len(hands)) if i not in best[1]),     # (hands the thumb can tell first)
                 key=lambda h: (_thumb_role(h, _side_pid(h[0])) is None, h[0]))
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
            th = _thumb_role(h, pid)
            if th is not None:                          # the thumb tells which hand it is
                role = th
            elif mates:                                 # two new hands: the left one is the left hand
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
        by_place = lh[0] > rh[0] and not (labels_agree and lh[0] - rh[0] <= HANDS_APART)
        tv = _thumb_vote(m, a, pid)                         # (the thumbs, when they can tell, win over the place)
        if young and (tv < 0 or (tv == 0 and by_place)):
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
        tv = _thumb_vote(m, a, pid)
        if tv > 0:
            bad = False                                 # the thumbs say they are right: MediaPipe's label is wrong
        pl.fix_count = pl.fix_count + 1 if bad else 0
        pl.thumb_count = pl.thumb_count + 1 if tv < 0 else 0
        if pl.fix_count >= FIX_FRAMES or pl.thumb_count >= THUMB_FIX_FRAMES:
            pl.fix_count = pl.thumb_count = 0
            pl.hands["skill"], pl.hands["main"] = pl.hands["main"], pl.hands["skill"]   # keep each hand's state
            for role, h in (("skill", a), ("main", m)):
                if h is None:
                    got.pop((pid, role), None)
                else:
                    got[(pid, role)] = h
            followed = {(q, _swap_role(r)) if q == pid else (q, r) for q, r in followed}

    # 4) learn MediaPipe's labels when a player's two hands are clearly apart the right way round
    #    (or the thumbs say which hand is which: then one hand is enough)
    def vote(label):
        before = right_label()
        HAND_LABEL_VOTES[label] += 1
        if sum(HAND_LABEL_VOTES.values()) > 40:
            for k in HAND_LABEL_VOTES:
                HAND_LABEL_VOTES[k] //= 2
        if right_label() != before and right_label() is not None:
            save_hand_label()

    for pid in players:
        m, a = got.get((pid, "skill")), got.get((pid, "main"))
        tv = _thumb_vote(m, a, pid)
        if m is not None and a is not None:
            lh, rh = (a, m) if SWAP_HANDS[pid] else (m, a)
            if tv >= 0 and (rh[0] - lh[0] > HANDS_APART or tv > 0) and rh[3] and lh[3] and rh[3] != lh[3]:
                vote(rh[3])
        elif tv > 0:                                    # one hand, its thumb seen clearly
            h = m if m is not None else a
            if h[3] and h[4] >= 0.8:
                vote(h[3] if h[5] == "right" else _other(h[3]))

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


# =========================== ARM CONTROL: the body finder (MediaPipe Pose) watches your arms ===========================
# One player per camera (two computers). Distances are in SHOULDER WIDTHS, so standing near or far is the same.
# LEFT arm:  wrist right of your left shoulder = walk right, left of it = walk left (always the same speed);
#            near the shoulder or hanging down = stand.
#            A quick flick UP (higher than a moment ago, fast, ending above the shoulder) = jump; in the air = double jump.
# RIGHT arm (the sword and all the skills):
#            a quick move DOWN = a chop; quickly RIGHT / LEFT = turn that way and slash across;
#            a very fast flick UP (ending above the shoulder) = the ranged move (WAVE / knives / fireball ...);
#            held still over the head = the quake move (QUAKE / spin / blaze ...);
#            held straight out to the right (or across the chest to the left) = DASH that way.
POSE_MODELS = {0: "pose_landmarker_lite", 1: "pose_landmarker_full", 2: "pose_landmarker_heavy"}
POSE_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/{0}/float16/latest/{0}.task"
POSE_MODEL = 1              # 0 lite (fast) / 1 full / 2 heavy (exact but slow)
STRICT_KEYS = ("slash_drop", "slash_vmin", "slash_side", "slash_side_vmin", "wave_rise",
               "wave_vmin", "fold_in", "fold_elbow", "fold_hold")


def strict_arm(strict):
    """ARM with every move made harder to set off by mistake: 判斷嚴格度 3 = as ARM is, 6 = 30 % more movement /
    speed needed (45 % at 6), from 8 one more frame to be sure; walking starts further out than it stops."""
    k = max(0.6, 1.0 + 0.15 * (float(strict) - 3.0))
    a = dict(ARM)
    for key in STRICT_KEYS:
        a[key] = ARM[key] * k
    a["fold_hold"] = ARM["fold_hold"] * k * k
    extra = 1 if k >= 1.7 else 0                                         # (from 嚴格度 8: one more frame to be sure)
    a["slash_frames"] = ARM["slash_frames"] + extra
    # (the jump is NOT made stricter: what stops false jumps is "from below the shoulder, mostly upward")
    a["strict_k"] = k
    a["walk_start"] = 1.0 + 0.6 * max(0.0, k - 1.0)
    a["walk_stop"] = 1.0 - 0.8 * max(0.0, k - 1.0)
    return a


ARM = {
    # walking (left wrist, from the left shoulder); "dead" comes from the S window's ANTI-SHAKE (3 -> 0.15)
    "dead": 0.15, "full_l": 0.6, "full_r": 0.6, "curve": 1.5, "rest": 1.2, "shift": 0.0,
    # jump: left wrist higher than its lowest point within jump_look s by jump_rise, coming up from there at
    # jump_vmin shoulder widths / s on average, ending about shoulder high (jump_over: a little below is fine)
    # walking and jumping: EXACTLY as in left_stick_test.py (the left hand's test program) - the left wrist right /
    # left of the left shoulder walks that way, the further the faster (curve); a quick flick up jumps:
    # higher than jump_look s ago by jump_rise, going up at jump_vmin, above the shoulder (jump_over), jump_frames in a row
    "walk_same": False, "analog": True,
    "jump_look": 0.2, "jump_rise": 0.35, "jump_vmin": 2.0, "jump_over": 0.0, "jump_frames": 2, "jump_still": 0.5,
    "left_test": True,      # (False: the old left-hand rules below - jump_from / jump_wide / leaps / walking hysteresis)
    "jump_from": -0.25,     # (the flick starts at least this far below the shoulder ...)
    "jump_wide": 1.4,       # (... and goes up more than sideways: sideways at most this x the rise)
    # a jump flicked up-right / up-left (the wrist also moved jump_side sideways, at least jump_slant of the rise):
    # a leap that way
    "jump_side": 0.35, "jump_slant": 0.8, "jump_late": 0.2,   # (decided up to jump_late s after the jump starts)
    # slashes (right wrist, from the right shoulder)
    "slash_look": 0.2, "slash_drop": 0.35, "slash_vmin": 2.0, "slash_from": -0.5,
    "slash_side": 0.3, "slash_side_vmin": 1.5, "slash_side_from": -1.3, "slash_frames": 2, "slash_return": 0.4,
    # ranged move: the right wrist flicked UP, faster than a normal raise, ending above the shoulder
    "wave_rise": 0.5, "wave_vmin": 3.0, "wave_top": 0.6, "wave_after_chop": 0.5,
    # quake move: the right wrist held still over the head (quake_up above the right shoulder) for quake_hold s
    "quake_up": 1.0, "quake_hold": 0.5,
    # dash: the right arm held still straight out to the right (dash_out past the right shoulder), or across the
    # chest past the left shoulder (dash_across), about shoulder high (dash_level), for dash_hold s
    "dash_out": 0.7, "dash_across": 0.9, "dash_level": 0.8, "dash_hold": 0.3,   # (easy: the arm needn't be straight)
    "dash_pose": False,     # the old dash pose (the right arm held out flat / across): off - the fold does it now
    "dash_out_slash": 1.1, "dash_across_slash": 1.4,   # (right after a slash, until the arm comes back in: straight)
    # fold: the right ELBOW out to the right (fold_elbow past the right shoulder), the forearm folded to the LEFT
    # (the wrist fold_in left of the elbow, about as high as it: fold_level), for fold_hold s = the knives (samurai)
    "fold_elbow": 0.25, "fold_in": 0.45, "fold_level": 0.6, "fold_low": -0.9, "fold_hold": 0.12, "fold_back": 0.2,
    "fold_elbow_still": 0.35,
    # HOOK (the quake slot): the right elbow up and out (hook_elbow_out past the shoulder, at least hook_elbow_up high),
    # the forearm swung DOWN fast with the elbow staying put (it moves under hook_elbow_still of the wrist's speed)
    "hook_elbow_out": 0.3, "hook_elbow_up": -0.45, "hook_elbow_still": 0.35,
    "quake_pose": False,    # the old quake pose (the hand held still over the head): off
    "hook_on": False,       # the hook down for the quake slot: off - the FLAT arm does it now (a hook is just a chop)
    # FLAT (the quake slot): the right arm held out flat to the right - the wrist flat_out past the shoulder, at most
    # flat_level above / below it, the forearm pointing out (the wrist flat_fore past the elbow) - still for flat_hold s
    "flat_on": False, "flat_out": 0.7, "flat_level": 0.5, "flat_fore": 0.25, "flat_hold": 0.3,
    # 防手抖 (steady 0..10) against slashes from a shaking hand: a swing must go shake_more x steady further, along a
    # path at least shake_straight (+0.03 x steady) straight (got there / went); from the arm held out flat: flat_swing more
    "shake_more": 0.03, "shake_straight": 0.55, "flat_swing": 0.25,   # (the elbow moving under this part of the wrist's speed: only the forearm turns)
    "hold_still": 1.5,      # (held still: the right wrist moving slower than this, shoulder widths / s)
    "smooth": 0.4, "min_vis": 0.4, "lost_hold": 0.2,
    "fast_follow": 2.5,     # the LEFT hand moving this fast (shoulder widths / s) or faster: (almost) no smoothing - the
                            # walking follows it without lag
                            # (0 = the same smoothing always, as before)
    "swap": False,          # True: left / right come out the wrong way round (a camera that mirrors the picture itself)
}
CAM_WINDOW = True           # the bottom-right window: the camera's real picture (False: the old two skeleton windows)
ARM_WINDOW_H = 0.16         # the two arm windows (bottom right corner): this part of the screen's height each
ARM_SKILLS = ("wave", "dash")   # the skills the arms can do (the HUD shows these): ranged (flick up), dash (fold left)
FOLD_SLOT = {"knight": "shield", "ninja": "shield", "mage": "shield", "samurai": "dash", "heavy": "dash"}
                                # the fold's skill: not a dash for everyone - the knight's weapon guard (shield / parry /
                                # flame aura / ice wall / mirror), the ninja's decoy log, the mage's ward; the samurai's
                                # knives, the heavy's grab-and-throw


def arm_slots(p_or_cls):
    """The two arm skills' slots for this player (or class): (flick up, fold left)."""
    cls = p_or_cls if isinstance(p_or_cls, str) else getattr(p_or_cls, "cls", "knight")
    return ("wave", FOLD_SLOT.get(cls, "dash"))
                                # (the quake slot has no arm move: the arm held out flat was dropped)
ARM_WALK_SPEED = 3.0        # arm control: full-speed walking, units per second (the map is 11 wide: ~3.7 s across;
                            # the ninja x1.5, the heavy x0.7). The S window's 走路速度 changes it (1P's computer decides)
ARM_WALK_AHEAD = 0.12       # each arm look walks this long (seconds) at the arm's speed, until the next look
ARM_SLASH_BUFFER = 0.3      # a slash a moment before the sword is ready: it swings as soon as it is
ARM_EVENT_KEEP = 0.8        # 2P sends each move again for this long (a lost message can't lose it; ids: never twice)
POSE_VIEW = (0, 11, 12, 13, 14, 15, 16, 23, 24)   # the points drawn in the arm windows
POSE_BONES = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24))


def ensure_pose_model(kind=POSE_MODEL) -> Path:
    name = POSE_MODELS.get(kind, POSE_MODELS[1])
    path = Path(tempfile.gettempdir()) / f"mediapipe_{name}.task"
    if not path.exists():
        print("Downloading the body tracking model...")
        try:
            urlretrieve(POSE_URL.format(name), path)
        except Exception as exc:
            path.unlink(missing_ok=True)
            raise RuntimeError("Could not download the body model. Check your internet connection.") from exc
    return path


class ArmControl:
    """This computer's player's arms -> {"v": walking -1..1, "ev": [[id, move, arg], ...]} for Game.handle_arms.
    update() takes one body-finder result (landmarks of the camera picture as it comes, NOT mirrored)."""

    def __init__(self):
        self.l = self.r = None          # wrists from their shoulders (smoothed), shoulder widths, as in a mirror (+x right, +y up)
        self.bx = None                  # the middle of the shoulders, in shoulder widths
        self.sw = None
        self.lvy = self.lvx = self.rvy = self.rvx = self.bvx = 0.0
        self.hist = deque()             # (t, lx, ly, rx, ry, bx)
        self.value, self.held, self.rising = 0.0, 0.0, False
        self.l_armed = self.r_armed = self.dash_armed = self.quake_armed = True
        self.l_count, self.r_count, self.r_kind = 0, 0, None
        self.quake_since = None
        self.dash_since, self.dash_way = None, 0
        self.wave_armed = True
        self.last_slash, self.last_kind, self.last_chop = -10.0, None, -10.0
        self.events = []                # [id, move, arg, time]
        self.next_id = 0
        self.run = random.randint(1, 10 ** 9)   # (a restarted game counts its moves from 0 again under a new run)
        self.seen = self.l_ok = self.r_ok = False
        self.last_l = self.last_r = self.last_body = -10.0
        self.t = None
        self.view, self.view_time = None, -10.0
        self.info = {}                  # (numbers for the H screen)

    def _leap_way(self, L, a, sens):
        """The jump flick so far: up-right (+1), up-left (-1) or straight up (0)."""
        jf = getattr(self, "jump_from", None)
        if not jf:
            return 0
        dx, rise = L[0] - jf[1], L[1] - jf[2]
        if abs(dx) >= a["jump_side"] / sens and abs(dx) >= a["jump_slant"] * max(rise, 0.0):
            return 1 if dx > 0 else -1
        return 0

    def _event(self, move, arg, now):
        self.next_id += 1
        self.events.append([self.next_id, move, arg, now])

    def output(self, now):
        self.events = [e for e in self.events if now - e[3] <= ARM_EVENT_KEEP]
        return {"v": round(self.value, 3), "ev": [e[:3] for e in self.events], "run": self.run}

    def update(self, lm, now, sens=1.0, dead=None, steady=0.0, strict=3.0):
        """steady 0..10 (the S window's 防手抖): held poses (arm out flat ...) put up with a shaking hand - a calmer
        copy of the hand is checked, it may move more and still count as held, and a moment's wobble out of the
        pose doesn't start the count again."""
        a = strict_arm(strict)                                           # (判斷嚴格度: every move needs more)
        self.steady = max(0.0, float(steady))
        sens = max(0.2, sens)
        dt = (now - self.t) if self.t is not None else 1 / 30
        dt = max(1e-3, min(0.2, dt))
        self.t = now
        vis = (lambda i: getattr(lm[i], "visibility", 1.0)) if lm is not None else None
        LS, RS, LW, RW = (12, 11, 16, 15) if a["swap"] else (11, 12, 15, 16)
        RE = 13 if a["swap"] else 14                                     # (the right elbow)
        self.seen = lm is not None and min(vis(LS), vis(RS)) >= a["min_vis"]
        if not self.seen:
            if now - self.last_body > a["lost_hold"]:
                self.l = self.r = self.bx = None
                self.value = self.held = 0.0
                self.hist.clear()
            return self.output(now)
        if now - self.last_body > a["lost_hold"]:                       # (back after a long time: start afresh)
            self.l = self.r = self.bx = None
            self.hist.clear()
        self.last_body = now
        X = (lambda i: lm[i].x) if a["swap"] else (lambda i: 1.0 - lm[i].x)   # (as in a mirror)
        Y = lambda i: -lm[i].y
        sw = max(0.03, math.hypot(X(LS) - X(RS), Y(LS) - Y(RS)))
        self.sw = sw if self.sw is None else 0.8 * self.sw + 0.2 * sw
        k = a["smooth"]

        def ease(old, new, speed=0.0):
            """Smooth the hand: fully when it is (nearly) still - no jitter; hardly at all when it really moves
            fast one way (speed: its smoothed speed, so shaking doesn't count) - no lag."""
            if old is None:
                return new
            kk = k
            if a["fast_follow"] > 0:
                kk = k * max(0.15, min(1.0, 1.0 - speed / a["fast_follow"]))
            return tuple(kk * o + (1 - kk) * n for o, n in zip(old, new))
        self.view = [(X(i), -Y(i)) for i in POSE_VIEW]
        self.view_time = now
        bx = ((X(LS) + X(RS)) / 2) / self.sw
        old_b = self.bx
        self.bx = bx if self.bx is None else k * self.bx + (1 - k) * bx
        self.bvx = 0.5 * self.bvx + 0.5 * ((self.bx - old_b) / dt if old_b is not None else 0.0)
        self.l_ok = vis(LW) >= a["min_vis"]
        self.r_ok = vis(RW) >= a["min_vis"]
        if self.l_ok:
            old = self.l
            raw_l = ((X(LW) - X(LS)) / sw, (Y(LW) - Y(LS)) / sw)
            if a["left_test"]:
                self.l = ease(self.l, raw_l)                             # (as left_stick_test: plain smoothing)
            else:
                fast_x = ease(self.l, raw_l, abs(self.lvx))[0]          # (sideways - the walking: follows at once ...
                self.l = (fast_x, ease(self.l, raw_l)[1])                #  up / down - the jump: steady, no false jumps)
            self.lvy = 0.5 * self.lvy + 0.5 * ((self.l[1] - old[1]) / dt if old else 0.0)
            self.lvx = 0.5 * self.lvx + 0.5 * ((self.l[0] - old[0]) / dt if old else 0.0)
            self.last_l = now
        elif now - self.last_l > a["lost_hold"]:
            self.l, self.lvy, self.lvx = None, 0.0, 0.0
        if self.r_ok:
            old = self.r
            self.r = ease(self.r, ((X(RW) - X(RS)) / sw, (Y(RW) - Y(RS)) / sw))   # (right hand: steady smoothing -
                                                                         #  the slashes are tuned to it)
            self.rvy = 0.5 * self.rvy + 0.5 * ((self.r[1] - old[1]) / dt if old else 0.0)
            self.rvx = 0.5 * self.rvx + 0.5 * ((self.r[0] - old[0]) / dt if old else 0.0)
            self.last_r = now
        elif now - self.last_r > a["lost_hold"]:
            self.r, self.rvy, self.rvx = None, 0.0, 0.0
        if vis(RE) >= a["min_vis"]:                                     # the right elbow (for the fold)
            old = getattr(self, "re", None)
            self.re = ease(old, ((X(RE) - X(RS)) / sw, (Y(RE) - Y(RS)) / sw))
            self.revx = 0.5 * getattr(self, "revx", 0.0) + 0.5 * ((self.re[0] - old[0]) / dt if old else 0.0)
            self.revy = 0.5 * getattr(self, "revy", 0.0) + 0.5 * ((self.re[1] - old[1]) / dt if old else 0.0)
        elif now - self.last_r > a["lost_hold"]:
            self.re = None
        L, R = self.l, self.r
        self.hist.append((now, L[0] if L else None, L[1] if L else None, R[0] if R else None, R[1] if R else None, self.bx))
        while len(self.hist) > 1 and self.hist[1][0] <= now - 0.6:
            self.hist.popleft()

        def window(col, look):
            return [h[col] for h in self.hist if h[0] >= now - look - 1e-6 and h[col] is not None]

        def straightness(look):
            """The right hand's path a moment ago: how far it got / how far it went (1 = a clean swing one way,
            near 0 = shaking back and forth on the spot)."""
            pts = [(h[3], h[4]) for h in self.hist if h[0] >= now - look - 1e-6 and h[3] is not None]
            if len(pts) < 3:
                return 1.0
            path = sum(math.hypot(b[0] - a_[0], b[1] - a_[1]) for a_, b in zip(pts, pts[1:]))
            return math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) / path if path > 1e-6 else 1.0

        def rise_of(col, look):
            """How much higher than its lowest point a moment ago, and how fast it came up from there (on average:
            steady at any camera speed)."""
            pts = [(h[0], h[col]) for h in self.hist if h[0] >= now - look - 1e-6 and h[col] is not None]
            if len(pts) < 2:
                return 0.0, 0.0
            t_low, y_low = min(pts, key=lambda q: q[1])
            up = pts[-1][1] - y_low
            return up, (up / (now - t_low) if now - t_low > 1e-3 else 0.0)

        # ---- LEFT arm: walking and jumping ----
        v = 0.0
        resting = False
        if L is not None and a["left_test"]:                            # ===== as left_stick_test.py =====
            off = L[0] - a["shift"]
            resting = L[1] < -a["rest"]
            d = a["dead"]
            if not resting and abs(off) > d:
                full = a["full_l"] if off < 0 else a["full_r"]
                f = min(1.0, (abs(off) - d) / max(1e-6, full - d))
                f = f ** a["curve"] if a["analog"] else 1.0
                v = math.copysign(f, off)
            past = [h for h in self.hist if h[2] is not None]            # the wrist's height jump_look s ago
            y0 = past[0][2] if past else L[1]
            for h in past:
                if h[0] <= now - a["jump_look"] + 1e-9:
                    y0 = h[2]
            rise = L[1] - y0
            above = L[1] >= a["jump_over"]
            high = rise >= a["jump_rise"] and self.lvy >= a["jump_vmin"] and above
            if self.lvy < a["jump_vmin"] * 0.3:                          # (the hand stopped going up: can jump again)
                self.l_armed = True
            self.l_count = self.l_count + 1 if (high and self.l_armed) else 0
            if self.l_count >= a["jump_frames"]:
                self.jump_way = 0
                self._event("jump", 0, now)                              # (walking while flicking = jumping that way)
                self.l_armed, self.l_count = False, 0
            self.rising = a["jump_still"] > 0 and self.lvy > a["jump_vmin"] * a["jump_still"]
            self.info.update(rise=rise, lvy=self.lvy, above=above)
        elif L is not None:
            off = L[0] - a["shift"]
            resting = L[1] < -a["rest"]
            d = (a["dead"] if dead is None else dead) * a["strict_k"]
            walking = getattr(self, "walk_dir", 0)                       # (strict: start a bit further out than you
            if walking and abs(off) < d * a["walk_stop"] or resting:     #  stop - no flicking on and off at the edge)
                walking = 0
            if not walking and abs(off) > d * a["walk_start"]:
                walking = 1 if off > 0 else -1
            if walking and (off > 0) != (walking > 0):
                walking = 0
            self.walk_dir = walking
            if not resting and walking:
                if a["walk_same"]:                                       # out of the stand zone: always full speed
                    v = math.copysign(1.0, off)
                else:                                                    # (the further out, the faster)
                    full = (a["full_l"] if off < 0 else a["full_r"]) / sens
                    f = min(1.0, (abs(off) - d) / max(1e-6, full - d)) ** a["curve"]
                    v = math.copysign(f, off)
            rise, speed = rise_of(2, a["jump_look"])
            lows = [h for h in self.hist if h[0] >= now - a["jump_look"] - 1e-6 and h[2] is not None and h[1] is not None]
            low = min(lows, key=lambda h: h[2]) if lows else (now, L[0], L[1])
            high = (rise >= a["jump_rise"] / sens and speed >= a["jump_vmin"] / sens and L[1] >= a["jump_over"]
                    and low[2] <= a["jump_from"]                         # (from below the shoulder, up past it ...
                    and abs(L[0] - low[1]) <= a["jump_wide"] * rise + 0.1)   #  mostly upward - not a wave about)
            if self.lvy < a["jump_vmin"] * 0.3 / sens and rise < a["jump_rise"] * 0.5 / sens:
                self.l_armed = True                                      # (stopped going up: can jump again)
            self.l_count = self.l_count + 1 if (high and self.l_armed) else 0
            if self.l_count >= a["jump_frames"]:
                pts = [h for h in self.hist if h[0] >= now - a["jump_look"] - 1e-6 and h[2] is not None and h[1] is not None]
                low = min(pts, key=lambda h: h[2]) if pts else (now, L[0], L[1])
                self.jump_from = (now, low[1], low[2])                   # (where the flick started: for the slant)
                way = self._leap_way(L, a, sens)
                self.jump_way = way
                self._event("jump", way, now)
                self.l_armed, self.l_count = False, 0
            jf = getattr(self, "jump_from", None)                        # the flick going on slanted: leap after all
            if jf and now - jf[0] <= a["jump_late"] and not getattr(self, "jump_way", 0):
                way = self._leap_way(L, a, sens)
                if way:
                    self.jump_way = way
                    self._event("leap", way, now)
            self.rising = a["jump_still"] > 0 and self.lvy > a["jump_vmin"] * a["jump_still"] / sens
            self.info.update(rise=rise, lvy=speed, above=L[1] >= a["jump_over"])
        if self.rising:                                                  # (flicking up to jump: keep going that way)
            v = self.held
        else:
            self.held = v
        self.value = v
        self.info.update(v=v, rest=resting)
        # ---- RIGHT arm: the sword and all the skills ----
        if R is not None:
            ys, xs = window(4, a["slash_look"]), window(3, a["slash_look"])
            top = max(ys) if ys else R[1]
            drop = top - R[1]
            right_by = R[0] - min(xs) if xs else 0.0
            left_by = max(xs) - R[0] if xs else 0.0
            side = right_by if right_by >= left_by else -left_by
            up, up_speed = rise_of(4, a["slash_look"])
            want = []
            st = getattr(self, "steady", 0.0)                            # 防手抖: a shaking hand is no swing -
            if st > 0:                                                   # bigger moves, in one clean direction
                drop -= a["shake_more"] * st
                side = math.copysign(max(0.0, abs(side) - a["shake_more"] * st), side)
                if straightness(a["slash_look"] + 0.1) < min(0.85, a["shake_straight"] + 0.03 * st):
                    drop, side = 0.0, 0.0
                Rc = getattr(self, "r_calm", None)                       # arm held out flat: a real swing is big
                if Rc is not None and Rc[0] >= a["flat_out"] * 0.8 and abs(Rc[1]) <= a["flat_level"] + 0.1:
                    drop -= a["flat_swing"]
                    side = math.copysign(max(0.0, abs(side) - a["flat_swing"]), side)
            if top >= a["slash_from"] and drop >= a["slash_drop"] / sens and -self.rvy >= a["slash_vmin"] / sens:
                E = getattr(self, "re", None)                            # the elbow held up and out, only the forearm
                hook = (a["hook_on"] and E is not None and E[0] >= a["hook_elbow_out"] / sens and E[1] >= a["hook_elbow_up"]
                        and abs(getattr(self, "revy", 0.0)) < a["hook_elbow_still"] * abs(self.rvy))   # down: a HOOK
                want.append((drop * sens / a["slash_drop"], "hook" if hook else "down"))
            if top >= a["slash_side_from"] and abs(side) >= a["slash_side"] / sens and abs(self.rvx) >= a["slash_side_vmin"] / sens:
                way = "right" if side > 0 and self.rvx > 0 else "left" if side < 0 and self.rvx < 0 else None
                E = getattr(self, "re", None)                            # the elbow held out, only the forearm turning:
                if (way and E is not None and E[0] >= a["fold_elbow"] / sens     # folding (or unfolding), not a slash
                        and abs(getattr(self, "revx", 0.0)) < a["fold_elbow_still"] * abs(self.rvx)):
                    way = None
                if way:
                    want.append((abs(side) * sens / a["slash_side"], way))
            if up < a["wave_rise"] * 0.5 / sens:
                self.wave_armed = True                                   # (the flick is over: can do it again)
            if (up >= a["wave_rise"] / sens and up_speed >= a["wave_vmin"] / sens and R[1] >= a["wave_top"]
                    and now - self.last_chop >= a["wave_after_chop"] and self.wave_armed):
                want.append((up * sens / a["wave_rise"], "wave"))
            kind = max(want)[1] if want else None
            back = {"right": "left", "left": "right"}.get(self.last_kind)
            if kind is not None and kind == back and now - self.last_slash < a["slash_return"]:
                kind = None                                              # (the hand coming back after a side slash)
            if abs(self.rvy) < a["slash_vmin"] * 0.3 / sens and abs(self.rvx) < a["slash_side_vmin"] * 0.3 / sens:
                self.r_armed = True
            if kind is not None and self.r_armed and kind == self.r_kind:
                self.r_count += 1
            else:
                self.r_count = 1 if (kind is not None and self.r_armed) else 0
            self.r_kind = kind
            if self.r_count >= a["slash_frames"]:
                if kind == "wave":
                    self._event("wave", 0, now)
                    self.quake_armed = self.wave_armed = False           # (the hand up after a wave: not a quake)
                elif kind == "hook":                                     # the forearm hooked down: the QUAKE slot
                    self._event("quake", 0, now)
                    self.last_chop = now
                else:
                    self._event("slash", kind, now)
                    self.last_slash, self.last_kind = now, kind
                    self.dash_after_slash = True                         # (a slash's arm stays out: not a dash yet)
                    if kind == "down":
                        self.last_chop = now
                self.r_armed, self.r_count = False, 0
            # held poses (the hand kept still): over the head = QUAKE; straight out to a side = DASH that way
            still = math.hypot(self.rvx, self.rvy) <= a["hold_still"] / sens
            over = R[1] >= a["quake_up"] / sens
            if R[1] < a["quake_up"] * 0.5:
                self.quake_armed = True                                  # (brought down: can do it again)
            if over and still and self.quake_armed and a["quake_pose"]:
                self.quake_since = self.quake_since if self.quake_since is not None else now
                if now - self.quake_since >= a["quake_hold"]:
                    self._event("quake", 0, now)
                    self.quake_armed, self.quake_since = False, None
            else:
                self.quake_since = None
            E = getattr(self, "re", None)                                # FLAT: the arm held out flat to the right
            st = self.steady                                             # (防手抖: a calmer hand, more leeway)
            kk = min(0.9, a["smooth"] + 0.05 * st)
            Rs = getattr(self, "r_calm", None)
            Rs = R if Rs is None else (kk * Rs[0] + (1 - kk) * R[0], kk * Rs[1] + (1 - kk) * R[1])
            self.r_calm = Rs
            calm = still or math.hypot(self.rvx, self.rvy) <= a["hold_still"] * (1.0 + 0.25 * st) / sens
            after = getattr(self, "dash_after_slash", False)            # (just slashed: only a really straight arm)
            flat = (a["flat_on"] and Rs[0] >= (a["dash_out_slash"] if after else a["flat_out"]) / sens
                    and abs(Rs[1]) <= a["flat_level"] + 0.04 * st and (E is None or Rs[0] - E[0] >= a["flat_fore"])
                    and R[0] >= a["flat_out"] * 0.75 / sens and abs(R[1]) <= a["flat_level"] + 0.3)   # (the hand IS there now)
            if Rs[0] < a["flat_out"] * 0.5:
                self.flat_armed = True                                   # (brought back in: can do it again)
            if flat and calm and getattr(self, "flat_armed", True):
                self.flat_since = getattr(self, "flat_since", None) or now
                self.flat_seen = now
                if now - self.flat_since >= a["flat_hold"]:
                    self._event("quake", 0, now)
                    self.flat_armed, self.flat_since = False, None
            elif now - getattr(self, "flat_seen", -10.0) > 0.03 * st:    # (a wobble shorter than this: keep counting)
                self.flat_since = None
            way = 0
            out_need = (a["dash_out_slash"] if after else a["dash_out"]) / sens
            across_need = (a["dash_across_slash"] if after else a["dash_across"]) / sens
            if abs(R[1]) <= a["dash_level"]:
                if R[0] >= out_need:
                    way = 1                                              # out to the right
                elif R[0] <= -across_need:
                    way = -1                                             # across the chest, to the left shoulder
            if way == 0 and abs(R[0]) < a["dash_out"] * 0.5:
                self.dash_armed = True                                   # (brought back in: can do it again)
                self.dash_after_slash = False
            if way and still and self.dash_armed and a["dash_pose"]:
                if self.dash_since is None or self.dash_way != way:
                    self.dash_since, self.dash_way = now, way
                if now - self.dash_since >= a["dash_hold"]:
                    self._event("dash", way, now)
                    self.dash_armed, self.dash_since = False, None
                    self.dash_after_slash = False
            else:
                self.dash_since = None
            E = getattr(self, "re", None)                                # FOLD: elbow out right, forearm folded left
            folded = (E is not None and E[0] >= a["fold_elbow"] / sens and E[0] - R[0] >= a["fold_in"] / sens
                      and abs(R[1] - E[1]) <= a["fold_level"] and R[1] >= a["fold_low"] and E[1] >= a["fold_low"])
            if E is None or E[0] - R[0] < a["fold_back"]:
                self.fold_armed = True                                   # (unfolded: can do it again)
            if folded and getattr(self, "fold_armed", True):
                self.fold_since = getattr(self, "fold_since", None) or now
                if now - self.fold_since >= a["fold_hold"]:
                    self._event("fold", 0, now)
                    self.fold_armed, self.fold_since = False, None
            else:
                self.fold_since = None
            self.info.update(drop=drop, side=side, up=up, rx=R[0], ry=R[1])
        return self.output(now)


class Game:
    def __init__(self, width, height, map_id=0):
        self.w, self.h = width, height
        self.scale = height / 480                           # size of text and the HUD
        self.ground_y = int(height * .82)                   # the floor (pixels)
        # 1 unit in pixels: the whole MAP_W x MAP_H map fits between the floor and the HUD at the top
        self.U = min(width / (MAP_W + 0.6), height * 0.52 / MAP_H)   # (the arm windows are in the bottom right corner)
        self.map_left = (width - MAP_W * self.U) / 2
        self.fig = PLAYER_H * self.U / 212.0                # the stick figure is drawn 212 "figure pixels" tall
        self.p1 = Player(1, +1, P1_ACCENT, MAP_W * .28)     # positions are in units: 0 .. MAP_W
        self.p2 = Player(2, -1, P2_ACCENT, MAP_W * .72)
        self.players = {1: self.p1, 2: self.p2}
        self.floaters = []
        self.waves = []                 # sword waves flying across the screen
        self.spells = []                # mage METEOR / CHAIN strikes waiting to land
        self.winner = None
        self.set_map(map_id)

    def set_map(self, map_id):
        """Use map 0..3 (MAPS) and start a new fight on it."""
        self.map_id = map_id % len(MAPS)
        m = MAPS[self.map_id]
        self.terrain = []
        for row in list(m["terrain"]) + (list(m.get("levels", ())) if LEVELS else []):
            k, x0, x1, top = row[:4]
            t = {"kind": k, "x0": x0, "x1": x1, "top": top,
                 "bottom": top - PLATFORM_T if k == "platform" else 0.0}           # (solid from bottom to top)
            if len(row) > 4:                                              # a moving platform: where it starts, how it moves
                t["move"], t["lift_base"], t["base_x"] = row[4], top, (x0, x1)
            self.terrain.append(t)
        self.p1.start_x, self.p2.start_x = m["start"]
        self.reset()

    def support(self, x, y, step=0.0):
        """Height of the highest surface under a player at x (1 unit wide) whose feet are at height y.
        Surfaces up to `step` above the feet count too (walking up a small step)."""
        best = 0.0
        for t in self.terrain:
            half = FOOT_W / 2 if t["kind"] == "platform" else PLAYER_W / 2   # (a platform: your feet must be on it)
            if t["kind"] == "lava" or not (t["x0"] < x + half - 1e-6 and t["x1"] > x - half + 1e-6):
                continue
            if t["top"] <= y + step + 1e-6 and t["top"] > best:
                best = t["top"]
        return best

    def ceiling(self, x, y, h, platforms=True, base=None):
        """Where a head stops: the lowest solid bottom above a body at x whose feet are at y and is h tall
        (the top of the map, MAP_H, if nothing is there). A platform stops a jump only when it is all above the
        head; if the head is already in it (a low platform at head height) the jump goes up through it and you can
        land on top. platforms=False: only blocks (for "is there room to stand up here")."""
        best = MAP_H
        half = PLAYER_W / 2
        for t in self.terrain:
            if t["kind"] == "lava" or not (t["x0"] < x + half - 1e-6 and t["x1"] > x - half + 1e-6):
                continue
            if t["kind"] == "platform":
                if not PLATFORMS_SOLID or not platforms:
                    continue                                            # (platforms: jump up through them)
                if not (t["x0"] < x + FOOT_W / 2 - 1e-6 and t["x1"] > x - FOOT_W / 2 + 1e-6):
                    continue                                            # (only one right over you: not at a shoulder)
                need = y + h if base is None else max(y + h, base + PLATFORM_PASS)
                if t["bottom"] >= need - 1e-6 and t["bottom"] < best:  # (base: the surface you're over - a platform
                    best = t["bottom"]                                  #  less than PLATFORM_PASS above it: up through)
                continue
            if t["bottom"] >= y + h - 1e-6 and t["bottom"] < best:
                best = t["bottom"]
        return best

    def wall_side(self, p):
        """In the air next to a wall: -1 = a wall on the left, +1 = on the right, 0 = none (WALL_NEAR)."""
        if p.on_ground:
            return 0
        half = PLAYER_W / 2
        if p.x - half <= WALL_NEAR:
            return -1                                                    # the map's left end
        if p.x + half >= MAP_W - WALL_NEAR:
            return 1                                                     # the map's right end
        y, h = p.ground + p.jump_offset, p.body_h
        for t in self.terrain:
            if t["kind"] in ("lava", "platform") or t["top"] <= y + 0.4 or t["bottom"] >= y + h - 1e-6:
                continue                                                 # (a low step is no wall to kick off)
            if 0 <= t["x0"] - (p.x + half) <= WALL_NEAR:
                return 1                                                 # a block's left side, on your right
            if 0 <= (p.x - half) - t["x1"] <= WALL_NEAR:
                return -1
        return 0

    def wall_stop(self, p, old_x):
        """Solid things stop you from the side (unless you are above or below them, or it's a small step)."""
        y = p.ground + p.jump_offset
        lim = STEP_UP if p.on_ground else 0.0
        half = PLAYER_W / 2
        h = p.body_h
        for t in self.terrain:
            if t["kind"] == "lava" or t["top"] <= y + lim + 1e-6 or t["bottom"] >= y + h - 1e-6:
                continue                                                # under the feet / a small step / over the head
            if t["kind"] == "platform":
                continue                                                # (platforms have no sides: walk under / into them)
            if old_x + half <= t["x0"] + 1e-6 and p.x + half > t["x0"]:       # walked right into its left side
                p.x = t["x0"] - half
            elif old_x - half >= t["x1"] - 1e-6 and p.x - half < t["x1"]:     # walked left into its right side
                p.x = t["x1"] + half

    def in_lava(self, p):
        return p.on_ground and p.ground == 0.0 and any(
            t["kind"] == "lava" and t["x0"] < p.x < t["x1"] for t in self.terrain)

    def lava_hop(self, p, now):
        """Burned by lava: hop up and out toward the nearer edge of the pool (nobody stays stuck in lava)."""
        for t in self.terrain:
            if t["kind"] == "lava" and t["x0"] < p.x < t["x1"]:
                p.hop_dir = -1 if p.x - t["x0"] < t["x1"] - p.x else 1
                p.hop_until = now + LAVA_HOP_TIME
                p.jump_vy = max(p.jump_vy, LAVA_HOP_SPEED)
                p.crouching = False
                p.walk_left = 0.0                                        # (the walk still waiting doesn't pull you back in)
                return

    def opponent(self, p):
        return self.p2 if p is self.p1 else self.p1

    def reset(self):
        for p in self.players.values():
            p.reset()
        self.terrain = [t for t in self.terrain if t["kind"] != "ice"]   # (ice walls from the last fight)
        for t in self.terrain:
            if "move" in t:                                               # moving platforms start where they start
                place_mover(t, 0.0)
        self.trap_t0 = None             # the trap clock starts with the fight (the first update)
        self.trap_hits = set()          # ((trap, its number), pid): each one hurts a player once
        self.pad_kick = [-10.0] * len(MAPS[self.map_id].get("traps", {}).get("pads", ()))   # when each pad last threw someone up
        self.pad_charge = [0.0] * len(self.pad_kick)                     # how full each pad is (0..1: someone stands on it)
        self.rock_plan = {}             # falling rocks: where each batch lands (picked when its shadows show)
        self.wind_v = 0.0               # the wind's push now (units / s)
        self._trap_prev = None
        self.floaters.clear()
        self.waves.clear()
        self.spells = []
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
    def handle_arms(self, p, inp, now):
        """ARM CONTROL: one look at a player's arms (ArmControl.output(): from this computer, or sent by 2P).
        "v": walking -1..1; "ev": moves [id, move, arg] - each id is done once (2P sends them a few times)."""
        p.arm_seen = now
        v = float(inp.get("v", 0.0)) if self.winner is None else 0.0
        p.arm_v = v                                                      # (a fold dashes the way you walk)
        top = min(WALK_MAX_SPEED, getattr(self, "arm_walk", ARM_WALK_SPEED))   # (S window: walk speed)
        p.walk_rate = abs(v) * top
        p.walk_left = v * top * ARM_WALK_AHEAD                           # (walks until the next look; then stops)
        if inp.get("run") != getattr(p, "arm_run", None):                 # (another camera run: its moves count from 0)
            p.arm_run, p.arm_last_id = inp.get("run"), 0
        last = getattr(p, "arm_last_id", 0)
        for ev in inp.get("ev", ()):
            try:
                eid, move, arg = int(ev[0]), ev[1], ev[2]
            except (TypeError, ValueError, IndexError):
                continue
            if eid <= last:                                              # (done already)
                continue
            last = eid
            self.arm_move(p, move, arg, now)
        p.arm_last_id = last
        buf = getattr(p, "arm_buffer", None)                             # a slash waiting for the sword to be ready
        if buf is not None:
            if now - buf[0] > 0.5:
                p.arm_buffer = None
            elif now >= buf[0] and now - p.attack_started > weapon_of(p)["gap"]:
                p.arm_buffer = None
                self.arm_slash(p, buf[1], now)

    def arm_move(self, p, move, arg, now):
        """One arm move: "jump", "slash" (arg "down" / "right" / "left"), "wave", "quake", "dash" (arg +1 / -1),
        "fold" (the right forearm folded left: the knives, thrown the way you face)."""
        if self.winner is not None:
            return
        if move == "jump":
            jumped = False
            side = self.wall_side(p)
            if side and now - getattr(p, "wall_jump_at", -10.0) >= WALL_JUMP_GAP and not p.slam:   # WALL JUMP
                p.jump_vy = JUMP_RISE_SPEED
                p.air_jump_at = p.wall_jump_at = now
                p.air_jumps = AIR_JUMPS                                  # (the double jump is back)
                p.leap_dir, p.leap_at, p.leap_speed = -side, now, WALL_LEAP_SPEED
                p.facing = p.face_dir = -side
                p.face_until = now + 0.3
                p.action = ("WALL JUMP", now)
                return
            if p.on_ground:
                p.jump_vy = JUMP_RISE_SPEED
                p.jump_at = now
                p.action = ("JUMP", now)
                jumped = True
            elif p.air_jumps > 0 and not p.slam:                         # in the air: the double jump
                p.jump_vy = JUMP_RISE_SPEED
                p.air_jump_at = now
                p.action = ("DOUBLE JUMP" if p.air_jumps == AIR_JUMPS else "TRIPLE JUMP", now)
                p.air_jumps -= 1
                jumped = True
            if jumped and (arg or p.action[0] == "JUMP"):              # (a straight double jump keeps any carry)
                p.leap_dir = 1 if arg and arg > 0 else -1 if arg and arg < 0 else 0   # up-right / up-left: a leap
                p.leap_at, p.leap_speed = now, LEAP_SPEED
        elif move == "leap":                                             # the jump flick turned out slanted
            if now - getattr(p, "leap_at", -10.0) < 0.35 and not getattr(p, "leap_dir", 0):
                p.leap_dir = 1 if arg > 0 else -1
        elif move == "slash":
            if arg in ("right", "left"):                                 # turn that way for the swing
                p.face_dir = 1 if arg == "right" else -1
                p.face_until = now + max(0.35, weapon_of(p)["gap"])
                p.facing = p.face_dir
            wait = weapon_of(p)["gap"] - (now - p.attack_started)
            if wait <= 0:
                self.arm_slash(p, arg, now)
            elif wait <= ARM_SLASH_BUFFER:
                p.arm_buffer = (now + wait, arg)                         # (a moment early: as soon as it's ready)
        elif move == "wave":
            self.use_skill(p, "wave", p.facing, now)
        elif move == "quake":
            self.use_skill(p, "quake", 0, now)
        elif move == "dash":
            if move_of(p, "dash") in PROJECTILES:                        # (knives: the fold throws them, not this)
                return
            self.use_skill(p, "dash", 1 if arg > 0 else -1, now)
        elif move == "fold":                                             # right forearm folded left: the arm skill
            slot = arm_slots(p)[1]
            if slot != "dash":                                           # (a guard: the weapon's / decoy / ward)
                self.use_skill(p, slot, p.facing, now)
                return
            if move_of(p, "dash") in PROJECTILES:
                self.use_skill(p, "dash", p.facing, now)                 # (knives: at the one you face)
            else:
                v = getattr(p, "arm_v", 0.0)                             # (a dash: the way you walk; standing: forward)
                self.use_skill(p, "dash", (1 if v > 0 else -1) if abs(v) > 0.05 else p.facing, now)

    def arm_slash(self, p, arg, now):
        if arg in ("right", "left"):
            p.facing = p.face_dir = 1 if arg == "right" else -1
            p.face_until = max(getattr(p, "face_until", 0.0), now + max(0.35, weapon_of(p)["gap"]))
        self.do_slash(p, now)                                            # (in the air: a jump slash)
        p.action = ({"jump": "JUMP SLASH", "low": "LOW SLASH"}.get(p.attack_kind, "SLASH"), now)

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

        if MOVE_FOLLOW and FOLLOW_MODE == "move":           # the fighter moves as the hand moves (like a mouse)
            half = PLAYER_W / 2
            lo, hi = HAND_AREAS.get(p.pid, (0.0, 1.0))
            if hs.prev_wrist is None or now - hs.last_time > 0.5 or p.follow_target is None:
                hs.walk_anchor = hs.follow_raw = w[0]       # (hand found again: go on from where the fighter is)
                p.follow_target = p.x
            else:
                d = w[0] - hs.prev_wrist[0]
                if abs(d) <= FOLLOW_JUMP:                   # (a bigger jump: the camera lost / mixed up the hand)
                    hs.follow_raw += d
                gap = hs.follow_raw - hs.walk_anchor        # smooth: trembling eased a lot, real moves go through
                if abs(gap) > FOLLOW_STILL:
                    step = gap * min(1.0, max(0.35, abs(gap) / 0.03))
                    hs.walk_anchor += step
                    p.follow_target += step / max(1e-6, hi - lo) * MAP_W * FOLLOW_SPAN
            if p.follow_shift:                              # (a dash / blink / throw moved the fighter: so does the goal)
                p.follow_target += p.follow_shift
                p.follow_shift = 0.0
            stuck = abs(p.x - p.follow_last_x) < 1e-4 and abs(p.follow_target - p.x) > 0.05 and now >= p.dash_until
            p.follow_last_x = p.x
            if stuck:                                       # (a wall / stone stops it: the goal doesn't run on past)
                p.follow_target = min(p.x + FOLLOW_LEAD, max(p.x - FOLLOW_LEAD, p.follow_target))
            p.follow_target = min(MAP_W - half, max(half, p.follow_target))
            p.walk_left = p.follow_target - p.x
            p.walk_rate = WALK_MAX_SPEED
        elif MOVE_FOLLOW:                                   # "place": the fighter goes where the hand is
            if hs.walk_anchor is None or (hs.prev_wrist is not None and abs(w[0] - hs.prev_wrist[0]) > WALK_GLITCH
                                          and now - hs.last_time <= SWIPE_MAX_SECONDS):
                hs.walk_anchor = w[0]
            # anti-shake: a move bigger than WALK_DEADZONE goes straight to the hand (no lag behind it); a smaller
            # one (the hand trembling) is only eased toward, so the fighter doesn't tremble
            if abs(w[0] - hs.walk_anchor) > p.walk_deadzone:
                hs.walk_anchor = w[0]
            else:
                hs.walk_anchor += (w[0] - hs.walk_anchor) * 0.15
            lo, hi = HAND_AREAS.get(p.pid, (0.0, 1.0))
            inner = (hi - lo) * (1.0 - 2.0 * FOLLOW_MARGIN)
            f = min(1.0, max(0.0, (hs.walk_anchor - lo - (hi - lo) * FOLLOW_MARGIN) / max(1e-6, inner)))
            base = PLAYER_W / 2 + f * (MAP_W - PLAYER_W)
            if p.follow_shift:                              # after a DASH / BLINK the fighter is off from the hand:
                half = PLAYER_W / 2                         # it stays there. Moving the hand toward that side uses
                moved = base - p.follow_prev                # the offset up first; moving it the other way the
                sgn = 1.0 if p.follow_shift > 0 else -1.0   # fighter goes along, reaching the wall with the hand
                if moved * sgn > 0:
                    p.follow_shift = sgn * max(0.0, abs(p.follow_shift) - abs(moved))
                elif moved:
                    edge = half if sgn > 0 else MAP_W - half
                    old_t = p.follow_prev + p.follow_shift
                    if abs(p.follow_prev - edge) > 1e-6:
                        p.follow_shift = edge + (old_t - edge) * (base - edge) / (p.follow_prev - edge) - base
                p.follow_shift = min(MAP_W - half - base, max(half - base, p.follow_shift))   # (never past a wall)
                gap = (base + p.follow_shift - p.x) * sgn - FOLLOW_STUCK   # it couldn't get there (a stone stopped
                if gap > 0 and now >= p.dash_until:                         # the dash): forget that part
                    p.follow_shift -= sgn * min(gap, abs(p.follow_shift))
            p.follow_prev = base
            target = min(MAP_W - PLAYER_W / 2, max(PLAYER_W / 2, base + p.follow_shift))
            p.walk_left = target - p.x
            p.walk_rate = WALK_MAX_SPEED
        elif hs.prev_wrist is not None and now - hs.last_time <= SWIPE_MAX_SECONDS:
            if hs.walk_anchor is None or abs(w[0] - hs.prev_wrist[0]) > WALK_GLITCH:
                hs.walk_anchor = w[0]                       # (a bigger jump = the camera lost track: start again here)
            # anti-shake: the anchor follows the hand only once it is more than WALK_DEADZONE away from it
            anchor = min(max(hs.walk_anchor, w[0] - p.walk_deadzone), w[0] + p.walk_deadzone)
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
        if hs.side and TURN_GESTURE:                        # right hand flipped over (back to the camera) = TURN AROUND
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
        turned = max((((hs.angle - a + 180.0) % 360.0 - 180.0) for _, a in ahist), key=abs, default=0.0) \
            if hs.angle is not None else 0.0                 # how far (and which way) the wrist turned in the last moment
        turn = abs(turned)
        if hs.slash_sign and now - p.attack_started < SLASH_RETURN_TIME and turned * hs.slash_sign < 0:
            turn = 0.0                                      # turning back the other way just after a slash: not a slash
        moved = max((abs(w[1] - e[2]) for e in hist if now - e[0] <= SLASH_WINDOW), default=0.0)
        ready = alive and now - p.attack_started > weapon_of(p)["gap"]   # (each weapon swings at its own speed)

        def slash():
            hs.slash_sign = 1 if turned >= 0 else -1
            hs.slash_buffer = -10.0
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
                p.jump_at = now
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
                p.jump_vy = JUMP_RISE_SPEED                 # DOUBLE JUMP: another 1 unit up from here
                p.air_jump_at = now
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
                slash()                                     # wrist turned in place: slash at once (a jump / duck
                                                            # right after makes it a jump / low slash: upgrade_slash)
        elif (not fired and settled and alive and not ready and turn >= WRIST_SWING_DEG and moved < SLASH_MAX_MOVE
              and now - p.attack_started >= SLASH_BUFFER_AFTER):
            hs.slash_buffer = now                           # flicked a bit early: swing as soon as the sword is ready
        if (not fired and ready and now - hs.slash_buffer <= SLASH_BUFFER and now - p.attack_started > 0.0
                and hs.slash_buffer > p.attack_started):
            slash()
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
            if entry[3] in ("point", "v"):
                return entry[3]
            for sign in ("point", "v"):                     # a sign seen in a good part of the move
                if shapes.count(sign) >= max(1, 0.3 * len(shapes)):
                    return sign
            if entry[3] == "fist" or ("fist" in shapes and "open" not in shapes):
                return "fist"
            return "open"

        table = CLASS_GESTURES.get(getattr(p, "cls", "knight"), CLASS_GESTURES["knight"])

        def slot_for(shape, motions):                       # which skill (if any) is this shape + motion
            for sl, (sh, mo) in table.items():
                if sh == shape and mo in motions:
                    return sl
            return None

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
            if max(to_right, to_left) > 1.5 * abs(w[1] - start[2]) * sens:   # (knight: fist = dash, open = wave)
                skill = slot_for(shape_at(start), ("side", "fwd" if direction == p.facing else "back"))
        rise, fall = (low_y - w[1]) * sens, (w[1] - high_y) * sens
        if skill is None and rise >= SKILL_RAISE_Y:         # raised up (knight: fist = shield, open = heal)
            start = [e for e in hist if e[2] >= low_y - 0.015][-1]
            if rise > abs(w[0] - start[1]) * sens:
                skill = slot_for(shape_at(start), ("up",))
        if skill is None and fall >= SKILL_RAISE_Y:         # slammed down (knight: fist = ground quake)
            start = [e for e in hist if e[2] <= high_y + 0.015][-1]
            if fall > abs(w[0] - start[1]) * sens:
                skill = slot_for(shape_at(start), ("down",))
        if skill is None:
            return
        while len(hist) > 1:                                # used up: the next move starts from where the hand is now
            hist.popleft()
        motion = table[skill][1]
        axis = "side" if motion in ("side", "fwd", "back") else "updown"
        way = direction if axis == "side" else (+1 if motion == "down" else -1)
        last_t, last_axis, last_way = p.left_move
        if now - last_t < RETURN_WINDOW and last_axis == axis and last_way == -way:
            return                                          # the hand coming back after the last skill move
        p.left_move = (now, axis, way)
        if axis == "updown":                                # up / down: is the left hand just following the right?
            mh = p.hands["main"].pos_hist
            ys = [e[2] for e in mh]
            right_up = len(ys) > 1 and max(ys) - ys[-1] >= 0.04
            right_down = len(ys) > 1 and ys[-1] - min(ys) >= 0.04
            followed = now - p.main_move_at < BOTH_HANDS_WINDOW and p.main_move_dir == way   # quake = down (+1)
            if followed or (right_down if way > 0 else right_up):
                return                                      # both hands moved the same way: only the jump / duck counts
        self.use_skill(p, skill, direction, now)

    def use_skill(self, p, skill, direction, now):
        """Fire a skill: the gesture slot "wave" / "shield" / "dash" / "heal" / "quake"; direction = dash way
        (+1 right, -1 left). WAVE / SHIELD / QUAKE do something else with each weapon (WEAPON_MOVES).
        (The hand version calls it from the left hand, the body version from body moves.) False if it can't now."""
        move = move_of(p, skill)
        label = MOVES[move]["en"]
        if now < p.skill_ready[skill]:                      # still cooling down (doesn't block other skills)
            p.skill_action = (f"{label} {p.skill_ready[skill] - now:.1f}s", now)
            return False
        if move == "heal" and p.hp >= max_hp(p):   # nothing to heal: don't waste it
            p.skill_action = ("HP FULL", now)
            return False
        reach = {"drain": DRAIN_RANGE, "hook": HOOK_RANGE, "shove": SHOVE_RANGE, "throw": THROW_REACH}.get(move)
        if reach is not None and abs(self.opponent(p).x - p.x) > reach + 1e-6:   # nothing in reach: don't waste it
            p.skill_action = ("TOO FAR", now)
            return False
        p.skill_used = now
        p.skill_ready[skill] = now + skill_cooldown(p, skill)
        p.skill_action = (label + "!", now)
        if move in PROJECTILES:                             # a flying move in any slot (samurai: knives on DASH)
            self.fire_projectile(p, move, now)
            return True
        if move in CLASS_SKILLS:                            # the classes' own skills
            self.cast(p, move, direction, now)
            return True
        if skill == "wave":
            self.fire_projectile(p, move, now)                           # (also the ninja's STAR, the heavy's ROCK)
        elif skill == "shield":
            self.guard(p, move, now)
        elif skill == "dash":
            p.dash_until = now + DASH_TIME
            p.dash_dir = direction
            p.dash_left = DASH_DIST
            self.float_text(p, "DASH!", p.accent, now)
        elif skill == "heal":
            p.hp = min(max_hp(p), p.hp + HEAL_HP)
            p.heal_fx = now
            self.float_text(p, f"+{HEAL_HP}", (120, 255, 140), now)
        else:
            self.ground_move(p, move, now)
        return True

    def free_spot(self, p, x_from, x_to):
        """How far along from x_from toward x_to this player can be put without going into a block."""
        y = p.ground + p.jump_offset
        half = PLAYER_W / 2
        for k in range(40):
            x = min(MAP_W - half, max(half, x_to + (x_from - x_to) * k / 39))
            if not any(t["kind"] not in ("lava", "platform") and t["x0"] < x + half and t["x1"] > x - half
                       and t["bottom"] < y + p.body_h - 1e-6 and t["top"] > y + 1e-6 for t in self.terrain):
                return x
        return x_from

    def cast(self, p, move, direction, now):
        """The classes' own skills (CLASS_MOVES)."""
        opp = self.opponent(p)
        self.float_text(p, MOVES[move]["en"] + "!", p.accent, now)
        d = direction if direction in (-1, 1) else p.facing
        if move == "hook":                                # pull them right in front of you
            p.hook_fx, p.hook_to = now, opp.x
            if self.winner is None and abs((opp.ground + opp.jump_offset) - (p.ground + p.jump_offset)) < 2.0:
                why = self.defends(opp, "burst", now)
                if why:
                    self.float_text(opp, why, (230, 230, 230), now)
                else:
                    old = opp.x
                    x = self.free_spot(opp, p.x, p.x + p.facing * 0.9)
                    opp.x = opp.prev_x = x
                    opp.walk_left = 0.0
                    opp.follow_shift += x - old
                    opp.stun_until = max(opp.stun_until, now + HOOK_HOLD)
                    self.hit(p, opp, HOOK_DMG, now, push=False, how="ranged", fx="hook")
        elif move == "shadow":                              # appear right behind them
            old = p.x
            x = self.free_spot(p, opp.x, opp.x - opp.facing * 0.9)
            if abs(x - opp.x) < 0.5:                        # (no room behind them: stay)
                x = old
            p.puff_fx, p.puff_from = now, old
            p.x = p.prev_x = x
            p.walk_left = 0.0
            p.follow_shift += x - old
        elif move == "break":                               # a heavy cut that breaks guards
            p.break_fx = now
            if self.winner is None and 0 <= (opp.x - p.x) * p.facing <= BREAK_RANGE + PLAYER_W / 2 \
                    and abs((opp.ground + opp.jump_offset) - (p.ground + p.jump_offset)) < PLAYER_H:
                if now < opp.shield_until:
                    opp.shield_until = now                  # (the shield breaks)
                    self.float_text(opp, "BREAK!", (255, 255, 255), now)
                self.hit(p, opp, BREAK_DMG, now, fx="smash")
        elif move == "sheathe":
            p.root_until = now + SHEATHE_TIME
            p.step_until = now + 4.0
            p.walk_left = 0.0
        elif move == "focus":
            p.focus_until = now + FOCUS_TIME
        elif move == "shove":                               # a palm blast: knocks them far away
            p.shove_fx = now
            if self.winner is None and 0 <= (opp.x - p.x) * p.facing <= SHOVE_RANGE + PLAYER_W / 2 \
                    and abs((opp.ground + opp.jump_offset) - (p.ground + p.jump_offset)) < PLAYER_H:
                why = self.defends(opp, "burst", now)
                if why:
                    self.float_text(opp, why, (230, 230, 230), now)
                else:
                    self.hit(p, opp, SHOVE_DMG, now, push=False, fx="shove")
                    if class_of(opp)["elem"] != "earth":
                        old = opp.x
                        opp.x = opp.prev_x = self.free_spot(opp, opp.x, opp.x + p.facing * SHOVE_PUSH)
                        opp.follow_shift += opp.x - old
                        opp.stun_until = max(opp.stun_until, now + 0.25)
        elif move == "thorns":
            p.thorns_until = now + THORNS_TIME
        elif move == "launch":                              # a rock pillar throws them up
            p.launch_fx, p.launch_x = now, opp.x
            p.quake_fx = now
            if self.winner is None and abs(opp.x - p.x) <= LAUNCH_R:
                if opp.jump_offset > 0.05:
                    self.float_text(opp, "JUMP!", (230, 230, 230), now)
                else:
                    why = self.defends(opp, "quake", now)
                    if why:
                        self.float_text(opp, why, (230, 230, 230), now)
                    else:
                        self.hit(p, opp, LAUNCH_DMG, now, push=False, fx="launch")
                        opp.jump_vy = math.sqrt(2 * JUMP_GRAVITY * LAUNCH_UP)
                        opp.jump_offset = max(opp.jump_offset, 0.02)
                        opp.stun_until = max(opp.stun_until, now + 1.0)
        elif move == "throw":                               # grab and throw that way (shields don't help)
            d = direction if direction in (-1, 1) else -p.facing
            if self.winner is None and abs(opp.x - p.x) <= THROW_REACH + 1e-6 \
                    and abs((opp.ground + opp.jump_offset) - (p.ground + p.jump_offset)) < PLAYER_H:
                if now < opp.dash_until:
                    self.float_text(opp, "DODGE!", (230, 230, 230), now)
                else:
                    old = opp.x
                    opp.shield_until = min(opp.shield_until, now)
                    x = self.free_spot(opp, p.x, p.x + d * THROW_DIST)
                    p.throw_fx, p.throw_from = now, old
                    opp.x = opp.prev_x = x
                    opp.walk_left = 0.0
                    opp.follow_shift += x - old
                    opp.jump_vy = math.sqrt(2 * JUMP_GRAVITY * 0.6)
                    opp.jump_offset = max(opp.jump_offset, 0.02)
                    opp.stun_until = max(opp.stun_until, now + 0.6)
                    self.hit(p, opp, THROW_DMG, now, push=False, fx="throw")
        elif move == "giant":
            p.giant_until = now + GIANT_TIME
        elif move == "decoy":
            p.decoy_until = now + DECOY_TIME
        elif move == "smoke":
            p.smoke_x, p.smoke_until = p.x, now + SMOKE_TIME
        elif move == "haste":
            p.haste_until = now + HASTE_TIME
        elif move == "counter":
            p.counter_until = now + COUNTER_TIME
        elif move == "iaido":                               # a flash forward; whoever is on the way is cut
            old = p.x
            x = self.free_spot(p, old, old + p.facing * IAIDO_DIST)
            feet, ofeet = p.ground + p.jump_offset, opp.ground + opp.jump_offset
            lo, hi = min(old, x) - PLAYER_W / 2, max(old, x) + PLAYER_W / 2
            p.slash_fx, p.slash_from = now, old
            p.x = p.prev_x = x
            p.walk_left = 0.0
            p.follow_shift += x - old
            if self.winner is None and lo <= opp.x <= hi and ofeet < feet + PLAYER_H and ofeet + opp.body_h > feet:
                why = self.defends(opp, "normal", now)
                if why:
                    self.float_text(opp, why, (230, 230, 230), now)
                else:
                    self.hit(p, opp, IAIDO_DMG, now, fx="iaido")
        elif move == "meteor":                                # lands where they stand now
            self.spells.append({"kind": "meteor", "owner": p.pid, "x": opp.x, "level": opp.ground, "at": now + METEOR_DELAY,
                                "born": now, "done": False})
        elif move == "chain":
            for k, d in enumerate(CHAIN_STEPS):
                x = p.x + p.facing * d
                if 0.0 <= x <= MAP_W:
                    self.spells.append({"kind": "bolt", "owner": p.pid, "x": x, "level": self.support(x, MAP_H),
                                        "at": now + CHAIN_FIRST + k * CHAIN_GAP, "born": now, "done": False})
        elif move == "ward":
            p.ward_hp, p.ward_until = WARD_HP, now + WARD_TIME
        elif move == "blink":
            d = direction if direction in (-1, 1) else p.facing
            old, y = p.x, p.ground + p.jump_offset
            half = PLAYER_W / 2
            for k in range(30):                             # as far as BLINK_DIST, but not into a block
                x = min(MAP_W - half, max(half, old + d * (BLINK_DIST - 0.1 * k)))
                if not any(t["kind"] not in ("lava", "platform") and t["x0"] < x + half and t["x1"] > x - half
                           and t["bottom"] < y + p.body_h - 1e-6 and t["top"] > y + 1e-6 for t in self.terrain):
                    break
            else:
                x = old
            p.blink_fx, p.blink_from = now, old
            p.x = p.prev_x = x
            p.walk_left = 0.0
            p.follow_shift += x - old                       # (hand-follow walking: don't walk straight back)
        elif move == "drain":
            p.drain_fx = now
            if self.winner is None:
                why = self.defends(opp, "burst", now)
                if why:
                    self.float_text(opp, why, (230, 230, 230), now)
                else:
                    before = opp.hp
                    self.hit(p, opp, DRAIN_DMG, now, push=False, how="tick", fx="drain")
                    got = before - opp.hp
                    if got > 0:
                        p.hp = min(max_hp(p), p.hp + got)
                        p.heal_fx = now
                        self.float_text(p, f"+{got}", (120, 255, 140), now)

    def update_spells(self, now):
        """Mage METEOR / CHAIN strikes land (they stay a moment longer for drawing)."""
        keep = []
        for sp in self.spells:
            if not sp["done"] and now >= sp["at"]:
                sp["done"] = True
                p = self.players.get(sp["owner"])
                opp = self.opponent(p) if p else None
                if opp is not None and self.winner is None:
                    feet = opp.ground + opp.jump_offset
                    if sp["kind"] == "meteor":
                        near = abs(opp.x - sp["x"]) <= METEOR_R + PLAYER_W / 2 and sp["level"] - 0.3 <= feet <= sp["level"] + 1.5
                        dmg, kind = METEOR_DMG, "burst"
                    else:
                        near, dmg, kind = abs(opp.x - sp["x"]) <= CHAIN_R + PLAYER_W / 2 - 0.15, CHAIN_DMG, "burst"
                    if near:
                        why = self.defends(opp, kind, now)
                        if why:
                            self.float_text(opp, why, (230, 230, 230), now)
                        else:
                            self.hit(p, opp, dmg, now, push=sp["kind"] == "meteor", how="ranged", fx=sp["kind"])
                if sp["kind"] == "meteor":
                    p.quake_fx = now                                     # (a thud: shakes the screen, a sound)
            if now < sp["at"] + 0.45:
                keep.append(sp)
        self.spells = keep

    def fire_projectile(self, p, move, now):
        """WAVE gesture: the weapon's flying move (sword wave, throwing knives, fireball, icicle, laser).
        It flies at your height: fired from the ground jump over it, fired from the air duck under it.
        (Katana knives fly at your HEAD: duck under them.)"""
        spec = PROJECTILES.get(move, PROJECTILES["wave"])
        air = p.jump_offset >= WAVE_DODGE_HEIGHT
        x = p.x + p.facing * 0.6
        n = spec.get("count", 1)
        for k in range(n):
            wv = {"owner": p.pid, "x": x, "x0": x, "dir": p.facing, "born": now, "passed": False,
                  "h": round(p.jump_offset + spec.get("height", 0.0), 4), "air": air, "level": round(p.ground, 4),
                  "kind": move, "start": now + k * spec.get("every", 0.0)}
            if spec.get("fan"):                                          # knives: one up, one straight, one down
                wv["vy"] = spec["fan"] * (k - (n - 1) / 2)
            if spec.get("lob"):                                          # fireball: thrown up in an arc from the chest
                wv["vy"], wv["h"] = spec["lob"], round(p.jump_offset + 0.35, 4)
            if spec.get("ground"):                                       # ice: along the floor under you
                wv["h"], wv["air"] = 0.0, False
            self.waves.append(wv)
        self.float_text(p, ("AIR " if air else "") + MOVES[move]["en"] + "!", p.accent, now)

    def guard(self, p, move, now):
        """SHIELD gesture: the weapon's defence (shield, parry, flame aura, ice wall, mirror)."""
        if move == "parry":
            p.parry_until = now + PARRY_TIME
        elif move == "aura":
            p.shield_until = p.aura_until = now + AURA_TIME
        elif move == "mirror":
            p.shield_until = p.mirror_until = now + MIRROR_TIME
        elif move == "icewall":
            self.make_icewall(p, now)
        else:
            p.shield_until = now + SHIELD_TIME
        self.float_text(p, MOVES[move]["en"] + "!", p.accent, now)

    def make_icewall(self, p, now):
        """Frost ICE WALL: a solid block of ice right in front of you (on the floor under you) for ICEWALL_TIME.
        Someone standing there is pushed out of it, away from you."""
        a = p.x + p.facing * (PLAYER_W / 2 + 0.05)
        a, b = sorted((a, a + p.facing * ICEWALL_W))
        if b > MAP_W:
            a, b = MAP_W - ICEWALL_W, MAP_W
        if a < 0.0:
            a, b = 0.0, ICEWALL_W
        wall = {"kind": "ice", "x0": a, "x1": b, "top": p.ground + ICEWALL_H, "bottom": p.ground, "until": now + ICEWALL_TIME}
        self.terrain.append(wall)
        opp = self.opponent(p)
        feet = opp.ground + opp.jump_offset
        if a - PLAYER_W / 2 < opp.x < b + PLAYER_W / 2 and feet < wall["top"] and feet + opp.body_h > wall["bottom"]:
            x = b + PLAYER_W / 2 + 0.01 if p.facing > 0 else a - PLAYER_W / 2 - 0.01
            if PLAYER_W / 2 <= x <= MAP_W - PLAYER_W / 2:
                opp.x = opp.prev_x = x

    def ground_move(self, p, move, now):
        """QUAKE gesture: the weapon's move on the floor (quake, spin, blaze, freeze, burst)."""
        if move == "spin":
            self.spin(p, now)
            return
        p.quake_move = move
        if move == "burst":                                 # charges up around you, then explodes (in the air too)
            p.quake_at = now + BURST_DELAY
            p.quake_delay, p.quake_range, p.quake_dmg = BURST_DELAY, BURST_RANGE, BURST_DMG
            self.float_text(p, "BURST!", p.accent, now)
            return
        p.quake_range = {"freeze": FREEZE_RANGE, "blaze": BLAZE_RANGE}.get(move, QUAKE_RANGE)
        p.quake_delay = QUAKE_DELAY
        if not p.on_ground:                                 # in the air: slam straight down, the move on landing
            p.slam = True
            p.jump_vy = -SLAM_SPEED
            p.dash_until = min(p.dash_until, now)
            p.dash_left = 0.0
            p.quake_dmg = {"freeze": AIR_FREEZE_DMG}.get(move, AIR_QUAKE_DMG)
            self.float_text(p, "SLAM!", p.accent, now)
        else:
            p.quake_at = now + QUAKE_DELAY                  # lands in a moment: the other one can still jump
            p.quake_dmg = {"freeze": FREEZE_DMG}.get(move, QUAKE_DMG)
            self.float_text(p, MOVES[move]["en"] + "!", p.accent, now)

    def spin(self, p, now):
        """Katana SPIN: one turn on the spot, hits in front AND behind (duck to dodge it, like a slash)."""
        p.spin_fx = now
        p.attack_started, p.attack_kind = now, "normal"
        self.float_text(p, "SPIN!", p.accent, now)
        opp = self.opponent(p)
        if self.winner is None and abs(opp.x - p.x) <= PLAYER_W + SPIN_REACH and self.sword_reaches(p, opp, "normal"):
            why = self.defends(opp, "normal", now)
            if why:
                self.float_text(opp, why, (230, 230, 230), now)
                self.melee_blocked(p, opp, why, now)
            else:
                self.hit(p, opp, SPIN_DMG, now, push=False, fx="spin")
                opp.x += (1 if opp.x >= p.x else -1) * KNOCKBACK

    def land_move(self, p, now):
        """A QUAKE-gesture move lands: the floor shakes (quake, freeze), catches fire (blaze) or it explodes (burst)."""
        p.quake_at = -10.0
        p.quake_fx = now
        opp = self.opponent(p)
        move = p.quake_move
        if move == "blaze":                                 # the floor burns for a while (update() does the damage)
            p.blaze_x, p.blaze_level = p.x, p.ground
            p.blaze_until, p.blaze_next = now + BLAZE_TIME, now
            return
        if self.winner is not None:
            return
        if move == "burst":                                 # a ball around you: up and down too
            dy = abs((opp.ground + opp.jump_offset) - (p.ground + p.jump_offset))
            reach, kind = abs(opp.x - p.x) - PLAYER_W / 2 <= p.quake_range and dy <= p.quake_range, "burst"
        else:
            reach, kind = abs(opp.x - p.x) - PLAYER_W / 2 <= p.quake_range, "quake"   # the shock reaches them
        if not reach:
            return
        why = self.defends(opp, kind, now)
        if why is None:
            self.hit(p, opp, p.quake_dmg, now, push=False, fx="quake")
            if move == "freeze":
                self.apply_slow(opp, FREEZE_SLOW, now)
        else:
            self.float_text(opp, why, (230, 230, 230), now)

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
        if 0 < gap <= PLAYER_W + weapon_of(p)["reach"] and self.sword_reaches(p, opp, kind) and self.winner is None:
            why = self.defends(opp, kind, now)
            if why:
                self.float_text(opp, why, (230, 230, 230), now)         # ducked / jumped / blocked / dashed away
                p.slash_result = "dodged"
                self.melee_blocked(p, opp, why, now)                    # (parry: cut back; flame aura: you burn)
                return
            self.hit(p, opp, slash_damage(p, kind), now, fx="slash_" + kind)
            self.weapon_hit(p, opp, now)
            p.slash_result = "hit"
        else:
            p.slash_result = "miss"

    def sword_reaches(self, p, opp, kind="normal"):
        """Is opp's body (feet to head) at a height p's sword sweeps: from a little under p's feet (more for a jump
        slash) to a little over p's head?"""
        y = p.ground + p.jump_offset
        lo, hi = y - SLASH_BELOW.get(kind, 0.05), y + p.body_h + SLASH_ABOVE
        oy = opp.ground + opp.jump_offset
        return max(lo, oy) < min(hi, oy + opp.body_h)

    def defends(self, opp, kind, now):
        """Why opp is NOT hit by this attack (the text to show), or None if it hits.
        kind: "normal" / "jump" / "low" slash, "wave", "quake" or "burst" (jumping doesn't help)."""
        if now < opp.dash_until:
            return "DODGE!"                                 # dashing: nothing hits
        if now < opp.shield_until:
            return "BLOCK!"                                 # shield (and flame aura / energy mirror): blocks everything
        if now < opp.parry_until:
            return "PARRY!"                                 # katana parry: blocks it (a slash gets cut back)
        if kind == "normal" and opp.body_h <= CROUCH_H:
            return "DUCK!"                                  # ducking (0.5 tall) dodges a normal slash
        if kind == "low" and opp.jump_offset >= LOW_DODGE_HEIGHT:
            return "JUMP!"                                  # only jumping 0.5 high dodges a low slash
        if kind == "quake" and opp.jump_offset >= QUAKE_DODGE_HEIGHT:
            return "JUMP!"                                  # 0.5 in the air when the floor shakes
        return None                                         # (sword waves: update_waves checks the 0.5-tall wave vs the body)

    def weapon_hit(self, p, opp, now):
        """The sword's extra: the flame sword sets them on fire, the frost sword slows them down."""
        w = weapon_of(p)
        if w.get("burn"):
            self.apply_burn(p, opp, now)
        if w.get("slow"):
            self.apply_slow(opp, FROST_TIME, now)

    def apply_burn(self, by, target, now):
        """Set target on fire: -1 every 0.5 s, 4 times (another burn starts the 2 s again, it doesn't add up)."""
        if target.hp <= 0 or self.winner is not None:
            return
        if target.burn_left <= 0:
            target.burn_next = now + BURN_EVERY
        target.burn_left = BURN_TICKS
        target.burn_until = target.burn_next + (BURN_TICKS - 1) * BURN_EVERY
        target.burn_by = by.pid

    def apply_slow(self, target, secs, now):
        """Freeze target: walks at half speed for secs."""
        if target.hp <= 0 or self.winner is not None:
            return
        if now >= target.slow_until:
            self.float_text(target, "FROZEN!", (255, 225, 160), now)
        target.slow_until = max(target.slow_until, now + secs)

    def melee_blocked(self, p, opp, why, now):
        """opp stopped p's sword: a katana PARRY cuts back at once, a flame AURA sets p on fire."""
        if why == "PARRY!":
            opp.parry_until = now                           # (one counter per parry)
            opp.attack_started, opp.attack_kind = now, "normal"
            self.float_text(opp, "COUNTER!", opp.accent, now)
            if self.winner is None and now >= p.dash_until and now >= p.shield_until:
                self.hit(opp, p, PARRY_DMG, now, fx="parry")
        elif why == "BLOCK!" and now < opp.aura_until:
            self.apply_burn(opp, p, now)

    def hit(self, p, opp, dmg, now, push=True, how="melee", fx=None):
        """p hits opp. how: "melee", "ranged" (a flying move) or "tick" (burning floor / fire: no class bonus)."""
        mine = class_of(p) if p is not opp else CLASSES["knight"]
        if p is not opp and how != "tick" and self.winner is None:
            if now < opp.decoy_until:                                    # ninja DECOY: a log takes it, you get behind
                opp.decoy_until = -10.0
                old = opp.x
                x = self.free_spot(opp, p.x, p.x - p.facing * DECOY_BEHIND)
                opp.decoy_fx, opp.decoy_from = now, old
                opp.x = opp.prev_x = x
                opp.walk_left = 0.0
                opp.follow_shift += x - old
                self.float_text(opp, "DECOY!", opp.accent, now)
                return
            if now < opp.counter_until:                                  # samurai COUNTER: nothing, and cut back
                opp.counter_until = -10.0
                opp.slash_fx, opp.slash_from = now, opp.x
                self.float_text(opp, "COUNTER!", opp.accent, now)
                self.hit(opp, p, COUNTER_DMG, now, fx="counter")
                return
            if how == "melee" and now < p.step_until:                    # samurai SHEATHE: this cut x2
                dmg *= SHEATHE_BONUS
                p.step_until = -10.0
            if how == "melee" and now < p.focus_until:                 # samurai FOCUS: cuts x1.3
                dmg *= FOCUS_MULT
        if how != "tick":
            dmg = dmg * mine["ranged" if how == "ranged" else "melee"]
        if class_of(opp)["elem"] == "earth":                              # heavy: guards, never pushed
            dmg *= EARTH_GUARD
            push = False
        if now < getattr(opp, "giant_until", -10.0):                     # heavy GIANT
            dmg *= GIANT_GUARD
        thorns = now < getattr(opp, "thorns_until", -10.0) and how == "melee" and p is not opp
        if thorns:                                                       # heavy THORNS: half, and it hurts back
            dmg *= 0.5
        dmg = max(1, int(round(dmg)))
        if now < getattr(opp, "ward_until", -10.0) and opp.ward_hp > 0:  # mage WARD soaks it up first
            soak = min(dmg, opp.ward_hp)
            opp.ward_hp -= soak
            dmg -= soak
            if dmg <= 0:
                self.float_text(opp, "WARD!", (255, 170, 220), now)
                return
        opp.hp = max(0, opp.hp - dmg)
        opp.flash_until = now + 0.25
        opp.hit_fx = fx or {"ranged": "wave", "tick": "embers"}.get(how, "slash_normal")   # (which hit effect)
        elem = mine["elem"] if how != "tick" else None
        if push:
            opp.x += p.facing * KNOCKBACK * (1.0 + WIND_PUSH if elem == "wind" else 1.0)
        if thorns and self.winner is None:
            self.float_text(p, "THORNS!", opp.accent, now)
            self.hit(opp, p, THORNS_DMG, now, push=False, how="tick", fx="thorns")
            if class_of(p)["elem"] != "earth":
                old = p.x
                p.x = p.prev_x = self.free_spot(p, p.x, p.x - p.facing * 1.0)
                p.follow_shift += p.x - old
        if elem and opp.hp > 0:
            opp.elem_fx, opp.elem_at = elem, now                          # (a flash in the element's colour)
            if elem == "thunder":
                opp.stun_until = max(getattr(opp, "stun_until", -10.0), now + STUN_TIME)
                opp.walk_left = 0.0
            elif elem == "fire" and self.winner is None:
                self.apply_burn(p, opp, now)
        self.float_text(opp, f"-{dmg}", (70, 70, 255), now)
        if opp.hp <= 0:
            self.winner = p

    def upgrade_slash(self, p, kind, now):
        """A normal slash from a moment ago becomes a jump slash / low slash (you flicked a bit early)."""
        p.attack_kind = kind
        self.float_text(p, "JUMP SLASH!" if kind == "jump" else "LOW SLASH!", p.accent, now)
        opp = self.opponent(p)
        full, normal = slash_damage(p, kind), slash_damage(p, "normal")
        if p.slash_result == "hit" and full > normal and self.winner is None:
            self.hit(p, opp, full - normal, now, push=False, fx="combo")              # top up to the combo's damage
        elif p.slash_result == "dodged" and self.winner is None:          # ducked the normal slash...
            if self.defends(opp, kind, now) is None:
                self.hit(p, opp, full, now, fx="slash_normal")              # ...but not the combo
                self.weapon_hit(p, opp, now)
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
            p.facing = -p.toward if (p.turned and TURN_GESTURE) else p.toward   # always face each other ...
            if getattr(self, "clock", 0.0) < getattr(p, "face_until", -1.0):
                p.facing = p.face_dir                                    # ... but a slash left / right faces that way

    # ---------------- traps ----------------
    def traps(self):
        """This map's traps that are on: {"pads": [...], "lift": True, "boulder": True, ...} (MAPS "traps", TRAP_ON)."""
        if not TRAPS:
            return {}
        return {k: v for k, v in MAPS[self.map_id].get("traps", {}).items() if TRAP_ON.get(k, True)}

    def trap_time(self, now):
        """Seconds since this fight's traps started."""
        if self.trap_t0 is None:
            self.trap_t0 = now
        return now - self.trap_t0

    def movers(self):
        """The moving platforms."""
        return [t for t in self.terrain if "move" in t]

    def rock_ground(self, x, r=BOULDER_R, platforms=False):
        """The ground under a rolling stone at x (the steps count; platforms and lava don't).
        platforms: a falling rock, which lands on the highest platform too."""
        best = 0.0
        for t in self.terrain:
            if (t["kind"] == "block" or (platforms and t["kind"] == "platform")) and t["x0"] < x + r * 0.6 and t["x1"] > x - r * 0.6:
                best = max(best, t["top"])
        return best

    def boulder(self, tt):
        """HILL: (x, centre height, direction, number) of the rolling stone, or None;
        and the warning for the next one (direction, 0..1 how soon), or None."""
        k = int(tt // BOULDER_EVERY)
        roll = warn = None
        if k >= 1:
            d = 1 if k % 2 else -1                                       # the 1st from the left, the 2nd from the right ...
            dist = (tt - k * BOULDER_EVERY) * BOULDER_SPEED
            if dist <= MAP_W + 4 * BOULDER_R:
                x = -2 * BOULDER_R + dist if d > 0 else MAP_W + 2 * BOULDER_R - dist
                roll = (x, self.rock_ground(x) + BOULDER_R, d, k)
        left = (k + 1) * BOULDER_EVERY - tt
        if left <= BOULDER_WARN:
            warn = (1 if (k + 1) % 2 else -1, 1.0 - left / BOULDER_WARN)
        return roll, warn

    def eruption(self, tt):
        """LAVA: (the pool, "warn" or "blast", 0..1 how far along, number), or None."""
        pools = [t for t in self.terrain if t["kind"] == "lava"]
        if not pools:
            return None
        k = int(tt // ERUPT_EVERY)
        if k >= 1 and tt - k * ERUPT_EVERY < ERUPT_TIME:
            return pools[(k - 1) % len(pools)], "blast", (tt - k * ERUPT_EVERY) / ERUPT_TIME, k
        left = (k + 1) * ERUPT_EVERY - tt
        if left <= ERUPT_WARN:
            return pools[k % len(pools)], "warn", 1.0 - left / ERUPT_WARN, k + 1
        return None

    def spikes(self, tt):
        """ARENA: ((x0, x1) of the spot, "warn" or "up", 0..1 how far along, number), or None."""
        slots = self.traps().get("spikes")
        if not slots:
            return None
        n, since = trap_event(tt, SPIKE_EVERY)
        if n >= 1 and since < SPIKE_TIME:
            return slots[(n - 1) % len(slots)], "up", since / SPIKE_TIME, n
        left = SPIKE_EVERY - since
        if n + 1 >= 1 and left <= SPIKE_WARN:
            return slots[n % len(slots)], "warn", 1.0 - left / SPIKE_WARN, n + 1
        return None

    def pillars(self, tt):
        """ARENA: each stone pillar now: (x, the way it falls, state, 0..1 how far along, number).
        state: "stand", "warn" (it shakes), "fall", "lie", "back" (sinks into the floor, a new one rises)."""
        ps = self.traps().get("pillar") or []
        n, _ = trap_event(tt, PILLAR_EVERY, PILLAR_PHASE)
        out = []
        for i, (x, d) in enumerate(ps):
            state = ("stand", 0.0, 0)
            for m in (n, n + 1):
                if m < 1 or (m - 1) % len(ps) != i:
                    continue
                s = tt - (PILLAR_PHASE + m * PILLAR_EVERY)                # seconds since it starts to fall
                if -PILLAR_WARN <= s < 0.0:
                    state = ("warn", 1.0 + s / PILLAR_WARN, m)
                elif 0.0 <= s < PILLAR_FALL:
                    state = ("fall", s / PILLAR_FALL, m)
                elif 0.0 <= s < PILLAR_FALL + PILLAR_LIE:
                    state = ("lie", (s - PILLAR_FALL) / PILLAR_LIE, m)
                elif 0.0 <= s < PILLAR_FALL + PILLAR_LIE + PILLAR_BACK:
                    state = ("back", (s - PILLAR_FALL - PILLAR_LIE) / PILLAR_BACK, m)
            out.append((x, d) + state)
        return out

    def pillar_touches(self, p, x, d, ang):
        """Does the pillar (foot at x, tipped over by ang the way d) touch p? Only the part that has swung out
        counts (its foot doesn't: standing behind it, or in it, is safe)."""
        feet = p.ground + p.jump_offset
        reach = PLAYER_W / 2 + PILLAR_W / 2 - 0.15
        for j in range(11):
            u = 1.0 + (PILLAR_H - 1.0) * j / 10
            if u * math.sin(ang) < 0.3:
                continue
            px, py = x + d * u * math.sin(ang), u * math.cos(ang)
            if abs(p.x - px) < reach and feet - PILLAR_W / 2 < py < feet + p.body_h + PILLAR_W / 2 - 0.1:
                return True
        return False

    def wind(self, tt):
        """SKY: (the way it blows, "warn" or "blow", 0..1 how far along, strength 0..1), or None."""
        if not self.traps().get("wind"):
            return None
        n, since = trap_event(tt, WIND_EVERY, WIND_PHASE)
        if n >= 1 and since < WIND_TIME:
            return (1 if n % 2 else -1), "blow", since / WIND_TIME, max(0.0, min(1.0, since / 0.4, (WIND_TIME - since) / 0.5))
        left = WIND_EVERY - since
        if n + 1 >= 1 and left <= WIND_WARN:
            return (1 if (n + 1) % 2 else -1), "warn", 1.0 - left / WIND_WARN, 0.0
        return None

    def aim_rocks(self, m):
        """Where batch m of falling rocks lands: one where each player stands now (in a random order), the rest anywhere."""
        rng = random.Random(m * 7919 + self.map_id)
        xs = [self.p1.x, self.p2.x]
        rng.shuffle(xs)
        xs = (xs + [rng.uniform(0.6, MAP_W - 0.6) for _ in range(ROCK_COUNT)])[:ROCK_COUNT]
        return [round(min(MAP_W - 0.4, max(0.4, x + rng.uniform(-0.3, 0.3))), 3) for x in xs]

    def rock_list(self, tt):
        """Falling rocks / lava bombs to show now: (x, the ground it lands on, s = seconds since it lands
        (below 0: still coming), id). Its shadow shows from s = -ROCK_WARN, you see it fall from s = -ROCK_FALL,
        and bits fly about until s = 0.5."""
        spec = self.traps().get("rocks")
        if not spec:
            return []
        n, _ = trap_event(tt, spec["every"], spec["phase"])
        out = []
        for m in (n, n + 1):
            if m < 1:
                continue
            land0 = spec["phase"] + m * spec["every"]
            xs = self.rock_plan.get(m)
            if xs is None:                                               # (not aimed yet: somewhere)
                rng = random.Random(m * 104729 + self.map_id)
                xs = [rng.uniform(0.6, MAP_W - 0.6) for _ in range(ROCK_COUNT)]
            for j, x in enumerate(xs):
                s = tt - (land0 + j * ROCK_GAP)
                if -ROCK_WARN <= s < 0.5:
                    out.append((x, self.rock_ground(x, ROCK_R, True), s, (m, j)))
        return out

    def trap_hurt(self, p, dmg, now):
        """A trap hurts p (and knocks it up a little)."""
        if self.winner is not None or p.hp <= 0:
            return
        p.hp = max(0, p.hp - dmg)
        p.flash_until = now + 0.25
        p.hit_fx = "trap"
        self.float_text(p, f"-{dmg}", (40, 140, 255), now)
        p.jump_vy = max(p.jump_vy, LAVA_HOP_SPEED)
        p.crouching = False
        p.walk_left = 0.0
        if p.hp <= 0:
            self.winner = self.opponent(p)

    def trap_hit(self, p, key, dmg, now, away=0):
        """A trap reaches p: once per trap event (key); a dash / the shield save you. away: thrown that way."""
        if (key, p.pid) in self.trap_hits:
            return
        self.trap_hits.add((key, p.pid))
        if self.defends(p, "wave", now) is None:
            if away:
                p.hop_dir = away
                p.hop_until = now + LAVA_HOP_TIME
            self.trap_hurt(p, dmg, now)

    def update_traps(self, now):
        """The map's traps, once a frame (before the players move)."""
        self.wind_v = 0.0
        tr = self.traps()
        if not tr:
            return
        tt = self.trap_time(now)
        prev = getattr(self, "_trap_prev", None)
        prev = tt if prev is None or prev > tt else prev
        self._trap_prev = tt
        half = PLAYER_W / 2
        live = self.winner is None
        players = (self.p1, self.p2)
        if "lift" in tr:                                                 # moving platforms: whoever stands on one rides
            for t in self.movers():
                riders = [p for p in players if p.on_ground and abs(p.ground - t["top"]) < 1e-6
                          and t["x0"] < p.x + half - 1e-6 and t["x1"] > p.x - half + 1e-6]
                x_old = t["x0"]
                place_mover(t, tt)
                for p in riders:
                    p.ground = t["top"]
                    p.x += t["x0"] - x_old                               # (a wall in the way stops you: Game.update)
        pads = tr.get("pads", ())                                        # stand on a pad for PAD_HOLD: fly up
        charge = [0.0] * len(pads)
        for p in players:
            on = -1
            for i, (px, base) in enumerate(pads):
                if p.on_ground and abs(p.ground - base) < 1e-6 and abs(p.x - px) < PAD_W / 2:
                    on = i
                    break
            if on != p.pad_on:                                           # stepped on (or off): the clock starts again
                p.pad_on, p.pad_t = on, now
            if on < 0 or now < p.pad_ready:
                continue
            held = now - p.pad_t
            if held >= PAD_HOLD:
                p.jump_vy = PAD_SPEED
                p.crouching = False
                p.pad_ready = now + 0.6
                p.pad_on = -1
                if on < len(self.pad_kick):
                    self.pad_kick[on] = now
            elif on < len(charge):
                charge[on] = max(charge[on], held / PAD_HOLD)
        self.pad_charge = charge
        if "wind" in tr:                                                 # SKY: the wind pushes everyone (Game.update)
            w = self.wind(tt)
            if w is not None and w[1] == "blow":
                self.wind_v = w[0] * WIND_SPEED * w[3]
        if "rocks" in tr:                                                # aim the next falling rocks (when their shadows show)
            spec = tr["rocks"]
            n, since = trap_event(tt, spec["every"], spec["phase"])
            if n + 1 >= 1 and spec["every"] - since <= ROCK_WARN + 0.05 and n + 1 not in self.rock_plan:
                self.rock_plan = {m: v for m, v in self.rock_plan.items() if m >= n}
                self.rock_plan[n + 1] = self.aim_rocks(n + 1)
        if not live:
            return
        if "boulder" in tr:                                              # HILL: the rolling stone
            roll, _ = self.boulder(tt)
            if roll is not None:
                x, cy, d, k = roll
                for p in players:
                    feet = p.ground + p.jump_offset
                    if (("boulder", k), p.pid) in self.trap_hits or abs(p.x - x) >= half + BOULDER_R * 0.5 \
                            or feet >= cy + BOULDER_R * 0.5 or feet + p.body_h <= cy - BOULDER_R:   # (a fair, small hit box)
                        continue
                    if self.defends(p, "wave", now) is None:
                        p.x += d * BOULDER_PUSH
                    self.trap_hit(p, ("boulder", k), BOULDER_DMG, now)
        if "erupt" in tr:                                                # LAVA: a pool erupts
            e = self.eruption(tt)
            if e is not None and e[1] == "blast":
                t, _, _, k = e
                for p in players:
                    feet = p.ground + p.jump_offset
                    if t["x0"] < p.x + half - 0.1 and t["x1"] > p.x - half + 0.1 and feet < ERUPT_H:
                        self.trap_hit(p, ("erupt", k), ERUPT_DMG, now, -1 if p.x < (t["x0"] + t["x1"]) / 2 else 1)
        if "spikes" in tr:                                               # ARENA: floor spikes
            s = self.spikes(tt)
            if s is not None and s[1] == "up" and spike_height(s[2]) > 0.2:
                (x0, x1), _, k, n = s
                for p in players:
                    feet = p.ground + p.jump_offset
                    if x0 < p.x + half - 0.2 and x1 > p.x - half + 0.2 and feet < spike_height(k):
                        self.trap_hit(p, ("spike", n), SPIKE_DMG, now, -1 if p.x < (x0 + x1) / 2 else 1)
        if "pillar" in tr:                                               # ARENA: a pillar falls on you
            for x, d, state, k, n in self.pillars(tt):
                if state == "fall" or (state == "lie" and k * PILLAR_LIE < 0.1):
                    ang = math.pi / 2 * (k * k if state == "fall" else 1.0)
                    for p in players:
                        if self.pillar_touches(p, x, d, ang):
                            self.trap_hit(p, ("pillar", n), PILLAR_DMG, now, d)
        if "rocks" in tr:                                                # HILL / LAVA: rocks fall on you
            for x, gy, s, rid in self.rock_list(tt):
                s_prev = s - (tt - prev)
                if s < -ROCK_FALL or s_prev >= 0.0:
                    continue                                             # (not falling, or landed before this frame)
                y_now, y_old = rock_height(gy, min(s, 0.0)), rock_height(gy, max(s_prev, -ROCK_FALL))
                lo, hi = min(y_now, y_old) - ROCK_R, max(y_now, y_old) + ROCK_R
                for p in players:
                    feet = p.ground + p.jump_offset
                    if abs(p.x - x) < half + ROCK_R * 0.5 and lo < feet + p.body_h and hi > feet:
                        self.trap_hit(p, ("rock",) + rid, ROCK_DMG, now, -1 if p.x < x else 1)

    def draw_traps(self, frame, now):
        """The traps behind the fighters: spikes, pillars, jump pads, the moving platform, the rolling stone,
        eruptions, where rocks will land."""
        tr = self.traps()
        tt = now - self.trap_t0 if self.trap_t0 is not None else 0.0
        U, sx, sy = self.U, self.sx, self.sy
        for t in self.movers():                                          # moving platforms (still when they're off)
            if "lift" in tr and getattr(self, "remote_view", False):      # (2P's screen: where 1P's computer has them)
                place_mover(t, tt)
            draw_lift(frame, self, t, now, "lift" in tr)
        if not tr:
            return
        if "spikes" in tr:
            s = self.spikes(tt)
            for slot in tr["spikes"]:
                on = s is not None and s[0] == slot
                draw_spike_slot(frame, slot[0], slot[1], sx, sy, U, s[1] if on else None, s[2] if on else 0.0, now)
        if "pillar" in tr:
            _LOOK["pillar"] = "lamp" if MAPS[self.map_id].get("scene") == "street" and MAP_SCENES else "stone"
            for x, d, state, k, n in self.pillars(tt):
                draw_pillar_state(frame, x, d, state, k, sx, sy, U, now)
        for i, (px, base) in enumerate(tr.get("pads", ())):
            draw_jump_pad(frame, sx(px), sy(base), U, now - (self.pad_kick[i] if i < len(self.pad_kick) else -10.0), now,
                          self.pad_charge[i] if i < len(self.pad_charge) else 0.0)
        if "boulder" in tr:
            roll, warn = self.boulder(tt)
            if warn is not None:
                draw_boulder_warning(frame, sx, sy, U, warn[0], warn[1], now)
            if roll is not None:
                x, cy, d, _ = roll
                _blend_ellipse(frame, (sx(x), sy(cy - BOULDER_R)), (int(BOULDER_R * U), max(2, int(0.06 * U))),
                               THEME["shadow"], 0.5)
                draw_boulder(frame, sx(x), sy(cy), U, x / BOULDER_R * d)
        if "erupt" in tr:
            e = self.eruption(tt)
            if e is not None:
                draw_eruption(frame, e[0], sx, sy, U, e[1], e[2], now)
        if "rocks" in tr:
            lava = tr["rocks"].get("skin") == "lava"
            for x, gy, s, rid in self.rock_list(tt):
                if s < 0.0:
                    draw_rock_mark(frame, sx(x), sy(gy), U, 1.0 + s / ROCK_WARN, lava, now)
                else:
                    draw_rock_smash(frame, sx(x), sy(gy), U, s / 0.5, lava, rid)

    def draw_traps_front(self, frame, now):
        """The traps in front of the fighters: falling rocks / lava bombs, the wind."""
        tr = self.traps()
        if not tr:
            return
        tt = now - self.trap_t0 if self.trap_t0 is not None else 0.0
        if "rocks" in tr:
            lava = tr["rocks"].get("skin") == "lava"
            for x, gy, s, rid in self.rock_list(tt):
                if -ROCK_FALL <= s < 0.0:
                    draw_falling_rock(frame, self.sx(x), self.sy(rock_height(gy, s)), self.U, lava, s, now)
        if "wind" in tr:
            w = self.wind(tt)
            if w is not None:
                draw_wind(frame, self, w[0], w[1], w[2], w[3], now)

    def scene(self, background):
        """This map's own background (MAP_SCENES), made once per map / art style / screen size.
        (background.png in the classic style is used as it is.)"""
        if not MAP_SCENES:
            return background
        h, w = background.shape[:2]
        key = (self.map_id, THEME["name"], background.shape, round(self.U, 3), round(self.map_left, 1))
        if getattr(self, "_scene_key", None) != key:
            custom = load_custom_background(w, h) if THEME["name"] == "classic" else None
            photo = None if custom is not None or THEME["name"] != "classic" else \
                load_map_photo(MAPS[self.map_id % len(MAPS)].get("scene", "street"), w, h)
            self._scene_img = background if custom is not None else photo if photo is not None else \
                make_map_scene(w, h, self.map_id, self.map_left, self.U, self.ground_y)
            self._scene_custom = custom is not None or photo is not None  # (a picture: nothing moves on it)
            self._scene_key = key
        return self._scene_img

    def update(self, now, dt):
        self.clock = now
        self.update_traps(now)                                           # the map's trap
        if any("until" in t for t in self.terrain):                     # ice walls melt
            self.terrain = [t for t in self.terrain if t.get("until", now + 1.0) > now]
        for p in (self.p1, self.p2):
            if now < p.stun_until or now < p.root_until:                 # stunned / heavy FORTRESS: can't walk
                p.walk_left = 0.0
            if p.walk_left:                                              # walking: a bit every frame, at most WALK_MAX_SPEED
                most = min(WALK_MAX_SPEED, max(p.walk_rate, 0.5)) * dt * class_of(p)["speed"]   # (each character's speed)
                if now < p.slow_until:                                   # frost sword: half speed
                    most *= FROST_SLOW
                if now < p.haste_until:                                  # ninja HASTE
                    most *= HASTE_MULT
                o = self.opponent(p)
                if now < o.smoke_until and abs(p.x - o.smoke_x) < SMOKE_R:   # in the ninja's SMOKE: slower
                    most *= SMOKE_SLOW
                step = max(-most, min(most, p.walk_left))
                p.x += step
                p.walk_left -= step
            if now < p.hop_until:                                        # burned by lava: hopping out of it
                p.x += p.hop_dir * LAVA_HOP_PUSH * dt
            if getattr(p, "leap_dir", 0):                                # jumped up-right / up-left: carried that way
                if p.on_ground and now - p.leap_at > 0.05:
                    p.leap_dir = 0                                       # (landed)
                elif now >= p.dash_until:
                    p.x += p.leap_dir * getattr(p, "leap_speed", LEAP_SPEED) * dt
            if self.wind_v and now >= p.dash_until:                      # SKY: the wind pushes you
                p.x += self.wind_v * dt
            if p.dash_left > 0.0:                                        # dashing: DASH_DIST units in all
                step = min(DASH_SPEED * dt, p.dash_left)
                p.x += p.dash_dir * step
                p.follow_shift += p.dash_dir * step                      # (hand-follow walking: don't walk back)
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
                side = self.wall_side(p) if p.jump_vy < -WALL_SLIDE_SPEED and not p.slam else 0
                if side and p.walk_left * side > 0:                      # pushing into a wall: slide down it
                    p.jump_vy = -WALL_SLIDE_SPEED
                    y_new = max(y_new, y - WALL_SLIDE_SPEED * dt)
                if y_new > y:                                            # going up: the head bumps into solid things
                    roof = self.ceiling(p.x, y, p.body_h, base=p.ground)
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
            p.low_ceiling = self.ceiling(p.x, y, CROUCH_H, platforms=False) - y < PLAYER_H - 1e-6   # (only under blocks)
            if p.on_ground:
                p.air_jumps = AIR_JUMPS                                  # landed: the double jump is back
            target = 1.0 if (p.crouching or p.low_ceiling) else 0.0      # smooth duck animation
            p.crouch_amt += (target - p.crouch_amt) * min(1.0, dt * 14)
            if self.in_lava(p) and self.winner is None:                  # lava burns
                if now >= p.lava_next:
                    p.lava_next = now + LAVA_TICK
                    p.hp = max(0, p.hp - LAVA_DMG)
                    p.flash_until = now + 0.2
                    p.hit_fx = "burn"
                    self.float_text(p, f"-{LAVA_DMG}", (40, 140, 255), now)
                    if p.hp <= 0:
                        self.winner = self.opponent(p)
                    else:
                        self.lava_hop(p, now)                            # too hot: you hop out of it
            else:
                p.lava_next = now + 0.15
            if p.burn_left > 0 and now >= p.burn_next and self.winner is None:   # flame sword: burning
                p.burn_left -= 1
                p.burn_next += BURN_EVERY
                self.hit(self.players.get(p.burn_by, self.opponent(p)), p, BURN_DMG, now, push=False, how="tick", fx="burn")
                if p.burn_left == 0:
                    p.burn_until = now
            if now < p.blaze_until and now >= p.blaze_next and self.winner is None:   # flame BLAZE: the floor burns
                p.blaze_next += BLAZE_EVERY
                opp = self.opponent(p)
                if opp.on_ground and abs(opp.ground - p.blaze_level) < 0.05 and now >= opp.dash_until \
                        and now >= opp.shield_until and abs(opp.x - p.blaze_x) - PLAYER_W / 2 <= BLAZE_RANGE:
                    self.hit(p, opp, BLAZE_DMG, now, push=False, how="tick", fx="blaze")
        self.update_waves(now, dt)
        self.update_spells(now)                                          # (mage meteors / lightning)
        for p in (self.p1, self.p2):                                     # a ground quake lands
            if p.quake_at > 0 and now >= p.quake_at:
                self.land_move(p, now)                                   # (quake / freeze / blaze / burst)
        self.resolve_positions()
        for p in (self.p1, self.p2):
            p.prev_x = p.x
        self.floaters = [f for f in self.floaters if now - f["t"] < 0.9]

    def _strike(self, wv, spec, target, now):
        """A flying move reached target: the mirror, a defence, or the hit. True = it hit (or was used up)."""
        owner = self.players[wv["owner"]]
        if self.winner is not None:
            return False
        why = self.defends(target, "burst" if spec.get("lob") else "wave", now)
        if why:
            self.float_text(target, why, (230, 230, 230), now)
            return False
        self.hit(owner, target, spec["dmg"], now, how="ranged", fx=wv.get("kind", "wave"))
        if spec.get("burn"):
            self.apply_burn(owner, target, now)
        if spec.get("slow"):
            self.apply_slow(target, spec["slow"], now)
        return True

    def update_laser(self, wv, spec, now):
        """LASER: a thin aiming line for spec charge s, then the beam: everything along it at that height is hit
        (stone / ice stop it; the mirror blocks it). Kept a moment to be drawn."""
        fire = wv["born"] + spec["charge"]
        if now < fire:
            return True
        if not wv.get("fired"):
            wv["fired"] = now
            lo, hi = wv.get("level", 0.0) + wv.get("h", 0.0), wv.get("level", 0.0) + wv.get("h", 0.0) + 0.35
            end = wv["x0"] + wv["dir"] * spec["range"]
            for t in self.terrain:                                       # the beam stops at stone / ice
                if t["kind"] in ("lava", "platform") or t["top"] <= lo or t["bottom"] >= hi:
                    continue
                edge = t["x0"] if wv["dir"] > 0 else t["x1"]
                if (edge - wv["x0"]) * wv["dir"] > 0 and (edge - end) * wv["dir"] < 0:
                    end = edge
            wv["x"] = end
            target = self.players[3 - wv["owner"]]
            feet = target.ground + target.jump_offset
            a, b = sorted((wv["x0"], end))
            if (a - PLAYER_W / 2 <= target.x <= b + PLAYER_W / 2 and feet < hi and feet + target.body_h > lo):
                if now < target.mirror_until:
                    self.float_text(target, "BLOCK!", target.accent, now)
                else:
                    self._strike(wv, spec, target, now)
        return now - wv["fired"] < spec["beam"]

    def update_fireball(self, wv, spec, now, dt):
        """FIREBALL: flies in an arc; bursts where it lands (or on a body, or a wall): everyone within spec boom
        is hit - ducking doesn't help, only being away (or on another level)."""
        y_old = wv.get("level", 0.0) + wv["h"]
        wv["x"] += wv["dir"] * spec["speed"] * dt
        wv["vy"] -= FIREBALL_GRAVITY * dt
        wv["h"] = round(wv["h"] + wv["vy"] * dt, 4)
        y = wv.get("level", 0.0) + wv["h"]
        target = self.players[3 - wv["owner"]]
        feet = target.ground + target.jump_offset
        floor = max([0.0] + [s["top"] for s in self.terrain if s["kind"] != "lava" and s["x0"] <= wv["x"] <= s["x1"]
                             and s["top"] <= y_old + 0.05])             # (the surface under it: it lands on top)
        if wv["vy"] > 0:
            floor = -1.0                                                 # (going up: it passes up through platforms)
        touch = abs(target.x - wv["x"]) < PLAYER_W / 2 + 0.15 and feet - 0.15 < y < feet + target.body_h + 0.15
        wall = any(s["kind"] not in ("lava", "platform") and s["x0"] <= wv["x"] <= s["x1"] and s["bottom"] < y < s["top"]
                   for s in self.terrain)
        if not (touch or wall or y <= floor or not (0.0 <= wv["x"] <= MAP_W)):
            return now - wv["born"] < 4.0
        y = max(y, floor)
        if now < target.mirror_until and touch:                          # the mirror sends it back up
            wv["dir"], wv["owner"], wv["vy"] = -wv["dir"], target.pid, spec["lob"] * 0.7
            self.float_text(target, "REFLECT!", target.accent, now)
            return True
        r = spec["boom"]
        near = abs(target.x - wv["x"]) <= r + PLAYER_W / 2 and feet - 0.3 <= y <= feet + target.body_h + r * 0.6
        if near:
            self._strike(wv, spec, target, now)
        self.waves_new.append({"owner": wv["owner"], "x": wv["x"], "x0": wv["x"], "dir": wv["dir"], "born": now,
                               "passed": True, "h": round(y - wv.get("level", 0.0), 4), "level": wv.get("level", 0.0),
                               "kind": "boom", "air": False})
        return False

    def update_ice_spikes(self, wv, spec, now, dt):
        """ICE: the front of a line of spikes runs along the floor (where it was cast); a body standing on that
        floor where the spikes burst up is hit - jump over them. A step or wall in the way stops them."""
        x_old = wv["x"]
        wv["x"] += wv["dir"] * spec["speed"] * dt
        end = wv["x0"] + wv["dir"] * spec["range"]
        level = wv.get("level", 0.0)
        if any(t["kind"] not in ("lava", "platform") and t["x0"] <= wv["x"] <= t["x1"] and t["top"] > level + 0.05
               for t in self.terrain) or not (0.0 <= wv["x"] <= MAP_W):
            wv["stop"] = wv.get("stop", now)
        if (wv["x"] - end) * wv["dir"] >= 0:
            wv["x"] = end
            wv["stop"] = wv.get("stop", now)
        if wv.get("stop"):
            wv["x"] = x_old if wv["stop"] == now else wv["x"]
            return now - wv["stop"] < 0.4                                # (the last spikes sink back)
        target = self.players[3 - wv["owner"]]
        lo, hi = min(x_old, wv["x"]), max(x_old, wv["x"])
        if not wv["passed"] and lo <= target.x + PLAYER_W / 2 and hi >= target.x - PLAYER_W / 2:
            feet = target.ground + target.jump_offset
            if abs(target.ground - level) < 0.05 and feet < level + ICE_SPIKE_H:
                if self._strike(wv, spec, target, now):
                    wv["passed"] = True
            elif target.jump_offset > 0 and abs(target.ground - level) < 0.05:
                self.float_text(target, "JUMP!", (230, 230, 230), now)
                wv["passed"] = True
        return True

    def update_waves(self, now, dt):
        alive = []
        self.waves_new = []                                              # (fireball bursts made this frame)
        for wv in self.waves:
            if now < wv.get("start", 0.0):                               # (knives 2 and 3: not thrown yet)
                alive.append(wv)
                continue
            spec = PROJECTILES.get(wv.get("kind", "wave"), PROJECTILES["wave"])
            kind = wv.get("kind", "wave")
            if kind == "boom":                                           # (a fireball's burst: only drawn, a moment)
                if now - wv["born"] < 0.45:
                    alive.append(wv)
                continue
            if spec.get("charge"):                                       # LASER: aim, then the beam
                if self.update_laser(wv, spec, now):
                    alive.append(wv)
                continue
            if spec.get("lob"):                                          # FIREBALL: an arc, then a burst
                if self.update_fireball(wv, spec, now, dt):
                    alive.append(wv)
                continue
            if spec.get("ground"):                                       # ICE: spikes running along the floor
                if self.update_ice_spikes(wv, spec, now, dt):
                    alive.append(wv)
                continue
            if "vy" in wv:                                               # (knives in a fan: up / straight / down)
                wv["h"] = round(wv["h"] + wv["vy"] * dt, 4)
                if wv["h"] < -0.05 or wv["h"] > MAP_H:
                    continue                                             # (into the floor / out of sight)
            x_old = wv["x"]
            wv["x"] += wv["dir"] * spec["speed"] * dt
            end = wv.setdefault("x0", x_old) + wv["dir"] * spec["range"]
            if (wv["x"] - end) * wv["dir"] >= 0:                         # flew its whole range: last frame
                wv["x"] = end
                wv["done"] = True
            level = wv.get("level", 0.0)
            w_lo = level + wv.get("h", 0.0)                              # the wave: from w_lo up to w_hi (0.5 tall)
            w_hi = w_lo + spec.get("size", WAVE_H)
            if any(t["kind"] != "lava" and (t["kind"] != "platform" or PLATFORMS_SOLID) and t["x0"] <= wv["x"] <= t["x1"]
                   and t["top"] > w_lo + 1e-6 and t["bottom"] < w_hi - 1e-6 for t in self.terrain):
                continue                                                 # hit stone / ice: gone (flies through platforms)
            owner, target = self.players[wv["owner"]], self.players[3 - wv["owner"]]
            lo, hi = min(x_old, wv["x"]), max(x_old, wv["x"])
            if not wv["passed"] and lo <= target.x + PLAYER_W / 2 and hi >= target.x - PLAYER_W / 2:   # reached the body
                feet = target.ground + target.jump_offset
                touches = feet < w_hi - 1e-6 and feet + target.body_h > w_lo + 1e-6
                if self.winner is None and touches and now < target.mirror_until:   # energy MIRROR: it flies back
                    wv["dir"], wv["owner"], wv["x0"], wv["born"] = -wv["dir"], target.pid, wv["x"], now
                    wv.pop("done", None)
                    self.float_text(target, "REFLECT!", target.accent, now)
                    alive.append(wv)
                    continue
                if self.winner is not None:
                    why = "-"
                elif touches:                                            # the wave touches the body
                    why = self.defends(target, "wave", now)                     # (shield / dash still save you)
                elif target.jump_offset > 0.0 and feet >= w_hi - 1e-6:
                    why = "JUMP!"                                        # jumped over it (0.5 high is enough)
                elif target.body_h <= CROUCH_H and feet + PLAYER_H > w_lo + 1e-6:
                    why = "DUCK!"                                        # ducked under it
                else:
                    why = "-"                                            # on another level: it flies past
                if why is None:
                    self.hit(owner, target, spec["dmg"], now, how="ranged", fx=wv.get("kind", "wave"))
                    if spec.get("burn"):
                        self.apply_burn(owner, target, now)
                    if spec.get("slow"):
                        self.apply_slow(target, spec["slow"], now)
                    continue                                             # the wave is used up
                if why != "-":
                    self.float_text(target, why, (230, 230, 230), now)
                wv["passed"] = True                                      # it flies on past
            if -1.0 < wv["x"] < MAP_W + 1.0 and now - wv["born"] < 4.0 and not wv.get("done"):
                alive.append(wv)
        for a in alive:                                                  # two waves meeting cancel each other
            for b in alive:
                if a["owner"] == 1 and b["owner"] == 2 and not a.get("gone") and not b.get("gone") \
                        and a.get("kind", "wave") in ("wave", "knife") and b.get("kind", "wave") in ("wave", "knife") \
                        and abs(a.get("level", 0.0) + a.get("h", 0.0) - b.get("level", 0.0) - b.get("h", 0.0)) < WAVE_H \
                        and (a["x"] - b["x"]) * a["dir"] >= -0.15:
                    a["gone"] = b["gone"] = True
                    self.floaters.append({"text": "CLASH!", "x": (a["x"] + b["x"]) / 2, "y": a.get("level", 0.0) + 1.3, "t": now,
                                          "color": (255, 255, 255)})
        self.waves = [wv for wv in alive if not wv.get("gone")] + self.waves_new

    # ---------- drawing ----------
    def draw_terrain_cached(self, frame, now):
        """The detailed terrain: the still parts are drawn once per map / art style / screen size onto a copy of
        the background, then only their boxes are copied in each frame; the lava's surface and the ice walls
        move, so they are drawn every frame."""
        still = [t for t in self.terrain if t["kind"] != "ice" and "lift_base" not in t]   # (the lift moves: draw_traps)
        h, w = frame.shape[:2]
        key = (self.map_id, THEME["name"], frame.shape, len(still), round(self.U, 3), round(self.map_left, 1),
               hash(frame[::max(1, h // 9), ::max(1, w // 13)].tobytes()))    # (+ a few background pixels)
        if getattr(self, "_terrain_key", None) != key:
            pic = frame.copy()                                           # (the background, just put there)
            draw_terrain_still(pic, still, self.sx, self.sy, self.U)
            self._terrain_pic = pic
            self._terrain_boxes = terrain_boxes(still, self.sx, self.sy, self.U, frame.shape[1], frame.shape[0])
            self._terrain_key = key
        for y0, y1, x0, x1 in self._terrain_boxes:
            frame[y0:y1, x0:x1] = self._terrain_pic[y0:y1, x0:x1]
        draw_terrain_live(frame, self.terrain, self.sx, self.sy, self.U, now)

    def draw(self, frame, now):
        s = self.scale                                                   # text / HUD size
        g = self.ground_y
        U = self.U                                                       # 1 unit in pixels
        fs = self.fig                                                    # stick-figure size
        thin = max(1, int(2 * s / 1.5))
        if self.map_left > 2:                                            # map narrower than the screen: mark its ends
            for x in (self.sx(0), self.sx(MAP_W)):
                cv2.line(frame, (x, g), (x, self.sy(MAP_H)), THEME["edge"], max(1, int(2 * s)))
        if FX_ON:
            combat_fx_events(self, now)                                  # hits, landings, quakes, clashes -> effects
        self.draw_terrain_cached(frame, now)                              # stone, platforms, lava, ice walls
        draw_scene_back(frame, self, now)                                 # clouds, birds, banners, smoke (high up)
        self.draw_traps(frame, now)                                       # spikes, pillars, pads, platform, stone, fire
        for p in (self.p1, self.p2):                                     # shadows
            cv2.ellipse(frame, (self.sx(p.x), self.sy(p.ground) + int(0.03 * U)), (int(0.38 * U), int(0.07 * U)),
                        0, 0, 360, THEME["shadow"], -1)
        for p in (self.p1, self.p2):                                     # flame BLAZE: the floor is on fire
            if now < p.blaze_until:
                fy, fade = self.sy(p.blaze_level), min(1.0, (p.blaze_until - now) / 0.4)
                n = int(BLAZE_RANGE * 2 / 0.25) + 1
                for k in range(n):
                    bx = p.blaze_x - BLAZE_RANGE + k * 0.25
                    if not 0.0 <= bx <= MAP_W:
                        continue
                    hgt = (0.14 + 0.13 * abs(math.sin(now * 9 + k * 1.3))) * U * fade
                    X0 = self.sx(bx)
                    tri = np.array([(X0 - int(0.11 * U), fy), (X0 + int(0.11 * U), fy), (X0, fy - int(hgt))], np.int32)
                    cv2.fillPoly(frame, [tri], (20, 100, 245), cv2.LINE_AA)
                    tri2 = np.array([(X0 - int(0.05 * U), fy), (X0 + int(0.05 * U), fy), (X0, fy - int(hgt * 0.55))], np.int32)
                    cv2.fillPoly(frame, [tri2], (80, 210, 255), cv2.LINE_AA)
        for p in (self.p1, self.p2):                                     # ground quake (and the weapons' versions):
            X, gy = self.sx(p.x), self.sy(p.ground)                      # warning, then shock
            rng, col = p.quake_range, MOVE_COLOURS.get(p.quake_move, p.accent)
            if p.quake_move == "burst":                                  # energy BURST: a ball of light around you
                cy = self.sy(p.ground + p.jump_offset + 0.5)
                if p.quake_at > now:
                    k = 1.0 - (p.quake_at - now) / max(1e-6, p.quake_delay)
                    if FX_ON:                                            # (a ball of light swelling - no circles)
                        r = int((0.3 + 0.45 * k) * U)
                        g = _glow_roi(frame, X, cy, r, r, U)
                        if g is not None:
                            layer, x0, y0, o = g
                            cv2.circle(layer, o((X, cy)), r, _sc(p.accent, 0.35 + 0.3 * k), -1, cv2.LINE_AA)
                            cv2.circle(layer, o((X, cy)), max(1, r // 2), _sc((255, 255, 255), 0.3 + 0.3 * k), -1, cv2.LINE_AA)
                            _fx_add(frame, layer, x0, y0, blur=max(5, int(0.3 * U)))
                    else:
                        cv2.circle(frame, (X, cy), int((0.3 + 0.45 * k) * U), p.accent, max(2, int(4 * fs)), cv2.LINE_AA)
                        if int(now * 12) % 2:
                            cv2.circle(frame, (X, cy), int((rng + PLAYER_W / 2) * U), p.accent, max(1, int(1.5 * fs)),
                                       cv2.LINE_AA)
                age = now - p.quake_fx
                if 0 <= age < 0.35:
                    r = int((0.4 + (rng + PLAYER_W / 2 - 0.4) * min(1.0, age / 0.12)) * U)
                    cv2.circle(frame, (X, cy), r, (255, 255, 255), max(2, int(9 * fs * (1 - age / 0.35))), cv2.LINE_AA)
                    cv2.circle(frame, (X, cy), max(2, r - int(0.12 * U)), p.accent, max(2, int(4 * fs)), cv2.LINE_AA)
                continue
            if p.quake_at > now:                                         # the warning: the floor cracking and glowing
                k = 1.0 - (p.quake_at - now) / max(1e-6, p.quake_delay)
                reach = int((0.3 + (rng - 0.3) * k) * U)
                if FX_ON:
                    g = _glow_roi(frame, X, gy, reach, int(0.1 * U), U)
                    if g is not None:
                        layer, x0, y0, o = g
                        cv2.ellipse(layer, o((X, gy)), (reach, max(2, int(0.05 * U))), 0, 0, 360, _sc(col, 0.5 * k), -1,
                                    cv2.LINE_AA)
                        _fx_add(frame, layer, x0, y0, blur=max(5, int(0.15 * U)))
                    rr = random.Random(p.pid * 7 + int(p.quake_at * 10))
                    for side in (-1, 1):                                 # cracks running out along the floor
                        px, py = X, gy
                        for j in range(5):
                            nx = px + side * reach / 5
                            ny = gy + int(rr.uniform(-0.03, 0.03) * U)
                            cv2.line(frame, (int(px), py), (int(nx), ny), _sc(col, 0.6 + 0.4 * k), max(1, int(0.02 * U)),
                                     cv2.LINE_AA)
                            px, py = nx, ny
                    if int(now * 20) % 2:                                # pebbles hopping
                        for j in range(4):
                            bx = X + int(rr.uniform(-1, 1) * reach)
                            cv2.circle(frame, (bx, gy - int(rr.uniform(0.02, 0.1) * U * k)), max(1, int(0.03 * U)),
                                       (90, 100, 115), -1, cv2.LINE_AA)
                else:
                    cv2.ellipse(frame, (X, gy + int(0.03 * U)), (reach, int((0.05 + 0.09 * k) * U)),
                                0, 0, 360, col, max(2, int(4 * fs)))
            age = now - p.quake_fx
            if 0 <= age < 0.45 and p.quake_move != "blaze":
                step = max(4, int(0.12 * U))
                for d in (-1, 1):
                    end = self.sx(min(MAP_W, p.x + rng)) if d > 0 else self.sx(max(0.0, p.x - rng))
                    reach = int(abs(end - X) * min(1.0, age / 0.2))
                    pts = [(X + d * i, gy + int(((i // step) % 2) * 0.05 * U - 0.02 * U)) for i in range(0, reach, step)]
                    if len(pts) > 1:
                        cv2.polylines(frame, [np.array(pts, np.int32)], False, col, max(2, int(4 * fs)))
        ghosts = []                                                      # (ninjas in SMOKE: drawn faintly over it later)
        for p in (self.p1, self.p2):
            X, feet = self.sx(p.x), self.sy(p.ground + p.jump_offset)
            dtr = min(0.1, max(0.0, now - getattr(p, "anim_t", now)))   # RUNNING: from how fast it really moves
            if dtr > 0:
                vx = (p.x - getattr(p, "anim_x", p.x)) / dtr
                if now < p.dash_until + 0.05 or abs(vx) > 12:
                    vx = 0.0                                             # (a dash / a teleport is no run)
                p.anim_v = 0.6 * getattr(p, "anim_v", 0.0) + 0.4 * vx
                old_ph = getattr(p, "anim_ph", 0.0)
                p.anim_ph = old_ph + abs(p.anim_v) * dtr * 4.5
                if (FX_ON and p.on_ground and abs(p.anim_v) > RUN_FULL * 0.6
                        and int(p.anim_ph / math.pi) != int(old_ph / math.pi)):      # a foot lands: a little dust
                    if have_fx_tex():
                        _tex_part(self, "smoke_07", p.x - p.facing * 0.2, p.ground + 0.06, now, 0.45, 0.15, 0.5,
                                  (150, 150, 158), stretch=0.55, mode="over", alpha=0.4, vx=-p.facing * 0.6)
            p.anim_x, p.anim_t = p.x, now
            run = min(1.0, abs(getattr(p, "anim_v", 0.0)) / RUN_FULL) if RUN_ANIM else 0.0
            FIGHTER["run"] = (run if run > 0.08 else 0.0, getattr(p, "anim_ph", 0.0))
            hide = None
            if in_smoke(p, now):                                         # ninja in the SMOKE: hardly / not seen
                hide = SMOKE_SEEN["shared" if self.viewer_pid is None else "own" if self.viewer_pid == p.pid else "other"]
                h, w = frame.shape[:2]
                hx0, hx1 = max(0, X - int(1.6 * U)), min(w, X + int(1.6 * U))
                hy0, hy1 = max(0, feet - int(2.4 * U)), min(h, feet + int(0.4 * U))
                under = frame[hy0:hy1, hx0:hx1].copy()
            swing = weapon_of(p)["gap"]                                  # (each weapon swings at its own speed)
            attacking = 0 <= now - p.attack_started <= swing
            if FX_ON and now < p.dash_until + 0.08:                     # dash: see-through copies trailing behind
                draw_afterimages(self, frame, p, X, feet, fs * (GIANT_SIZE if now < p.giant_until else 1.0), now)
            if now < p.dash_until + 0.08:                               # dash streaks behind the fighter
                for k, hy in enumerate((0.33, 0.54, 0.75)):
                    x1, y1 = X - p.dash_dir * int(0.14 * U), feet - int(hy * U)
                    cv2.line(frame, (x1, y1), (x1 - p.dash_dir * int((0.42 - 0.1 * k) * U), y1), p.accent, max(2, int(3 * fs)))
            draw_fighter(frame, X, feet, fs * (GIANT_SIZE if now < p.giant_until else 1.0),
                         (now - p.attack_started) * ATTACK_SECONDS / swing, attacking,
                         p.facing, p.crouch_amt, not p.on_ground, p.accent, now < p.flash_until, p.attack_kind,
                         stride=p.x, moving=abs(p.x - getattr(p, "seen_x", p.x)) > 1e-4 or abs(p.walk_left) > 0.02,
                         weapon=p.weapon, cls=getattr(p, "cls", "knight"),
                         sheathed=now < p.step_until)                    # (samurai SHEATHE: until the next cut)
            FIGHTER["run"] = None
            if False and FX_ON and now < p.flash_until:                  # (old hit burst: the hit effects do it now)
                other = self.players[3 - p.pid]
                draw_hit_burst(frame, X, feet - int(0.45 * U), U, other.weapon, other.accent,
                               1.0 - (p.flash_until - now) / 0.25, getattr(other, "cls", "knight"))
            if now < p.stun_until:                                       # samurai thunder: sparks over the head
                draw_stun(frame, X, feet - int(PLAYER_H * U) - int(0.25 * U), U, now)
            if now - getattr(p, "elem_at", -10.0) < 0.35:                 # hit by an element: a ring in its colour
                a = (now - p.elem_at) / 0.35
                cv2.ellipse(frame, (X, feet - int(0.75 * U)), (int((0.35 + 0.5 * a) * U), int((0.75 + 0.3 * a) * U)), 0, 0, 360,
                            ELEM_COLORS.get(p.elem_fx, (255, 255, 255)), max(1, int(4 * fs * (1 - a))), cv2.LINE_AA)
            if now < p.burn_until or now < p.slow_until:                 # burning / frozen
                draw_status(frame, X, feet, U, now, now < p.burn_until, now < p.slow_until)
            p.seen_x = p.x                                               # (to see if it moved since the last picture)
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
            cy = feet - int(0.5 * U * (1.0 - 0.3 * p.crouch_amt))
            if FX_ON and left > 0:                                       # the guards, drawn glowing
                if now < p.aura_until:
                    fx_fire_aura(frame, X, feet, U, now)
                elif now < p.mirror_until:
                    fx_mirror_prism(frame, X, cy, U, p.accent, now)
                else:
                    fx_shield_dome(frame, X, cy, U, p.accent, now, left)
            elif left > 0 and (left > 0.4 or int(now * 12) % 2 == 0):  # shield bubble (blinks before it ends)
                if now < p.aura_until:                                   # flame AURA: a ring of fire
                    for k in range(12):
                        a = now * 5 + k * math.pi / 6
                        r = max(2, int((0.06 + 0.03 * math.sin(now * 14 + k)) * U))
                        cv2.circle(frame, (X + int(math.cos(a) * 0.56 * U), cy + int(math.sin(a) * 0.62 * U)), r,
                                   (30, 120 + 40 * (k % 3), 255), -1, cv2.LINE_AA)
                    cv2.circle(frame, (X, cy), int(0.56 * U), (40, 160, 255), max(1, int(2 * fs)), cv2.LINE_AA)
                elif now < p.mirror_until:                               # energy MIRROR: a turning hexagon
                    hexa = np.array([(X + int(math.cos(now * 2 + k * math.pi / 3) * 0.64 * U),
                                      cy + int(math.sin(now * 2 + k * math.pi / 3) * 0.64 * U)) for k in range(6)], np.int32)
                    cv2.polylines(frame, [hexa], True, p.accent, max(2, int(6 * fs)), cv2.LINE_AA)
                    cv2.polylines(frame, [hexa], True, (255, 255, 255), max(1, int(2 * fs)), cv2.LINE_AA)
                else:
                    cv2.circle(frame, (X, cy), int(0.56 * U), p.accent, max(2, int(4 * fs)))
                    cv2.circle(frame, (X, cy), int(0.51 * U), (255, 255, 255), max(1, int(1.5 * fs)))
            if FX_ON and now < p.parry_until:
                fx_parry(frame, X, feet, p.facing, U, now)
            elif now < p.parry_until:                                    # katana PARRY: ready to cut back (a glint)
                gx = X + p.facing * int(0.42 * U)
                cv2.line(frame, (gx, feet - int(1.25 * U)), (gx + p.facing * int(0.12 * U), feet - int(0.25 * U)),
                         (255, 255, 255), max(2, int(3 * fs)), cv2.LINE_AA)
                tw = int((0.05 + 0.05 * abs(math.sin(now * 16))) * U)
                gx2, gy2 = gx + p.facing * int(0.06 * U), feet - int(0.75 * U)
                cv2.line(frame, (gx2 - tw, gy2), (gx2 + tw, gy2), (255, 255, 255), max(1, int(2 * fs)), cv2.LINE_AA)
                cv2.line(frame, (gx2, gy2 - tw), (gx2, gy2 + tw), (255, 255, 255), max(1, int(2 * fs)), cv2.LINE_AA)
            draw_mage_fx(frame, self, p, X, feet, U, fs, now)                # (mage WARD / BLINK / DRAIN)
            if 0 <= now - p.spin_fx < 0.3:                               # katana SPIN: a full circle of steel
                k = (now - p.spin_fx) / 0.3
                axes = (int((PLAYER_W / 2 + SPIN_REACH) * U), int(0.32 * U))
                cv2.ellipse(frame, (X, feet - int(0.6 * U)), axes, 0, 0, int(360 * min(1.0, k * 1.6)), (255, 255, 255),
                            max(2, int(5 * fs * (1.2 - k))), cv2.LINE_AA)
                cv2.ellipse(frame, (X, feet - int(0.6 * U)), axes, 0, 0, int(360 * min(1.0, k * 1.6)), p.accent,
                            max(1, int(2 * fs)), cv2.LINE_AA)
            if hide is not None and under.size:                          # (taken off again: hidden in the smoke)
                drawn = frame[hy0:hy1, hx0:hx1].copy()
                frame[hy0:hy1, hx0:hx1] = under
                if hide > 0:
                    ghosts.append((hy0, hy1, hx0, hx1, drawn, np.any(drawn != under, axis=2), hide))
        for p in (self.p1, self.p2):                                     # ninja SMOKE: in front of everyone
            draw_smoke(frame, self, p, now)
        for hy0, hy1, hx0, hx1, drawn, mask, a in ghosts:                # ... and the ninja only as a faint ghost on it
            spot = frame[hy0:hy1, hx0:hx1]
            mix = cv2.addWeighted(drawn, a, spot, 1.0 - a, 0)
            spot[mask] = mix[mask]
        for sp in self.spells:                                           # mage METEOR / CHAIN
            draw_spell(frame, self, sp, now)
        for wv in self.waves:                                            # sword waves (at the height they were fired)
            if now < wv.get("start", 0.0):
                continue                                                 # (knives 2 and 3: not thrown yet)
            col = self.players[wv["owner"]].accent
            cx, cy = self.sx(wv["x"]), self.sy(wv.get("level", 0.0) + wv.get("h", 0.0) + WAVE_H / 2)   # as tall as it hits
            kind, d = wv.get("kind", "wave"), wv["dir"]
            if kind in ("boom", "icicle", "laser"):
                draw_special_projectile(frame, self, wv, now)
                continue
            if kind == "fireball":
                cy = self.sy(wv.get("level", 0.0) + wv.get("h", 0.0))   # (its centre: it flies in an arc)
                if FX_ON and have_fx_tex():                              # a turning ball of fire (pictures)
                    for k in range(3, 0, -1):
                        draw_tex(frame, "fire_02", cx - d * int(k * 0.16 * U), cy + int(k * 0.05 * U), (0.55 - 0.08 * k) * U,
                                 (20, 90 + 30 * k, 255), 0.6, rot=now * 400 + k * 50)
                    draw_tex(frame, "fire_01", cx, cy, 1.0 * U, (40, 150, 255), 1.0, rot=now * 500)
                    draw_tex(frame, "fire_02", cx, cy, 0.8 * U, (80, 210, 255), 0.9, rot=-now * 400)
                    draw_tex(frame, "flare_01", cx, cy, 1.4 * U, (150, 230, 255), 0.9)
                    continue
                for k in range(4, 0, -1):                                # tail
                    cv2.circle(frame, (cx - d * int(k * 0.11 * U), cy + int(math.sin(now * 20 + k) * 0.03 * U)),
                               max(2, int((0.2 - k * 0.035) * U)), (20, 70 + 30 * k, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), max(3, int(0.21 * U)), (25, 90, 245), -1, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), max(2, int(0.14 * U)), (40, 170, 255), -1, cv2.LINE_AA)
                cv2.circle(frame, (cx + d * int(0.04 * U), cy), max(1, int(0.07 * U)), (150, 240, 255), -1, cv2.LINE_AA)
                continue
            if kind == "icicle":
                pts = np.array([(cx + d * int(0.32 * U), cy), (cx, cy - int(0.1 * U)), (cx - d * int(0.3 * U), cy),
                                (cx, cy + int(0.1 * U))], np.int32)
                cv2.fillPoly(frame, [pts], (255, 222, 165), cv2.LINE_AA)
                cv2.polylines(frame, [pts], True, (230, 175, 105), max(1, int(2 * fs)), cv2.LINE_AA)
                cv2.line(frame, (cx - d * int(0.25 * U), cy), (cx + d * int(0.28 * U), cy), (255, 255, 255), max(1, int(1.5 * fs)), cv2.LINE_AA)
                continue
            if kind == "laser":
                x0 = self.sx(wv.get("x0", wv["x"]))
                cv2.line(frame, (x0, cy), (cx, cy), col, max(4, int(0.17 * U)), cv2.LINE_AA)
                cv2.line(frame, (x0, cy), (cx, cy), tuple(int(c + (255 - c) * 0.55) for c in col), max(3, int(0.09 * U)), cv2.LINE_AA)
                cv2.line(frame, (x0, cy), (cx, cy), (255, 255, 255), max(2, int(0.035 * U)), cv2.LINE_AA)
                continue
            if kind == "knife":                                          # katana: a throwing knife (small: its own height)
                cy = self.sy(wv.get("level", 0.0) + wv.get("h", 0.0) + PROJECTILES["knife"]["size"] / 2)
                draw_knife(frame, cx, cy, d, U, fs, col)
                continue
            if FX_ON and have_fx_tex():                                  # the sword wave: a crescent of light (picture)
                r_ = 0 if wv["dir"] > 0 else 180
                for k in (3, 2, 1):                                      # (a fading trail)
                    draw_tex(frame, "slash_03", cx - wv["dir"] * int(k * 0.15 * U), cy, 1.5 * U, _sc(col, 0.35 / k), 1.0, rot=r_)
                draw_tex(frame, "slash_03", cx, cy, 1.5 * U, col, 1.0, rot=r_)
                draw_tex(frame, "slash_03", cx, cy, 1.5 * U, (255, 255, 255), 0.8, rot=r_)
                draw_tex(frame, "light_01", cx, cy, 0.8 * U, _sc(col, 0.5), 0.6)
                continue
            if FX_ON:
                fx_wave_glow(frame, cx, cy, wv["dir"], U, col)
            a0, a1 = (-70, 70) if wv["dir"] > 0 else (110, 250)
            ax, ay = int(0.13 * U), int(WAVE_H / 2 * U)
            for k in range(3, 0, -1):                                    # fading trail
                tx = cx - wv["dir"] * int(k * 0.1 * U)
                cv2.ellipse(frame, (tx, cy), (ax, ay), 0, a0, a1,
                            tuple(int(c * (0.25 + 0.15 * (3 - k))) for c in col), max(2, int(5 * fs)))
            cv2.ellipse(frame, (cx, cy), (ax, ay), 0, a0, a1, col, max(3, int(9 * fs)))
            cv2.ellipse(frame, (cx, cy), (ax, ay), 0, a0, a1, (255, 255, 255), max(1, int(3 * fs)))
        for p in ((self.p1, self.p2) if VIEW["info"] else ()):          # the players' hands (only after H)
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
        FIGHTER["run"] = None                                            # (the menus draw their own walk)
        self.draw_traps_front(frame, now)                                 # falling rocks, wind
        draw_scene_front(frame, self, now)                                # embers (lava map)
        if FX_ON:
            draw_combat_fx(self, frame, now)                             # sparks, shock rings, cut flashes, dust
            apply_combat_shake(self, frame, now)                         # (the HUD and hand windows stay still)
        self.draw_hand_panels(frame, now)
        for f in (self.floaters if SHOW_FLOATS else ()):                  # floating words (stored in units)
            age = now - f["t"]
            size = .6 * s
            th = max(2, int(2 * s))
            (tw, _), _ = cv2.getTextSize(f["text"], cv2.FONT_HERSHEY_SIMPLEX, size, th)
            cv2.putText(frame, f["text"], (self.sx(f["x"]) - tw // 2, int(self.sy(f["y"]) - age * 40 * s)),
                        cv2.FONT_HERSHEY_SIMPLEX, size, f["color"], th)
        self.draw_hud(frame, now)

    viewer_pid = None       # whose hands the hand windows show: one player (two computers: you) or None = both

    def draw_hand_panels(self, frame, now):
        """ARM CONTROL: two small windows side by side in the bottom right corner (under the floor, out of the
        fight's way) show your body as the camera sees it, like a mirror. The LEFT one marks your left arm (walking:
        the grey band = your left shoulder = stand), the RIGHT one your right arm (the sword). Grey when the camera
        just lost you."""
        pic = getattr(self, "cam_pic", None)
        if pic is not None and CAM_WINDOW:                               # the camera's own picture, as it is
            H_, W_ = frame.shape[:2]
            wh = int(H_ * ARM_WINDOW_H)
            gap = max(4, int(H_ * 0.01))
            ph, pw = pic.shape[:2]
            ww = min(2 * int(wh * 0.9) + gap, int(wh * pw / max(1, ph)))
            hh = int(ww * ph / max(1, pw))
            x0, y0 = max(0, W_ - gap - ww), max(0, H_ - gap - hh)
            view = cv2.resize(pic, (W_ - gap - x0, H_ - gap - y0), interpolation=cv2.INTER_AREA)
            if getattr(self, "cam_flip", True):
                view = cv2.flip(view, 1)
            frame[y0:H_ - gap, x0:W_ - gap] = view
            p = self.players.get(self.viewer_pid)
            border = p.accent if p is not None else (150, 140, 170)
            cv2.rectangle(frame, (x0, y0), (W_ - gap - 1, H_ - gap - 1), border, max(1, int(self.U / 70)))
            return
        U = self.U
        H_, W_ = frame.shape[:2]
        wh = int(H_ * ARM_WINDOW_H)                                      # (each window: this tall ...)
        ww = int(wh * 0.9)                                               # (... and about as wide)
        gap = max(4, int(H_ * 0.01))
        bottom, top = H_ - gap, H_ - gap - wh
        p = self.players.get(self.viewer_pid)
        arm = getattr(p, "arm", None) if p is not None else None
        border = p.accent if p is not None else (150, 140, 170)
        for side, x0 in (("left", W_ - 2 * (ww + gap)), ("right", W_ - (ww + gap))):
            x0 = max(0, x0)
            x1 = min(frame.shape[1], x0 + ww)
            if x1 - x0 < 10 or bottom - top < 10:
                continue
            box = frame[top:bottom, x0:x1]
            box[:] = (box * 0.35 + np.array(THEME["panel"]) * 0.65).astype(box.dtype)   # dark see-through window
            cv2.rectangle(frame, (x0, top), (x1 - 1, bottom - 1), border, max(1, int(U / 70)))
            if arm is None or arm.view is None or now - arm.view_time > 1.0:
                continue
            age = now - arm.view_time
            lit = p.accent if age <= 0.3 else (120, 120, 120)
            dim = (110, 105, 125)
            view = {i: (vx * 4 / 3, vy) for i, (vx, vy) in zip(POSE_VIEW, arm.view)}   # (the camera picture is 4:3)
            ls, rs = view[11], view[12]
            sw = max(1e-3, math.hypot(ls[0] - rs[0], ls[1] - rs[1]))
            cw, ch = x1 - x0, bottom - top
            k = min(cw / (3.0 * sw), ch / (4.4 * sw))                     # (arms out to the sides still fit)
            cx, cy = (ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2 + 0.6 * sw
            win = frame[top:bottom, x0:x1]
            P = lambda i: (int(cw / 2 + (view[i][0] - cx) * k), int(ch / 2 + (view[i][1] - cy) * k))
            lw = max(2, int(U / 40))
            mine = ((11, 13), (13, 15)) if side == "left" else ((12, 14), (14, 16))
            if side == "left":                                           # walking: the band where it stands
                d = getattr(self, "arm_dead", ARM["dead"])
                sx_ = P(11)[0]
                half = int(d * sw * k)
                win[:, max(0, sx_ - half):max(0, sx_ + half + 1)] = (win[:, max(0, sx_ - half):max(0, sx_ + half + 1)] * 0.6
                                                                    + np.array((90, 90, 100)) * 0.4).astype(win.dtype)
                for f, col in ((-ARM["full_l"], (255, 170, 60)), (ARM["full_r"], (60, 140, 255))):
                    X_ = sx_ + int(f * sw * k)
                    if 0 <= X_ < cw:
                        cv2.line(win, (X_, 0), (X_, ch - 1), col, 1)
            for a2, b2 in POSE_BONES:
                if (a2, b2) in mine:
                    continue
                cv2.line(win, P(a2), P(b2), dim, max(1, lw // 2), cv2.LINE_AA)
            r_ = max(4, int(0.12 * sw * k))
            cv2.circle(win, P(0), r_ * 2, dim, max(1, lw // 2), cv2.LINE_AA)   # the head
            for a2, b2 in mine:
                cv2.line(win, P(a2), P(b2), lit, lw * 2, cv2.LINE_AA)
            wrist = 15 if side == "left" else 16
            cv2.circle(win, P(wrist), r_, (255, 255, 255) if age <= 0.3 else lit, -1, cv2.LINE_AA)

    def draw_hud(self, frame, now=None):
        s, w, h = self.scale, self.w, self.h
        font = cv2.FONT_HERSHEY_SIMPLEX
        bar_w, bar_h = int(w * 0.36), int(16 * s)
        top, margin = int(18 * s), int(30 * s)
        for p in (self.p1, self.p2):
            x0 = margin if p.pid == 1 else w - margin - bar_w
            ratio = p.hp / max_hp(p)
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
            wname = f"{class_of(p)['en']}  {weapon_name(p.weapon, p.cls, True)}"         # the character and weapon, on the line below
            (ww, _), _ = cv2.getTextSize(wname, font, .4 * s, max(1, int(s)))
            cv2.putText(frame, wname, (x0 if p.pid == 1 else x0 + bar_w - ww, ty + int(17 * s)), font, .4 * s,
                        p.accent, max(1, int(s)))
            if now is not None:                                          # left-hand skills: ready or cooling down
                bw, bh, gap = int(46 * s), int(16 * s), int(4 * s)
                slots = arm_slots(p)
                n = len(slots)
                bx = x0 + tw + int(14 * s) if p.pid == 1 else x0 + bar_w - tw - int(14 * s) - n * bw - (n - 1) * gap
                for k, name in enumerate(slots):
                    x1 = bx + k * (bw + gap)
                    wait = max(0.0, p.skill_ready[name] - now)
                    ready = 1.0 - min(1.0, wait / skill_cooldown(p, name))
                    cv2.rectangle(frame, (x1, ty - bh + int(3 * s)), (x1 + bw, ty + int(3 * s)), (45, 35, 55), -1)
                    cv2.rectangle(frame, (x1, ty - bh + int(3 * s)), (x1 + int(bw * ready), ty + int(3 * s)),
                                  p.accent if wait == 0 else (90, 80, 110), -1)
                    text = skill_label(p, name) if wait == 0 else f"{wait:.1f}"
                    (lw, _), _ = cv2.getTextSize(text, font, .3 * s, 1)
                    cv2.putText(frame, text, (x1 + bw // 2 - lw // 2, ty - int(1 * s)), font, .3 * s,
                                (30, 25, 40) if wait == 0 else (230, 230, 240), max(1, int(s)))
        (tw, _), _ = cv2.getTextSize("VS", font, .9 * s, max(2, int(2 * s)))
        cv2.putText(frame, "VS", (w // 2 - tw // 2, top + bar_h), font, .9 * s, (230, 220, 245), max(2, int(2 * s)))
        if VIEW["info"]:                                                 # (clean screen unless H)
            mname = f"MAP {self.map_id + 1}: {MAPS[self.map_id]['en']}"
            (tw, _), _ = cv2.getTextSize(mname, font, .4 * s, max(1, int(s)))
            cv2.putText(frame, mname, (w // 2 - tw // 2, top + bar_h + int(20 * s)), font, .4 * s, (190, 180, 215), max(1, int(s)))
        hints = [
            "RIGHT hand: L/R = walk  |  palm UP = jump (again in air = double)  |  FIST DOWN = duck  |  flick = slash",
            "JUMP + flick = JUMP SLASH (ducking can't dodge)   |   DUCK + flick = LOW SLASH (only jumping dodges)",
            "LEFT hand:  open PUSH = WAVE  |  FIST UP = SHIELD  |  FIST SWIPE = DASH  |  open UP = HEAL  |  FIST DOWN = QUAKE",
        ]
        y = int(88 * s)
        for line in (hints if VIEW["info"] else []):                      # (the moves: Esc shows them all)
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
            sub = "press R to play again (pick weapons)"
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
        slot.view, slot.view_time = [(1.0 - pt.x, pt.y) for pt in lm], now
        slot.trail.append((int(x * width), int(y * height)))
        sign = see_hand_shape(slot, lm, now, signs=role == "skill")
        is_open = sign is None and hand_is_open(lm)
        is_fist = sign is None and not is_open and hand_is_fist(lm)
        slot.sign = sign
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
    msg = {"t": round(now, 4), "sens": sens, "dz": round(me.walk_deadzone, 4),   # (2P's walking is worked out on 1P's computer)
           "wp": getattr(me, "pick", me.weapon), "cl": CLASS_PICKS.get(me.pid, getattr(me, "cls", "knight"))}   # 2P's weapon and character (K / the pick screen)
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
                        "open": is_open, "fist": is_fist, "sign": getattr(ss, "sign", None),
                        "age": round(min(now - ss.track_start, 99.0), 3)}
    return msg


def make_arm_input(me, arm_out, now):
    """2P -> 1P: what 2P's arms did (ArmControl.output()), with 2P's weapon and character."""
    return {"t": round(now, 4), "arm": arm_out,
            "wp": getattr(me, "pick", me.weapon), "cl": CLASS_PICKS.get(me.pid, getattr(me, "cls", "knight"))}


def apply_remote_input(game, p, msg, t):
    """1P's computer: feed 2P's arm look (or an old hand frame) into the game, as if it came from a camera here at time t."""
    if "arm" in msg:
        if msg.get("wp") in WEAPONS:
            p.weapon = msg["wp"]                     # 2P's weapon (picked on 2P's computer)
        if msg.get("cl") in CLASSES:
            set_class(p, msg["cl"])                  # 2P's character
        game.handle_arms(p, msg["arm"], t)
        return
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
            if s.get("sign") == "point":
                ss.point_seen = t
            elif s.get("sign") == "v":
                ss.v_seen = t
            elif s.get("open"):
                ss.open_seen = t
            elif s.get("fist"):
                ss.fist_seen = t
            ss.track_start = t - s.get("age", 99.0)
        hands["skill"] = (s["x"], s["y"])
    p.walk_deadzone = msg.get("dz", WALK_DEADZONE)   # 2P's anti-shake setting
    if msg.get("wp") in WEAPONS:
        p.weapon = msg["wp"]                         # 2P's weapon (picked on 2P's computer)
    if msg.get("cl") in CLASSES:
        set_class(p, msg["cl"])                      # 2P's character
    game.handle_player(p, hands, t, msg.get("sens", 1.0))


CX_UNTIL = ("decoy_until", "smoke_until", "haste_until", "counter_until", "step_until", "focus_until", "root_until",
            "thorns_until", "giant_until")       # (the class skills' state sent to 2P: running until ...)
CX_FX = ("decoy_fx", "slash_fx", "hook_fx", "puff_fx", "break_fx", "shove_fx", "launch_fx",
         "throw_fx")                              # (... when it happened, for drawing ...)
CX_POS = ("decoy_from", "smoke_x", "slash_from", "hook_to", "puff_from", "launch_x", "throw_from")   # (... and where)


def game_state(game, now):
    """1P -> 2P: everything 2P's screen needs (positions in units, times as ages)."""
    players = []
    for p in (game.p1, game.p2):
        players.append({
            "x": round(p.x, 4), "hp": p.hp, "jo": round(p.jump_offset, 4), "air": not p.on_ground,
            "gr": round(p.ground, 4), "f": p.facing,
            "ca": round(p.crouch_amt, 3), "cr": p.crouching, "ak": p.attack_kind,
            "aa": round(min(now - p.attack_started, 99.0), 3), "fl": round(max(0.0, p.flash_until - now), 3),
            "hx": getattr(p, "hit_fx", "slash_normal"),
            "ja": round(min(now - p.jump_at, 99.0), 3), "aj": round(min(now - p.air_jump_at, 99.0), 3),
            "act": p.action[0], "acta": round(min(now - p.action[1], 99.0), 3),
            "sk": p.skill_action[0], "ska": round(min(now - p.skill_action[1], 99.0), 3),
            "cd": [round(max(0.0, p.skill_ready[k] - now), 2) for k in SKILLS],
            "sh": round(max(0.0, p.shield_until - now), 3), "da": round(max(0.0, p.dash_until - now), 3),
            "dd": p.dash_dir, "qa": round(max(0.0, p.quake_at - now), 3) if p.quake_at > 0 else 0.0,
            "qf": round(min(now - p.quake_fx, 99.0), 3), "hf": round(min(now - p.heal_fx, 99.0), 3),
            "wp": p.weapon, "cl": p.cls, "sn": round(max(0.0, p.stun_until - now), 3),
            "ef": [p.elem_fx, round(min(now - p.elem_at, 99.0), 3)] if hasattr(p, "elem_at") else None, "bu": round(max(0.0, p.burn_until - now), 3), "sl": round(max(0.0, p.slow_until - now), 3),
            "qm": p.quake_move, "qr": p.quake_range, "qdl": p.quake_delay,       # (the weapons' own moves)
            "pa": round(max(0.0, p.parry_until - now), 3), "au": round(max(0.0, p.aura_until - now), 3),
            "mi": round(max(0.0, p.mirror_until - now), 3), "spf": round(min(now - p.spin_fx, 99.0), 3),
            "bz": [round(p.blaze_x, 3), round(p.blaze_level, 3), round(max(0.0, p.blaze_until - now), 3)],
            "wd": [p.ward_hp, round(max(0.0, p.ward_until - now), 3)],                # (mage spells)
            "bk": [round(min(now - p.blink_fx, 99.0), 3), round(p.blink_from, 3)], "dr": round(min(now - p.drain_fx, 99.0), 3),
            "cx": {"u": [round(max(0.0, getattr(p, f) - now), 3) for f in CX_UNTIL],     # (class skills)
                   "f": [round(min(now - getattr(p, f), 99.0), 3) for f in CX_FX],
                   "p": [round(getattr(p, f), 3) for f in CX_POS]}})
    return {"state": players, "win": game.winner.pid if game.winner is not None else 0, "map": game.map_id,
            "wv": [{"x": round(wv["x"], 4), "d": wv["dir"], "o": wv["owner"], "h": wv.get("h", 0.0),
                    "air": wv.get("air", False), "lv": wv.get("level", 0.0), "k": wv.get("kind", "wave"),
                    "x0": round(wv.get("x0", wv["x"]), 4), "a": round(now - wv.get("born", now), 3),
                    "f": round(now - wv["fired"], 3) if wv.get("fired") else -1,
                    "st": round(now - wv["stop"], 3) if wv.get("stop") else -1}
                   for wv in game.waves if now >= wv.get("start", 0.0)],
            "iw": [[round(t["x0"], 3), round(t["x1"], 3), round(t.get("bottom", 0.0), 3), round(t["top"], 3),
                    round(t.get("until", now) - now, 3)] for t in game.terrain if t["kind"] == "ice"],   # ice walls
            "fx": [{"s": f["text"], "x": round(f["x"], 4), "y": round(f["y"], 4),
                    "a": round(now - f["t"], 3), "c": list(f["color"])} for f in game.floaters],
            "tt": round(now - game.trap_t0, 3) if game.trap_t0 is not None else -1.0,      # the trap clock
            "pk": [round(min(now - k, 99.0), 3) for k in game.pad_kick],
            "pc": [round(c, 2) for c in game.pad_charge],                      # how full each jump pad is
            "rp": {str(m): xs for m, xs in game.rock_plan.items()},                   # where falling rocks land
            "sp": [[sp["kind"], sp["owner"], round(sp["x"], 3), round(sp["level"], 3), round(sp["at"] - now, 3),
                    round(now - sp["born"], 3)] for sp in game.spells]}     # mage meteors / lightning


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
        p.jump_at, p.air_jump_at = now - d.get("ja", 99.0), now - d.get("aj", 99.0)
        p.flash_until = now + d["fl"]
        p.hit_fx = d.get("hx", "slash_normal")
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
        if d.get("wp") in WEAPONS:
            p.weapon = d["wp"]                          # (each player's weapon, for drawing)
        if d.get("cl") in CLASSES:
            p.cls = d["cl"]                             # (and character: the HP comes with the state)
        p.stun_until = now + d.get("sn", 0.0) if d.get("sn", 0.0) > 0 else -10.0
        if d.get("ef"):
            p.elem_fx, p.elem_at = d["ef"][0], now - d["ef"][1]
        p.burn_until = now + d.get("bu", 0.0) if d.get("bu", 0.0) > 0 else -10.0
        p.slow_until = now + d.get("sl", 0.0) if d.get("sl", 0.0) > 0 else -10.0
        p.quake_move, p.quake_range, p.quake_delay = d.get("qm", "quake"), d.get("qr", QUAKE_RANGE), d.get("qdl", QUAKE_DELAY)
        p.parry_until = now + d.get("pa", 0.0) if d.get("pa", 0.0) > 0 else -10.0
        p.aura_until = now + d.get("au", 0.0) if d.get("au", 0.0) > 0 else -10.0
        p.mirror_until = now + d.get("mi", 0.0) if d.get("mi", 0.0) > 0 else -10.0
        p.spin_fx = now - d.get("spf", 99.0)
        bz = d.get("bz") or [0.0, 0.0, 0.0]
        p.blaze_x, p.blaze_level = bz[0], bz[1]
        p.blaze_until = now + bz[2] if bz[2] > 0 else -10.0
        wd = d.get("wd") or [0, 0.0]
        p.ward_hp, p.ward_until = wd[0], (now + wd[1] if wd[1] > 0 else -10.0)
        bk = d.get("bk") or [99.0, p.x]
        p.blink_fx, p.blink_from = now - bk[0], bk[1]
        p.drain_fx = now - d.get("dr", 99.0)
        cx = d.get("cx")
        if isinstance(cx, dict):
            for f, v in zip(CX_UNTIL, cx.get("u", [])):
                setattr(p, f, now + v if v > 0 else -10.0)
            for f, v in zip(CX_FX, cx.get("f", [])):
                setattr(p, f, now - v)
            for f, v in zip(CX_POS, cx.get("p", [])):
                setattr(p, f, v)
    game.winner = game.players.get(st["win"])
    game.waves = [{"x": wv["x"], "dir": wv["d"], "owner": wv["o"], "born": now - wv.get("a", 0.0), "passed": True,
                   "h": wv.get("h", 0.0), "air": wv.get("air", False), "level": wv.get("lv", 0.0),
                   "kind": wv.get("k", "wave"), "x0": wv.get("x0", wv["x"]),
                   **({"fired": now - wv["f"]} if wv.get("f", -1) >= 0 else {}),
                   **({"stop": now - wv["st"]} if wv.get("st", -1) >= 0 else {})}
                  for wv in st.get("wv", [])]
    game.terrain = [t for t in game.terrain if t["kind"] != "ice"] + [      # the map + 1P's computer's ice walls
        {"kind": "ice", "x0": a, "x1": b, "bottom": lo, "top": hi, "until": now + left} for a, b, lo, hi, left in st.get("iw", [])]
    game.floaters = [{"text": f["s"], "x": f["x"], "y": f["y"],
                      "t": now - f["a"], "color": tuple(f["c"])} for f in st["fx"]]
    game.remote_view = True                                     # (the traps: drawn from 1P's trap clock)
    tt = st.get("tt", -1.0)
    game.trap_t0 = now - tt if tt >= 0 else None
    game.pad_kick = [now - a for a in st.get("pk", [])] or game.pad_kick
    game.pad_charge = st.get("pc", game.pad_charge)
    game.rock_plan = {int(m): xs for m, xs in st.get("rp", {}).items()}
    game.spells = [{"kind": k, "owner": o, "x": x, "level": lv, "at": now + left, "born": now - age, "done": left <= 0}
                   for k, o, x, lv, left, age in st.get("sp", [])]


# =========================== how-to-play screen (Esc) ===========================
HELP_FONTS = (                      # (file, which face inside it); the first one that exists is used
    ("C:/Windows/Fonts/msjhbd.ttc", 0), ("C:/Windows/Fonts/msjh.ttc", 0),       # Microsoft JhengHei (Windows)
    ("C:/Windows/Fonts/mingliu.ttc", 0), ("C:/Windows/Fonts/msyh.ttc", 0),
    ("/System/Library/Fonts/PingFang.ttc", 2), ("/System/Library/Fonts/STHeiti Medium.ttc", 0),   # macOS
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 3),                 # Linux (Noto Sans CJK TC)
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 3),
)
_help_cache = {}


HELP_WEAPONS = {1: "longsword", 2: "longsword"}   # the weapons the how-to-play screen (Esc) explains
HELP_CLASSES = {1: "knight", 2: "knight"}         # ... and the characters


def _help_pids(pid):
    return (pid,) if pid in (1, 2) else (1, 2)


def _help_dmg(kind, pid):
    """Damage of a slash for this player (or both: "1P 8 / 2P 10" when they differ), with weapon and character."""
    vals = []
    for q in _help_pids(pid):
        fake = type("P", (), {"weapon": HELP_WEAPONS.get(q, "longsword")})()
        vals.append(max(1, int(round(slash_damage(fake, kind) * CLASSES[HELP_CLASSES.get(q, "knight")]["melee"]))))
    if len(set(vals)) == 1:
        return str(vals[0])
    return " / ".join(f"{q}P {v}" for q, v in zip(_help_pids(pid), vals))


def _help_speed(pid, zh):
    """How fast this player (or each player) walks, when it isn't the normal speed."""
    parts = []
    for q in _help_pids(pid) if pid in (1, 2) else ():           # (two players: it's on the bottom line)
        c = CLASSES[HELP_CLASSES.get(q, "knight")]
        if c["speed"] != 1.0:
            who = "" if pid in (1, 2) else f"{q}P "
            parts.append(f"{who}{c['zh']}走路速度 ×{c['speed']:g}" if zh else f"{who}{c['en'].lower()} walks x{c['speed']:g}")
    if not parts:
        return ""
    return ("（" + "，".join(parts) + "）") if zh else (" (" + ", ".join(parts) + ")")


def _help_class_line(pid, zh):
    """The bottom line: what each character is good at and what its element does."""
    out = []
    for q in _help_pids(pid):
        c = CLASSES[HELP_CLASSES.get(q, "knight")]
        head = "" if pid in (1, 2) else f"{q}P "
        if zh:
            out.append(f"{head}{c['zh']}：血量 {c['hp']}、移速 ×{c['speed']:g}、近戰 ×{c['melee']:g}、遠程 ×{c['ranged']:g}"
                       f"　{c['tip']}")
        else:
            out.append(f"{head}{c['en']}: HP {c['hp']}, speed x{c['speed']:g}, melee x{c['melee']:g}, ranged x{c['ranged']:g}"
                       f"  {c['tip_en']}")
    return "　　|　　".join(out) if zh else "   |   ".join(out)
HELP_MOVES = {      # the longer how-to-play text of each weapon move (zh, en)
    "wave": ("飛 4 格，高 0.5 格，傷害 10。地上放的跳 0.5 格閃，空中放的蹲下閃。",
             "Flies 4 units, 0.5 tall, 10 damage. From the ground: jump to dodge; from the air: duck."),
    "shield": ("1.5 秒內擋下所有攻擊。", "Blocks every attack for 1.5 s."),
    "quake": ("0.35 秒後左右 1.5 格震地，傷害 8，跳起來閃。空中砸會直接摔下去震地，傷害 10。",
              "0.35 s later the floor shakes 1.5 units around you, 8 damage unless they jump. In the air: slam down, 10."),
    "knife": ("一次扇形丟出 3 把飛刀（往上、平、往下），越飛越散開，每把傷害 4。", "3 knives at once in a fan (up, level, down), 4 damage each."),
    "parry": ("0.7 秒內被砍、被打中都擋下；被砍的話立刻反砍對方 10。", "For 0.7 s every hit is blocked; a slash gets cut back for 10."),
    "spin": ("原地轉一圈，前面和後面 1.2 格內都砍得到，傷害 9。蹲下閃得掉。",
             "Spin on the spot: hits front AND back within 1.2 units, 9 damage. Ducking dodges it."),
    "fireball": ("火球拋物線丟出，落地爆炸，周圍 1 格傷害 8＋燒 2 秒。跳不掉，要跑離落點。",
                 "Lobbed in an arc, bursts where it lands: 8 + burns 2 s within 1 unit. Run away from where it lands."),
    "aura": ("1.2 秒內擋下所有攻擊；這時砍你的人會著火。", "Blocks everything for 1.2 s; whoever slashes you catches fire."),
    "blaze": ("0.35 秒後身邊 2 格地面燒 2.5 秒，站在上面每 0.5 秒 -2，跳起來不會燒。空中砸：落地處著火。",
              "The floor 2 units around you burns 2.5 s: -2 every 0.5 s standing in it. Jump over it."),
    "icicle": ("地上一路冒出冰刺 4.5 格，傷害 6，打中冰凍 2 秒（走路變一半慢）。跳過去就躲掉。",
               "Ice spikes burst up along the floor 4.5 units: 6 damage, frozen 2 s. Jump over them."),
    "icewall": ("面前立一道 1.3 格高的冰牆 3 秒，擋住飛行招式和走路（自己的也擋）。",
                "A 1.3-tall ice wall in front of you for 3 s: stops flying moves and walking (yours too)."),
    "freeze": ("0.35 秒後左右 2 格冰凍：傷害 6，冰凍 2.5 秒，跳起來閃。空中砸：傷害 8。",
               "0.35 s later: 6 damage 2 units around + frozen 2.5 s, jump to dodge. In the air: slam, 8."),
    "laser": ("先瞄準 0.35 秒（出現一條細線），再整條射穿 6 格，傷害 9。看到細線就跳或離開那條線。",
              "Aims 0.35 s (a thin line), then a 6-unit beam, 9 damage. See the line: jump or get off it."),
    "mirror": ("1 秒內飛來的招式全部彈回去打對方；砍你的也擋下。", "For 1 s flying moves bounce back at their owner; slashes are blocked."),
    "burst": ("0.6 秒後身邊 2 格（上下也算）爆炸，傷害 10。跳起來閃不掉，要衝刺或擋。",
              "0.6 s later explodes 2 units around you (up and down too): 10. Jumping doesn't help."),
}
HELP_MOVES.update({   # the mage's spells, and plain dash / heal (for mixed cards: one mage, one not)
    "meteor": ("0.9 秒後隕石砸在對手站的位置，傷害 11。地上先出現紅圈，走開就躲掉。",
               "0.9 s later a meteor lands where they stood: 8 (x1.4 for the mage = 11). A red ring shows where: move away."),
    "ward": ("身邊出現粉紅色屏障 4 秒，先替你吸收 15 點傷害，吸完就破。",
             "A pink bubble for 4 s: it soaks up the first 15 damage."),
    "chain": ("前方 1.2、2.4、3.6 格依序落雷，每道 5 傷害（×1.4 = 7）。跳起來也躲不掉，要退開或擋。",
              "Lightning 1.2, 2.4 and 3.6 ahead, one after another, 5 each (x1.4 = 7). Jumping won't help: back off."),
    "blink": ("瞬間移動 3 格，可以穿過對手（不能穿進石頭）。",
              "Teleport 3 units, even past them (not into stone)."),
    "drain": ("對手在 3 格內時，吸走他 6 血補給自己；太遠不會放出來。",
              "If they're within 3 units: take 6 HP from them. Too far: nothing happens."),
    "dash": ("往那邊衝 5 格，衝的時候打不到你。空中衝會停在空中。", "Dash 5 units that way, nothing hits you."),
    "decoy": ("2.5 秒內被打到時，挨打的是一根木頭，你閃到對手背後，完全不痛。", "2.5 s: a hit only hits a log, and you appear behind them."),
    "smoke": ("在你身邊丟煙霧 3 秒（1.6 格），對手在煙裡走路只剩一半速度。", "Smoke 1.6 around you for 3 s: they walk at half speed in it."),
    "haste": ("5 秒內走路速度 ×1.6。", "Walk x1.6 for 5 s."),
    "iaido": ("瞬間往前斬 2.5 格，路上的對手 12 傷害（×1.15 = 14）。", "Flash 2.5 units ahead: who's in the way takes 12 (x1.15 = 14)."),
    "counter": ("1 秒內被打到：完全不痛，立刻反砍 10。", "1 s: a hit does nothing and you cut back 10."),
    "hook": ("鎖鏈飛出去，把 4.5 格內的對手拉到你面前，3 傷害，定住 0.3 秒。", "A chain pulls them (4.5 range) right in front of you: 3, held 0.3 s."),
    "shadow": ("瞬間繞到對手背後。", "Appear right behind them."),
    "break": ("往前方 1.4 格重劈，15 傷害。護盾擋不住，還會被打破。", "A heavy cut 1.4 ahead: 15. Shields can't stop it: they break."),
    "sheathe": ("收刀蓄力，0.8 秒不能走；4 秒內的下一刀傷害 ×2。", "Sheathe: 0.8 s you can't walk; your next cut within 4 s does x2."),
    "focus": ("6 秒內揮刀傷害 ×1.3。", "Cuts x1.3 for 6 s."),
    "shove": ("一掌把前方 1.8 格內的對手打飛 3.5 格，6 傷害。", "A palm blast: whoever is 1.8 ahead flies 3.5 away, 6."),
    "thorns": ("3.5 秒內被砍只痛一半，砍你的人反受 6 傷害並被彈開。", "3.5 s: cuts do half, and who cuts you takes 6 and bounces off."),
    "launch": ("3.5 格內站在地上的對手被石柱頂上天，7 傷害，1 秒不能動。跳起來就躲掉。", "A rock pillar throws them up (3.5, on the ground): 7, held 1 s. Jump it."),
    "throw": ("抓住 1.3 格內的對手，往你揮的方向摔出去 3 格，12 傷害。護盾擋不住。", "Grab them (1.3) and throw them 3 the way you swipe: 12. Shields don't help."),
    "giant": ("5 秒內身體變大，受到的傷害只剩 6 成。", "5 s: you grow, damage to you x0.6."),
    "heal": (f"回復 {HEAL_HP} HP。", f"Get {HEAL_HP} HP back."),
})
HELP_GESTURE = {"wave": ("左手張開往對手推。", "Open left hand PUSHED toward the enemy. ", "左手：張開推", "LEFT: PUSH"),
                "dash": ("左手握拳往左或往右快揮。", "Left FIST swiped left / right. ", "左手：握拳快揮", "LEFT: SWIPE"),
                "heal": ("左手張開往上舉。", "Open left hand raised UP. ", "左手：張開舉", "LEFT: HAND UP"),
                "shield": ("左手握拳往上舉。", "Left FIST raised UP. ", "左手：握拳舉", "LEFT: FIST UP"),
                "quake": ("左手握拳往下砸。", "Left FIST slammed DOWN. ", "左手：握拳砸", "LEFT: FIST DOWN")}


def _weapon_card(slot, pid, zh):
    """A how-to-play card for a WAVE / SHIELD / QUAKE gesture: what it does with the weapon of this player
    (two computers), or of both players (one computer: one card for both if they do the same)."""
    pids = (pid,) if pid in (1, 2) else (1, 2)
    moves = [CLASS_MOVES[HELP_CLASSES[q]][slot] if HELP_CLASSES.get(q) in CLASS_MOVES else
             WEAPON_MOVES.get(HELP_WEAPONS.get(q), WEAPON_MOVES["longsword"]).get(slot, slot) for q in pids]
    gests = [gesture_of(HELP_CLASSES.get(q, "knight"), slot) for q in pids]
    icon = "g:%s:%s" % gests[0] if len(set(gests)) == 1 and gests[0] != gesture_of("knight", slot) else slot
    if len(set(moves)) == 1 and len(set(gests)) == 1 and gests[0] != gesture_of("knight", slot):
        m, (h_zh, h_en) = MOVES[moves[0]], HELP_MOVES[moves[0]]
        g = gesture_name(HELP_CLASSES.get(pids[0], "knight"), slot, zh)
        if zh:
            return (f"左手：{m['zh']}", icon, g + "。" + h_zh + f"冷卻 {m['cd']:g} 秒。")
        return (f"LEFT: {m['en']}", icon, g + ". " + h_en + f" {m['cd']:g} s cooldown.")
    if len(set(gests)) > 1:                                  # two players, two ways: say each one
        if zh:
            return (f"左手技能（{'、'.join(MOVES[mv]['zh'] for mv in moves)}）", icon,
                    "".join(f"{q}P {gesture_name(HELP_CLASSES.get(q, 'knight'), slot, True, True)}＝{MOVES[mv]['zh']}：{MOVES[mv]['tip']}。"
                            for q, mv in zip(pids, moves)))
        return (f"LEFT: {' / '.join(MOVES[mv]['en'] for mv in moves)}", icon,
                " ".join(f"{q}P {gesture_name(HELP_CLASSES.get(q, 'knight'), slot, False, True)} = {MOVES[mv]['en']}: {MOVES[mv]['tip_en']}."
                         for q, mv in zip(pids, moves)))
    if len(set(moves)) == 1:
        m, (h_zh, h_en) = MOVES[moves[0]], HELP_MOVES[moves[0]]
        if zh:
            return (f"左手：{m['zh']}", slot, HELP_GESTURE[slot][0] + h_zh + f"冷卻 {m['cd']:g} 秒。")
        return (f"LEFT: {m['en']}", slot, HELP_GESTURE[slot][1] + h_en + f" {m['cd']:g} s cooldown.")
    if zh:
        return (HELP_GESTURE[slot][2], slot, "".join(f"{q}P {MOVES[mv]['zh']}：{MOVES[mv]['tip']}。" for q, mv in zip(pids, moves)))
    return (HELP_GESTURE[slot][3], slot, " ".join(f"{q}P {MOVES[mv]['en']}: {MOVES[mv]['tip_en']}." for q, mv in zip(pids, moves)))


def _mage_card(card, slot, pid, zh):
    """The plain DASH / HEAL card, or a class's own skill there (any class but the knight)."""
    if any(HELP_CLASSES.get(q) in CLASS_MOVES for q in _help_pids(pid)):
        return _weapon_card(slot, pid, zh)
    return card


def _arm_card(slot, pid, zh):
    """A how-to-play card for one of the three arm skills (ranged / quake / dash) with this player's character and weapon."""
    q = pid if pid in (1, 2) else 1
    cls, wp = HELP_CLASSES.get(q, "knight"), HELP_WEAPONS.get(q, "longsword")
    fold_slot = arm_slots(cls)[1] if slot == "dash" else None            # (the fold card: this character's fold skill)
    real = fold_slot or slot
    move = CLASS_MOVES[cls][real] if cls in CLASS_MOVES else WEAPON_MOVES.get(wp, WEAPON_MOVES["longsword"]).get(real, real)
    m, (h_zh, h_en) = MOVES[move], HELP_MOVES.get(move, ("", ""))
    how = {"wave": ("右手很快地往上甩，甩到肩膀以上（要劈之前慢慢舉手，才不會變成這招）。",
                    "Flick the right hand UP fast, ending above the shoulder (raise it slowly before a chop). "),
           "quake": ("右手往右邊伸出去放平（大約肩膀高，手肘不用打直），停住 0.3 秒。",
                     "Hold the right arm out FLAT to the right at shoulder height, still for 0.3 s. "),
           "dash": ("右手往旁邊伸直到肩膀高停住 0.4 秒＝往右衝；橫過胸前伸到左肩外停住＝往左衝。",
                    "Hold the right arm straight out to the right (dash right) or across past the left shoulder (dash left). ")}[slot]
    icon = {"wave": "a:wave", "quake": "a:quake", "dash": "a:dash"}[slot]
    fold = slot == "dash"                                               # (the right forearm folded left)
    if fold and fold_slot != "dash":
        how = ("右手手肘抬到右肩外側（差不多肩膀高），前臂往左折到胸前＝馬上使出。",
               "Elbow out to the right at shoulder height, fold the forearm LEFT across the chest: at once. ")
    elif fold and move in PROJECTILES:
        how = ("右手手肘抬到右肩外側（差不多肩膀高），前臂往左折到胸前＝朝對手射出。",
               "Elbow out to the right at shoulder height, fold the forearm LEFT across the chest: thrown at them. ")
    elif fold:
        how = ("右手手肘抬到右肩外側（差不多肩膀高），前臂往左折到胸前＝往走路的方向用（站著就往對手的方向）。",
               "Elbow out to the right, fold the forearm LEFT across the chest: the way you walk (standing: forward). ")
    if zh:
        head = {"wave": "右手上甩", "quake": "右手放平", "dash": "右手往左折" if fold else "右手伸出"}[slot]
        return (f"{head}：{m['zh']}", icon, how[0] + h_zh + f"冷卻 {m['cd']:g} 秒。")
    head = {"wave": "FLICK UP", "quake": "ARM FLAT", "dash": "FOLD LEFT" if fold else "ARM OUT"}[slot]
    return (f"{head}: {m['en']}", icon, how[1] + h_en + f" {m['cd']:g} s cooldown.")


def _help_texts(pid, zh):
    """pid 1 / 2 = 'you are this player' (online), 0 = both players on one computer. ARM CONTROL: the arm moves."""
    if zh:
        if pid == 1:
            who = f"你是 1P（黃色，在左邊）　　職業：{CLASSES[HELP_CLASSES[1]]['zh']}　　武器：{weapon_name(HELP_WEAPONS[1], HELP_CLASSES[1])}"
        elif pid == 2:
            who = f"你是 2P（藍色，在右邊）　　職業：{CLASSES[HELP_CLASSES[2]]['zh']}　　武器：{weapon_name(HELP_WEAPONS[2], HELP_CLASSES[2])}"
        else:
            who = (f"1P（黃色）：{CLASSES[HELP_CLASSES[1]]['zh']}．{weapon_name(HELP_WEAPONS[1], HELP_CLASSES[1])}      "
                   f"2P（藍色）：{CLASSES[HELP_CLASSES[2]]['zh']}．{weapon_name(HELP_WEAPONS[2], HELP_CLASSES[2])}")
        return {
            "title": "怎麼玩（手臂偵測）",
            "keys": "ESC 關閉說明   X 左右相反   H 顯示資訊   S 設定   T 換畫風   K 換職業   G 換造型   M 換地圖   V 音效   B 音樂   R 重新開始   Q 離開",
            "who": who,
            "cards": [
                ("走路", "a:walk", "左肩是中間點：左手腕在左肩右邊＝往右走，在左邊＝往左走，速度都一樣（手伸多遠都一樣快）"
                 + _help_speed(pid, True) + "。手腕在肩膀附近、或手垂下休息＝站著。角色永遠面對對手。"),
                ("跳 / 三段跳 / 蹬牆", "a:jump", "左手快速往上抬過肩＝跳，空中再抬＝二段跳、三段跳。往右上／左上抬＝往那邊跳。"
                 "在空中貼著牆（地圖兩端）再抬＝蹬牆往反方向跳，可以一直連跳。空中最多再跳 2 次（三段跳）。"),
                ("往下劈", "a:chop", f"右手從胸口以上快速往下＝揮劍，砍前方 1 格。傷害 {_help_dmg('normal', pid)}；"
                 f"在空中劈＝跳劈 {_help_dmg('jump', pid)}。"),
                ("往左 / 往右揮", "a:side", "右手快速往右（或往左）揮＝轉向那邊揮劍，可以砍背後的對手。"
                 "往右揮完手移回來不算往左揮。"),
                _arm_card("wave", pid, True),
                _arm_card("dash", pid, True),
            ],
            "rules": "站到鏡頭前：要拍到肩膀和兩隻手 · 左手走路跳躍、右手揮刀和技能 · 沒有蹲下 · 跳起來閃地面的劍氣和冰刺 · 衝刺閃全部",
            "tips": _help_class_line(pid, True),
        }
    if pid == 1:
        who = f"You are 1P (yellow, on the left)   {CLASSES[HELP_CLASSES[1]]['en']}   weapon: {weapon_name(HELP_WEAPONS[1], HELP_CLASSES[1], True)}"
    elif pid == 2:
        who = f"You are 2P (blue, on the right)   {CLASSES[HELP_CLASSES[2]]['en']}   weapon: {weapon_name(HELP_WEAPONS[2], HELP_CLASSES[2], True)}"
    else:
        who = (f"1P (yellow): {CLASSES[HELP_CLASSES[1]]['en']} / {weapon_name(HELP_WEAPONS[1], HELP_CLASSES[1], True)}    "
               f"2P (blue): {CLASSES[HELP_CLASSES[2]]['en']} / {weapon_name(HELP_WEAPONS[2], HELP_CLASSES[2], True)}")
    return {
        "title": "HOW TO PLAY (arm control)",
        "keys": "ESC close   X swap L/R   H info   S settings   T style   K fighter   G look   M map   V sound   B music   R restart   Q quit",
        "who": who,
        "cards": [
            ("WALK", "a:walk", "Your left shoulder is the middle: left wrist right of it = walk right, left of it = walk left, "
             "always the same speed" + _help_speed(pid, False) + ". Near the shoulder or hanging down = stand. You always face the other player."),
            ("JUMP / TRIPLE", "a:jump", "Flick the left hand UP fast, above the shoulder: jump 1 unit; again in the air = double, then triple jump. Up-right / up-left: a leap that way. In the air by a wall: a wall jump. "
             "A slow raise does nothing. Jump up through 1-high platforms; higher ones (balconies) stop your head - use a pad or the double jump."),
            ("CHOP", "a:chop", f"Right hand from chest height quickly DOWN: a slash 1 unit ahead, {_help_dmg('normal', pid)} damage; "
             f"in the air a jump slash, {_help_dmg('jump', pid)}."),
            ("SLASH LEFT / RIGHT", "a:side", "Right hand quickly RIGHT (or LEFT): turn that way and slash - even behind you. "
             "The hand coming back doesn't count."),
            _arm_card("wave", pid, False),
            _arm_card("dash", pid, False),
        ],
        "rules": "Shoulders and both arms in the camera  ·  Left arm: walk, jump  ·  Right arm: sword, skills  ·  Jump: ground waves, ice spikes  ·  Dash: all",
        "tips": _help_class_line(pid, False),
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

    def sign(x, y, col, which):                     # ☝ / ✌: a fist with one or two fingers up
        hand(x, y + 10 * u, col, fist=True)
        for k in range(1 if which == "point" else 2):
            fx = x - 24 * u + k * 15 * u
            d.rounded_rectangle((fx, y - 50 * u, fx + 12 * u, y - 12 * u), radius=5 * u, fill=col)

    if kind.startswith("a:"):                        # ARM CONTROL: a little person (as in a mirror) and the arm move
        what = kind[2:]
        x, y = cx, cy + 6 * u
        lw = max(2, int(5 * u))
        d.ellipse((x - 12 * u, y - 74 * u, x + 12 * u, y - 50 * u), outline=white, width=lw)
        d.line((x, y - 50 * u, x, y + 14 * u), fill=white, width=lw)
        for s_ in (-1, 1):
            d.line((x, y + 14 * u, x + s_ * 16 * u, y + 56 * u), fill=white, width=lw)
        lsh, rsh = (x - 16 * u, y - 40 * u), (x + 16 * u, y - 40 * u)
        arms = {"walk": ((-62, -34), (22, 20)), "jump": ((-26, -96), (22, 20)), "chop": ((-22, 20), (30, -92)),
                "side": ((-22, 20), (70, -34)), "wave": ((-22, 20), (34, -98)), "quake": ((-22, 20), (20, -112)),
                "dash": ((-22, 20), (88, -40))}.get(what, ((-22, 20), (22, 20)))
        (lx, ly), (rx, ry) = arms
        d.line((lsh[0], lsh[1], x + lx * u, y + ly * u), fill=accent if what in ("walk", "jump") else white, width=lw + 2)
        if what == "quake":                          # flat: the right arm held straight out at shoulder height
            d.line((rsh[0], rsh[1], rsh[0] + 84 * u, rsh[1]), fill=accent, width=lw + 2)
            for k in range(3):                       # (held: a little pause mark over the hand)
                d.line((rsh[0] + (66 + 8 * k) * u, rsh[1] - 26 * u, rsh[0] + (66 + 8 * k) * u, rsh[1] - 12 * u),
                       fill=accent, width=max(2, lw - 2))
        elif what == "dash":                         # the fold: elbow out to the right, the forearm folded back left
            ex, ey = rsh[0] + 46 * u, rsh[1] + 6 * u
            d.line((rsh[0], rsh[1], ex, ey), fill=accent, width=lw + 2)
            d.line((ex, ey, x + 2 * u, y - 64 * u), fill=accent, width=lw + 2)
        else:
            d.line((rsh[0], rsh[1], x + rx * u, y + ry * u), fill=accent if what in ("chop", "side", "wave", "quake") else white,
                   width=lw + 2)
        if what == "walk":
            arrow(x - 70 * u, y + 76 * u, x - 120 * u, y + 76 * u, accent)
            arrow(x - 30 * u, y + 76 * u, x + 20 * u, y + 76 * u, accent)
        elif what == "jump":
            arrow(x - 64 * u, y - 20 * u, x - 64 * u, y - 100 * u, accent)
        elif what == "chop":
            arrow(x + 70 * u, y - 96 * u, x + 70 * u, y - 4 * u, accent)
        elif what == "side":
            arrow(x + 70 * u, y - 4 * u, x + 120 * u, y - 4 * u, accent)
            arrow(x + 60 * u, y + 20 * u, x + 10 * u, y + 20 * u, accent)
        elif what == "wave":
            arrow(x + 76 * u, y + 10 * u, x + 76 * u, y - 100 * u, accent)
            arrow(x + 92 * u, y + 10 * u, x + 92 * u, y - 70 * u, accent)
        elif what == "dash":
            arrow(x + 80 * u, y - 92 * u, x + 26 * u, y - 92 * u, accent)       # (fold it to the left)
        return

    if kind.startswith("g:"):                        # a class's own gesture: the shape and an arrow for the motion
        _, shape, motion = kind.split(":")
        hx, hy = (cx - 30 * u, cy + 8 * u) if motion in ("up", "down") else (cx - 10 * u, cy - 4 * u)
        if shape in ("point", "v"):
            sign(hx, hy, white, shape)
        else:
            hand(hx, hy, white, fist=shape == "fist")
        if motion == "up":
            arrow(cx + 48 * u, cy + 40 * u, cx + 48 * u, cy - 44 * u, accent)
        elif motion == "down":
            arrow(cx + 48 * u, cy - 40 * u, cx + 48 * u, cy + 44 * u, accent)
        elif motion == "fwd":
            arrow(cx - 40 * u, cy + 60 * u, cx + 70 * u, cy + 60 * u, accent)
        elif motion == "back":
            arrow(cx + 50 * u, cy + 60 * u, cx - 60 * u, cy + 60 * u, accent)
        else:
            arrow(cx - 30 * u, cy + 60 * u, cx - 90 * u, cy + 60 * u, accent)
            arrow(cx + 10 * u, cy + 60 * u, cx + 70 * u, cy + 60 * u, accent)
        return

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
        if d.textlength(cur + tok, font=font) <= width or not cur:
            cur += tok
        elif tok in no_start:                           # punctuation never starts a line: the character
            k = len(cur)                                # before it goes down with it (nothing sticks out)
            while k > 1 and cur[k - 1] in no_start:
                k -= 1
            k -= 1
            if k <= 0 or cur[k] in no_end:
                cur += tok
            else:
                lines.append(cur[:k].rstrip())
                cur = cur[k:] + tok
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
    key = (width, height, pid, HELP_WEAPONS[1], HELP_WEAPONS[2], HELP_CLASSES[1], HELP_CLASSES[2])   # (other weapons / characters)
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

    cols = 6 if len(t["cards"]) > 8 else 4                         # (arm control: 7 cards, 4 + 3)
    rows = 2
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
    center(t["tips"], height - 66 * u, small if pid not in (1, 2) else mid, accent)   # (the characters)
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


def windows_timer_1ms():
    """Windows: ask for 1 ms timer steps while the game runs. Without it (Python 3.9 and older) time.sleep and
    cv2.waitKey wait in 15.6 ms steps, so frames come out unevenly and the whole game judders."""
    try:
        ctypes.windll.winmm.timeBeginPeriod(1)
        import atexit
        atexit.register(ctypes.windll.winmm.timeEndPeriod, 1)
    except (AttributeError, OSError):
        pass                                            # (not Windows)


# =========================== sound effects ===========================
# Every sound is made here by the program (no sound files needed), played with pygame (pip install pygame).
# Without pygame on Windows, winsound plays them one at a time; with neither the game is silent. V: sound on / off.
# The sounds come from what happens in the game (the words that float up, a slash starting, a jump, the traps),
# so on 2P's screen (online) they play just the same.
SOUND = True                # False: no sound at all
SOUND_VOLUME = 0.6          # 0..1
SOUND_DIR = "sounds"        # your own sound files: put e.g. hit.wav (or .ogg / .mp3) in a "sounds" folder next to this
                            # program and it is used instead of the made-up one (names: SOUND_LOUD below)
_SR = 22050                 # samples per second


def _snd_t(sec):
    return np.arange(int(_SR * sec)) / _SR


def _snd_env(n, attack=0.005, decay=6.0):
    """Quick rise, then dying away (decay: how fast)."""
    t = np.arange(n) / _SR
    a = np.clip(t / max(attack, 1e-4), 0.0, 1.0)
    return a * np.exp(-decay * t)


def _snd_bell(n, peak=0.4):
    """Rises to its loudest at `peak` (0..1 of the way), then fades."""
    x = np.linspace(0.0, 1.0, n)
    return np.where(x < peak, x / peak, (1.0 - x) / (1.0 - peak)) ** 1.5


def _snd_noise(sec, seed=0):
    return np.random.default_rng(seed).uniform(-1.0, 1.0, int(_SR * sec))


def _snd_low(x, k):
    """Duller (only the low part): an average over k samples."""
    k = max(1, int(k))
    return np.convolve(x, np.ones(k) / k, mode="same")


def _snd_sweep(f0, f1, sec, shape=np.sin):
    f = np.linspace(f0, f1, int(_SR * sec))
    return shape(2 * np.pi * np.cumsum(f) / _SR)


def _snd_mix(*parts):
    n = max(len(p) for p in parts)
    out = np.zeros(n)
    for p in parts:
        out[:len(p)] += p
    return out


def _snd_at(x, delay):
    return np.concatenate([np.zeros(int(_SR * delay)), x])


def _snd_clang(freqs, sec, decay=7.0, seed=0):
    t = _snd_t(sec)
    out = sum(np.sin(2 * np.pi * f * t) * np.exp(-decay * (1.0 + i * 0.6) * t) / (1 + i * 0.5) for i, f in enumerate(freqs))
    click = _snd_low(_snd_noise(0.01, seed), 2) * 0.8
    return _snd_mix(out, click)


def make_sounds():
    """All the sound effects: {name: samples between -1 and 1}."""
    S = {}
    def whoosh(sec, k, seed, peak=0.4):
        n = _snd_noise(sec, seed)
        return (_snd_low(n, k) - 0.6 * _snd_low(n, k * 6)) * _snd_bell(len(n), peak) * 2.2
    S["slash"] = whoosh(0.2, 3, 1, 0.3)
    S["whiff"] = whoosh(0.14, 4, 2) * 0.5
    t = _snd_t(0.22)
    S["hit"] = _snd_mix(_snd_sweep(110, 45, 0.22) * np.exp(-14 * t), _snd_low(_snd_noise(0.05, 3), 3) * _snd_env(int(_SR * 0.05), 0.001, 60))
    S["hit_big"] = _snd_mix(S["hit"] * 1.2, _snd_low(_snd_noise(0.25, 4), 8) * _snd_env(int(_SR * 0.25), 0.002, 12) * 0.7)
    S["clang"] = _snd_clang((520, 1310, 2050, 2900), 0.45, 7, 5)
    S["jump"] = np.tanh(2 * _snd_sweep(260, 620, 0.11)) * _snd_env(int(_SR * 0.11), 0.003, 18) * 0.5
    S["jump2"] = np.tanh(2 * _snd_sweep(420, 980, 0.11)) * _snd_env(int(_SR * 0.11), 0.003, 18) * 0.5
    t = _snd_t(0.12)
    S["land"] = _snd_mix(np.sin(2 * np.pi * 70 * t) * np.exp(-30 * t), _snd_low(_snd_noise(0.06, 6), 6) * _snd_env(int(_SR * 0.06), 0.001, 50) * 0.6) * 0.45
    S["dash"] = whoosh(0.28, 2, 7, 0.25)
    t = _snd_t(0.4)
    S["wave"] = _snd_mix(_snd_sweep(950, 280, 0.4) * (0.6 + 0.4 * np.sin(2 * np.pi * 28 * t)) * _snd_bell(len(t), 0.15) * 0.7,
                         whoosh(0.4, 3, 8, 0.2) * 0.5)
    n = _snd_noise(0.55, 9)
    crackle = (np.random.default_rng(10).random(len(n)) > 0.996) * np.random.default_rng(11).uniform(-1, 1, len(n)) * 3
    S["fire"] = (_snd_low(n, 5) * 1.6 + _snd_low(crackle, 2)) * _snd_bell(len(n), 0.25)
    t = _snd_t(0.32)
    saw = lambda ph: 2 * ((ph / (2 * np.pi)) % 1.0) - 1
    S["laser"] = _snd_sweep(1400, 500, 0.32, saw) * (0.7 + 0.3 * np.sin(2 * np.pi * 40 * t)) * _snd_env(len(t), 0.003, 6) * 0.5
    S["knife"] = _snd_mix(*[_snd_at(whoosh(0.07, 1, 12 + i, 0.3) * 0.8, i * 0.06) for i in range(3)])
    S["ice"] = _snd_mix(*[_snd_at(np.sin(2 * np.pi * f * _snd_t(0.25)) * _snd_env(int(_SR * 0.25), 0.002, 14) * 0.4, d)
                          for f, d in ((2100, 0), (2790, 0.05), (3330, 0.1), (2490, 0.16))])
    S["charge"] = _snd_sweep(55, 170, 0.35) * _snd_bell(int(_SR * 0.35), 0.8) * 0.8
    t = _snd_t(0.8)
    S["boom"] = _snd_mix(_snd_sweep(70, 32, 0.8) * np.exp(-5 * t), _snd_low(_snd_noise(0.8, 13), 30) * 4 * _snd_env(len(t), 0.005, 4))
    t = _snd_t(0.55)
    S["shield"] = sum(np.sin(2 * np.pi * f * t) for f in (440, 554, 659, 880)) / 4 * (0.7 + 0.3 * np.sin(2 * np.pi * 9 * t)) \
        * _snd_bell(len(t), 0.2)
    S["heal"] = _snd_mix(*[_snd_at(np.sin(2 * np.pi * f * _snd_t(0.2)) * _snd_env(int(_SR * 0.2), 0.004, 9) * 0.5, i * 0.07)
                           for i, f in enumerate((523, 659, 784, 1046))])
    t = _snd_t(0.38)
    S["spin"] = whoosh(0.38, 3, 14, 0.5) * (0.5 + 0.5 * np.abs(np.sin(2 * np.pi * 5 * t)))
    S["zing"] = _snd_sweep(600, 2400, 0.25) * _snd_env(int(_SR * 0.25), 0.002, 8) * 0.5
    S["counter"] = _snd_mix(S["clang"], _snd_at(S["zing"], 0.05))
    t = _snd_t(0.4)
    S["boing"] = np.sin(2 * np.pi * np.cumsum(150 + 270 * t / 0.4 + 25 * np.sin(2 * np.pi * 18 * t)) / _SR) * np.exp(-5 * t) * 0.8
    S["spike"] = _snd_mix(_snd_clang((1800, 2600, 3900), 0.25, 14, 15) * 0.6,
                          (_snd_noise(0.08, 16) - _snd_low(_snd_noise(0.08, 16), 4)) * _snd_env(int(_SR * 0.08), 0.001, 40))
    S["rattle"] = _snd_mix(*[_snd_at(_snd_low(_snd_noise(0.015, 17 + i), 2) * 0.5, i * 0.09) for i in range(6)])
    t = _snd_t(0.7)
    S["creak"] = _snd_low(np.sign(np.sin(2 * np.pi * np.cumsum(75 + 12 * np.sin(2 * np.pi * 3 * t)) / _SR)), 20) * _snd_bell(len(t), 0.5) * 0.5
    S["crash"] = _snd_mix(S["boom"], _snd_low(_snd_noise(0.6, 18), 4) * _snd_env(int(_SR * 0.6), 0.002, 6) * 0.9,
                          _snd_clang((210, 470, 830), 0.6, 5, 19) * 0.5)
    t = _snd_t(1.6)
    S["rumble"] = (_snd_low(_snd_noise(1.6, 20), 60) * 5 + np.sin(2 * np.pi * 42 * t) * 0.4) * _snd_bell(len(t), 0.3)
    S["bubble"] = _snd_mix(*[_snd_at(_snd_sweep(f, f * 1.8, 0.06) * _snd_env(int(_SR * 0.06), 0.003, 40) * 0.45, d)
                             for f, d in ((220, 0.0), (310, 0.17), (260, 0.33), (400, 0.5), (280, 0.68), (350, 0.85))])
    n = _snd_noise(1.0, 21)
    S["roar"] = (_snd_low(n, 9) * 1.8 + _snd_low(n, 40) * 2.5) * _snd_bell(len(n), 0.15)
    t = _snd_t(0.25)
    S["rock"] = _snd_mix(np.sin(2 * np.pi * 60 * t) * np.exp(-18 * t), _snd_low(_snd_noise(0.2, 22), 3) * _snd_env(int(_SR * 0.2), 0.001, 22) * 0.8)
    S["lava_hit"] = _snd_mix(S["rock"] * 0.7, (_snd_noise(0.35, 23) - _snd_low(_snd_noise(0.35, 23), 3)) * _snd_env(int(_SR * 0.35), 0.003, 7) * 0.5)
    t = _snd_t(3.0)
    n = _snd_noise(3.0, 24)
    S["wind"] = (_snd_low(n, 25) * 3.0 * (0.6 + 0.4 * np.sin(2 * np.pi * 0.9 * t)) + np.sin(2 * np.pi * 620 * t) * 0.05
                 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.7 * t))) * _snd_bell(len(t), 0.2)
    t = _snd_t(1.3)
    S["ko"] = _snd_mix(S["boom"] * 1.2, sum(np.sin(2 * np.pi * f * t) for f in (196, 247, 294)) / 3 * _snd_bell(len(t), 0.1) * 0.5)
    S["sizzle"] = (_snd_noise(0.3, 25) - _snd_low(_snd_noise(0.3, 25), 2)) * _snd_env(int(_SR * 0.3), 0.002, 9) * 0.4
    # the classes' own skills
    S["chain"] = _snd_mix(whoosh(0.18, 2, 26, 0.3) * 0.6,
                          *[_snd_at(_snd_clang((1900 + 300 * (i % 3), 3100), 0.06, 40, 27 + i) * 0.35, 0.03 + i * 0.025) for i in range(7)])
    n = _snd_noise(0.45, 34)
    S["poof"] = (_snd_low(n, 12) * 2.5 + _snd_low(n, 3) * 0.6) * _snd_env(len(n), 0.01, 7)
    t = _snd_t(0.9)
    n = _snd_noise(0.9, 35)
    S["thunder"] = _snd_mix((n - _snd_low(n, 3)) * _snd_env(len(n), 0.001, 25) * 1.2,
                            _snd_low(n, 40) * 6 * _snd_env(len(n), 0.03, 3), np.sin(2 * np.pi * 45 * t) * _snd_env(len(t), 0.01, 4) * 0.4)
    t = _snd_t(0.6)
    S["magic"] = _snd_mix(*[_snd_at(np.sin(2 * np.pi * f * _snd_t(0.35)) * _snd_env(int(_SR * 0.35), 0.01, 7) * 0.35, i * 0.045)
                            for i, f in enumerate((880, 1175, 1397, 1760, 2349))],
                          np.sin(2 * np.pi * 440 * t + 3 * np.sin(2 * np.pi * 7 * t)) * _snd_bell(len(t), 0.3) * 0.25)
    S["drain"] = _snd_mix(_snd_sweep(900, 220, 0.6) * (0.6 + 0.4 * np.sin(2 * np.pi * 14 * _snd_t(0.6))) * _snd_bell(int(_SR * 0.6), 0.3) * 0.5,
                          S["magic"][::-1] * 0.4)
    t = _snd_t(0.2)
    S["punch"] = _snd_mix(np.sin(2 * np.pi * np.cumsum(np.linspace(160, 50, len(t))) / _SR) * np.exp(-16 * t),
                          _snd_low(_snd_noise(0.12, 36), 2) * _snd_env(int(_SR * 0.12), 0.001, 35) * 0.7, whoosh(0.15, 2, 37, 0.2) * 0.4)
    S["sheath"] = _snd_mix(whoosh(0.25, 1, 38, 0.6) * 0.4, _snd_at(_snd_clang((1650, 2480, 3700), 0.3, 12, 39), 0.22))
    t = _snd_t(0.9)
    S["growl"] = _snd_low(np.tanh(3 * np.sin(2 * np.pi * np.cumsum(70 + 18 * np.sin(2 * np.pi * 6 * t)) / _SR))
                          + _snd_low(_snd_noise(0.9, 40), 6) * 0.6, 8) * _snd_bell(len(t), 0.3)
    S["meteor"] = _snd_mix(_snd_sweep(1700, 300, 0.85) * _snd_bell(int(_SR * 0.85), 0.7) * 0.45,
                           _snd_low(_snd_noise(0.85, 41), 6) * _snd_bell(int(_SR * 0.85), 0.8) * 1.2)
    S["throw"] = _snd_mix(whoosh(0.3, 2, 42, 0.5), _snd_at(S["land"] * 2.0, 0.28))
    S["break"] = _snd_mix(S["clang"], _snd_at(S["crash"] * 0.6, 0.02))
    for k, v in S.items():                                                # each as loud as the others, a little room left
        S[k] = v / max(1e-6, np.abs(v).max()) * 0.9
    return S


MUSIC = True                # background music (B: on / off)
MUSIC_VOLUME = 0.32         # 0..1 (under the sound effects)
# your own music: put music_street / music_temple / music_falls / music_forge (or just music) .ogg / .mp3 / .wav
# in the "sounds" folder: it plays instead of the made-up track
MUSIC_STYLES = {   # bpm, key (MIDI note), the scale, the chord roots (one a bar), the lead sound, the drums
    "street": {"bpm": 124, "root": 45, "scale": (0, 3, 5, 7, 10), "chords": (0, 8, 3, 10), "lead": "saw", "drums": "club", "seed": 1},
    "temple": {"bpm": 100, "root": 50, "scale": (0, 2, 5, 7, 9), "chords": (0, 5, 3, 7), "lead": "pluck", "drums": "taiko", "seed": 2},
    "falls": {"bpm": 92, "root": 52, "scale": (0, 2, 4, 7, 9), "chords": (0, 9, 5, 7), "lead": "flute", "drums": "soft", "seed": 3},
    "forge": {"bpm": 144, "root": 40, "scale": (0, 1, 5, 7, 8), "chords": (0, 1, 0, 10), "lead": "dist", "drums": "metal", "seed": 4},
}


def _midi_hz(m):
    return 440.0 * 2 ** ((m - 69) / 12.0)


def make_music(kind, bars=16):
    """An original fight-music loop for a stage (samples between -1 and 1, loops without a gap)."""
    st = MUSIC_STYLES.get(kind, MUSIC_STYLES["street"])
    rng = np.random.default_rng(st["seed"])
    beat = 60.0 / st["bpm"]
    total = int(_SR * beat * 4 * bars)
    out = np.zeros(total + _SR * 2)

    def put(x, at, vol=1.0):
        i = int(at * _SR)
        out[i:i + len(x)] += x[:len(out) - i] * vol

    def tone(f, sec, how, att=0.005, dec=4.0):
        t = _snd_t(sec)
        ph = f * t
        if how == "saw":
            x = _snd_low(2 * (ph % 1.0) - 1, 3) + 0.5 * (2 * ((ph * 1.005) % 1.0) - 1)
        elif how == "square":
            x = np.sign(np.sin(2 * np.pi * ph)) * 0.6
        elif how == "pluck":
            x = (2 * (ph % 1.0) - 1) * np.exp(-9 * t) + np.sin(2 * np.pi * ph) * 0.6
            x = _snd_low(x, 2)
        elif how == "flute":
            vib = 1 + 0.006 * np.sin(2 * np.pi * 5.5 * t) * np.clip(t * 3, 0, 1)
            x = np.sin(2 * np.pi * np.cumsum(f * vib) / _SR) + 0.15 * np.sin(4 * np.pi * np.cumsum(f * vib) / _SR)
            x += _snd_low(_snd_noise(sec, int(f) % 97), 4) * 0.08
            att = 0.06
        elif how == "dist":
            x = np.tanh(4 * (2 * (ph % 1.0) - 1 + 0.5 * (2 * ((ph * 0.997) % 1.0) - 1)))
            x = _snd_low(x, 4)
        else:
            x = np.sin(2 * np.pi * ph)
        a = np.clip(t / att, 0, 1) * np.exp(-dec * t)
        rel = np.clip((sec - t) / 0.03, 0, 1)
        return x * a * rel

    def kick(f0=130, f1=45, dec=11):
        t = _snd_t(0.35)
        return np.sin(2 * np.pi * np.cumsum(f1 + (f0 - f1) * np.exp(-30 * t)) / _SR) * np.exp(-dec * t)

    def noise_hit(sec, k, dec, seed):
        n = _snd_noise(sec, seed)
        return (n - _snd_low(n, k)) * _snd_env(len(n), 0.001, dec)

    def snare(seed):
        t = _snd_t(0.2)
        return np.sin(2 * np.pi * 185 * t) * np.exp(-25 * t) * 0.5 + noise_hit(0.2, 3, 18, seed) * 0.8

    def taiko(seed, f=70):
        t = _snd_t(0.6)
        return np.sin(2 * np.pi * np.cumsum(f * (1 + 0.4 * np.exp(-20 * t))) / _SR) * np.exp(-6 * t) \
            + _snd_low(_snd_noise(0.6, seed), 8) * np.exp(-14 * t) * 0.8

    root, scale, lead = st["root"], st["scale"], st["lead"]
    notes = [root + 12 + o + 12 * k for k in range(2) for o in scale]          # the melody's notes (two octaves)
    motif = []                                                                  # a 2-bar tune, then varied
    i = rng.integers(2, 5)
    for step in range(16):
        if rng.random() < (0.25 if lead != "flute" else 0.4):
            motif.append(None)
            continue
        i = int(np.clip(i + rng.choice((-2, -1, -1, 1, 1, 2)), 0, len(notes) - 1))
        motif.append(i)
    for bar in range(bars):
        t0 = bar * 4 * beat
        ch = root + st["chords"][bar % len(st["chords"])]
        part = bar // 4                                                         # 0: start, 1/3: full, 2: lighter
        # drums
        for b in range(4):
            tb = t0 + b * beat
            d = st["drums"]
            if d == "club":
                put(kick(), tb, 0.9)
                if b % 2:
                    put(snare(bar * 4 + b), tb, 0.55)
                for h in range(2):
                    put(noise_hit(0.05, 2, 60, bar * 8 + b * 2 + h), tb + h * beat / 2, 0.25 if h else 0.12)
            elif d == "taiko":
                if b in (0, 2) or (part % 2 and b == 3):
                    put(taiko(bar * 4 + b, 62 if b == 0 else 74), tb, 0.9)
                if b == 3:
                    put(taiko(bar * 4 + b + 50, 90), tb + beat / 2, 0.5)
                put(noise_hit(0.03, 2, 80, bar * 9 + b), tb + beat / 2, 0.12)
            elif d == "soft":
                if b in (0, 2):
                    put(kick(90, 45, 9), tb, 0.6)
                if b == 2:
                    put(noise_hit(0.15, 3, 20, bar + b), tb, 0.18)
                put(noise_hit(0.04, 2, 70, bar * 7 + b), tb + beat / 2, 0.08)
            else:                                                               # metal: double kicks, loud snare
                put(kick(150, 45, 14), tb, 0.85)
                put(kick(150, 45, 14), tb + beat / 2, 0.6)
                if b % 2:
                    put(snare(bar * 4 + b + 7), tb, 0.7)
                put(noise_hit(0.08, 2, 30, bar * 5 + b), tb, 0.15)
        if part == 0 and bar < 2:
            continue                                                            # (the first bars: drums only)
        # bass: eighth notes on the chord's root
        for e in range(8):
            if st["drums"] == "soft" and e % 2:
                continue
            f = _midi_hz(ch - 12 + (12 if (st["drums"] == "metal" and e % 4 == 3) else 0))
            put(tone(f, beat / 2 * 0.9, "square" if st["drums"] in ("club", "metal") else "sine", 0.003, 6), t0 + e * beat / 2, 0.35)
        # a soft chord under it all
        for o in (0, 3 if 3 in scale else 4, 7):
            put(tone(_midi_hz(ch + 12 + o), beat * 4, "sine", 0.3, 0.4), t0, 0.07)
        # the tune (eighth notes): the motif, the second time a little changed
        if part == 2 and bar % 2:
            continue
        for k in range(8):
            m = motif[(bar % 2) * 8 + k]
            if m is None:
                continue
            if part == 3 and k % 4 == 3:
                m = min(len(notes) - 1, m + 2)
            put(tone(_midi_hz(notes[m]), beat / 2 * (1.6 if lead == "flute" else 0.95), lead, 0.005, 3.0 if lead == "flute" else 5.0),
                t0 + k * beat / 2, 0.22 if lead != "dist" else 0.16)
    out[:len(out) - total] += out[total:]                                       # (tails wrap to the start: no gap)
    out = out[:total]
    out = np.tanh(out / max(1e-6, np.abs(out).max()) * 1.4) * 0.9
    return out


SOUND_LOUD = {"slash": 0.55, "whiff": 0.35, "hit": 0.9, "hit_big": 1.0, "clang": 0.7, "jump": 0.35, "jump2": 0.35, "land": 0.3,
              "dash": 0.55, "wave": 0.6, "fire": 0.6, "laser": 0.5, "knife": 0.55, "ice": 0.5, "charge": 0.5, "boom": 0.9,
              "shield": 0.45, "heal": 0.5, "spin": 0.6, "zing": 0.5, "counter": 0.8, "boing": 0.6, "spike": 0.6, "rattle": 0.35,
              "creak": 0.45, "crash": 0.9, "rumble": 0.7, "bubble": 0.4, "roar": 0.7, "rock": 0.6, "lava_hit": 0.6, "wind": 0.45,
              "ko": 1.0, "sizzle": 0.4, "chain": 0.6, "poof": 0.55, "thunder": 0.85, "magic": 0.5, "drain": 0.55,
              "punch": 0.8, "sheath": 0.6, "growl": 0.7, "meteor": 0.6, "throw": 0.75, "break": 0.85}


class Sfx:
    """Makes the sounds, plays them, and listens to the game for what should make one (watch, once a frame)."""

    def __init__(self):
        self.on = SOUND
        self.backend = None
        self.sounds = {}
        self.wav = {}
        self.seen = {}
        self.game_id = None
        if not SOUND:
            return
        try:
            data = make_sounds()
        except Exception as e:                                            # (never stop the game over sound)
            print("Sound effects could not be made:", e)
            return
        try:
            os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
            import pygame
            pygame.mixer.pre_init(_SR, -16, 2, 512)
            pygame.mixer.init()
            pygame.mixer.set_num_channels(24)
            pygame.mixer.set_reserved(1)                                  # (channel 0: the music)
            for k, v in data.items():
                a = (v * 32767 * SOUND_VOLUME * SOUND_LOUD.get(k, 0.6)).astype(np.int16)
                self.sounds[k] = pygame.sndarray.make_sound(np.ascontiguousarray(np.column_stack([a, a])))
            folder = Path(__file__).resolve().parent / SOUND_DIR          # your own sound files win
            own = []
            for k in list(self.sounds):
                for ext in (".wav", ".ogg", ".mp3"):
                    path = folder / (k + ext)
                    if path.exists():
                        try:
                            snd = pygame.mixer.Sound(str(path))
                            snd.set_volume(SOUND_VOLUME)
                            self.sounds[k] = snd
                            own.append(k)
                        except Exception as e:
                            print("Could not play", path.name, ":", e)
                        break
            self.backend = "pygame"
            if MUSIC:                                                     # make every stage's music now, in the background
                for kind in MUSIC_STYLES:
                    self._music_track(kind)
            print("Sound: on (pygame). V: all sound off / on, B: music off / on." + (f" Your own sounds: {', '.join(own)}" if own else ""))
            return
        except Exception as e:
            print("pygame not found or no sound device:", e)
        # no pygame: Windows' own player (MCI), several sounds at once and the music; else winsound, one at a time
        try:
            self._dir = Path(tempfile.mkdtemp(prefix="fighter_sound_"))
            for k, v in data.items():                                     # every sound as a .wav file
                self.wav[k] = str(self._write_wav(self._dir / (k + ".wav"), v * SOUND_VOLUME * SOUND_LOUD.get(k, 0.6)))
            folder = Path(__file__).resolve().parent / SOUND_DIR          # your own sound files win
            for k in list(self.wav):
                for ext in (".wav", ".mp3"):
                    if (folder / (k + ext)).exists():
                        self.wav[k] = str(folder / (k + ext))
                        break
        except Exception as e:
            print("Sound: off (could not write the sounds:", e, ")")
            return
        try:
            import ctypes
            self._mci_dll = ctypes.windll.winmm
            self._mci_buf = ctypes.create_unicode_buffer(256)
            self._mci_open = {}                                           # sound -> [aliases], each can play at once
            self._mci_next = {}
            if self._mci("open \"%s\" type waveaudio alias fighter_test" % self.wav["hit"]) == 0:
                self._mci("close fighter_test")
                self.backend = "mci"
                for k, path in self.wav.items():                          # one copy of each ready now (no wait later)
                    kind = "waveaudio" if path.lower().endswith(".wav") else "mpegvideo"
                    if self._mci("open \"%s\" type %s alias fx_%s_0" % (path, kind, k)) == 0:
                        self._mci_open[k] = ["fx_%s_0" % k]
                if MUSIC:
                    self.tracks, self.making = {}, set()
                    for kind in MUSIC_STYLES:
                        self._music_track(kind)
                print("Sound: on (Windows player, no pygame needed). V: all sound off / on, B: music off / on.")
                return
            print("Sound: the Windows player (MCI) did not start:", self._mci_error())
        except Exception as e:
            print("Sound: no Windows player (MCI):", e)
        try:
            import winsound
            self._winsound = winsound
            self.backend = "winsound"
            print("Sound: on (winsound: one sound at a time, no music; pip install pygame for better sound).")
        except Exception:
            print("Sound: off (no pygame, no Windows sound). pip install pygame")

    @staticmethod
    def _write_wav(path, samples):
        import wave
        a = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(_SR); w.writeframes(a.tobytes())
        return path

    def _mci(self, command):
        """One command to Windows' player (MCI); 0 = it worked."""
        return self._mci_dll.mciSendStringW(command, self._mci_buf, 255, 0)

    def _mci_error(self):
        return ""

    def _mci_play(self, name):
        """Play a sound with MCI: a few copies of each, so the same sound can play over itself."""
        path = self.wav.get(name)
        if path is None:
            return
        aliases = self._mci_open.setdefault(name, [])
        k = self._mci_next.get(name, 0)
        if k >= len(aliases):                                             # open one more copy (at most 3)
            alias = "fx_%s_%d" % (name, k)
            kind = "waveaudio" if path.lower().endswith(".wav") else "mpegvideo"
            if self._mci("open \"%s\" type %s alias %s" % (path, kind, alias)) != 0:
                return
            aliases.append(alias)
        alias = aliases[k]
        self._mci_next[name] = (k + 1) % 3
        self._mci("play %s from 0" % alias)

    def toggle(self):
        self.on = not self.on
        if not self.on and self.backend == "pygame":
            import pygame
            pygame.mixer.stop()
        if not self.on and self.backend == "mci":
            self._mci("stop bgm")
        self.music_kind = None                                            # (the music starts again if it's on)

    def toggle_music(self):
        self.music_on = not getattr(self, "music_on", MUSIC)
        if not self.music_on and self.backend == "mci":
            self._mci("stop bgm")
        if not self.music_on and self.backend == "pygame":
            try:
                import pygame
                pygame.mixer.Channel(0).fadeout(400)
            except Exception:
                pass
        self.music_kind = None

    def _music_track(self, kind):
        """This stage's music: your own file if there is one, else made up (in the background, it takes a moment).
        pygame: a Sound; the Windows player: the file's path."""
        if self.backend == "mci" or getattr(self, "_mci_dll", None) is not None and self.backend != "pygame":
            return self._music_file(kind)
        import pygame
        if not hasattr(self, "tracks"):
            self.tracks, self.making = {}, set()
        if kind in self.tracks:
            return self.tracks[kind]
        folder = Path(__file__).resolve().parent / SOUND_DIR
        for name in ("music_" + kind, "music"):
            for ext in (".ogg", ".mp3", ".wav"):
                path = folder / (name + ext)
                if path.exists():
                    try:
                        snd = pygame.mixer.Sound(str(path))
                        self.tracks[kind] = snd
                        return snd
                    except Exception as e:
                        print("Could not play", path.name, ":", e)
        if kind not in self.making:
            self.making.add(kind)
            if not hasattr(self, "_todo"):
                self._todo = []

                def work():                                               # one after another, in the background
                    while self._todo:
                        k = self._todo.pop(0)
                        try:
                            a = (make_music(k) * 32767).astype(np.int16)
                            self.tracks[k] = pygame.sndarray.make_sound(np.ascontiguousarray(np.column_stack([a, a])))
                        except Exception as e:
                            print("Music could not be made:", e)
                            self.tracks[k] = None
                    del self._todo
                self._todo.append(kind)
                threading.Thread(target=work, daemon=True).start()
            else:
                self._todo.append(kind)
        return None

    def music_ready(self, wait=0.0):
        """True once every stage's music is made (waits up to `wait` seconds)."""
        end = time.monotonic() + wait
        while True:
            if all(k in getattr(self, "tracks", {}) for k in MUSIC_STYLES):
                return True
            if time.monotonic() >= end:
                return False
            time.sleep(0.02)

    def _music_file(self, kind):
        """The Windows player plays music from a file: yours, or the made-up track written to a .wav."""
        if not hasattr(self, "tracks"):
            self.tracks, self.making = {}, set()
        if kind in self.tracks:
            return self.tracks[kind]
        folder = Path(__file__).resolve().parent / SOUND_DIR
        for name in ("music_" + kind, "music"):
            for ext in (".mp3", ".wav", ".wma"):
                if (folder / (name + ext)).exists():
                    self.tracks[kind] = str(folder / (name + ext))
                    return self.tracks[kind]
        if kind not in self.making:
            self.making.add(kind)

            def work():
                try:
                    self.tracks[kind] = str(self._write_wav(self._dir / ("music_%s.wav" % kind), make_music(kind)))
                except Exception as e:
                    print("Music could not be made:", e)
                    self.tracks[kind] = None
            threading.Thread(target=work, daemon=True).start()
        return None

    def music(self, kind):
        """Keep this stage's music playing (call every frame)."""
        if self.backend not in ("pygame", "mci") or not self.on or not getattr(self, "music_on", MUSIC):
            return
        if getattr(self, "music_kind", None) == kind:
            return
        if self.backend == "mci":
            path = self._music_file(kind)
            if path is None:
                return                                                    # (still being made: next frame)
            self._mci("close bgm")
            if self._mci("open \"%s\" type mpegvideo alias bgm" % path) == 0:
                self._mci("setaudio bgm volume to %d" % int(1000 * MUSIC_VOLUME))
                self._mci("play bgm repeat")
            self.music_kind = kind
            return
        try:
            import pygame
            snd = self._music_track(kind)
            if snd is None:
                return                                                    # (still being made: next frame)
            ch = pygame.mixer.Channel(0)
            ch.set_volume(MUSIC_VOLUME)
            ch.play(snd, loops=-1, fade_ms=900)
            self.music_kind = kind
        except Exception as e:
            print("Music:", e)
            self.music_kind = kind

    def play(self, name, vol=1.0):
        if not self.on or self.backend is None:
            return
        try:
            if self.backend == "pygame":
                s = self.sounds.get(name)
                if s is not None:
                    ch = s.play()
                    if ch is not None:
                        ch.set_volume(max(0.0, min(1.0, vol)))
            elif self.backend == "mci":
                self._mci_play(name)
            elif name in self.wav:                                        # (from a file: winsound can't play memory async)
                self._winsound.PlaySound(self.wav[name], self._winsound.SND_FILENAME | self._winsound.SND_ASYNC
                                         | self._winsound.SND_NODEFAULT)
        except Exception:
            pass

    def _first(self, key):
        """True the first time this event is seen (each event makes its sound once)."""
        if key in self.seen:
            return False
        self.seen[key] = self.now
        return True

    def _floater_sound(self, text):
        s = text.strip()
        if s.startswith("-"):
            try:
                n = int(s[1:])
            except ValueError:
                return None, 1.0
            return ("hit_big" if n >= 10 else "hit"), min(1.0, 0.6 + n / 25)
        if s.startswith("+"):
            return "heal", 1.0
        if s in ("BLOCK!", "PARRY!"):
            return "clang", 1.0
        if s in ("DUCK!", "JUMP!", "DODGE!"):
            return "whiff", 1.0
        if s == "COUNTER!":
            return "counter", 1.0
        if s == "REFLECT!":
            return "zing", 1.0
        if s == "FROZEN!":
            return "ice", 1.0
        if s == "DASH!":
            return "dash", 1.0
        for word, snd in (("HOOK", "chain"), ("SHADOW", "poof"), ("DECOY", "poof"), ("SMOKE", "poof"), ("HASTE", "dash"),
                          ("IAIDO", "slash"), ("COUNTR", "shield"), ("BREAK", "break"), ("SHEATH", "sheath"),
                          ("FOCUS", "charge"), ("SHOVE", "punch"), ("THORNS", "spike"), ("LAUNCH", "rock"), ("THROW", "throw"),
                          ("GIANT", "growl"), ("METEOR", "meteor"), ("WARD", "magic"), ("CHAIN", "thunder"),
                          ("BLINK", "magic"), ("DRAIN", "drain")):
            if s.startswith(word):                                         # (the classes' own skills)
                return snd, 1.0
        for word, snd in (("WAVE", "wave"), ("FIRE", "fire"), ("BLAZE", "fire"), ("LASER", "laser"), ("KNIFE", "knife"),
                          ("ICE", "ice"), ("FREEZE", "ice"), ("WALL", "ice"), ("QUAKE", "charge"), ("SLAM", "charge"),
                          ("BURST", "charge"), ("SHIELD", "shield"), ("PARRY", "shield"), ("MIRROR", "shield"),
                          ("AURA", "fire"), ("SPIN", "spin"), ("HEAL", "heal")):
            if word in s:
                return snd, 1.0
        return None, 1.0

    def watch(self, game, now):
        """Listen to the game once a frame and play what happened."""
        if self.backend is None:
            return
        self.music(MAPS[game.map_id % len(MAPS)].get("scene", "street"))     # (the stage's music)
        self.now = now
        if self.game_id != (id(game), game.map_id):                       # a new fight / map: start listening afresh
            self.game_id = (id(game), game.map_id)
            self.seen.clear()
            self.last = {}
            self.warm = now + 0.3                                         # (nothing from before counts)
        quiet = now < self.warm
        for f in game.floaters:                                           # words floating up: hits, blocks, moves
            if now - f["t"] > 0.6:
                continue
            if self._first(("fx", f["text"], round(f["x"], 2), round(f["y"], 2), round(f["t"], 1))) and not quiet:
                name, vol = self._floater_sound(f["text"])
                if name:
                    self.play(name, vol)
        for p in game.players.values():
            down = p.jump_offset < 0.02 and p.jump_vy <= 0.0                # (on 2P's screen the glide never quite ends)
            L = self.last.setdefault(p.pid, {"att": p.attack_started, "ground": down, "y": p.ground + p.jump_offset,
                                             "vy": 0.0, "q": p.quake_fx, "ja": p.jump_at, "aj": p.air_jump_at})
            y = p.ground + p.jump_offset
            vy = (y - L["y"]) / max(1e-3, now - L.get("t", now - 1 / 60))
            if p.attack_started > L["att"] + 0.05 and now - p.attack_started < 0.3 and not quiet:
                self.play("slash")                                        # a slash starts
            if p.jump_at > L["ja"] + 0.05 and now - p.jump_at < 0.3 and not quiet:
                self.play("jump")
            if p.air_jump_at > L["aj"] + 0.05 and now - p.air_jump_at < 0.3 and not quiet:
                self.play("jump2")                                        # a jump in the air
            if not down:
                L["peak"] = max(L.get("peak", y), y)                      # (how high it got in the air)
            elif not L["ground"]:
                drop = L.get("peak", y) - y
                if drop > 0.4 and not quiet:
                    self.play("land", min(1.0, 0.4 + drop / 3.0))          # landed (louder from higher up)
                L["peak"] = y
            if p.quake_fx > L["q"] + 0.05 and now - p.quake_fx < 0.3 and not quiet:
                self.play("boom")                                         # a quake / slam lands
            L.update(att=p.attack_started, ground=down, y=y, vy=vy, q=p.quake_fx, t=now, ja=p.jump_at, aj=p.air_jump_at)
        if game.winner is not None and self._first(("ko",)) and not quiet:
            self.play("ko")
        for i, k in enumerate(getattr(game, "pad_kick", [])):            # jump pads
            if now - k < 0.2 and self._first(("pad", i, round(k, 1))) and not quiet:
                self.play("boing")
        if game.trap_t0 is None or not TRAPS:
            return
        tt = now - game.trap_t0
        s = game.spikes(tt)
        if s is not None:
            if self._first(("spike", s[1], s[3])) and not quiet:
                self.play("rattle" if s[1] == "warn" else "spike")
        for x, d, state, k, n in game.pillars(tt):
            if state == "warn" and self._first(("pillar warn", n)) and not quiet:
                self.play("creak")
            if state == "lie" and self._first(("pillar down", n)) and not quiet:
                self.play("crash")
        if "boulder" in game.traps():
            roll, _ = game.boulder(tt)
            if roll is not None and self._first(("boulder", roll[3])) and not quiet:
                self.play("rumble")
        e = game.eruption(tt) if "erupt" in game.traps() else None
        if e is not None and self._first(("erupt", e[1], e[3])) and not quiet:
            self.play("bubble" if e[1] == "warn" else "roar")
        lava = (game.traps().get("rocks") or {}).get("skin") == "lava"
        for x, gy, rs, rid in game.rock_list(tt):
            if rs >= 0.0 and rs < 0.3 and self._first(("rock",) + tuple(rid)) and not quiet:
                self.play("lava_hit" if lava else "rock", 0.8)
        w = game.wind(tt)
        if w is not None and w[1] == "blow" and self._first(("wind", int((tt - WIND_PHASE) // WIND_EVERY))) and not quiet:
            self.play("wind")
        if len(self.seen) > 400:                                          # (forget old events now and then)
            self.seen = {k: v for k, v in self.seen.items() if now - v < 20.0}


def main() -> None:
    windows_timer_1ms()
    report_fx()                                     # (says in the black window whether the effect pictures were found)
    sfx = Sfx()                                     # sound effects (V: on / off)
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
    my_pid = 1 if hosting else 2
    my_weapon = choose_weapons(background, {my_pid: load_settings()[f"w{my_pid}"]}, who=(my_pid,))   # each picks their own
    if my_weapon is None:
        cv2.destroyAllWindows()
        return
    game = Game(width, height, map_id)
    scale = game.scale
    me = game.p1 if hosting else game.p2
    me.weapon = me.pick = my_weapon[my_pid]                         # (pick: sent to 1P with every hand frame)
    set_class(me, CLASS_PICKS.get(my_pid, "knight"))                # (my character, sent the same way)
    frame = np.empty_like(background)
    arm = ArmControl()                                              # this computer's player's arms
    me.arm = arm                                                    # (the arm windows draw it)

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

    model_path = ensure_pose_model()                    # ARM CONTROL: the body finder
    result_lock = threading.Lock()
    latest = {"result": None, "time": 0.0, "count": 0, "lag": 0.0}

    def on_result(result, _image, _timestamp):
        with result_lock:
            latest["result"], latest["time"] = result, time.monotonic()
            latest["count"] += 1
            lag = time.monotonic_ns() // 1_000_000 - _timestamp           # (how long the body finder took)
            if 0 <= lag < 5000:
                latest["lag"] = lag if latest["lag"] == 0 else 0.9 * latest["lag"] + 0.1 * lag

    vision = mp.tasks.vision
    settings = load_settings()                          # (S in the game: the settings window; saved to a file)
    set_theme(settings["theme"])                        # the art style (T in the game)
    sync_fighter(settings)                              # the fighters' look: knight / stick figure (K in the game)
    use_weapons(game, {me.pid: me.pick}, settings, me.pid)   # (remember it for next time)
    panel = SettingsPanel(settings, width, height, scale)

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
    light = LightCheck()                                # dark hands / backlight: more contrast for the hand finder
    tips = {}                                           # (camera tips: since when)
    cam_note = ("", "", -9.0)                           # (C: what happened, when)
    main_result = None                                  # the normal hand finder's last answer
    zoom = None                                         # the second hand finder (lost / small far hands)
    previous_time = time.monotonic()
    help_open = False
    opened_at = time.monotonic()
    hidden_for = 0.0
    theme_shown_at = time.monotonic() + 1.5            # (the art style's name is shown at the start too)
    char_shown_at = -9.0                                # (when G last changed the fighters' look)
    swap_shown_at = -9.0                                # (when X last swapped left / right)
    class_shown = (-9.0, None)                          # (when K / L last changed a character, and whose)
    build_help(width, height, me.pid)                   # make the help screen now, so Esc opens it at once

    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.setMouseCallback(WINDOW, panel.mouse)
        while True:
            resolution = settings["resolution"]
            inference_size = (resolution, resolution * 3 // 4)
            conf = hand_confidences(settings["hand"])
            options = vision.PoseLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.LIVE_STREAM,
                result_callback=on_result,
                num_poses=1,                                    # one player per camera
                min_pose_detection_confidence=conf[0],
                min_pose_presence_confidence=conf[1],
                min_tracking_confidence=conf[2],
            )
            landmarker = vision.PoseLandmarker.create_from_options(options)
            zoom = None                                         # (the hand zoom search: not used by the body finder)
            restart_tracking = False
            quit_game = False
            speed_report = {"t": 0.0, "cam": 0, "pose": 0}       # (the speed line in the black window)
            try:
                while True:
                    loop_start = time.monotonic()
                    ok, camera_frame, frame_no = reader.latest()
                    game.cam_pic = camera_frame                    # (the bottom-right window shows the real picture)
                    game.cam_flip = not settings.get("mirror", 0)  # (like a mirror, unless the camera mirrors itself)
                    if not ok:
                        raise RuntimeError("鏡頭 5 秒都沒有畫面：可能被其他程式用著（Zoom、Teams、相機 App、另一個開著的遊戲），關掉後再開一次。"
                                           "(The camera gave no picture for 5 seconds - is another program using it?)")
                    now = time.monotonic()
                    screen_fps = 0.95 * screen_fps + 0.05 / max(1e-3, now - previous_time)
                    dt = min(now - previous_time, 0.05)
                    previous_time = now

                    if now - speed_report["t"] >= 5.0:            # every 5 s in the black window: how fast it all runs
                        span = now - speed_report["t"]
                        if speed_report["t"] > 0:
                            with result_lock:
                                n_pose, lag = latest["count"], latest["lag"]
                            print(f"速度：鏡頭 {speed_report['cam'] / span:.0f} 張/秒、身體辨識 {(n_pose - speed_report['pose']) / span:.0f}"
                                  f" 次/秒、辨識要 {lag:.0f} 毫秒、遊戲畫面 {screen_fps:.0f} 張/秒")
                            speed_report["pose"] = n_pose
                        speed_report["t"], speed_report["cam"] = now, 0
                    if camera_frame is not None and frame_no != last_frame_no:   # a new camera picture: find the hands
                        speed_report["cam"] += 1
                        last_frame_no = frame_no
                        small = cv2.resize(camera_frame, inference_size, interpolation=cv2.INTER_AREA)
                        if settings["camera"] != 1.0:              # camera brightness (S window): brighter for the hand finder
                            small = camera_light(small, settings["camera"])   # (a curve: lit hands don't turn white)
                        brightness = 0.9 * brightness + 0.1 * float(small.mean())
                        small = auto_light(small, brightness)      # dim room: brighter for the hand finder
                        light.update(small, hand_boxes({1: me}, now), brightness < AUTO_LIGHT, now)
                        rgb = light.finder_rgb(small)              # (dark hands / backlight: more contrast)
                        stamp = time.monotonic_ns() // 1_000_000
                        landmarker.detect_async(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), stamp)
                        if zoom is not None:                       # a lost / far hand: search around it, enlarged
                            zoom.run({1: me}, main_result, 2, now, rgb, stamp)
                    with result_lock:
                        got, got_time, count = latest["result"], latest["time"], latest["count"]
                    if now - got_time > 0.5:
                        result = main_result = None

                    # ---- this computer's player ----
                    if count != last_count:
                        last_count = count
                        main_result = got
                        result = add_found(got, zoom.take(now)) if zoom is not None else got   # + hands found again
                        if last_process:
                            tracker_fps = 0.8 * tracker_fps + 0.2 / max(1e-3, now - last_process)
                        last_process = now
                        lm = result.pose_landmarks[0] if result is not None and result.pose_landmarks else None
                        ARM["swap"] = bool(settings.get("mirror", 0))       # (a mirroring camera: left / right swapped)
                        arm_out = arm.update(lm, now, settings["sensitivity"], dead=0.05 * settings["shake"],
                                             steady=settings.get("steady", 4), strict=settings.get("strict", 6))
                        if hosting:
                            game.handle_arms(me, arm_out, now)
                        else:
                            link.send(make_arm_input(me, arm_out, now))

                    # ---- the other computer ----
                    connected = link.connected
                    if hosting:
                        if connected and not was_connected:          # 2P just joined: new fight
                            game.reset()
                            game.float_text(game.p2, "2P JOINED!", P2_ACCENT, now)
                        for msg, arrived in link.receive():
                            if msg.get("restart"):
                                if msg.get("wp") in WEAPONS:
                                    game.p2.weapon = msg["wp"]          # (2P picked a weapon for the new fight)
                                if msg.get("cl") in CLASSES:
                                    set_class(game.p2, msg["cl"])       # (and a character)
                                game.reset()
                            if "t" in msg:
                                apply_remote_input(game, game.p2, msg, clock.to_local(msg["t"], arrived))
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
                    np.copyto(frame, game.scene(background))     # (each map: its own scenery)
                    game.viewer_pid = me.pid                    # (the hand windows show your own hands)
                    sfx.watch(game, now)                        # sound effects for what just happened
                    game.draw(frame, now)
                    talk = VIEW["info"] or SCREEN_TEXT          # (False: no words over the game while playing)
                    if VIEW["info"] or (SCREEN_TEXT and now - opened_at < 6):   # "YOU" over your fighter: at the start
                        head = (game.sx(me.x), game.sy(me.ground + me.jump_offset + PLAYER_H) - int(30 * scale))
                        (tw, _), _ = cv2.getTextSize("YOU", cv2.FONT_HERSHEY_SIMPLEX, .6 * scale, max(1, int(2 * scale)))
                        cv2.putText(frame, "YOU", (head[0] - tw // 2, max(int(130 * scale), head[1])),
                                    cv2.FONT_HERSHEY_SIMPLEX, .6 * scale, me.accent, max(1, int(2 * scale)))
                    if result is not None and VIEW["info"]:
                        for ix, iy, text in ignored_hands:
                            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .5 * scale, 1)
                            cv2.putText(frame, text, (int(ix * width) - tw // 2, int(iy * height)),
                                        cv2.FONT_HERSHEY_SIMPLEX, .5 * scale, (140, 140, 140), max(1, int(scale)))
                    if not talk:
                        pass
                    elif camera_frame is None:
                        put("STARTING THE CAMERA...", int(height * 0.30), (90, 210, 250), .8, center=True)
                    elif brightness < TOO_DARK:
                        put(f"TOO DARK ({int(brightness)}) - the camera can't see hands well: turn on a light, face the light",
                            int(height * 0.30), (80, 80, 255), .6, center=True)
                    if talk and camera_frame is not None and brightness >= TOO_DARK and not help_open:   # backlight / slow camera
                        camera_tip(frame, light, reader.fps, now, tips, VIEW["info"], width // 2, int(height * 0.30),
                                   int(24 * panel.ui))
                    if now - cam_note[2] < 5.0:                 # (C pressed)
                        label_pic(frame, cam_note[0], cam_note[1], width // 2, int(height * 0.36), int(24 * panel.ui),
                                  (255, 255, 255))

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
                    if VIEW["info"]:
                        put(net_line, hud_y - int(48 * scale), net_col)
                    if not talk:
                        pass
                    elif not arm.seen:
                        put("STAND IN FRONT OF THE CAMERA: shoulders and both arms in the picture",
                            hud_y - int(24 * scale), (90, 210, 250))
                    elif not (arm.l_ok and arm.r_ok):
                        put("the camera can't see your " + ("LEFT" if not arm.l_ok else "RIGHT") + " hand",
                            hud_y - int(24 * scale), (90, 210, 250))
                    if VIEW["info"]:                            # H: hand tracking numbers and the keys
                        ok_body = arm.seen
                        ai = arm.info
                        put(f"BODY {'OK' if ok_body else '--'}  L {'OK' if arm.l_ok else '--'}  R {'OK' if arm.r_ok else '--'}   "
                            f"walk {ai.get('v', 0):+.2f}   jump: rise {ai.get('rise', 0):.2f}/{ARM['jump_rise']:.2f} "
                            f"v {ai.get('lvy', 0):.1f}/{ARM['jump_vmin']:.1f} {'above' if ai.get('above') else 'LOW'}   "
                            f"right hand ({ai.get('rx', 0):+.1f}, {ai.get('ry', 0):+.1f})   "
                            f"fps: body {tracker_fps:.0f}  camera {reader.fps:.0f}  screen {screen_fps:.0f}",
                            hud_y, (125, 245, 165) if ok_body else (120, 170, 250))
                        keys = "ESC: HOW TO PLAY  H: HIDE  S: SETTINGS  C: CAMERA  M: MAP  R: RESTART  Q: QUIT"
                        (tw, _), _ = cv2.getTextSize(keys, cv2.FONT_HERSHEY_SIMPLEX, .45 * scale, max(1, int(scale)))
                        cv2.putText(frame, keys, (width - tw - int(30 * scale), hud_y - int(72 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                                    .45 * scale, (215, 210, 225), max(1, int(scale)))
                    elif SCREEN_TEXT and not help_open and now - opened_at < 12:
                        put("ESC: how to play     S: settings     H: show hands", hud_y, (230, 230, 240))
                    if talk and EXIT["old_camera_auto"] and now - opened_at < 15:
                        put("OLD CAMERA MODE: the game closed by itself last time (see crash_log.txt)",
                            hud_y - int(96 * scale), (90, 210, 250))
                    if now - class_shown[0] < 1.5 and class_shown[1] is not None:   # the new character for a moment
                        cp = class_shown[1]
                        cd = class_of(cp)
                        panel._text(frame, f"{cp.pid}P 職業：{cd['zh']}　{cd['tip']}" if _help_font(10)[1]
                                    else f"{cp.pid}P: {cd['en']}  {cd['tip_en']}", width // 2,
                                    int(height * 0.40), int(30 * panel.ui), cp.accent, center=True)
                    if now - swap_shown_at < 2.0:               # X: left / right swapped, for a moment
                        on = settings.get("mirror", 0)
                        panel._text(frame, ("左右相反：開（X 可以換回來）" if on else "左右相反：關（X 可以換）") if _help_font(10)[1]
                                    else ("SWAP LEFT / RIGHT: ON (X)" if on else "SWAP LEFT / RIGHT: OFF (X)"), width // 2,
                                    int(height * 0.32), int(34 * panel.ui), (255, 255, 255), center=True)
                    if now - char_shown_at < 1.5:               # the fighters' new look for a moment
                        nm = FIGHTER_NAMES[FIGHTER["style"]]
                        panel._text(frame, f"造型：{nm[0]}（G / S 設定 可以換）" if _help_font(10)[1]
                                    else f"LOOK: {nm[1]}  (G / S to change)", width // 2,
                                    int(height * 0.32), int(34 * panel.ui), (255, 255, 255), center=True)
                    if now - theme_shown_at < 1.5:              # the new art style's name for a moment
                        panel._text(frame, f"畫風：{THEME['zh']}（T / Tab / S 設定 可以換）" if _help_font(10)[1]
                                    else f"STYLE: {THEME['en']}  (T / Tab / S to change)", width // 2,
                                    int(height * 0.24), int(34 * panel.ui), (255, 255, 255), center=True)
                    panel.draw(frame)
                    if help_open:
                        draw_help(frame, me.pid)
                    cv2.imshow(WINDOW, frame)

                    key, arrow = read_key()
                    if arrow and panel.visible:
                        panel.arrow(arrow)                      # up / down / left / right: the settings window
                    spare = 1.0 / SCREEN_FPS - (time.monotonic() - loop_start)   # (waiting for the camera counts too)
                    if spare > 0.002:
                        time.sleep(spare)                       # (SCREEN_FPS, no faster: leave the computer to the hands)
                    if key == 27:                               # Esc: how-to-play screen on / off
                        help_open = not help_open
                    if key in (ord("v"), ord("V")):            # V: sound on / off
                        sfx.toggle()
                    if key in (ord("b"), ord("B")):            # B: music on / off
                        sfx.toggle_music()
                    if key in (ord("t"), ord("T"), 9):         # T or Tab (Tab works with the Chinese input method on): next art style
                        settings["style"] = (settings["style"] + 1) % len(THEME_ORDER)
                        panel.dirty, panel.changed_at = True, time.monotonic()
                    if key in (ord("g"), ord("G")):            # G: armour <-> stick figure
                        settings["char"] = (int(settings.get("char", 1)) + 1) % len(FIGHTER_STYLES)
                        panel.dirty, panel.changed_at = True, time.monotonic()
                        char_shown_at = now
                    if key in (ord("k"), ord("K")):            # K: my next character (sent to the other computer)
                        next_class(me, settings)
                        panel.dirty = True
                        class_shown = (now, me)
                    sync_fighter(settings)                      # (K / the S window: stick figure / knight)
                    if sync_theme(settings):                    # (T / Tab / the S window changed the art style)
                        background = make_background(width, height)
                        frame = background.copy()
                        theme_shown_at = now
                    if key in (ord("x"), ord("X")):            # X: left / right swapped (a mirroring camera)
                        settings["mirror"] = 0 if settings.get("mirror", 0) else 1
                        panel.dirty, panel.changed_at = True, time.monotonic()
                        arm.__init__()                          # (start afresh with the arms the other way round)
                        swap_shown_at = now
                    if key in (ord("h"), ord("H")):            # H: show / hide the hands and the info text
                        VIEW["info"] = not VIEW["info"]
                    if key in (ord("q"), ord("Q")):
                        EXIT["why"] = "Q pressed"
                        quit_game = True
                        break
                    if key in (ord("s"), ord("S")):
                        panel.visible = not panel.visible
                    if key in (ord("c"), ord("C")):            # C: the camera's own settings window (Windows)
                        if reader.open_settings():
                            cam_note = ("鏡頭設定視窗開了（被遊戲蓋住就按 Alt+Tab）：背光補償打開、低光源補償關掉",
                                        "CAMERA SETTINGS opened (Alt+Tab if hidden): backlight comp. ON, low-light comp. OFF", now)
                        else:
                            cam_note = ("這台電腦的鏡頭沒有設定視窗（只有 Windows 有）", "no camera settings window on this computer", now)
                    if key in (ord("r"), ord("R")):             # play again: pick my weapon first (Enter: the same one)
                        picked = choose_weapons(background, {me.pid: me.pick}, who=(me.pid,), cancel_ok=True)
                        if picked is None:
                            quit_game = True
                            break
                        if picked:                                  # (Esc: no restart)
                            me.pick = picked[me.pid]
                            use_weapons(game, picked, settings, me.pid)
                            if hosting:
                                game.reset()
                            else:
                                link.send({"restart": 1, "wp": me.pick, "cl": CLASS_PICKS.get(me.pid, me.cls)})
                        previous_time = time.monotonic()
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
                    me.walk_deadzone = shake_deadzone(settings["shake"])   # (anti-shake from the S window)
                    game.arm_dead = 0.05 * settings["shake"]              # (arm control: the band where you stand)
                    game.arm_walk = settings.get("walk", ARM_WALK_SPEED)        # (arm control: full walking speed)
                    globals()["FX_SIZE"] = float(settings.get("fxsize", FX_SIZE))   # (S window: 特效大小)
                    if panel.dirty and panel.settled(now):        # changed a moment ago: save it
                        panel.dirty = False
                        save_settings(settings)
                    if panel.tracker_dirty and panel.settled(now):   # hand tracking / resolution: new hand finder
                        panel.tracker_dirty = False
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
                if zoom is not None:
                    zoom.close()
                    zoom = None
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
