"""左手移動測試（身體追蹤）：左肩是中立點，左手腕在肩膀右邊往右走、左邊往左走；左手快速往上抬過肩膀就跳

一張全空的地圖、一個角色。右手不用（留給之後的攻擊）。
用 MediaPipe 的身體追蹤（Pose）看你的左手：手是跟著整個身體一起追蹤的，比單獨追蹤手穩很多。
每個參數都能在畫面右邊直接調，調完馬上生效，按 S 存起來（left_stick_test_settings.json）。

怎麼玩（站在鏡頭前約 1.5～2.5 公尺，要拍到頭、肩膀和左手）：
  1. 左右：左肩就是中立點。左手腕在左肩右邊（往胸前）→ 往右走；在左肩左邊（外側）→ 往左走。
     離肩膀越遠走越快。手腕在肩膀附近、或手垂下休息 = 站著。
  2. 跳：左手快速往上一抬，要同時做到三件事才會跳：
       比剛才（約 0.2 秒前）高出夠多、往上的速度夠快、手腕高過肩膀。
     慢慢抬不會跳；手停下來後才能再跳。邊走邊抬手 = 邊走邊跳（抬手那一下角色維持原本的方向）。
  3. 在空中：照樣用左手控制左右，可以在空中轉向。
距離都用「肩膀寬」來量，所以站遠站近都一樣準。

按鍵：
  ↑ ↓  選參數       ← →  調整       PgUp / PgDn  跳到上一組 / 下一組
  S    存檔         R    全部恢復預設
  C    鏡頭畫面（骨架）                   G    曲線圖
  Q / Esc  離開

需要：python -m pip install opencv-python mediapipe numpy pillow
"""

import json
import math
import os
import tempfile
import time
from collections import deque
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision

HERE = Path(__file__).resolve().parent
SAVE_FILE = HERE / "left_stick_test_settings.json"
MODELS = {0: "pose_landmarker_lite", 1: "pose_landmarker_full", 2: "pose_landmarker_heavy"}
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/{0}/float16/latest/{0}.task"

MAP_W = 11.0
PLAYER_W = 0.6
SCREEN = (1280, 720)

NOSE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 0, 11, 12, 13, 14, 15, 16
BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (0, 11), (0, 12)]

# ---------------- the settings: (key, Chinese name, explanation, default, min, max, step) in groups ----------------
GROUPS = [
    ("移動", [
        ("sh_dead", "中立範圍", "左手腕離左肩左右不到「肩寬的這個倍數」= 站著", 0.15, 0.0, 1.0, 0.05),
        ("sh_full_l", "往左全速距離", "手腕在肩膀左邊（外側）這麼遠（肩寬倍數）就全速往左", 0.6, 0.2, 2.0, 0.05),
        ("sh_full_r", "往右全速距離", "手腕在肩膀右邊（往胸前）這麼遠就全速往右", 0.6, 0.2, 2.0, 0.05),
        ("analog", "偏越多走越快", "1 = 離肩膀越遠走越快　0 = 一出中立範圍就全速", 1, 0, 1, 1),
        ("curve", "加速曲線", "1 = 直線；越大＝小幅偏移走很慢、偏多才快（好控制慢慢靠近）", 1.5, 1.0, 3.0, 0.1),
        ("speed", "走路速度", "角色最快每秒幾格", 8.0, 0.5, 20.0, 0.5),
        ("ramp", "加速時間", "從站著到全速要幾秒（0 = 馬上全速）", 0.05, 0.0, 1.0, 0.02),
        ("sh_rest", "手垂下＝站著", "左手腕比左肩低「肩寬的這個倍數」以上 = 手放下休息，不走（手自然垂著不會往左走）", 1.2, 0.4, 2.5, 0.1),
        ("sh_shift", "中立點左右微調", "中立點從肩膀往右移「肩寬的這個倍數」（負的 = 往左；手自然放的位置不在肩膀正上下方時用）", 0.0, -0.8, 0.8, 0.05),
    ]),
    ("跳", [
        ("jump_on", "跳", "1 = 開　0 = 關", 1, 0, 1, 1),
        ("jump_over", "要高過肩膀", "手腕要高過左肩「肩寬的這個倍數」才能跳（0 = 剛好過肩膀；負的 = 肩膀以下一點也算）", 0.0, -0.5, 1.5, 0.05),
        ("jump_look", "跟多久前比", "拿現在的手腕高度跟「幾秒前」比", 0.2, 0.05, 0.6, 0.05),
        ("jump_rise", "要抬多高", "手腕比剛才高出「肩寬的這個倍數」才算", 0.35, 0.05, 1.5, 0.05),
        ("jump_vmin", "速度門檻", "手往上的速度要大於這個（每秒幾個肩寬）才算跳（慢慢抬不會跳）", 2.0, 0.2, 10.0, 0.2),
        ("jump_still", "抬手時維持方向", "手往上的速度超過「速度門檻」的這個比例時，左右維持抬手前的方向（邊走邊跳；抬手時手偏了也不會改方向或停下）", 0.5, 0.0, 1.0, 0.05),
        ("jump_frames", "跳的確認幾幀", "要連續幾幀都符合才算", 2, 1, 6, 1),
        ("jump_height", "角色跳多高", "角色跳起來的高度（格）", 1.2, 0.3, 3.0, 0.1),
        ("jump_time", "上升時間", "角色從起跳到最高點要幾秒", 0.35, 0.15, 0.8, 0.05),
        ("jump_cd", "跳的冷卻", "落地後要等幾秒才能再跳", 0.15, 0.0, 1.0, 0.05),
        ("air_keep", "空中保持速度", "0 = 在空中照樣用左手控制左右（可以空中轉向）　1 = 維持起跳時的速度", 0, 0, 1, 1),
    ]),
    ("偵測", [
        ("model", "模型", "0 = 輕量（快）　1 = 完整　2 = 精準（最慢）", 1, 0, 2, 1),
        ("detect", "偵測信心", "越高越不容易把別的東西當成人", 0.5, 0.1, 0.9, 0.05),
        ("presence", "存在信心", "越低越不容易斷線", 0.5, 0.1, 0.9, 0.05),
        ("track", "追蹤信心", "越高越常重新找人（比較準但會掉幀）", 0.5, 0.1, 0.9, 0.05),
        ("min_vis", "看得見程度", "左手腕的「看得見程度」低於這個就不用（被擋住、出了畫面）", 0.4, 0.0, 0.95, 0.05),
        ("smooth", "平滑", "手的位置平滑的程度（0 = 不平滑；越大越穩但反應越慢）", 0.4, 0.0, 0.9, 0.05),
        ("lost_hold", "斷線維持時間", "左手短暫看不到時，維持剛才的動作幾秒（之後才停）", 0.2, 0.0, 1.0, 0.05),
        ("infer_w", "辨識解析度", "給 MediaPipe 的畫面寬（越大越準但越慢）", 640, 256, 1280, 64),
        ("gain", "亮度", "畫面先調亮再辨識（房間暗時調高）", 1.0, 0.5, 3.0, 0.1),
        ("swap", "左右相反", "往左移手角色卻往右的話（有些鏡頭本身就是鏡像畫面），改成 1", 0, 0, 1, 1),
        ("mirror", "鏡像顯示", "1 = 鏡頭畫面像照鏡子", 1, 0, 1, 1),
    ]),
]
PARAMS = [p for _, ps in GROUPS for p in ps]
GROUP_OF = {p[0]: g for g, ps in GROUPS for p in ps}
DEFAULTS = {p[0]: p[3] for p in PARAMS}


def load_settings():
    s = dict(DEFAULTS)
    try:
        for k, v in json.loads(SAVE_FILE.read_text(encoding="utf-8")).items():
            if k in s:
                s[k] = v
    except Exception:
        pass
    return s


def save_settings(s):
    SAVE_FILE.write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------- Chinese text ----------------
_FONT = None
for f in ("C:/Windows/Fonts/msjh.ttc", "C:/Windows/Fonts/msjhbd.ttc", "C:/Windows/Fonts/mingliu.ttc",
          "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/System/Library/Fonts/PingFang.ttc"):
    if os.path.exists(f):
        _FONT = f
        break
_font_cache = {}


def put_text(img, text, xy, size, color):
    if _FONT is None:
        cv2.putText(img, text.encode("ascii", "replace").decode(), (xy[0], xy[1] + size), cv2.FONT_HERSHEY_SIMPLEX,
                    size / 32, color, 1, cv2.LINE_AA)
        return
    from PIL import Image, ImageDraw, ImageFont
    if size not in _font_cache:
        _font_cache[size] = ImageFont.truetype(_FONT, size)
    font = _font_cache[size]
    x0, y0, x1, y1 = font.getbbox(text)
    x, y = xy
    w, h = min(x1 + 2, img.shape[1] - x), min(y1 + 4, img.shape[0] - y)
    if w <= 0 or h <= 0:
        return
    patch = Image.fromarray(cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(patch).text((0, 0), text, font=font, fill=(color[2], color[1], color[0]))
    img[y:y + h, x:x + w] = cv2.cvtColor(np.asarray(patch), cv2.COLOR_RGB2BGR)


# ---------------- the character ----------------
CHAR_COLOR = (65, 220, 255)


def draw_character(img, X, ground, U, stride, moving, facing):
    lw = max(3, int(0.07 * U))
    sw = math.sin(stride * 5.0) if moving else 0.0
    hip = (X, ground - int(0.48 * U))
    neck = (X + facing * int(0.03 * U), ground - int(0.86 * U))
    head = (neck[0] + facing * int(0.02 * U), neck[1] - int(0.15 * U))
    for k in (-1, 1):
        knee = (X + int((0.09 * k + 0.12 * sw * k) * U), ground - int(0.24 * U))
        foot = (X + int((0.12 * k + 0.22 * sw * k) * U), ground)
        cv2.line(img, hip, knee, CHAR_COLOR, lw, cv2.LINE_AA)
        cv2.line(img, knee, foot, CHAR_COLOR, lw, cv2.LINE_AA)
    cv2.line(img, hip, neck, CHAR_COLOR, lw, cv2.LINE_AA)
    sh = (neck[0], neck[1] + int(0.06 * U))
    for k in (-1, 1):
        elbow = (sh[0] + int((0.1 * k - 0.1 * sw * k) * U), sh[1] + int(0.17 * U))
        hand = (sh[0] + int((0.12 * k - 0.18 * sw * k) * U), sh[1] + int(0.33 * U))
        cv2.line(img, sh, elbow, CHAR_COLOR, lw, cv2.LINE_AA)
        cv2.line(img, elbow, hand, CHAR_COLOR, lw, cv2.LINE_AA)
    cv2.circle(img, head, int(0.12 * U), CHAR_COLOR, lw, cv2.LINE_AA)
    eye = (head[0] + facing * int(0.05 * U), head[1] - int(0.01 * U))
    cv2.circle(img, eye, max(2, int(0.02 * U)), CHAR_COLOR, -1, cv2.LINE_AA)


# ---------------- the body finder ----------------
def ensure_model(kind):
    name = MODELS[int(kind)]
    path = Path(tempfile.gettempdir()) / f"mediapipe_{name}.task"
    if not path.exists():
        print("Downloading the body model:", name)
        urlretrieve(MODEL_URL.format(name), path)
    return path


def make_pose(s):
    return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(ensure_model(s["model"]))),
        running_mode=vision.RunningMode.VIDEO, num_poses=1,
        min_pose_detection_confidence=s["detect"], min_pose_presence_confidence=s["presence"],
        min_tracking_confidence=s["track"]))


class Stick:
    """The left hand, measured from the left shoulder in shoulder widths (as in a mirror: left = -x, up = +y).
    Left / right: the wrist left or right of the shoulder. Jump: a quick flick up that ends above the shoulder."""

    def __init__(self):
        self.hand = None                # the left wrist (smoothed), from the left shoulder, in shoulder widths
        self.offset = 0.0               # how far right (+) / left (-) of the middle
        self.value = 0.0                # the walking value: -1 left .. 1 right
        self.held = 0.0                 # (the walking value from before the hand started going up)
        self.resting = False
        self.rising = False             # (the hand going up fast: keep the direction)
        self.upv = 0.0                  # how fast the hand goes up (shoulder widths a second)
        self.ypast = deque()            # ((time, wrist height) for the last moments)
        self.rise = 0.0                 # the wrist's height now minus a moment ago
        self.above = False              # the wrist is above the shoulder (enough)
        self.jump_count, self.armed = 0, True
        self.jump_event = False
        self.seen, self.hand_ok = False, False
        self.last_hand = -10.0
        self.t = None

    def update(self, lm, now, s):
        self.jump_event = False
        dt = (now - self.t) if self.t is not None else 1 / 30
        self.t = now
        vis = (lambda i: getattr(lm[i], "visibility", 1.0)) if lm is not None else None
        body_ok = lm is not None and min(vis(L_SHOULDER), vis(R_SHOULDER)) >= s["min_vis"]
        self.seen = body_ok
        wr, sh, other = (R_WRIST, R_SHOULDER, L_SHOULDER) if s["swap"] else (L_WRIST, L_SHOULDER, R_SHOULDER)
        self.hand_ok = body_ok and vis(wr) >= s["min_vis"]
        if not self.hand_ok:
            if now - self.last_hand > s["lost_hold"]:               # (gone a while: stop)
                self.value, self.held, self.jump_count = 0.0, 0.0, 0
                self.hand = None
                self.ypast.clear()
                self.rising = False
            return self.value
        if now - self.last_hand > s["lost_hold"]:                   # (back after a long time: start afresh)
            self.hand = None
            self.ypast.clear()
        self.last_hand = now
        X = (lambda i: lm[i].x) if s["swap"] else (lambda i: 1.0 - lm[i].x)   # (as in a mirror)
        Y = lambda i: -lm[i].y
        sw = max(0.03, math.hypot(X(sh) - X(other), Y(sh) - Y(other)))
        raw = ((X(wr) - X(sh)) / sw, (Y(wr) - Y(sh)) / sw)        # the wrist from the left shoulder
        if self.hand is None:
            self.hand = raw
        k = s["smooth"]
        prev_y = self.hand[1]
        self.hand = (k * self.hand[0] + (1 - k) * raw[0], k * self.hand[1] + (1 - k) * raw[1])
        self.upv = 0.5 * self.upv + 0.5 * ((self.hand[1] - prev_y) / max(1e-3, dt))

        # jump: higher than a moment ago, fast enough, and above the shoulder - once until the hand stops going up
        self.ypast.append((now, self.hand[1]))
        while len(self.ypast) > 1 and self.ypast[1][0] <= now - s["jump_look"]:
            self.ypast.popleft()
        self.rise = self.hand[1] - self.ypast[0][1]
        self.above = self.hand[1] >= s["jump_over"]
        high = self.rise >= s["jump_rise"] and self.upv >= s["jump_vmin"] and self.above
        if self.upv < s["jump_vmin"] * 0.3:                         # (the hand stopped going up: can jump again)
            self.armed = True
        self.jump_count = self.jump_count + 1 if (high and self.armed) else 0
        if self.jump_count >= s["jump_frames"] and s["jump_on"]:
            self.jump_event, self.armed, self.jump_count = True, False, 0
        self.rising = bool(s["jump_on"] and s["jump_still"] > 0 and self.upv > s["jump_vmin"] * s["jump_still"])

        # walking: the wrist right / left of the shoulder
        self.offset = self.hand[0] - s["sh_shift"]
        self.resting = self.hand[1] < -s["sh_rest"]
        v = 0.0
        if not self.resting and abs(self.offset) > s["sh_dead"]:
            full = s["sh_full_l"] if self.offset < 0 else s["sh_full_r"]
            f = min(1.0, (abs(self.offset) - s["sh_dead"]) / max(1e-6, full - s["sh_dead"]))
            f = f ** s["curve"] if s["analog"] else 1.0
            v = math.copysign(f, self.offset)
        if self.rising:                                             # (flicking up: keep going the way we were)
            v = self.held
        else:
            self.held = v
        self.value = v
        return v


class Walker:
    """The character: walks at value x speed (-1..1), jumps."""

    def __init__(self):
        self.x = MAP_W / 2
        self.v = 0.0
        self.y, self.vy = 0.0, 0.0
        self.landed_at = -10.0
        self.t = 0.0
        self.jumps = 0

    def jump(self, s):
        if self.y <= 0.0 and self.t - self.landed_at >= s["jump_cd"]:
            self.vy = 2.0 * s["jump_height"] / s["jump_time"]
            self.y = 1e-4
            self.jumps += 1

    def update(self, value, dt, s, jump=False):
        self.t += dt
        if jump:
            self.jump(s)
        if self.y > 0.0:
            g = 2.0 * s["jump_height"] / s["jump_time"] ** 2
            self.vy -= g * dt
            self.y += self.vy * dt
            if self.y <= 0.0:
                self.y, self.vy, self.landed_at = 0.0, 0.0, self.t
        half = PLAYER_W / 2
        if not (self.y > 0.0 and s["air_keep"]):                    # (air_keep 1: keeps its speed in the air)
            want = value * s["speed"]
            if s["ramp"] <= 0:
                self.v = want
            else:
                acc = s["speed"] / s["ramp"] * dt
                self.v += max(-acc, min(acc, want - self.v))
        self.x += self.v * dt
        if self.x <= half or self.x >= MAP_W - half:
            self.v = 0.0 if (self.x <= half and self.v < 0) or (self.x >= MAP_W - half and self.v > 0) else self.v
        self.x = min(MAP_W - half, max(half, self.x))
        return abs(self.v) > 0.05


# ---------------- the screen ----------------
UP_KEYS, DOWN_KEYS = (2490368, 65362, 63232), (2621440, 65364, 63233)
LEFT_KEYS, RIGHT_KEYS = (2424832, 65361, 63234), (2555904, 65363, 63235)
PGUP_KEYS, PGDN_KEYS = (2162688, 65365, 63276), (2228224, 65366, 63277)
LEFT_COL, RIGHT_COL = (255, 170, 60), (60, 140, 255)


def fmt(v, step):
    return str(int(round(v))) if step >= 1 else (f"{v:.3f}" if step < 0.01 else f"{v:.2f}")


def bar(img, x, y, label, value, vmax, marks, on, col):
    """A bar: value (0..vmax), threshold marks, lit up when on."""
    w, h = 26, 120
    cv2.rectangle(img, (x, y), (x + w, y + h), (70, 65, 65), -1)
    fill = int(min(1.0, max(0.0, value / vmax)) * h)
    cv2.rectangle(img, (x, y + h - fill), (x + w, y + h), col if on else (130, 130, 130), -1)
    for th, c in marks:
        ty = y + h - int(min(1.0, max(0.0, th / vmax)) * h)
        cv2.line(img, (x - 4, ty), (x + w + 4, ty), c, 2)
    put_text(img, label, (x - 4, y + h + 6), 16, col if on else (200, 200, 200))


def draw_graph(img, hist, now, top, width):
    """The walking value (-1 left .. 1 right) over 4 seconds; jumps marked."""
    gx0, gy0, gw, gh = 10, top, width - 20, 190
    cv2.rectangle(img, (gx0, gy0), (gx0 + gw, gy0 + gh), (60, 55, 55), 1)
    mid = gy0 + gh // 2
    cv2.line(img, (gx0, mid), (gx0 + gw, mid), (90, 90, 90), 1)
    pts = []
    for t, v, j in hist:
        x = int(gx0 + gw - (now - t) / 4.0 * gw)
        if x < gx0:
            continue
        pts.append((x, int(mid - v * (gh // 2 - 8))))
        if j:
            cv2.line(img, (x, gy0), (x, gy0 + gh), (120, 230, 130), 1)
    if len(pts) > 1:
        cv2.polylines(img, [np.array(pts, np.int32)], False, CHAR_COLOR, 2, cv2.LINE_AA)
    put_text(img, "黃：走路（上 = 往右，下 = 往左）　綠線：跳　（最近 4 秒）", (gx0 + 6, gy0 + 4), 16, (200, 200, 210))


def draw_panel(img, x0, y0, st, s):
    """The left hand seen from the front: the shoulder (the middle), the zones, the jump line, where the hand is."""
    W, H = 260, 200
    cv2.rectangle(img, (x0, y0), (x0 + W, y0 + H), (55, 48, 46), -1)
    sc = 70                                                       # pixels per shoulder width
    cx, cy = x0 + W // 2, y0 + 80
    P = lambda hx, hy: (int(cx + (hx - s["sh_shift"]) * sc), int(cy - hy * sc))
    d = int(s["sh_dead"] * sc)
    cv2.rectangle(img, (cx - d, y0 + 4), (cx + d, y0 + H - 4), (75, 70, 65), -1)   # the middle zone
    for f, col in ((-s["sh_full_l"], LEFT_COL), (s["sh_full_r"], RIGHT_COL)):
        X = int(cx + f * sc)
        cv2.line(img, (X, y0 + 4), (X, y0 + H - 4), col, 1)
    jy = P(0, s["jump_over"])[1]                                  # the jump line: the wrist must get above it
    if y0 < jy < y0 + H:
        cv2.line(img, (x0, jy), (x0 + W, jy), (120, 230, 130), 1)
    ry = P(0, -s["sh_rest"])[1]                                   # below this = resting
    if y0 < ry < y0 + H:
        cv2.line(img, (x0, ry), (x0 + W, ry), (120, 120, 120), 1)
    sx, sy = P(0, 0)
    cv2.drawMarker(img, (sx, sy), (230, 230, 230), cv2.MARKER_CROSS, 16, 2)
    if st.hand is not None:
        hx, hy = P(*st.hand)
        hx, hy = min(x0 + W - 4, max(x0 + 4, hx)), min(y0 + H - 4, max(y0 + 4, hy))
        col = (120, 230, 130) if st.rising else (150, 150, 150) if st.resting else \
            LEFT_COL if st.value < 0 else RIGHT_COL if st.value > 0 else (230, 230, 230)
        cv2.circle(img, (hx, hy), 9, col, -1, cv2.LINE_AA)
    put_text(img, "十字 = 左肩　藍／橘線 = 全速　綠線 = 要高過這裡才能跳", (x0 + 4, y0 + H + 4), 14, (190, 190, 200))


def main():
    s = load_settings()
    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
    if not cam.isOpened():
        cam = cv2.VideoCapture(0)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    pose = make_pose(s)
    pose_conf = (s["model"], s["detect"], s["presence"], s["track"])
    stick, walker = Stick(), Walker()
    sel, show_cam, show_graph = 0, True, False
    hist = deque(maxlen=300)
    last, t0, stamp = time.monotonic(), time.monotonic(), 0
    fps = 0.0
    msg, msg_at = "", -10.0
    win = "left stick test"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, *SCREEN)
    while True:
        now = time.monotonic()
        dt = min(0.05, now - last)
        last = now
        ok, frame = cam.read()
        lm = None
        if ok:
            conf = (s["model"], s["detect"], s["presence"], s["track"])
            if conf != pose_conf:
                pose.close()
                pose, pose_conf = make_pose(s), conf
            h, w = frame.shape[:2]
            iw = int(s["infer_w"])
            small = cv2.resize(frame, (iw, int(h * iw / w)), interpolation=cv2.INTER_AREA) if iw != w else frame
            if s["gain"] != 1.0:
                small = cv2.LUT(small, np.clip(np.arange(256) * s["gain"], 0, 255).astype(np.uint8))
            stamp = max(stamp + 1, int((now - t0) * 1000))
            result = pose.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                                    data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB)), stamp)
            if result and result.pose_landmarks:
                lm = result.pose_landmarks[0]
        value = stick.update(lm, now, s)
        moving = walker.update(value, dt, s, jump=stick.jump_event)
        fps = 0.9 * fps + 0.1 / max(1e-3, dt)
        hist.append((now, value, stick.jump_event))

        # --- the empty map and the character ---
        W, H = SCREEN
        img = np.full((H, W, 3), (40, 32, 30), np.uint8)
        game_w = 860
        U = game_w / MAP_W
        ground = 470
        cv2.line(img, (0, ground), (game_w, ground), (150, 160, 170), 2)
        facing = -1 if walker.v < -0.05 else 1
        draw_character(img, int(walker.x * U), ground - int(walker.y * U), U, walker.x, moving and walker.y <= 0, facing)
        put_text(img, f"位置 {walker.x:5.2f} / {MAP_W:.0f}　畫面 {fps:4.0f} fps　跳了 {walker.jumps} 次", (12, 10), 20,
                 (230, 230, 240))
        if not stick.seen:
            state, col = "沒看到人（鏡頭要拍到頭和肩膀）", (90, 90, 240)
        elif not stick.hand_ok:
            state, col = "看不到左手", (90, 90, 240)
        elif walker.y > 0:
            state, col = "跳！" + ("（往左）" if value < -0.01 else "（往右）" if value > 0.01 else ""), (120, 230, 130)
        elif stick.resting:
            state, col = "手放下休息", (200, 200, 200)
        elif value < -0.01:
            state, col = f"往左（{abs(value) * 100:.0f}%）", LEFT_COL
        elif value > 0.01:
            state, col = f"往右（{value * 100:.0f}%）", RIGHT_COL
        else:
            state, col = "站著", (220, 220, 220)
        put_text(img, state, (12, 38), 22, col)
        if s["jump_on"] and stick.hand is not None:
            ok_r, ok_v = stick.rise >= s["jump_rise"], stick.upv >= s["jump_vmin"]
            good, plain = (120, 230, 130), (200, 200, 210)
            put_text(img, f"跳：抬高 {stick.rise:+.2f}/{s['jump_rise']:.2f}", (390, 40), 17, good if ok_r else plain)
            put_text(img, f"速度 {stick.upv:+.1f}/{s['jump_vmin']:.1f}", (590, 40), 17, good if ok_v else plain)
            put_text(img, "過肩：是" if stick.above else "過肩：否", (750, 40), 17, good if stick.above else plain)
        draw_panel(img, 12, 76, stick, s)
        if show_graph:
            draw_graph(img, hist, now, ground + 40, game_w)

        # --- the camera picture with the skeleton ---
        if show_cam and ok:
            cw, ch_ = 400, 225
            view = cv2.resize(frame, (cw, ch_))
            if lm is not None:
                P = lambda i: (int(lm[i].x * cw), int(lm[i].y * ch_))
                for a_, b_ in BONES:
                    cv2.line(view, P(a_), P(b_), (220, 220, 220), 1, cv2.LINE_AA)
                wr = R_WRIST if s["swap"] else L_WRIST
                cv2.circle(view, P(wr), 8, col, -1, cv2.LINE_AA)
            if s["mirror"]:
                view = cv2.flip(view, 1)
            img[80:80 + ch_, game_w - cw - 10:game_w - 10] = view
            put_text(img, "大圓點：左手", (game_w - cw - 10, 80 + ch_ + 4), 15, (190, 190, 200))

        # --- the settings ---
        px = game_w + 14
        put_text(img, "左手移動設定", (px, 8), 22, (255, 255, 255))
        put_text(img, "↑↓選 ←→調 PgUp/PgDn換組 S存 R預設 C鏡頭 G曲線 Q離開", (px, 36), 12, (170, 170, 190))
        rows = []
        for g, ps in GROUPS:
            rows.append(("group", g))
            rows += [("param", PARAMS.index(p)) for p in ps]
        here = next(i for i, r in enumerate(rows) if r == ("param", sel))
        show = 22
        first = max(0, min(len(rows) - show, here - show // 2))
        y = 58
        for kind, v in rows[first:first + show]:
            if kind == "group":
                put_text(img, f"— {v} —", (px, y + 2), 15, (150, 200, 255))
                y += 24
                continue
            key, zh_, tip, dflt, lo_, hi_, step = PARAMS[v]
            on = v == sel
            if on:
                cv2.rectangle(img, (px - 6, y - 2), (W - 6, y + 22), (90, 70, 60), -1)
            c = (80, 230, 255) if on else ((230, 230, 240) if s[key] == dflt else (150, 220, 255))
            put_text(img, zh_, (px + 8, y), 16, c)
            put_text(img, fmt(s[key], step), (W - 80, y), 16, c)
            y += 24
        tip = PARAMS[sel][2]
        line, yy = "", y + 8
        for ch in tip:
            line += ch
            if len(line) >= 22:
                put_text(img, line, (px, yy), 15, (200, 210, 220))
                line, yy = "", yy + 20
        if line:
            put_text(img, line, (px, yy), 15, (200, 210, 220))
        if now - msg_at < 2.0:
            put_text(img, msg, (px, H - 30), 17, (120, 230, 130))

        cv2.imshow(win, img)
        key = cv2.waitKeyEx(1)
        if key == -1:
            try:
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break
            continue
        low = key & 0xFF if key < 256 else -1
        if low in (ord("q"), ord("Q"), 27):
            break
        name, _, _, dflt, lo_, hi_, step = PARAMS[sel]
        if key in UP_KEYS:
            sel = (sel - 1) % len(PARAMS)
        elif key in DOWN_KEYS:
            sel = (sel + 1) % len(PARAMS)
        elif key in PGUP_KEYS or key in PGDN_KEYS:
            names = [g for g, _ in GROUPS]
            gi = (names.index(GROUP_OF[name]) + (1 if key in PGDN_KEYS else -1)) % len(GROUPS)
            sel = PARAMS.index(GROUPS[gi][1][0])
        elif key in LEFT_KEYS or key in RIGHT_KEYS:
            v = s[name] + (step if key in RIGHT_KEYS else -step)
            s[name] = round(min(hi_, max(lo_, v)), 4)
        elif low in (ord("s"), ord("S")):
            save_settings(s)
            msg, msg_at = f"已存到 {SAVE_FILE.name}", now
        elif low in (ord("r"), ord("R")):
            s = dict(DEFAULTS)
            msg, msg_at = "全部恢復預設", now
        elif low in (ord("c"), ord("C")):
            show_cam = not show_cam
        elif low in (ord("g"), ord("G")):
            show_graph = not show_graph
    cam.release()
    pose.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

