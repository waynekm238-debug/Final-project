"""地圖的程式碼（從 hand_fighter_online.py 原樣摘出來的片段，方便看和改；不能單獨執行）

  零、地圖大小、平台、岩漿的數值
  一、陷阱的數值
  二、四張地圖的資料 MAPS（平台、石塊、岩漿、陷阱、起點）
  三、地形：石塊、平台、岩漿、冰牆的畫法和碰撞框
  四、背景場景：四張地圖的背景（街頭／空中神社／山丘瀑布／熔岩鍛造廠）、會動的部分、寫實光影、照片背景
  五、陷阱和機關的畫法：彈跳板、落石
  六、Game 類別裡跟地圖有關的方法：換地圖、撞頭、牆、岩漿、落地、陷阱更新和畫法
  七、選地圖畫面

要改地圖：改「二、MAPS」裡的數字就好（單位是「格」：x 從左邊算，top 是表面的高度），
其他部分會照著 MAPS 自動畫出來、自動算碰撞。改完記得貼回 hand_fighter_online.py 同樣的位置。
"""


# ====================================================================================================
# 零、地圖大小、平台、岩漿的數值
# ====================================================================================================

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


# ====================================================================================================
# 一、陷阱的數值
# ====================================================================================================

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


# ====================================================================================================
# 二、四張地圖的資料 MAPS
# ====================================================================================================

# ---------------- the four maps (units: x from the left end, top = height of the top surface) ----------------
#   block    = solid stone from the floor up to "top": stand on it; it stops you (and sword waves) from the side
#   platform = thin floating platform: walk / jump up through it, land on it from above.
#              A 5th item makes it move: {"dx": .., "dy": .., "period": seconds, "phase": 0..1} (back and forth)
#   lava     = floor that hurts while you stand in it
# (MAPS: after the trap settings below)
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


# ====================================================================================================
# 三、地形：石塊、平台、岩漿、冰牆的畫法和碰撞框
# ====================================================================================================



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


# ====================================================================================================
# 四、背景場景
# ====================================================================================================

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


# ====================================================================================================
# 五、陷阱和機關的畫法：彈跳板、落石
# ====================================================================================================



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


# ====================================================================================================
# 六、Game 類別裡跟地圖有關的方法（原本是 class Game 裡面的，所以有縮排）
# ====================================================================================================

class Game:   # (只列出跟地圖有關的方法)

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


# ====================================================================================================
# 七、選地圖畫面
# ====================================================================================================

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
