"""Pixel-style hand-controlled fruit slicing game using MediaPipe Tasks.

Install: python -m pip install opencv-python mediapipe
Run:     python fruit_ninja.py
Controls: slice with your right hand; R restarts; Q or Esc quits.
"""

from dataclasses import dataclass
import ctypes
import math
import random
import threading
import time
from pathlib import Path
import tempfile
from urllib.request import urlretrieve

import cv2
import mediapipe as mp
import numpy as np


WINDOW = "Pixel Fruit Ninja - Right Hand"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path(tempfile.gettempdir()) / "mediapipe_hand_landmarker.task"
WIDTH, HEIGHT = 640, 480
INFER_SIZE = (320, 240)
PIXEL = 8
GAME_SCALE = 1.0
DIRECTIONS = ("E", "SE", "S", "SW", "W", "NW", "N", "NE")
FRUIT_COLORS = [
    (45, 75, 230),   # red
    (40, 190, 245),  # orange
    (70, 190, 70),   # green
    (210, 100, 210), # purple
]
CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


@dataclass
class Fruit:
    x: float
    y: float
    vx: float
    vy: float
    color: tuple[int, int, int]
    sliced: bool = False


def ensure_model() -> Path:
    if not MODEL_PATH.exists():
        print("Downloading the hand tracking model...")
        try:
            urlretrieve(MODEL_URL, MODEL_PATH)
        except Exception as exc:
            MODEL_PATH.unlink(missing_ok=True)
            raise RuntimeError("Could not download the hand model. Check your internet connection.") from exc
    return MODEL_PATH


def new_round() -> tuple[list[Fruit], int, int]:
    return [], 0, 0


def direction_name(dx: float, dy: float) -> str:
    sector = int(round(math.atan2(dy, dx) / (math.pi / 4))) % 8
    return DIRECTIONS[sector]


def point_segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    length_sq = dx * dx + dy * dy
    if length_sq == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length_sq))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def pixel_fruit(frame, x: int, y: int, color: tuple[int, int, int]) -> None:
    """Draw a chunky, grid-aligned fruit sprite without external image assets."""
    radius_cells = 4
    cx, cy = round(x / PIXEL) * PIXEL, round(y / PIXEL) * PIXEL
    outline = (35, 30, 55)
    highlight = tuple(min(255, c + 65) for c in color)
    for gy in range(-radius_cells, radius_cells + 1):
        for gx in range(-radius_cells, radius_cells + 1):
            if gx * gx + gy * gy > radius_cells * radius_cells + 2:
                continue
            edge = (gx - 0.5) ** 2 + (gy - 0.5) ** 2 > (radius_cells - 1) ** 2
            cell_color = outline if edge else (highlight if gx < -1 and gy < -1 else color)
            left, top = cx + gx * PIXEL, cy + gy * PIXEL
            cv2.rectangle(frame, (left, top), (left + PIXEL - 1, top + PIXEL - 1), cell_color, -1)
    # Stem and a two-cell leaf.
    cv2.rectangle(frame, (cx - 2, cy - radius_cells * PIXEL - 8), (cx + 5, cy - radius_cells * PIXEL), (55, 90, 45), -1)
    cv2.rectangle(frame, (cx + 4, cy - radius_cells * PIXEL - 8), (cx + 13, cy - radius_cells * PIXEL - 2), (70, 190, 70), -1)


def draw_arrow(frame, x: int, y: int, direction: str, color=(255, 255, 255)) -> None:
    offsets = {
        "E": (48, 0), "SE": (34, 34), "S": (0, 48), "SW": (-34, 34),
        "W": (-48, 0), "NW": (-34, -34), "N": (0, -48), "NE": (34, -34),
    }
    dx, dy = offsets[direction]
    dx, dy = int(dx * GAME_SCALE), int(dy * GAME_SCALE)
    end = (x + dx, y + dy)
    thickness = max(3, int(5 * GAME_SCALE))
    tip = max(3, int(4 * GAME_SCALE))
    cv2.line(frame, (x, y), end, color, thickness)
    cv2.rectangle(frame, (end[0] - tip, end[1] - tip), (end[0] + tip, end[1] + tip), color, -1)


def make_background() -> "object":
    """Create a static pixel-art night landscape at the current screen size."""
    background = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    bands = 24
    sky_colors = []
    for i in range(bands):
        t = i / max(1, bands - 1)
        sky_colors.append((int(30 + 26 * t), int(18 + 8 * t), int(32 + 24 * t)))
    for i, color in enumerate(sky_colors):
        y0 = i * HEIGHT // bands
        y1 = (i + 1) * HEIGHT // bands
        cv2.rectangle(background, (0, y0), (WIDTH, y1), color, -1)

    tile = max(12, int(24 * GAME_SCALE))
    rng = random.Random(23)
    # Stars, placed on a coarse grid for a pixel-art look.
    for _ in range(max(35, WIDTH * HEIGHT // 18000)):
        x = rng.randrange(0, WIDTH // tile + 1) * tile
        y = rng.randrange(0, max(1, int(HEIGHT * 0.58) // tile)) * tile
        cv2.rectangle(background, (x, y), (x + tile // 3, y + tile // 3), (175, 190, 225), -1)

    # Blocky distant mountains.
    points = []
    x = 0
    while x <= WIDTH:
        y = int(HEIGHT * 0.62) + rng.randint(-int(HEIGHT * .08), int(HEIGHT * .07))
        points.append((x, y))
        x += tile * 3
    mountain_poly = points + [(WIDTH, HEIGHT), (0, HEIGHT)]
    cv2.fillPoly(background, [np.array(mountain_poly, dtype=np.int32)], (58, 39, 75))

    # Pixel skyline and lit windows.
    ground_y = int(HEIGHT * .78)
    x = 0
    while x < WIDTH:
        building_w = rng.randint(4, 9) * tile
        building_h = rng.randint(5, 15) * tile
        top = max(ground_y - building_h, int(HEIGHT * .47))
        cv2.rectangle(background, (x, top), (x + building_w, HEIGHT), (31, 28, 55), -1)
        for wx in range(x + tile, x + building_w - tile, tile * 2):
            for wy in range(top + tile, ground_y - tile, tile * 2):
                if rng.random() < .42:
                    cv2.rectangle(background, (wx, wy), (wx + tile // 2, wy + tile // 2), (105, 94, 135), -1)
        x += building_w + tile

    # Foreground platform.
    cv2.rectangle(background, (0, ground_y), (WIDTH, HEIGHT), (24, 25, 47), -1)
    cv2.rectangle(background, (0, ground_y), (WIDTH, ground_y + tile), (75, 58, 105), -1)
    return background


def main() -> None:
    global WIDTH, HEIGHT, PIXEL, GAME_SCALE
    try:
        WIDTH = ctypes.windll.user32.GetSystemMetrics(0)
        HEIGHT = ctypes.windll.user32.GetSystemMetrics(1)
    except (AttributeError, OSError):
        WIDTH, HEIGHT = 1280, 720
    GAME_SCALE = HEIGHT / 480
    PIXEL = max(8, min(16, round(8 * GAME_SCALE)))
    background = make_background()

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
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.LIVE_STREAM,
        result_callback=on_result,
        num_hands=1,
        min_hand_detection_confidence=0.55,
        min_hand_presence_confidence=0.55,
        min_tracking_confidence=0.55,
    )
    camera = cv2.VideoCapture(0)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not camera.isOpened():
        raise RuntimeError("Could not open the camera.")

    fruits, score, misses = new_round()
    trail: list[tuple[int, int]] = []
    last_hand_point = None
    last_sequence = 0
    last_direction = "E"
    direction_until = 0.0
    spawn_timer = 0.0
    previous_frame_time = time.monotonic()
    game_over = False

    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, camera_frame = camera.read()
                if not ok:
                    break
                frame = cv2.resize(camera_frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
                now = time.monotonic()
                dt = min(now - previous_frame_time, 0.05)
                previous_frame_time = now

                small = cv2.resize(frame, INFER_SIZE, interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                landmarker.detect_async(image, time.monotonic_ns() // 1_000_000)

                with result_lock:
                    result = latest_result
                    result_age = now - latest_time
                    sequence = result_sequence
                if result_age > 0.5:
                    result = None

                hand_point = None
                if result is not None and result.hand_landmarks and result.handedness:
                    if result.handedness[0] and result.handedness[0][0].category_name == "Right":
                        lm = result.hand_landmarks[0]
                        # Palm center: wrist plus the four finger base joints.
                        u = sum(lm[i].x for i in (0, 5, 9, 13, 17)) / 5
                        v = sum(lm[i].y for i in (0, 5, 9, 13, 17)) / 5
                        hand_point = (int((1 - u) * WIDTH), int(v * HEIGHT))

                if sequence != last_sequence:
                    last_sequence = sequence
                    if hand_point is not None:
                        if last_hand_point is not None:
                            ax, ay = last_hand_point
                            bx, by = hand_point
                            dx, dy = bx - ax, by - ay
                            distance = math.hypot(dx, dy)
                            if distance >= 18:
                                last_direction = direction_name(dx, dy)
                                direction_until = now + 0.45
                                hit_radius = PIXEL * 5
                                survivors = []
                                for fruit in fruits:
                                    # Fruit and camera preview are both shown mirrored.
                                    visual_fruit_x = WIDTH - fruit.x
                                    if point_segment_distance(visual_fruit_x, fruit.y, ax, ay, bx, by) <= hit_radius:
                                        score += 1
                                    else:
                                        survivors.append(fruit)
                                fruits = survivors
                        last_hand_point = hand_point
                        trail.append(hand_point)
                        trail = trail[-12:]
                    else:
                        last_hand_point = None
                        trail.clear()
                if result is None:
                    hand_point = None
                    last_hand_point = None
                    trail.clear()

                if not game_over:
                    spawn_timer += dt
                    if spawn_timer >= 0.8:
                        spawn_timer = 0.0
                        fruit_margin = PIXEL * 6
                        spawn_x = random.randint(fruit_margin, WIDTH - fruit_margin)
                        fruits.append(Fruit(
                            x=spawn_x,
                            y=HEIGHT + 35,
                            vx=random.uniform(-115, 115) * GAME_SCALE,
                            vy=random.uniform(-650, -540) * GAME_SCALE,
                            color=random.choice(FRUIT_COLORS),
                        ))
                    for fruit in fruits:
                        fruit.x += fruit.vx * dt
                        fruit.y += fruit.vy * dt
                        fruit.vy += 1050 * GAME_SCALE * dt
                    kept = []
                    for fruit in fruits:
                        if fruit.y > HEIGHT + 55:
                            misses += 1
                        else:
                            kept.append(fruit)
                    fruits = kept
                    game_over = misses >= 3

                display = background.copy()
                for fruit in fruits:
                    pixel_fruit(display, int(WIDTH - fruit.x), int(fruit.y), fruit.color)

                for a, b in zip(trail, trail[1:]):
                    cv2.line(display, a, b, (215, 245, 255), 5)
                    cv2.rectangle(display, (a[0] - 3, a[1] - 3), (a[0] + 3, a[1] + 3), (255, 255, 255), -1)

                if hand_point is not None:
                    cx, cy = hand_point
                    cv2.rectangle(display, (cx - 8, cy - 8), (cx + 8, cy + 8), (255, 255, 255), -1)
                    cv2.rectangle(display, (cx - 4, cy - 4), (cx + 4, cy + 4), (30, 40, 230), -1)

                # Pixel-style HUD panels.
                hud_scale = max(.7, GAME_SCALE)
                cv2.rectangle(display, (12, 12), (int(235 * hud_scale), int(82 * hud_scale)), (28, 24, 52), -1)
                cv2.rectangle(display, (12, 12), (int(235 * hud_scale), int(82 * hud_scale)), (130, 105, 230), max(2, int(3 * hud_scale)))
                cv2.putText(display, f"SCORE  {score:03d}", (int(25 * hud_scale), int(43 * hud_scale)), cv2.FONT_HERSHEY_SIMPLEX, .75 * hud_scale, (245, 245, 255), max(1, int(2 * hud_scale)))
                cv2.putText(display, f"MISSES  {misses}/3", (int(25 * hud_scale), int(69 * hud_scale)), cv2.FONT_HERSHEY_SIMPLEX, .6 * hud_scale, (130, 170, 255), max(1, int(2 * hud_scale)))
                cv2.putText(display, "SLICE: 8 DIRECTIONS", (WIDTH - int(268 * hud_scale), int(32 * hud_scale)), cv2.FONT_HERSHEY_SIMPLEX, .55 * hud_scale, (255, 255, 255), max(1, int(2 * hud_scale)))

                if now < direction_until:
                    draw_arrow(display, WIDTH - int(75 * hud_scale), int(92 * hud_scale), last_direction, (80, 240, 255))
                    cv2.putText(display, last_direction, (WIDTH - int(105 * hud_scale), int(155 * hud_scale)), cv2.FONT_HERSHEY_SIMPLEX, .8 * hud_scale, (80, 240, 255), max(1, int(2 * hud_scale)))
                cv2.putText(display, "MOVE RIGHT HAND TO SLICE   |   R: RESTART   Q: QUIT", (15, HEIGHT - 18), cv2.FONT_HERSHEY_SIMPLEX, .48 * hud_scale, (255, 255, 255), max(1, int(hud_scale)))

                if game_over:
                    box_w, box_h = int(370 * hud_scale), int(105 * hud_scale)
                    bx, by = (WIDTH - box_w) // 2, (HEIGHT - box_h) // 2
                    cv2.rectangle(display, (bx, by), (bx + box_w, by + box_h), (25, 20, 48), -1)
                    cv2.rectangle(display, (bx, by), (bx + box_w, by + box_h), (130, 105, 230), max(2, int(4 * hud_scale)))
                    cv2.putText(display, "GAME OVER", (bx + int(70 * hud_scale), by + int(47 * hud_scale)), cv2.FONT_HERSHEY_SIMPLEX, 1.0 * hud_scale, (255, 230, 120), max(2, int(3 * hud_scale)))
                    cv2.putText(display, "PRESS R TO PLAY AGAIN", (bx + int(55 * hud_scale), by + int(82 * hud_scale)), cv2.FONT_HERSHEY_SIMPLEX, .6 * hud_scale, (245, 245, 255), max(1, int(2 * hud_scale)))

                cv2.imshow(WINDOW, display)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key in (ord("r"), ord("R")):
                    fruits, score, misses = new_round()
                    trail.clear()
                    last_hand_point = None
                    game_over = False
                    spawn_timer = 0.0
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
