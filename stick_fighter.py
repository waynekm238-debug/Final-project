"""A simple full-screen stick fighter controlled by a downward right-hand swipe.

Install: python -m pip install opencv-python mediapipe
Run:     python stick_fighter.py
Controls: move your hand horizontally to move; swipe down to slash; Q or Esc quits.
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


WINDOW = "Stick Fighter - Downward Hand Slash"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path(tempfile.gettempdir()) / "mediapipe_hand_landmarker.task"
CAMERA_SIZE = (640, 480)
SWIPE_MIN_Y = 0.12
SWIPE_MAX_SECONDS = 0.45
ATTACK_SECONDS = 0.55
RESOLUTION_STEPS = tuple(range(320, 641, 40))
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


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
    # Build the pixel-art arena directly with simple rectangles.
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    for i in range(24):
        y0, y1 = i * height // 24, (i + 1) * height // 24
        shade = 24 + i
        cv2.rectangle(frame, (0, y0), (width, y1), (shade, shade // 2, shade // 2), -1)

    scale = height / 480
    tile = max(12, int(24 * scale))
    # Distant blocky skyline.
    for i in range(0, width, tile * 3):
        building_h = int(height * (0.15 + ((i // max(1, tile * 3)) % 4) * 0.025))
        cv2.rectangle(frame, (i, int(height * .65) - building_h), (i + tile * 2, int(height * .82)), (35, 31, 55), -1)
    # Floor and edge stripe.
    floor_y = int(height * .82)
    cv2.rectangle(frame, (0, floor_y), (width, height), (22, 28, 38), -1)
    cv2.rectangle(frame, (0, floor_y), (width, floor_y + max(5, int(8 * scale))), (70, 48, 90), -1)
    # Pixel floor lines.
    for x in range(-width, width * 2, tile * 4):
        cv2.line(frame, (width // 2, floor_y), (x, height), (38, 35, 52), max(1, int(scale)))
    return frame


def draw_stick_fighter(frame, x: int, ground_y: int, scale: float, phase: float, attacking: bool) -> None:
    ink = (225, 235, 245)
    accent = (65, 220, 255)
    shadow = (20, 18, 30)
    body = max(4, int(7 * scale))

    # A small forward lunge during the slash.
    lunge = int((18 * scale) * math.sin(math.pi * min(1.0, max(0.0, phase)))) if attacking else 0
    x += lunge
    head_r = max(12, int(22 * scale))
    head = (x, ground_y - int(190 * scale))
    cv2.circle(frame, (head[0] + 4, head[1] + 5), head_r, shadow, -1)
    cv2.circle(frame, head, head_r, ink, body)
    # Eye, facing right.
    cv2.rectangle(frame, (head[0] + int(7 * scale), head[1] - int(3 * scale)), (head[0] + int(11 * scale), head[1] + int(2 * scale)), accent, -1)

    shoulder = (x, ground_y - int(155 * scale))
    hip = (x, ground_y - int(82 * scale))
    cv2.line(frame, shoulder, hip, ink, body)
    cv2.rectangle(frame, (shoulder[0] - int(17 * scale), shoulder[1] - int(5 * scale)), (shoulder[0] + int(17 * scale), shoulder[1] + int(5 * scale)), accent, -1)
    cv2.rectangle(frame, (hip[0] - int(14 * scale), hip[1] - int(6 * scale)), (hip[0] + int(14 * scale), hip[1] + int(6 * scale)), ink, -1)

    # Legs, in a grounded fighting stance.
    left_knee = (x - int(25 * scale), ground_y - int(40 * scale))
    right_knee = (x + int(32 * scale), ground_y - int(42 * scale))
    cv2.line(frame, hip, left_knee, ink, body)
    cv2.line(frame, left_knee, (x - int(49 * scale), ground_y), ink, body)
    cv2.line(frame, hip, right_knee, ink, body)
    cv2.line(frame, right_knee, (x + int(55 * scale), ground_y), ink, body)

    # Guard arm and sword arm.
    guard_hand = (x + int(47 * scale), ground_y - int(130 * scale))
    cv2.line(frame, shoulder, (x + int(28 * scale), ground_y - int(120 * scale)), ink, body)
    cv2.line(frame, (x + int(28 * scale), ground_y - int(120 * scale)), guard_hand, ink, body)
    sword_shoulder = (x + int(4 * scale), ground_y - int(153 * scale))
    hilt = (x + int(40 * scale), ground_y - int(140 * scale))
    # Keep the blade at a moderate length so the fullscreen frame stays light
    # to draw while retaining a clearly longer-than-arm sword.
    blade_length = int(140 * scale)
    if attacking:
        # Sweep a longer blade clockwise through a broad fan-shaped arc.
        sweep = min(1.0, max(0.0, phase / 0.38))
        start_angle = math.radians(-135)
        end_angle = math.radians(40)
        current_angle = start_angle + (end_angle - start_angle) * sweep
        tip = (
            hilt[0] + int(blade_length * math.cos(current_angle)),
            hilt[1] + int(blade_length * math.sin(current_angle)),
        )
        cv2.line(frame, sword_shoulder, hilt, ink, body)
        cv2.line(frame, hilt, tip, accent, max(4, int(13 * scale)))
        cv2.line(frame, hilt, tip, (245, 250, 255), max(2, int(4 * scale)))
    else:
        angle = math.radians(-65)
        tip = (
            hilt[0] + int(blade_length * math.cos(angle)),
            hilt[1] + int(blade_length * math.sin(angle)),
        )
        cv2.line(frame, sword_shoulder, hilt, ink, body)
        cv2.line(frame, hilt, tip, accent, max(4, int(13 * scale)))
        cv2.line(frame, hilt, tip, (245, 250, 255), max(2, int(4 * scale)))
    cv2.circle(frame, hilt, max(4, int(7 * scale)), (75, 65, 100), -1)


def draw_target(frame, x: int, ground_y: int, scale: float, hit: bool) -> None:
    color = (75, 130, 245) if hit else (175, 105, 85)
    stroke = max(4, int(8 * scale))
    head = (x, ground_y - int(165 * scale))
    cv2.circle(frame, head, max(16, int(24 * scale)), color, stroke)
    shoulder = (x, ground_y - int(128 * scale))
    hip = (x, ground_y - int(65 * scale))
    cv2.line(frame, shoulder, hip, color, stroke)
    cv2.line(frame, shoulder, (x - int(48 * scale), ground_y - int(95 * scale)), color, stroke)
    cv2.line(frame, shoulder, (x + int(48 * scale), ground_y - int(95 * scale)), color, stroke)
    cv2.line(frame, hip, (x - int(35 * scale), ground_y), color, stroke)
    cv2.line(frame, hip, (x + int(35 * scale), ground_y), color, stroke)
    cv2.putText(frame, "TRAINING DUMMY", (x - int(85 * scale), ground_y + int(32 * scale)), cv2.FONT_HERSHEY_SIMPLEX, .5 * scale, (205, 190, 210), max(1, int(scale)))


def main() -> None:
    try:
        width = ctypes.windll.user32.GetSystemMetrics(0)
        height = ctypes.windll.user32.GetSystemMetrics(1)
    except (AttributeError, OSError):
        width, height = 1280, 720
    scale = height / 480
    ground_y = int(height * .82)
    fighter_x = int(width * .24)
    target_x = int(width * .76)
    background = make_background(width, height)
    # Reuse the full-screen image buffer instead of allocating a new frame on
    # every camera iteration. This helps avoid periodic pauses on high-res screens.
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
    # Start on the lighter inference setting to keep the game responsive; increase via the slider if needed.
    settings = {"detection": 0.50, "presence": 0.45, "tracking": 0.40, "resolution": 320, "sensitivity": 1.0}
    settings_visible = True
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
    last_palm = None
    last_palm_time = 0.0
    attack_started = -10.0
    hand_visible = False
    hand_trail: deque[tuple[int, int]] = deque(maxlen=28)
    last_hand_points: list[tuple[int, int]] | None = None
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
                num_hands=1,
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

                    palm = None
                    hand_points = None
                    if result is not None and result.hand_landmarks and result.handedness:
                        if result.handedness[0] and result.handedness[0][0].category_name == "Right":
                            lm = result.hand_landmarks[0]
                            sensitivity = settings["sensitivity"]
                            hand_points = []
                            for point in lm:
                                mirrored_x = 1.0 - point.x
                                mapped_x = max(0.0, min(1.0, 0.5 + (mirrored_x - 0.5) * sensitivity))
                                mapped_y = max(0.0, min(1.0, 0.5 + (point.y - 0.5) * sensitivity))
                                hand_points.append((int(mapped_x * width), int(mapped_y * height)))
                            # Use the centroid of the complete 21-point hand, not only the palm.
                            palm = (
                                sum(point.x for point in lm) / len(lm),
                                sum(point.y for point in lm) / len(lm),
                            )
                            # The game view is mirrored. Sensitivity changes the mapped swipe distance.
                            mirrored_x = 1.0 - palm[0]
                            palm = (
                                max(0.0, min(1.0, 0.5 + (mirrored_x - 0.5) * sensitivity)),
                                max(0.0, min(1.0, 0.5 + (palm[1] - 0.5) * sensitivity)),
                            )

                    hand_visible = palm is not None
                    if sequence != last_sequence:
                        last_sequence = sequence
                        if palm is not None:
                            if last_palm is not None:
                                delta_time = now - last_palm_time
                                delta_y = palm[1] - last_palm[1]
                                delta_x = palm[0] - last_palm[0]
                                # Horizontal arm movement moves the fighter across the left side of the arena.
                                fighter_x = max(
                                    int(width * 0.12),
                                    min(int(width * 0.62), fighter_x + int(delta_x * width * 0.85)),
                                )
                                if (
                                    now - attack_started > ATTACK_SECONDS
                                    and delta_time <= SWIPE_MAX_SECONDS
                                    and delta_y >= SWIPE_MIN_Y
                                    and delta_y > abs(delta_x) * 1.2
                                ):
                                    attack_started = now
                            last_palm = palm
                            last_palm_time = now
                            center_x = int(palm[0] * width)
                            center_y = int(palm[1] * height)
                            hand_trail.append((center_x, center_y))
                            last_hand_points = hand_points
                        elif now - last_palm_time > 0.3:
                            last_palm = None
                            last_hand_points = None
                            hand_trail.clear()

                    if now - last_palm_time > 0.5:
                        last_palm = None
                        last_hand_points = None
                        hand_trail.clear()

                    np.copyto(frame, background)
                    # Arena title and simple floor marker.
                    cv2.putText(frame, "HAND FIGHTER", (int(38 * scale), int(60 * scale)), cv2.FONT_HERSHEY_SIMPLEX, .9 * scale, (220, 210, 245), max(2, int(2 * scale)))
                    cv2.putText(frame, "MOVE ARM RIGHT/LEFT TO MOVE  |  SWIPE DOWN TO SLASH", (int(38 * scale), int(92 * scale)), cv2.FONT_HERSHEY_SIMPLEX, .52 * scale, (155, 210, 235), max(1, int(scale)))
                    cv2.ellipse(frame, (fighter_x, ground_y + int(7 * scale)), (int(90 * scale), int(15 * scale)), 0, 0, 360, (18, 18, 28), -1)
                    cv2.ellipse(frame, (target_x, ground_y + int(7 * scale)), (int(65 * scale), int(12 * scale)), 0, 0, 360, (18, 18, 28), -1)

                    attack_elapsed = now - attack_started
                    attacking = 0 <= attack_elapsed <= ATTACK_SECONDS
                    draw_target(frame, target_x, ground_y, scale, False)
                    draw_stick_fighter(frame, fighter_x, ground_y, scale, attack_elapsed, attacking)

                    trail_points = tuple(hand_trail)
                    for index, (start, end) in enumerate(zip(trail_points, trail_points[1:])):
                        shade = 100 + int(150 * (index + 1) / max(1, len(hand_trail) - 1))
                        cv2.line(frame, start, end, (shade, 235, 255), max(2, int(5 * scale)))
                    visible_hand_points = hand_points
                    if visible_hand_points is None and now - last_palm_time <= 0.3:
                        visible_hand_points = last_hand_points
                    if visible_hand_points is not None:
                        for start, end in HAND_CONNECTIONS:
                            cv2.line(frame, visible_hand_points[start], visible_hand_points[end], (100, 225, 180), max(2, int(2 * scale)))
                        for index, point in enumerate(visible_hand_points):
                            color = (70, 245, 255) if index in (4, 8, 12, 16, 20) else (230, 245, 235)
                            point_size = max(2, int((4 if index in (4, 8, 12, 16, 20) else 2) * scale))
                            cv2.rectangle(frame, (point[0] - point_size, point[1] - point_size), (point[0] + point_size, point[1] + point_size), color, -1)
                    if palm is not None:
                        palm_x, palm_y = int(palm[0] * width), int(palm[1] * height)
                        cv2.rectangle(frame, (palm_x - int(7 * scale), palm_y - int(7 * scale)), (palm_x + int(7 * scale), palm_y + int(7 * scale)), (70, 70, 250), -1)

                    hud_y = height - int(30 * scale)
                    status = "RIGHT HAND TRACKED" if hand_visible else "SHOW YOUR RIGHT HAND TO CAMERA"
                    status_color = (125, 245, 165) if hand_visible else (120, 170, 250)
                    cv2.putText(frame, status, (int(38 * scale), hud_y), cv2.FONT_HERSHEY_SIMPLEX, .55 * scale, status_color, max(1, int(scale)))
                    cv2.putText(frame, "S: SLIDERS  Q / ESC: QUIT", (width - int(300 * scale), hud_y), cv2.FONT_HERSHEY_SIMPLEX, .5 * scale, (215, 210, 225), max(1, int(scale)))
                    draw_settings(frame)
                    cv2.imshow(WINDOW, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key in (ord("s"), ord("S")):
                        settings_visible = not settings_visible
                    if settings_dirty:
                        settings_dirty = False
                        if tracker_settings_dirty:
                            tracker_settings_dirty = False
                            restart_tracking = True
                            last_palm = None
                            last_hand_points = None
                            hand_trail.clear()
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
