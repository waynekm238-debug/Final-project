"""使用新版 MediaPipe Tasks 與電腦鏡頭追蹤右手。

安裝依賴：python -m pip install opencv-python mediapipe pyautogui
執行方式：python right_hand_tracker.py
第一次執行會下載 Hand Landmarker 模型到系統暫存資料夾。
按 q 或 Esc 可離開。
可在畫面拖曳拉條調整追蹤、握拳與防晃動參數；快速握拳兩次可雙擊，握拳超過 0.45 秒會按住左鍵，張開後放開。
"""

from collections import deque
import math
from pathlib import Path
import tempfile
import threading
import time
from urllib.request import urlretrieve

import cv2
import mediapipe as mp
import pyautogui


CAMERA_INDEX = 0
TRAIL_LENGTH = 32
WINDOW = "MediaPipe Right Hand Tracker"
RESOLUTION_STEPS = tuple(range(320, 641, 40))
LONG_PRESS_SECONDS = 0.45
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path(tempfile.gettempdir()) / "mediapipe_hand_landmarker.task"

# Hand landmark pairs used to draw the hand skeleton.
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


def get_model_path() -> Path:
    if not MODEL_PATH.exists():
        print("首次執行，正在下載 MediaPipe 手部模型……")
        try:
            urlretrieve(MODEL_URL, MODEL_PATH)
        except Exception as exc:
            MODEL_PATH.unlink(missing_ok=True)
            raise RuntimeError(
                "下載手部模型失敗，請確認網路連線後重新執行。"
            ) from exc
    return MODEL_PATH


def is_fist(landmarks, sensitivity: float = 1.0) -> bool:
    """以四指指尖是否收近手掌，判斷握拳狀態。"""
    wrist = landmarks[0]
    finger_pairs = ((8, 5), (12, 9), (16, 13), (20, 17))
    folded = 0
    for tip_index, knuckle_index in finger_pairs:
        tip = landmarks[tip_index]
        knuckle = landmarks[knuckle_index]
        tip_distance = math.hypot(tip.x - wrist.x, tip.y - wrist.y)
        knuckle_distance = math.hypot(knuckle.x - wrist.x, knuckle.y - wrist.y)
        if tip_distance < knuckle_distance * 0.85 * sensitivity:
            folded += 1
    return folded == 4


def main() -> None:
    model_path = get_model_path()
    vision = mp.tasks.vision
    result_lock = threading.Lock()
    latest_result = None
    latest_result_time = 0.0
    latest_result_sequence = 0

    def on_result(result, _output_image, _timestamp_ms) -> None:
        nonlocal latest_result, latest_result_time, latest_result_sequence
        with result_lock:
            latest_result = result
            latest_result_time = time.monotonic()
            latest_result_sequence += 1

    settings = {
        "detection": 0.60,
        "presence": 0.60,
        "tracking": 0.60,
        "resolution": 480,
        "sensitivity": 1.5,
        "fist_sensitivity": 1.0,
        "anti_shake": 1.0,
    }
    settings_visible = True
    active_slider = None
    settings_dirty = False
    tracker_settings_dirty = False

    def slider_layout():
        panel_x, panel_y, panel_width, panel_height = 12, 48, 370, 400
        bar_x, bar_width = panel_x + 150, 205
        rows = {
            name: (bar_x, bar_x + bar_width, panel_y + 70 + index * 45)
            for index, name in enumerate(("detection", "presence", "tracking", "resolution", "sensitivity", "fist_sensitivity", "anti_shake"))
        }
        return panel_x, panel_y, panel_width, panel_height, rows

    def change_slider(name, mouse_x):
        _, _, _, _, rows = slider_layout()
        bar_left, bar_right, _ = rows[name]
        ratio = max(0.0, min(1.0, (mouse_x - bar_left) / (bar_right - bar_left)))
        if name == "resolution":
            settings[name] = RESOLUTION_STEPS[round(ratio * (len(RESOLUTION_STEPS) - 1))]
        elif name == "sensitivity":
            settings[name] = round(0.5 + ratio * 2.5, 2)
        elif name == "fist_sensitivity":
            settings[name] = round(0.5 + ratio * 1.0, 2)
        elif name == "anti_shake":
            settings[name] = round(ratio * 2.0, 2)
        else:
            settings[name] = round(0.30 + ratio * 0.60, 2)

    def on_mouse(event, x, y, flags, _parameter):
        nonlocal active_slider, settings_dirty, tracker_settings_dirty
        if not settings_visible:
            return
        _, _, _, _, rows = slider_layout()
        if event == cv2.EVENT_LBUTTONDOWN:
            for name, (bar_left, bar_right, row_y) in rows.items():
                if bar_left - 10 <= x <= bar_right + 10 and abs(y - row_y) <= 12:
                    active_slider = name
                    change_slider(name, x)
                    break
        elif event == cv2.EVENT_MOUSEMOVE and active_slider is not None and flags & cv2.EVENT_FLAG_LBUTTON:
            change_slider(active_slider, x)
        elif event == cv2.EVENT_LBUTTONUP and active_slider is not None:
            tracker_settings_dirty = active_slider not in ("sensitivity", "fist_sensitivity", "anti_shake")
            change_slider(active_slider, x)
            active_slider = None
            settings_dirty = True

    def draw_settings(frame):
        if not settings_visible:
            return
        panel_x, panel_y, panel_width, panel_height, rows = slider_layout()
        roi = frame[panel_y:panel_y + panel_height, panel_x:panel_x + panel_width]
        overlay = roi.copy()
        overlay[:] = (30, 26, 52)
        cv2.addWeighted(overlay, 0.86, roi, 0.14, 0, roi)
        cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (140, 115, 235), 2)
        cv2.putText(frame, "TRACKING SETTINGS - RELEASE TO APPLY", (panel_x + 10, panel_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 245, 255), 1)
        labels = {
            "detection": f"DETECTION  {settings['detection']:.2f}",
            "presence": f"PRESENCE   {settings['presence']:.2f}",
            "tracking": f"TRACKING   {settings['tracking']:.2f}",
            "resolution": f"RESOLUTION {settings['resolution']}x{settings['resolution'] * 3 // 4}",
            "sensitivity": f"SENSITIVITY {settings['sensitivity']:.2f}x",
            "fist_sensitivity": f"FIST SENS   {settings['fist_sensitivity']:.2f}x",
            "anti_shake": f"ANTI-SHAKE  {settings['anti_shake']:.2f}",
        }
        for name, (left, right, y) in rows.items():
            cv2.putText(frame, labels[name], (panel_x + 10, y + 5), cv2.FONT_HERSHEY_PLAIN, 0.9, (235, 235, 255), 1)
            cv2.line(frame, (left, y), (right, y), (95, 90, 125), 6)
            if name == "resolution":
                ratio = RESOLUTION_STEPS.index(settings[name]) / (len(RESOLUTION_STEPS) - 1)
            elif name == "sensitivity":
                ratio = (settings[name] - 0.5) / 2.5
            elif name == "fist_sensitivity":
                ratio = settings[name] - 0.5
            elif name == "anti_shake":
                ratio = settings[name] / 2.0
            else:
                ratio = (settings[name] - 0.30) / 0.60
            knob_x = int(left + ratio * (right - left))
            cv2.line(frame, (left, y), (knob_x, y), (140, 115, 235), 6)
            cv2.rectangle(frame, (knob_x - 6, y - 6), (knob_x + 6, y + 6), (255, 245, 190), -1)
    trail: deque[tuple[int, int]] = deque(maxlen=TRAIL_LENGTH)
    screen_width, screen_height = pyautogui.size()
    # 避開 PyAutoGUI 的螢幕角落安全區，不關閉 fail-safe。
    edge_margin = max(20, int(min(screen_width, screen_height) * 0.01))
    smooth_x, smooth_y = pyautogui.position()
    fist_started_at = None
    mouse_is_down = False
    pending_click_at = None
    last_processed_sequence = 0

    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        raise RuntimeError("無法開啟攝影機，請確認攝影機已連接且未被其他程式占用。")
    # 降低攝影機輸入解析度與緩衝，減少推論負擔和畫面延遲。
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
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
            restart_tracker = False
            try:
                while True:
                    ok, frame = camera.read()
                    if not ok:
                        print("讀取攝影機畫面失敗。")
                        break
                    now = time.monotonic()

                    # Camera preview stays at a comfortable size; only inference uses the slider resolution.
                    preview_frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)
                    height, width = preview_frame.shape[:2]
                    inference_frame = cv2.resize(frame, inference_size, interpolation=cv2.INTER_AREA)
                    # 用未鏡像的畫面判斷左右手，避免左右手分類被反轉。
                    rgb = cv2.cvtColor(inference_frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    timestamp_ms = time.monotonic_ns() // 1_000_000
                    landmarker.detect_async(mp_image, timestamp_ms)
                    with result_lock:
                        result = latest_result
                        result_age = time.monotonic() - latest_result_time
                        result_sequence = latest_result_sequence
                    if result_age > 0.5:
                        result = None
                    # 預覽採自拍鏡像方向；手部標記與軌跡也映射到鏡像座標。
                    display_frame = cv2.flip(preview_frame, 1)

                    right_hand_found = False
                    fist_detected = False
                    new_result = result_sequence != last_processed_sequence
                    if new_result:
                        last_processed_sequence = result_sequence
                    detected_hands = (
                        zip(result.hand_landmarks, result.handedness)
                        if result is not None else ()
                    )
                    for landmarks, handedness in detected_hands:
                        if not handedness or handedness[0].category_name != "Right":
                            continue

                        right_hand_found = True
                        points = [
                            (width - 1 - int(point.x * width), int(point.y * height))
                            for point in landmarks
                        ]
                        for start, end in HAND_CONNECTIONS:
                            cv2.line(display_frame, points[start], points[end], (0, 220, 0), 2)
                        for point in points:
                            cv2.circle(display_frame, point, 4, (0, 80, 255), -1)

                        # 用手腕與四個掌指關節的中心作為手掌中心追蹤點。
                        palm_indices = (0, 5, 9, 13, 17)
                        x = sum(points[index][0] for index in palm_indices) // len(palm_indices)
                        y = sum(points[index][1] for index in palm_indices) // len(palm_indices)
                        trail.append((x, y))
                        cv2.circle(display_frame, (x, y), 10, (0, 255, 255), -1)

                        sensitivity = settings["sensitivity"]
                        anti_shake = settings["anti_shake"]
                        smoothing = 0.5 / (1.0 + anti_shake)
                        jitter_deadzone = round(3 * anti_shake)
                        fist_detected = is_fist(landmarks, settings["fist_sensitivity"])
                        cursor_locked = (
                            fist_detected
                            or fist_started_at is not None
                            or pending_click_at is not None
                            or mouse_is_down
                        )
                        # 手掌中心相對畫面中心的位置，乘上靈敏度後映射到螢幕。
                        target_x = int(((x / width - 0.5) * sensitivity + 0.5) * screen_width)
                        target_y = int(((y / height - 0.5) * sensitivity + 0.5) * screen_height)
                        target_x = max(edge_margin, min(screen_width - 1 - edge_margin, target_x))
                        target_y = max(edge_margin, min(screen_height - 1 - edge_margin, target_y))
                        if not cursor_locked:
                            delta_x = target_x - smooth_x
                            delta_y = target_y - smooth_y
                            if abs(delta_x) > jitter_deadzone:
                                smooth_x += delta_x * smoothing
                            if abs(delta_y) > jitter_deadzone:
                                smooth_y += delta_y * smoothing
                            smooth_x = max(edge_margin, min(screen_width - 1 - edge_margin, smooth_x))
                            smooth_y = max(edge_margin, min(screen_height - 1 - edge_margin, smooth_y))
                            pyautogui.moveTo(round(smooth_x), round(smooth_y), duration=0)

                        cv2.putText(
                            display_frame, f"Right hand  x:{x}  y:{y}", (12, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 160, 0), 2,
                        )
                        break

                    # Delay a short fist click briefly so a second quick fist can become a double-click.
                    if pending_click_at is not None and now - pending_click_at >= 0.34:
                        pyautogui.click(button="left")
                        pending_click_at = None

                    # A short fist is a click; two short fists within the window form a double-click.
                    # Holding a fist past the threshold holds the button until the hand opens.
                    if new_result:
                        if right_hand_found and fist_detected:
                            if fist_started_at is None:
                                fist_started_at = now
                            if now - fist_started_at >= LONG_PRESS_SECONDS and not mouse_is_down:
                                if pending_click_at is not None:
                                    pyautogui.click(button="left")
                                    pending_click_at = None
                                pyautogui.mouseDown(button="left")
                                mouse_is_down = True
                        elif right_hand_found and not fist_detected:
                            if mouse_is_down:
                                pyautogui.mouseUp(button="left")
                                mouse_is_down = False
                            elif fist_started_at is not None:
                                if now - fist_started_at < LONG_PRESS_SECONDS:
                                    if pending_click_at is not None and now - pending_click_at < 0.34:
                                        pending_click_at = None
                                        pyautogui.doubleClick(button="left", interval=0.08)
                                    else:
                                        pending_click_at = now
                            fist_started_at = None

                    if not right_hand_found:
                        trail.clear()
                        if mouse_is_down:
                            pyautogui.mouseUp(button="left")
                            mouse_is_down = False
                        fist_started_at = None
                        cv2.putText(
                            display_frame, "Show your right hand to the camera", (12, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 150, 255), 2,
                        )

                    if mouse_is_down:
                        click_status = "LEFT BUTTON: HELD"
                    elif fist_started_at is not None:
                        click_status = "FIST: HOLDING"
                    elif pending_click_at is not None:
                        click_status = "CLICK PENDING: DOUBLE TAP AGAIN"
                    else:
                        click_status = "FIST: OPEN"
                    cv2.putText(
                        display_frame,
                        f"Sensitivity: {settings['sensitivity']:.1f}x   {click_status}   S: SETTINGS",
                        (12, height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (255, 255, 255), 2,
                    )

                    for start, end in zip(trail, list(trail)[1:]):
                        cv2.line(display_frame, start, end, (255, 120, 0), 3)

                    draw_settings(display_frame)
                    cv2.imshow(WINDOW, display_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key in (ord("s"), ord("S")):
                        settings_visible = not settings_visible
                    if settings_dirty:
                        settings_dirty = False
                        if tracker_settings_dirty:
                            tracker_settings_dirty = False
                            restart_tracker = True
                            trail.clear()
                            fist_started_at = None
                            if mouse_is_down:
                                pyautogui.mouseUp(button="left")
                                mouse_is_down = False
                            break
                    # 點擊視窗右上角 X 時，OpenCV 會將視窗設為不可見。
                    if cv2.getWindowProperty(
                        WINDOW, cv2.WND_PROP_VISIBLE
                    ) < 1:
                        break
            finally:
                if mouse_is_down:
                    pyautogui.mouseUp(button="left")
                    mouse_is_down = False
                landmarker.close()
                with result_lock:
                    latest_result = None
                    latest_result_time = 0.0
                    latest_result_sequence += 1
            if not restart_tracker:
                break
    except pyautogui.FailSafeException:
        print("PyAutoGUI 安全保護已觸發，滑鼠控制已停止。")
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
