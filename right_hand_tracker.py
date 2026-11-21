"""使用新版 MediaPipe Tasks 與電腦鏡頭追蹤右手。

安裝依賴：python -m pip install opencv-python mediapipe pyautogui
執行方式：python right_hand_tracker.py
第一次執行會下載 Hand Landmarker 模型到系統暫存資料夾。
按 q 或 Esc 可離開。
按 + / - 調整滑鼠靈敏度；四指握緊並維持片刻會點擊一次，張開手後可再次點擊。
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


def is_fist(landmarks) -> bool:
    """以四指指尖是否收近手掌，判斷握拳狀態。"""
    wrist = landmarks[0]
    finger_pairs = ((8, 5), (12, 9), (16, 13), (20, 17))
    folded = 0
    for tip_index, knuckle_index in finger_pairs:
        tip = landmarks[tip_index]
        knuckle = landmarks[knuckle_index]
        tip_distance = math.hypot(tip.x - wrist.x, tip.y - wrist.y)
        knuckle_distance = math.hypot(knuckle.x - wrist.x, knuckle.y - wrist.y)
        if tip_distance < knuckle_distance * 0.85:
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

    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        # 非同步模式會略過忙碌時累積的影格，讓預覽和游標保持即時。
        running_mode=vision.RunningMode.LIVE_STREAM,
        result_callback=on_result,
        # 專案只控制右手，減少到單手追蹤以降低每幀運算量。
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    trail: deque[tuple[int, int]] = deque(maxlen=TRAIL_LENGTH)
    screen_width, screen_height = pyautogui.size()
    # 避開 PyAutoGUI 的螢幕角落安全區，不關閉 fail-safe。
    edge_margin = max(20, int(min(screen_width, screen_height) * 0.01))
    sensitivity = 1.5
    # 低通平滑與小死區可減少手部辨識座標的細微跳動。
    smoothing = 0.25
    jitter_deadzone = 2
    smooth_x, smooth_y = pyautogui.position()
    fist_streak = 0
    fist_latched = False
    last_processed_sequence = 0

    camera = cv2.VideoCapture(CAMERA_INDEX)
    if not camera.isOpened():
        raise RuntimeError("無法開啟攝影機，請確認攝影機已連接且未被其他程式占用。")
    # 降低攝影機輸入解析度與緩衝，減少推論負擔和畫面延遲。
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = camera.read()
                if not ok:
                    print("讀取攝影機畫面失敗。")
                    break

                # 即使攝影機不接受解析度設定，也固定縮小送入模型的影格。
                frame = cv2.resize(frame, (320, 240), interpolation=cv2.INTER_AREA)
                # 用未鏡像的畫面判斷左右手，避免左右手分類被反轉。
                height, width = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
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
                display_frame = cv2.flip(frame, 1)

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

                    # 手掌中心相對畫面中心的位置，乘上靈敏度後映射到螢幕。
                    target_x = int(((x / width - 0.5) * sensitivity + 0.5) * screen_width)
                    target_y = int(((y / height - 0.5) * sensitivity + 0.5) * screen_height)
                    target_x = max(edge_margin, min(screen_width - 1 - edge_margin, target_x))
                    target_y = max(edge_margin, min(screen_height - 1 - edge_margin, target_y))
                    delta_x = target_x - smooth_x
                    delta_y = target_y - smooth_y
                    if abs(delta_x) > jitter_deadzone:
                        smooth_x += delta_x * smoothing
                    if abs(delta_y) > jitter_deadzone:
                        smooth_y += delta_y * smoothing
                    smooth_x = max(edge_margin, min(screen_width - 1 - edge_margin, smooth_x))
                    smooth_y = max(edge_margin, min(screen_height - 1 - edge_margin, smooth_y))
                    pyautogui.moveTo(round(smooth_x), round(smooth_y), duration=0)

                    fist_detected = is_fist(landmarks)
                    if new_result:
                        if fist_detected:
                            fist_streak += 1
                            if fist_streak >= 3 and not fist_latched:
                                pyautogui.click(button="left")
                                fist_latched = True
                        else:
                            fist_streak = 0
                            fist_latched = False

                    cv2.putText(
                        display_frame, f"Right hand  x:{x}  y:{y}", (12, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 160, 0), 2,
                    )
                    break

                if not right_hand_found:
                    trail.clear()
                    if new_result or result is None:
                        fist_streak = 0
                        fist_latched = False
                    cv2.putText(
                        display_frame, "Show your right hand to the camera", (12, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 150, 255), 2,
                    )

                click_status = "FIST: HOLD" if fist_detected else "FIST: OPEN"
                cv2.putText(
                    display_frame,
                    f"Sensitivity: {sensitivity:.1f}  [+/-]   {click_status}",
                    (12, height - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (255, 255, 255), 2,
                )

                for start, end in zip(trail, list(trail)[1:]):
                    cv2.line(display_frame, start, end, (255, 120, 0), 3)

                preview = cv2.resize(display_frame, (640, 480), interpolation=cv2.INTER_LINEAR)
                cv2.imshow("MediaPipe Right Hand Tracker", preview)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key in (ord("+"), ord("=")):
                    sensitivity = min(3.0, sensitivity + 0.1)
                elif key in (ord("-"), ord("_")):
                    sensitivity = max(0.3, sensitivity - 0.1)
                # 點擊視窗右上角 X 時，OpenCV 會將視窗設為不可見。
                if cv2.getWindowProperty(
                    "MediaPipe Right Hand Tracker", cv2.WND_PROP_VISIBLE
                ) < 1:
                    break
    except pyautogui.FailSafeException:
        print("PyAutoGUI 安全保護已觸發，滑鼠控制已停止。")
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
