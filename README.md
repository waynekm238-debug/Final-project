import time

class JumpDetector:
    """偵測『手快速往上揮 → 跳』。
    每一幀把手的 y 座標丟進 update()，回傳 True 就代表該跳。
    注意：影像座標 y 向下為正，所以往上揮時 y 會變小。"""

    def __init__(self, speed_threshold=900):
        self.speed_threshold = speed_threshold  # 往上的速度門檻
        self.prev_y = None
        self.prev_t = 0.0
        self.latched = False                    # 跳過後要等手慢下來才能再跳

    def update(self, y):
        now = time.monotonic()
        jump = False
        if self.prev_y is not None and now > self.prev_t:
            vy = (y - self.prev_y) / (now - self.prev_t)   # 像素/秒，往上為負
            if vy < -self.speed_threshold and not self.latched:
                jump = True
                self.latched = True
            elif vy > -self.speed_threshold * 0.3:          # 手停住或往下 → 解鎖
                self.latched = False
        self.prev_y = y
        self.prev_t = now
        return jump

    def reset(self):          # 手不見時呼叫，避免手再出現時誤觸發
        self.prev_y = None
        self.latched = False
