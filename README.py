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
class CrouchControl:
    """手放低 -> 角色下蹲閃避;手抬回來 -> 站起。
    用正規化座標 y(0 = 畫面最上, 1 = 最下),手越低 y 越大。"""

    def __init__(self, enter_y=0.68, exit_y=0.58):
        self.enter_y = enter_y   # 手低於這個高度(y 大於此值)就蹲下
        self.exit_y = exit_y     # 手回到這個高度以上(y 小於此值)才站起
        self.crouching = False

    def update(self, y):
        if not self.crouching and y >= self.enter_y:
            self.crouching = True
        elif self.crouching and y <= self.exit_y:
            self.crouching = False
        return self.crouching     # True = 正在蹲

    def reset(self):              # 手不見時呼叫
        self.crouching = False
import time
from collections import deque

class SkillSystem:
    """進階手勢技能系統。每幀 update(x, y) 一次(座標正規化 0~1)。
    回傳 dict:{skill, charge_level, charge_ratio, meter, facing}。"""

    COMBOS = [                      # 結尾方向序列符合就觸發;(指令, 技能, 加的能量)
        (("d", "f"), "projectile", 20),
        (("d", "u"), "uppercut",   15),
        (("b", "f"), "lunge",      15),
        (("u", "f"), "divekick",   10),
        (("f", "f"), "dash",       10),
        (("b", "b"), "backdash",    5),
        (("d", "d"), "slam",       10),   # 能量滿 -> ultimate
    ]

    def __init__(self, facing=+1, flick_speed=1.6, rearm_speed=0.5,
                 charge_steps=(0.5, 1.1, 1.7), combo_window=0.5, cooldown=0.35):
        self.facing = 1 if facing >= 0 else -1
        self.flick_speed = flick_speed     # 觸發一次「揮」的速度門檻(每秒幾個畫面寬)
        self.rearm_speed = rearm_speed      # 速度降到這以下才算一招結束(一揮=一招)
        self.charge_steps = charge_steps    # 蓄到 1/2/3 級各需幾秒
        self.combo_window = combo_window    # 兩招之間最長間隔
        self.cooldown = cooldown
        self.prev = None; self.prev_t = 0.0
        self.armed = True
        self.flicks = deque()               # (方向, 時間)
        self.still_since = None
        self.charge_level = 0
        self.meter = 0.0
        self.last_skill_t = -10.0

    def set_facing(self, facing):           # 角色轉向時呼叫,招式方向才會跟著對
        self.facing = 1 if facing >= 0 else -1

    def _symbol(self, vx, vy):
        if abs(vx) >= abs(vy):
            return "f" if vx * self.facing > 0 else "b"
        return "u" if vy < 0 else "d"       # 影像 y 向下為正

    def _gain(self, n):
        self.meter = min(100.0, self.meter + n)

    def update(self, x, y):
        now = time.monotonic()
        out = {"skill": None, "charge_level": self.charge_level,
               "charge_ratio": 0.0, "meter": self.meter, "facing": self.facing}
        if self.prev is None:
            self.prev = (x, y); self.prev_t = now; return out
        dt = now - self.prev_t
        if dt <= 0:
            return out
        vx = (x - self.prev[0]) / dt
        vy = (y - self.prev[1]) / dt
        speed = (vx * vx + vy * vy) ** 0.5
        self.prev = (x, y); self.prev_t = now

        while self.flicks and now - self.flicks[0][1] > self.combo_window * 2:
            self.flicks.popleft()

        # 蓄力:手幾乎不動
        if speed < self.rearm_speed:
            self.armed = True
            if self.still_since is None:
                self.still_since = now
            held = now - self.still_since
            self.charge_level = sum(1 for s in self.charge_steps if held >= s)
            out["charge_level"] = self.charge_level
            out["charge_ratio"] = min(1.0, held / self.charge_steps[-1])
        else:
            self.still_since = None

        # 一次揮 = 一招
        if speed > self.flick_speed and self.armed and now - self.last_skill_t > self.cooldown:
            self.armed = False
            if self.charge_level > 0:                 # 蓄力完成 -> 放電,優先
                lvl = self.charge_level
                self.charge_level = 0
                self.last_skill_t = now
                self._gain(8 * lvl)
                self.flicks.clear()
                out.update(skill=f"beam_{lvl}", charge_level=0, meter=self.meter)
                return out
            if self.flicks and now - self.flicks[-1][1] > self.combo_window:
                self.flicks.clear()
            self.flicks.append((self._symbol(vx, vy), now))
            skill = self._match()
            if skill:
                self.last_skill_t = now
                out["skill"] = skill
                self.flicks.clear()
        out["meter"] = self.meter
        return out

    def _match(self):
        syms = [s for s, _ in self.flicks]
        best = None
        for pattern, name, gain in self.COMBOS:
            n = len(pattern)
            if len(syms) >= n and tuple(syms[-n:]) == pattern and (best is None or n > best[0]):
                best = (n, name, gain)
        if not best:
            return None
        _, name, gain = best
        if name == "slam" and self.meter >= 100:
            self.meter = 0.0
            return "ultimate"
        self._gain(gain)
        return name
sys = SkillSystem(facing=+1)
# ---- 每一幀 ----
r = sys.update(hand_x, hand_y)
if r["skill"]:
    character.do_skill(r["skill"])     # projectile / uppercut / lunge / divekick /
                                       # dash / backdash / slam / beam_1..3 / ultimate
draw_charge_bar(r["charge_ratio"], r["charge_level"])   # 蓄力條(0~3 級)
draw_super_meter(r["meter"])                            # 能量槽(0~100)
sys.set_facing(character.facing)       # 角色面向改變就更新

# ---- 手不見時 ----
sys.reset()

    def reset(self):              # 手不見時呼叫
        self.prev = None; self.armed = True
        self.flicks.clear(); self.still_since = None; self.charge_level = 0
