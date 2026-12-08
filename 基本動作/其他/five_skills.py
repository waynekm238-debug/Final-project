"""五個左手技能的程式碼(從 hand_fighter_online.py 節錄)

這個檔案是「看」用的:把跟技能有關的程式碼集中在一起,方便讀、報告或複製到別的版本。
它不能單獨執行。完整能玩的程式是 hand_fighter_online.py(兩台電腦連線)和
hand_fighter_2p.py(一台電腦),兩個都已經包含這些程式碼。

  技能     左手動作                效果                                冷卻
  劍氣     張開,往對手方向推       劍氣飛過去,傷害 10,跳起來可以閃       3.5 秒
  護盾     握拳,往上舉             1.5 秒內擋下所有攻擊                   6 秒
  衝刺     握拳,往左或往右快揮     往那邊衝,衝的時候什麼都打不到你        2.5 秒
  治療     張開,往上舉             回復 15 HP                             12 秒
  震地     握拳,往下砸             0.35 秒後地面震動,傷害 8,跳起來可以閃 8 秒

每一段上面都寫了它在完整程式裡的位置。標「整個換成這個」的,是整個函式都要用這一版;
其他是要「加進去」的幾行。第 1–10 段兩個版本都有;第 11 段只有連線版需要。
"""

import math
from collections import deque

import cv2
import numpy as np


# =============================================================================
# 1. 設定(加在檔案上方的設定區,UPGRADE_WINDOW 那行的下面)
# =============================================================================
# ---------------- LEFT hand skills ----------------
SKILL_SWIPE_X = 0.10        # the left hand moves sideways this much (within GESTURE_WINDOW) -> wave / dash
SKILL_RAISE_Y = 0.08        # the left hand moves up / down this much -> shield, heal / quake
SKILL_GAP = 0.4             # after a skill, no other skill for this long
WAVE_COOLDOWN = 3.5         # SWORD WAVE: open left hand PUSHED toward the enemy -> a wave flies at them
WAVE_DMG = 10
WAVE_SPEED = 0.9            # screen widths per second
WAVE_DODGE_HEIGHT = 0.10    # in the air higher than this (part of the screen height) -> the wave flies under you
SHIELD_COOLDOWN = 6.0       # SHIELD: left FIST raised UP -> blocks every slash and wave for SHIELD_TIME
SHIELD_TIME = 1.5
DASH_COOLDOWN = 2.5         # DASH: left FIST swiped left / right -> dash that way, nothing can hit you meanwhile
DASH_TIME = 0.18
DASH_SPEED = 1.4            # screen widths per second while dashing
HEAL_COOLDOWN = 12.0        # HEAL: open left hand raised UP -> get HEAL_HP back
HEAL_HP = 15
QUAKE_COOLDOWN = 8.0        # GROUND QUAKE: left FIST slammed DOWN -> after QUAKE_DELAY the whole floor shakes
QUAKE_DMG = 8
QUAKE_DELAY = 0.35          # time to see it coming and jump
QUAKE_DODGE_HEIGHT = 0.06   # in the air higher than this (part of the screen height) when it lands -> no damage
SKILLS = ("wave", "shield", "dash", "heal", "quake")
SKILL_COOLDOWN = {"wave": WAVE_COOLDOWN, "shield": SHIELD_COOLDOWN, "dash": DASH_COOLDOWN,
                  "heal": HEAL_COOLDOWN, "quake": QUAKE_COOLDOWN}


# =============================================================================
# 2. 每個玩家的技能狀態(加在 class Player 的 reset() 最後面)
# =============================================================================
class Player:  # 節錄
    def reset(self):
        ...                             # (原本的內容)
        self.skill_ready = {k: 0.0 for k in SKILLS}   # when each left-hand skill can be used again
        self.skill_used = -10.0         # last time a skill gesture was seen
        self.skill_action = ("", -10.0) # last skill (or "not ready yet") shown next to the left hand
        self.shield_until = -10.0
        self.dash_until = -10.0
        self.dash_dir = 1
        self.quake_at = -10.0           # when this player's ground quake lands (-10 = none coming)
        self.quake_fx = -10.0           # when it landed (for the shock on the floor)
        self.heal_fx = -10.0            # when this player last healed (for the green glow)


# =============================================================================
# 3–9. class Game 裡的部分
# =============================================================================
class Game:  # 節錄

    # ---- 3. 飛行中的劍氣列表:__init__() 加這行,reset() 也加 self.waves.clear() ----
    def __init__(self, width, height):
        ...                             # (原本的內容)
        self.waves = []                 # sword waves flying across the screen

    def reset(self):
        ...                             # (原本的內容)
        self.waves.clear()

    # ---- 4. handle_player() 裡呼叫左手的那一行,多傳 sens(靈敏度) ----
    def handle_player(self, p, hands, now, sens=1.0):
        ...                             # (原本的內容)
        self.handle_skill_hand(p, hands.get("skill"), now, sens)
        ...                             # (原本的內容)

    # ---- 5. 左手手勢 -> 五個技能(整個換成這個) ----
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
        hist.clear()
        p.skill_used = now
        if now < p.skill_ready[skill]:                      # still cooling down
            p.skill_action = (f"{skill.upper()} {p.skill_ready[skill] - now:.1f}s", now)
            return
        if skill == "heal" and p.hp >= MAX_HP:              # nothing to heal: don't waste it
            p.skill_action = ("HP FULL", now)
            return
        p.skill_ready[skill] = now + SKILL_COOLDOWN[skill]
        p.skill_action = (skill.upper() + "!", now)
        if skill == "wave":
            self.waves.append({"owner": p.pid, "x": float(p.x + p.facing * 60 * self.scale), "dir": p.facing,
                               "born": now, "passed": False})
            self.float_text(p, "WAVE!", p.accent, now)
        elif skill == "shield":
            p.shield_until = now + SHIELD_TIME
            self.float_text(p, "SHIELD!", p.accent, now)
        elif skill == "dash":
            p.dash_until = now + DASH_TIME
            p.dash_dir = direction
            self.float_text(p, "DASH!", p.accent, now)
        elif skill == "heal":
            p.hp = min(MAX_HP, p.hp + HEAL_HP)
            p.heal_fx = now
            self.float_text(p, f"+{HEAL_HP}", (120, 255, 140), now)
        else:
            p.quake_at = now + QUAKE_DELAY                  # lands in a moment: the other one can still jump
            self.float_text(p, "QUAKE!", p.accent, now)

    # ---- 6. 誰會被打到:揮劍、劍氣、震地都用 defends() 判斷閃避和格擋(do_slash 整個換成這個,defends 是新的) ----
    def do_slash(self, p, now):
        """Swing the sword. In the air = JUMP SLASH, ducking = LOW SLASH, otherwise a normal slash."""
        kind = "jump" if not p.on_ground else "low" if p.crouching else "normal"
        p.attack_started = now
        p.attack_kind = kind
        if kind != "normal":
            self.float_text(p, "JUMP SLASH!" if kind == "jump" else "LOW SLASH!", p.accent, now)
        opp = self.opponent(p)
        gap = (opp.x - p.x) * p.facing
        if 0 < gap <= SLASH_REACH * self.scale and self.winner is None:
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
        if kind == "normal" and opp.crouch_amt > 0.5:
            return "DUCK!"                                  # ducking dodges a normal slash
        if kind == "low" and opp.jump_offset > LOW_DODGE_HEIGHT * self.h:
            return "JUMP!"                                  # only jumping dodges a low slash
        if kind == "wave" and opp.jump_offset > WAVE_DODGE_HEIGHT * self.h:
            return "JUMP!"                                  # the wave flies under you
        if kind == "quake" and opp.jump_offset > QUAKE_DODGE_HEIGHT * self.h:
            return "JUMP!"                                  # in the air when the floor shakes
        return None

    # ---- upgrade_slash():原本的「被蹲下閃掉」判斷改成用 defends()(整個換成這個) ----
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

    # ---- 7. 每一格更新:衝刺移動、劍氣飛行、震地落下(整個換成這個) ----
    def update(self, now, dt):
        for p in (self.p1, self.p2):
            if p.jump_offset > 0.0 or p.jump_vy != 0.0:                  # jump physics
                p.jump_offset += p.jump_vy * dt
                p.jump_vy -= JUMP_GRAVITY * self.h * dt
                if p.jump_offset <= 0.0:
                    p.jump_offset = 0.0
                    p.jump_vy = 0.0
            target = 1.0 if p.crouching else 0.0                         # smooth duck animation
            p.crouch_amt += (target - p.crouch_amt) * min(1.0, dt * 14)
            if now < p.dash_until:                                       # dashing
                p.x += int(p.dash_dir * DASH_SPEED * self.w * dt)
        self.update_waves(now, dt)
        for p in (self.p1, self.p2):                                     # a ground quake lands
            if p.quake_at > 0 and now >= p.quake_at:
                p.quake_at = -10.0
                p.quake_fx = now
                opp = self.opponent(p)
                if self.winner is None:
                    why = self.defends(opp, "quake", now)
                    if why is None:
                        self.hit(p, opp, QUAKE_DMG, now, push=False)
                    else:
                        self.float_text(opp, why, (230, 230, 230), now)
        self.resolve_positions()
        self.floaters = [f for f in self.floaters if now - f["t"] < 0.9]

    # ---- 8. 劍氣飛行、打中、被閃過、兩道劍氣對撞(新的函式) ----
    def update_waves(self, now, dt):
        alive = []
        for wv in self.waves:
            wv["x"] += wv["dir"] * WAVE_SPEED * self.w * dt
            owner, target = self.players[wv["owner"]], self.players[3 - wv["owner"]]
            if not wv["passed"] and (wv["x"] - target.x) * wv["dir"] >= -25 * self.scale:   # reached the target
                why = self.defends(target, "wave", now) if self.winner is None else "-"
                if why is None:
                    self.hit(owner, target, WAVE_DMG, now)
                    continue                                             # the wave is used up
                if why != "-":
                    self.float_text(target, why, (230, 230, 230), now)
                wv["passed"] = True                                      # it flies on past
            if -80 < wv["x"] < self.w + 80 and now - wv["born"] < 4.0:
                alive.append(wv)
        for a in alive:                                                  # two waves meeting cancel each other
            for b in alive:
                if a["owner"] == 1 and b["owner"] == 2 and not a.get("gone") and not b.get("gone") \
                        and a["x"] >= b["x"] - 20 * self.scale:
                    a["gone"] = b["gone"] = True
                    self.floaters.append({"text": "CLASH!", "x": int((a["x"] + b["x"]) / 2),
                                          "y": self.ground_y - int(150 * self.scale), "t": now, "color": (255, 255, 255)})
        self.waves = [wv for wv in alive if not wv.get("gone")]

    # ---- 9. 畫面:震地預警和震波、衝刺殘影、治療綠光、護盾泡泡、劍氣、左手旁邊的技能名稱(整個換成這個) ----
    def draw(self, frame, now):
        s = self.scale
        g = self.ground_y
        thin = max(1, int(2 * s / 1.5))
        for p in (self.p1, self.p2):
            cv2.ellipse(frame, (p.x, g + int(7 * s)), (int(80 * s), int(14 * s)), 0, 0, 360, (18, 18, 28), -1)
        for p in (self.p1, self.p2):                                     # ground quake: warning, then shock
            if p.quake_at > now:
                k = 1.0 - (p.quake_at - now) / QUAKE_DELAY
                cv2.ellipse(frame, (p.x, g + int(7 * s)), (int((60 + 160 * k) * s), int((10 + 18 * k) * s)),
                            0, 0, 360, p.accent, max(2, int(4 * s)))
            age = now - p.quake_fx
            if 0 <= age < 0.45:
                reach = int(self.w * min(1.0, age / 0.2))
                for d in (-1, 1):
                    pts = [(p.x + d * i, g + int(((i // int(24 * s)) % 2) * 10 * s - 4 * s))
                           for i in range(0, reach, int(24 * s))]
                    if len(pts) > 1:
                        cv2.polylines(frame, [np.array(pts, np.int32)], False, p.accent, max(2, int(4 * s)))
        for p in (self.p1, self.p2):
            attacking = 0 <= now - p.attack_started <= ATTACK_SECONDS
            if now < p.dash_until + 0.08:                               # dash streaks behind the fighter
                for k, hy in enumerate((70, 115, 160)):
                    x1 = p.x - p.dash_dir * int(30 * s)
                    cv2.line(frame, (x1, g - int(p.jump_offset) - int(hy * s)),
                             (x1 - p.dash_dir * int((90 - 20 * k) * s), g - int(p.jump_offset) - int(hy * s)),
                             p.accent, max(2, int(3 * s)))
            draw_stick_fighter(frame, p.x, g - int(p.jump_offset), s, now - p.attack_started, attacking,
                               p.facing, p.crouch_amt, not p.on_ground, p.accent, now < p.flash_until, p.attack_kind)
            if now - p.heal_fx < 0.6:                                    # healing glow
                cy = g - int(p.jump_offset) - int(105 * s)
                cv2.circle(frame, (p.x, cy), int((90 + 60 * (now - p.heal_fx)) * s), (120, 255, 140), max(2, int(3 * s)))
                for k in range(3):
                    px, py = p.x + int((k - 1) * 50 * s), cy - int((40 + 120 * (now - p.heal_fx) + k * 15) * s)
                    cv2.line(frame, (px - int(9 * s), py), (px + int(9 * s), py), (120, 255, 140), max(2, int(4 * s)))
                    cv2.line(frame, (px, py - int(9 * s)), (px, py + int(9 * s)), (120, 255, 140), max(2, int(4 * s)))
            left = p.shield_until - now
            if left > 0 and (left > 0.4 or int(now * 12) % 2 == 0):    # shield bubble (blinks before it ends)
                cy = g - int(p.jump_offset) - int(105 * s * (1.0 - 0.3 * p.crouch_amt))
                cv2.circle(frame, (p.x, cy), int(118 * s), p.accent, max(2, int(4 * s)))
                cv2.circle(frame, (p.x, cy), int(108 * s), (255, 255, 255), max(1, int(1.5 * s)))
        for wv in self.waves:                                            # sword waves
            col = self.players[wv["owner"]].accent
            cx, cy = int(wv["x"]), g - int(110 * s)
            a0, a1 = (-70, 70) if wv["dir"] > 0 else (110, 250)
            for k in range(3, 0, -1):                                    # fading trail
                tx = cx - wv["dir"] * int(k * 22 * s)
                cv2.ellipse(frame, (tx, cy), (int(26 * s), int(70 * s)), 0, a0, a1,
                            tuple(int(c * (0.25 + 0.15 * (3 - k))) for c in col), max(2, int(5 * s)))
            cv2.ellipse(frame, (cx, cy), (int(28 * s), int(74 * s)), 0, a0, a1, col, max(3, int(9 * s)))
            cv2.ellipse(frame, (cx, cy), (int(28 * s), int(74 * s)), 0, a0, a1, (255, 255, 255), max(1, int(3 * s)))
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
        for f in self.floaters:
            age = now - f["t"]
            size = .7 * s
            th = max(2, int(2 * s))
            (tw, _), _ = cv2.getTextSize(f["text"], cv2.FONT_HERSHEY_SIMPLEX, size, th)
            cv2.putText(frame, f["text"], (int(f["x"] - tw / 2), int(f["y"] - age * 40 * s)),
                        cv2.FONT_HERSHEY_SIMPLEX, size, f["color"], th)
        self.draw_hud(frame, now)

    # ---- 9. 血條旁邊的五個技能格(能用 / 冷卻秒數)和上方的左手說明(整個換成這個) ----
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
        hints = [
            "RIGHT hand: move L/R = walk  |  palm UP = jump  |  FIST DOWN = duck  |  flick WRIST = slash (ducking dodges)",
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



# =============================================================================
# 10. Esc 教學畫面:12 張卡(第二排是五個技能)和技能的小圖
# =============================================================================
# _build_help_picture() 裡改成 6 欄:  cols, rows = 6, 2
# 小圖和文字的位置也跟著調:            _draw_icon(..., y0 + 76 * u, u * 0.8, accent);  ty = y0 + 134 * u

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
            "title": "怎麼玩", "keys": "ESC 關閉說明      R 重新開始      S 偵測設定      Q 離開遊戲", "who": who,
            "cards": [
                ("前進 / 後退", "walk", "右手左右移動就會走路。" + fwd),
                ("跳", "jump", "張開手掌（不是握拳）往上揮。"),
                ("蹲下閃避", "duck", "握拳往下壓，手抬回來就站起來。可以閃過普通揮劍。"),
                ("揮劍", "slash", "手腕在原地快速轉一下。傷害 8。"),
                ("跳劈", "jumpslash", "跳的同時甩手腕，或在空中甩。蹲下閃不掉！傷害 12。"),
                ("蹲劈", "lowslash", "握拳往下的同時甩手腕，或蹲著甩。只有跳起來閃得掉。傷害 8。"),
                ("把手移回中間", "reset", "張開手往下、握拳往上都不算動作，可以放心把手移回中間。"),
                ("左手：劍氣", "wave", "左手張開往對手推。劍氣飛過去，傷害 10，跳起來可閃。冷卻 3.5 秒。"),
                ("左手：護盾", "shield", "左手握拳往上舉。1.5 秒內擋下所有攻擊。冷卻 6 秒。"),
                ("左手：衝刺", "dash", "左手握拳往左或往右快揮，就往那邊衝，衝的時候打不到你。冷卻 2.5 秒。"),
                ("左手：治療", "heal", "左手張開往上舉。回復 15 HP。冷卻 12 秒。"),
                ("左手：震地", "quake", "左手握拳往下砸。0.35 秒後地面震動，傷害 8，只有跳起來閃得掉。冷卻 8 秒。"),
            ],
            "rules": "蹲下閃普通揮劍 · 跳起來閃蹲劈、劍氣、震地 · 跳劈蹲不掉 · 護盾擋全部 · 衝刺閃全部",
            "tips": "小技巧：站近一點讓手大一點 · 手掌朝鏡頭 · 光線打在正面 · 畫面下方會顯示鏡頭看到幾隻手",
        }
    if pid == 1:
        who, fwd = "You are 1P (yellow, on the left)", "Hand RIGHT = forward (toward the enemy), hand LEFT = back."
    elif pid == 2:
        who, fwd = "You are 2P (blue, on the right)", "Hand LEFT = forward (toward the enemy), hand RIGHT = back."
    else:
        who, fwd = "1P = person on the left (yellow)    2P = person on the right (blue)", "Toward the enemy = forward."
    return {
        "title": "HOW TO PLAY", "keys": "ESC close    R restart    S tracking settings    Q quit", "who": who,
        "cards": [
            ("FORWARD / BACK", "walk", "Move the right hand left / right to walk. " + fwd),
            ("JUMP", "jump", "Open hand (not a fist), move it UP."),
            ("DUCK", "duck", "Fist, push it DOWN. Hand back up = stand. Ducking dodges a normal slash."),
            ("SLASH", "slash", "Flick the wrist in place, like swinging a sword. 8 damage."),
            ("JUMP SLASH", "jumpslash", "Jump and flick at the same time (or flick in the air). Ducking can't dodge it! 12 damage."),
            ("LOW SLASH", "lowslash", "Fist down and flick at the same time (or flick while ducking). Only jumping dodges it. 8 damage."),
            ("RESET HAND", "reset", "Open hand moving down / fist moving up do nothing: move your hand back."),
            ("LEFT: WAVE", "wave", "Open left hand PUSHED toward the enemy. 10 damage, jump to dodge. 3.5 s cooldown."),
            ("LEFT: SHIELD", "shield", "Left FIST raised UP. Blocks every attack for 1.5 s. 6 s cooldown."),
            ("LEFT: DASH", "dash", "Left FIST swiped left / right: dash that way, nothing hits you. 2.5 s cooldown."),
            ("LEFT: HEAL", "heal", "Open left hand raised UP. Get 15 HP back. 12 s cooldown."),
            ("LEFT: QUAKE", "quake", "Left FIST slammed DOWN. The floor shakes 0.35 s later: 8 damage unless they jump. 8 s cooldown."),
        ],
        "rules": "Duck: normal slash  ·  Jump: low slash, wave, quake  ·  Jump slash: can't duck  ·  Shield / dash: all",
        "tips": "Tips: stand close, palm toward the camera, light on your face, check 'camera sees N hands' at the bottom",
    }


def _draw_icon(d, kind, cx, cy, u, accent):  # 節錄:五個技能的小圖(接在原本 reset 那段後面)
    ...                                       # (原本的 hand()、arrow()、flick() 和前面幾個小圖)
    if kind == "reset":
        ...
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


# =============================================================================
# 11. 只有連線版需要:2P 的左手傳給 1P,技能狀態傳回 2P 的畫面(四個函式都整個換成這個)
# =============================================================================

def make_input(me, hands, shapes, now, sens):
    """2P -> 1P: what 2P's hands did in this camera frame."""
    msg = {"t": round(now, 4), "sens": sens}
    hs = me.hands["main"]
    if "main" in hands and hs.wrist is not None and hs.angle is not None:
        is_open, is_fist = shapes.get("main", (False, False))
        msg["main"] = {"x": round(hands["main"][0], 4), "y": round(hands["main"][1], 4),
                       "wx": round(hs.wrist[0], 4), "wy": round(hs.wrist[1], 4), "ang": round(hs.angle, 2),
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
    """1P -> 2P: everything 2P's screen needs (positions as parts of the screen, times as ages)."""
    players = []
    for p in (game.p1, game.p2):
        players.append({
            "x": round(p.x / game.w, 5), "hp": p.hp, "jo": round(p.jump_offset / game.h, 5), "air": not p.on_ground,
            "ca": round(p.crouch_amt, 3), "cr": p.crouching, "ak": p.attack_kind,
            "aa": round(min(now - p.attack_started, 99.0), 3), "fl": round(max(0.0, p.flash_until - now), 3),
            "act": p.action[0], "acta": round(min(now - p.action[1], 99.0), 3),
            "sk": p.skill_action[0], "ska": round(min(now - p.skill_action[1], 99.0), 3),
            "cd": [round(max(0.0, p.skill_ready[k] - now), 2) for k in SKILLS],
            "sh": round(max(0.0, p.shield_until - now), 3), "da": round(max(0.0, p.dash_until - now), 3),
            "dd": p.dash_dir, "qa": round(max(0.0, p.quake_at - now), 3) if p.quake_at > 0 else 0.0,
            "qf": round(min(now - p.quake_fx, 99.0), 3), "hf": round(min(now - p.heal_fx, 99.0), 3)})
    return {"state": players, "win": game.winner.pid if game.winner is not None else 0,
            "wv": [{"x": round(wv["x"] / game.w, 4), "d": wv["dir"], "o": wv["owner"]} for wv in game.waves],
            "fx": [{"s": f["text"], "x": round(f["x"] / game.w, 4), "y": round(f["y"] / game.h, 4),
                    "a": round(now - f["t"], 3), "c": list(f["color"])} for f in game.floaters]}


def apply_state(game, st, now):
    """2P's computer: show the game exactly as 1P's computer has it."""
    for p, d in zip((game.p1, game.p2), st["state"]):
        p.x = int(d["x"] * game.w)
        p.hp = d["hp"]
        p.jump_offset = d["jo"] * game.h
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
    game.waves = [{"x": wv["x"] * game.w, "dir": wv["d"], "owner": wv["o"], "born": now, "passed": True}
                  for wv in st.get("wv", [])]
    game.floaters = [{"text": f["s"], "x": int(f["x"] * game.w), "y": int(f["y"] * game.h),
                      "t": now - f["a"], "color": tuple(f["c"])} for f in st["fx"]]
