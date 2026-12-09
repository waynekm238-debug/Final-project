"""五個左手技能的程式碼(從完整程式節錄)

這個檔案只放「技能」。地圖的程式碼在 maps_code.py。
它不能單獨執行;完整能玩的程式是 hand_fighter_online.py(連線)和 hand_fighter_2p.py(一台電腦),
兩個都已經包含這些程式碼。

  技能   左手動作               在地上                               在空中                         冷卻
  劍氣   張開,往對手方向推     飛 4 格,高 0.5,傷害 10,跳 0.5 格閃     從放的高度飛過去,蹲下閃        3.5 秒
  護盾   握拳,往上舉           1.5 秒內擋下所有攻擊                   一樣                           6 秒
  衝刺   握拳,往左或往右快揮   往那邊衝 5 格,衝的時候打不到你         衝的時候停在空中               2.5 秒
  治療   張開,往上舉           回復 15 HP                             一樣                           12 秒
  震地   握拳,往下砸           0.35 秒後左右 3 格震地,傷害 8,跳起來閃 直接摔下去,落地就震,傷害 10   8 秒

左手跟著右手一起往上或往下(例如右手跳的時候左手也跟著舉起來),只算右手的跳或蹲。
放完技能後 0.8 秒內,手「收回來」的反方向動作不算(震地後拳收回上面不會變護盾…)。

每一段上面寫了它在完整程式裡的位置;「...」是沒有列出來的其他程式(例如地圖)。
第 1–7 段兩個版本都有;第 8 段只有連線版需要。
"""

import math
from collections import deque

import cv2
import numpy as np


# =============================================================================
# 1. 設定(檔案上方的設定區)
# =============================================================================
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
QUAKE_RANGE = 3.0           # the shock runs this far to each side of you (units); farther away it misses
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
        self.dash_left = 0.0            # how much of the dash is still to go (units)
        self.quake_at = -10.0           # when this player's ground quake lands (-10 = none coming)
        self.quake_fx = -10.0           # when it landed (for the shock on the floor)
        self.heal_fx = -10.0            # when this player last healed (for the green glow)
        self.quake_dmg = QUAKE_DMG
        self.slam = False               # slamming down from the air: quake when landing
        self.main_move_at = -10.0       # last time the RIGHT hand made a jump / duck / stand-up ...
        self.main_move_dir = 0          # ... and which way: -1 up (jump, stand up), +1 down (duck)
        self.left_move = (-10.0, "", 0) # last left-hand skill move: (time, "up/down" or "side", which way)


# =============================================================================
# 3. class Game:左手手勢、誰會被打到
# =============================================================================
class Game:  # 節錄
    # ---- 飛行中的劍氣列表:__init__() 和 reset() 各加一行 ----
    def __init__(self, width, height, map_id=0):
        ...
        self.waves = []                 # sword waves flying across the screen
        ...

    def reset(self):
        ...
        self.waves.clear()
        ...

    # ---- 先處理右手、再處理左手(整個換成這個);原本 handle_player 的內容改名成 handle_main_hand ----
    def handle_player(self, p, hands, now, sens=1.0):
        """hands = {"skill": (x, y), "main": (x, y)} from one tracking frame (a hand not seen is left out).
        main() also sets each slot's .wrist, .angle and .open_seen / .fist_seen from the landmarks.
        The right hand goes first, so the left hand knows if it is only following a jump / duck."""
        self.handle_main_hand(p, hands, now, sens)
        self.handle_skill_hand(p, hands.get("skill"), now, sens)

    # ---- handle_main_hand() 裡,右手站起來、跳、蹲的地方各加一行(左手才知道是不是只是跟著動) ----
    def handle_main_hand(self, p, hands, now, sens=1.0):
        ...
        # 站起來 / 跳:
        p.main_move_at, p.main_move_dir = now, -1
        # 蹲:
        p.main_move_at, p.main_move_dir = now, +1

    # ---- 左手手勢 -> 五個技能,包括空中版(整個換成這個) ----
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
        while len(hist) > 1:                                # used up: the next move starts from where the hand is now
            hist.popleft()
        axis = "side" if skill in ("wave", "dash") else "updown"
        way = direction if axis == "side" else (+1 if skill == "quake" else -1)
        last_t, last_axis, last_way = p.left_move
        if now - last_t < RETURN_WINDOW and last_axis == axis and last_way == -way:
            return                                          # the hand coming back after the last skill move
        p.left_move = (now, axis, way)
        if skill in ("shield", "heal", "quake"):            # up / down: is the left hand just following the right?
            mh = p.hands["main"].pos_hist
            ys = [e[2] for e in mh]
            right_up = len(ys) > 1 and max(ys) - ys[-1] >= 0.04
            right_down = len(ys) > 1 and ys[-1] - min(ys) >= 0.04
            followed = now - p.main_move_at < BOTH_HANDS_WINDOW and p.main_move_dir == way   # quake = down (+1)
            if followed or (right_down if way > 0 else right_up):
                return                                      # both hands moved the same way: only the jump / duck counts
        if now < p.skill_ready[skill]:                      # still cooling down (doesn't block other skills)
            p.skill_action = (f"{skill.upper()} {p.skill_ready[skill] - now:.1f}s", now)
            return
        if skill == "heal" and p.hp >= MAX_HP:              # nothing to heal: don't waste it
            p.skill_action = ("HP FULL", now)
            return
        p.skill_used = now
        p.skill_ready[skill] = now + SKILL_COOLDOWN[skill]
        p.skill_action = (skill.upper() + "!", now)
        if skill == "wave":                                 # flies at your height (in the air: duck to dodge it)
            air = p.jump_offset >= WAVE_DODGE_HEIGHT
            self.waves.append({"owner": p.pid, "x": p.x + p.facing * 0.6, "x0": p.x + p.facing * 0.6, "dir": p.facing,
                               "born": now, "passed": False, "h": round(p.jump_offset, 4), "air": air,
                               "level": round(p.ground, 4)})
            self.float_text(p, "AIR WAVE!" if air else "WAVE!", p.accent, now)
        elif skill == "shield":
            p.shield_until = now + SHIELD_TIME
            self.float_text(p, "SHIELD!", p.accent, now)
        elif skill == "dash":
            p.dash_until = now + DASH_TIME
            p.dash_dir = direction
            p.dash_left = DASH_DIST
            self.float_text(p, "DASH!", p.accent, now)
        elif skill == "heal":
            p.hp = min(MAX_HP, p.hp + HEAL_HP)
            p.heal_fx = now
            self.float_text(p, f"+{HEAL_HP}", (120, 255, 140), now)
        elif not p.on_ground:                               # in the air: slam straight down, quake on landing
            p.slam = True
            p.jump_vy = -SLAM_SPEED
            p.dash_until = min(p.dash_until, now)
            p.dash_left = 0.0
            p.quake_dmg = AIR_QUAKE_DMG
            self.float_text(p, "SLAM!", p.accent, now)
        else:
            p.quake_at = now + QUAKE_DELAY                  # lands in a moment: the other one can still jump
            p.quake_dmg = QUAKE_DMG
            self.float_text(p, "QUAKE!", p.accent, now)

    # ---- 誰會被打到:揮劍、劍氣、震地都用 defends() 判斷閃避和格擋(新的函式) ----
    def defends(self, opp, kind, now):
        """Why opp is NOT hit by this attack (the text to show), or None if it hits.
        kind: "normal" / "jump" / "low" slash, "wave" or "quake"."""
        if now < opp.dash_until:
            return "DODGE!"                                 # dashing: nothing hits
        if now < opp.shield_until:
            return "BLOCK!"                                 # shield: blocks everything
        if kind == "normal" and opp.body_h <= CROUCH_H:
            return "DUCK!"                                  # ducking (0.5 tall) dodges a normal slash
        if kind == "low" and opp.jump_offset >= LOW_DODGE_HEIGHT:
            return "JUMP!"                                  # only jumping 0.5 high dodges a low slash
        if kind == "quake" and opp.jump_offset >= QUAKE_DODGE_HEIGHT:
            return "JUMP!"                                  # 0.5 in the air when the floor shakes
        return None                                         # (sword waves: update_waves checks the 0.5-tall wave vs the body)

    # ---- do_slash():判斷閃避改用 defends() ----
    def do_slash(self, p, now):
        ...
        if 0 < gap <= PLAYER_W + SLASH_REACH and dy <= SLASH_REACH_UP and self.winner is None:   # within reach
            why = self.defends(opp, kind, now)
            if why:
                self.float_text(opp, why, (230, 230, 230), now)         # ducked / jumped / blocked / dashed away
                p.slash_result = "dodged"
                return
            ...

    # ---- upgrade_slash():「被閃掉的普通揮劍升級成跳劈 / 蹲劈」也用 defends() ----
    def upgrade_slash(self, p, kind, now):
        ...
        if p.slash_result == "hit" and full > SLASH_DMG and self.winner is None:
            ...
        elif p.slash_result == "dodged" and self.winner is None:          # ducked the normal slash...
            if self.defends(opp, kind, now) is None:
                self.hit(p, opp, full, now)                               # ...but not the combo
        ...


# =============================================================================
# 4. class Game 的 update():衝刺移動、空中衝刺停住、砸地、震地落下(只列技能的部分)
# =============================================================================
class Game:  # 節錄
    def update(self, now, dt):
        for p in (self.p1, self.p2):
            if p.dash_left > 0.0:                                        # dashing: DASH_DIST units in all
                step = min(DASH_SPEED * dt, p.dash_left)
                p.x += p.dash_dir * step
                p.dash_left -= step
                if p.dash_left <= 1e-6:
                    p.dash_left = 0.0
                    p.dash_until = now                                   # dash done
                else:
                    p.dash_until = max(p.dash_until, now + p.dash_left / DASH_SPEED)
            ...
            if now < p.dash_until and p.jump_offset > 0.0:               # air dash: hang in the air
                p.jump_vy = 0.0
            elif p.jump_offset > 0.0 or p.jump_vy != 0.0:                # in the air
                ...
                fall = 0.0 if p.slam else JUMP_GRAVITY
                y_new = y + p.jump_vy * dt - 0.5 * fall * dt * dt         # (exact: the same height at any frame rate)
                p.jump_vy -= fall * dt
                if y_new <= below and y_new <= y:                        # landed
                    ...
                    if p.slam:                                           # slammed down: the floor shakes now
                        p.slam = False
                        p.quake_at = now
                ...
            ...
        self.update_waves(now, dt)
        for p in (self.p1, self.p2):                                     # a ground quake lands
            if p.quake_at > 0 and now >= p.quake_at:
                p.quake_at = -10.0
                p.quake_fx = now
                opp = self.opponent(p)
                if self.winner is None and abs(opp.x - p.x) - PLAYER_W / 2 <= QUAKE_RANGE:   # the shock reaches them
                    why = self.defends(opp, "quake", now)
                    if why is None:
                        self.hit(p, opp, p.quake_dmg, now, push=False)
                    else:
                        self.float_text(opp, why, (230, 230, 230), now)
        ...

    # ---- 劍氣飛行、打中、被閃過、兩道劍氣對撞(新的函式;和 level、石頭有關的幾行是地圖的部分) ----
    def update_waves(self, now, dt):
        alive = []
        for wv in self.waves:
            x_old = wv["x"]
            wv["x"] += wv["dir"] * WAVE_SPEED * dt
            end = wv.setdefault("x0", x_old) + wv["dir"] * WAVE_RANGE
            if (wv["x"] - end) * wv["dir"] >= 0:                         # flew WAVE_RANGE units: last frame
                wv["x"] = end
                wv["done"] = True
            level = wv.get("level", 0.0)
            w_lo = level + wv.get("h", 0.0)                              # the wave: from w_lo up to w_hi (0.5 tall)
            w_hi = w_lo + WAVE_H
            if any(t["kind"] != "lava" and t["x0"] <= wv["x"] <= t["x1"] and t["top"] > w_lo + 1e-6
                   and t["bottom"] < w_hi - 1e-6 for t in self.terrain):
                continue                                                 # hit stone / a platform: gone
            owner, target = self.players[wv["owner"]], self.players[3 - wv["owner"]]
            lo, hi = min(x_old, wv["x"]), max(x_old, wv["x"])
            if not wv["passed"] and lo <= target.x + PLAYER_W / 2 and hi >= target.x - PLAYER_W / 2:   # reached the body
                feet = target.ground + target.jump_offset
                if self.winner is not None:
                    why = "-"
                elif feet < w_hi - 1e-6 and feet + target.body_h > w_lo + 1e-6:   # the wave touches the body
                    why = self.defends(target, "wave", now)                     # (shield / dash still save you)
                elif target.jump_offset > 0.0 and feet >= w_hi - 1e-6:
                    why = "JUMP!"                                        # jumped over it (0.5 high is enough)
                elif target.body_h <= CROUCH_H and feet + PLAYER_H > w_lo + 1e-6:
                    why = "DUCK!"                                        # ducked under it
                else:
                    why = "-"                                            # on another level: it flies past
                if why is None:
                    self.hit(owner, target, WAVE_DMG, now)
                    continue                                             # the wave is used up
                if why != "-":
                    self.float_text(target, why, (230, 230, 230), now)
                wv["passed"] = True                                      # it flies on past
            if -1.0 < wv["x"] < MAP_W + 1.0 and now - wv["born"] < 4.0 and not wv.get("done"):
                alive.append(wv)
        for a in alive:                                                  # two waves meeting cancel each other
            for b in alive:
                if a["owner"] == 1 and b["owner"] == 2 and not a.get("gone") and not b.get("gone") \
                        and abs(a.get("level", 0.0) + a.get("h", 0.0) - b.get("level", 0.0) - b.get("h", 0.0)) < WAVE_H \
                        and (a["x"] - b["x"]) * a["dir"] >= -0.15:
                    a["gone"] = b["gone"] = True
                    self.floaters.append({"text": "CLASH!", "x": (a["x"] + b["x"]) / 2, "y": a.get("level", 0.0) + 1.3, "t": now,
                                          "color": (255, 255, 255)})
        self.waves = [wv for wv in alive if not wv.get("gone")]

    # ---------- drawing ----------


# =============================================================================
# 5. class Game 的 draw() / draw_hud():技能的畫面效果、左手旁的技能名稱、血條旁的技能格
# =============================================================================
class Game:  # 節錄
    def draw(self, frame, now):
        ...
        for p in (self.p1, self.p2):                                     # ground quake: warning, then shock
            X, gy = self.sx(p.x), self.sy(p.ground)
            if p.quake_at > now:
                k = 1.0 - (p.quake_at - now) / QUAKE_DELAY
                cv2.ellipse(frame, (X, gy + int(0.03 * U)), (int((0.3 + (QUAKE_RANGE - 0.3) * k) * U), int((0.05 + 0.09 * k) * U)),
                            0, 0, 360, p.accent, max(2, int(4 * fs)))
            age = now - p.quake_fx
            if 0 <= age < 0.45:
                step = max(4, int(0.12 * U))
                for d in (-1, 1):
                    end = self.sx(min(MAP_W, p.x + QUAKE_RANGE)) if d > 0 else self.sx(max(0.0, p.x - QUAKE_RANGE))
                    reach = int(abs(end - X) * min(1.0, age / 0.2))
                    pts = [(X + d * i, gy + int(((i // step) % 2) * 0.05 * U - 0.02 * U)) for i in range(0, reach, step)]
                    if len(pts) > 1:
                        cv2.polylines(frame, [np.array(pts, np.int32)], False, p.accent, max(2, int(4 * fs)))
        for p in (self.p1, self.p2):
            ...
            if now < p.dash_until + 0.08:                               # dash streaks behind the fighter
                for k, hy in enumerate((0.33, 0.54, 0.75)):
                    x1, y1 = X - p.dash_dir * int(0.14 * U), feet - int(hy * U)
                    cv2.line(frame, (x1, y1), (x1 - p.dash_dir * int((0.42 - 0.1 * k) * U), y1), p.accent, max(2, int(3 * fs)))
            ...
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
            if left > 0 and (left > 0.4 or int(now * 12) % 2 == 0):    # shield bubble (blinks before it ends)
                cy = feet - int(0.5 * U * (1.0 - 0.3 * p.crouch_amt))
                cv2.circle(frame, (X, cy), int(0.56 * U), p.accent, max(2, int(4 * fs)))
                cv2.circle(frame, (X, cy), int(0.51 * U), (255, 255, 255), max(1, int(1.5 * fs)))
        for wv in self.waves:                                            # sword waves (at the height they were fired)
            col = self.players[wv["owner"]].accent
            cx, cy = self.sx(wv["x"]), self.sy(wv.get("level", 0.0) + wv.get("h", 0.0) + WAVE_H / 2)   # as tall as it hits
            a0, a1 = (-70, 70) if wv["dir"] > 0 else (110, 250)
            ax, ay = int(0.13 * U), int(WAVE_H / 2 * U)
            for k in range(3, 0, -1):                                    # fading trail
                tx = cx - wv["dir"] * int(k * 0.1 * U)
                cv2.ellipse(frame, (tx, cy), (ax, ay), 0, a0, a1,
                            tuple(int(c * (0.25 + 0.15 * (3 - k))) for c in col), max(2, int(5 * fs)))
            cv2.ellipse(frame, (cx, cy), (ax, ay), 0, a0, a1, col, max(3, int(9 * fs)))
            cv2.ellipse(frame, (cx, cy), (ax, ay), 0, a0, a1, (255, 255, 255), max(1, int(3 * fs)))
        for p in (self.p1, self.p2):                                     # the players' hands
            for role, slot in p.hands.items():
                ...
                if slot.points:
                    ...
                    shown = p.action if role == "main" else p.skill_action
                    if now - shown[1] < (0.5 if role == "main" else 0.9):   # the move the game just saw
                        cv2.putText(frame, shown[0], (lx - int(30 * s), ly + int(52 * s)),
                                    cv2.FONT_HERSHEY_SIMPLEX, .6 * s,
                                    (255, 255, 255) if not shown[0].endswith("s") else (160, 160, 175), max(1, int(2 * s)))
        ...

    def draw_hud(self, frame, now=None):
        ...
        for p in (self.p1, self.p2):
            ...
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
        ...
        hints = [
            ...,
            "LEFT hand:  open PUSH = WAVE  |  FIST UP = SHIELD  |  FIST SWIPE = DASH  |  open UP = HEAL  |  FIST DOWN = QUAKE",
        ]


# =============================================================================
# 6. Esc 教學畫面:五張技能卡(_help_texts 裡)
# =============================================================================
def _help_texts(pid, zh):  # 節錄
    cards_zh = [
        ...,
                ("左手：劍氣", "wave", "左手張開往對手推，飛 4 格，高 0.5 格，傷害 10。地上放的跳 0.5 格閃，空中放的蹲下閃。冷卻 3.5 秒。"),
                ("左手：護盾", "shield", "左手握拳往上舉。1.5 秒內擋下所有攻擊。冷卻 6 秒。"),
                ("左手：衝刺", "dash", "左手握拳往左或往右快揮，往那邊衝 5 格，衝的時候打不到你。空中衝會停在空中。冷卻 2.5 秒。"),
                ("左手：治療", "heal", "左手張開往上舉。回復 15 HP。冷卻 12 秒。"),
                ("左手：震地", "quake", "左手握拳往下砸，0.35 秒後左右 3 格震地，傷害 8，跳起來閃。空中砸會直接摔下去震地，傷害 10。冷卻 8 秒。"),
    ]
    cards_en = [
        ...,
            ("LEFT: WAVE", "wave", "Open left hand PUSHED toward the enemy. Flies 4 units, 0.5 tall, 10 damage. From the ground: jump to dodge; from the air: duck. 3.5 s cooldown."),
            ("LEFT: SHIELD", "shield", "Left FIST raised UP. Blocks every attack for 1.5 s. 6 s cooldown."),
            ("LEFT: DASH", "dash", "Left FIST swiped left / right: dash 5 units that way, nothing hits you. In the air you hang there. 2.5 s cooldown."),
            ("LEFT: HEAL", "heal", "Open left hand raised UP. Get 15 HP back. 12 s cooldown."),
            ("LEFT: QUAKE", "quake", "Left FIST slammed DOWN: 0.35 s later the floor shakes 3 units around you, 8 damage unless they jump. In the air: slam down, 10. 8 s cooldown."),
    ]


# =============================================================================
# 7. Esc 教學畫面:五個技能的小圖(_draw_icon 裡,接在 reset 那段後面)
# =============================================================================
def _draw_icon(d, kind, cx, cy, u, accent):  # 節錄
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
# 8. 只有連線版需要:2P 的左手傳給 1P,技能狀態傳回 2P 的畫面
# =============================================================================
def make_input(me, hands, shapes, now, sens):  # 節錄
    ...
    ss = me.hands["skill"]
    if "skill" in hands and ss.wrist is not None:            # the left hand (skills)
        is_open, is_fist = shapes.get("skill", (False, False))
        msg["skill"] = {"x": round(hands["skill"][0], 4), "y": round(hands["skill"][1], 4),
                        "wx": round(ss.wrist[0], 4), "wy": round(ss.wrist[1], 4),
                        "open": is_open, "fist": is_fist, "age": round(min(now - ss.track_start, 99.0), 3)}
    ...


def apply_remote_input(game, p, msg, t):  # 節錄
    ...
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
    ...


def game_state(game, now):  # 節錄:每個玩家多傳的技能狀態,和飛行中的劍氣
    players = []
    for p in (game.p1, game.p2):
        players.append({
            # ...(原本的內容)
            "sk": p.skill_action[0], "ska": round(min(now - p.skill_action[1], 99.0), 3),
            "cd": [round(max(0.0, p.skill_ready[k] - now), 2) for k in SKILLS],
            "sh": round(max(0.0, p.shield_until - now), 3), "da": round(max(0.0, p.dash_until - now), 3),
            "dd": p.dash_dir, "qa": round(max(0.0, p.quake_at - now), 3) if p.quake_at > 0 else 0.0,
            "qf": round(min(now - p.quake_fx, 99.0), 3), "hf": round(min(now - p.heal_fx, 99.0), 3)})
    return {"state": players, "win": game.winner.pid if game.winner is not None else 0, "map": game.map_id,
            "wv": [{"x": round(wv["x"], 4), "d": wv["dir"], "o": wv["owner"], "h": wv.get("h", 0.0),
                    "air": wv.get("air", False), "lv": wv.get("level", 0.0)} for wv in game.waves],
            "fx": [{"s": f["text"], "x": round(f["x"], 4), "y": round(f["y"], 4),
                    "a": round(now - f["t"], 3), "c": list(f["color"])} for f in game.floaters]}



def apply_state(game, st, now):  # 節錄
    for p, d in zip((game.p1, game.p2), st["state"]):
        ...
        p.skill_action = (d.get("sk", ""), now - d.get("ska", 99.0))
        for k, wait in zip(SKILLS, d.get("cd", [0] * len(SKILLS))):
            p.skill_ready[k] = now + wait
        p.quake_at = now + d["qa"] if d.get("qa", 0.0) > 0 else -10.0
        p.quake_fx = now - d.get("qf", 99.0)
        p.heal_fx = now - d.get("hf", 99.0)
    ...
    game.waves = [{"x": wv["x"], "dir": wv["d"], "owner": wv["o"], "born": now, "passed": True,
                   "h": wv.get("h", 0.0), "air": wv.get("air", False), "level": wv.get("lv", 0.0)}
                  for wv in st.get("wv", [])]
