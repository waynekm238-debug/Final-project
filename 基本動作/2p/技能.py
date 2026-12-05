# =====================================================================
#  SKILLS ADD-ON  (paste this whole block ABOVE the last two lines:
#      if __name__ == "__main__":
#          main()
#  Nothing else in the basic file needs to change.)
#
#  1. DASH SLASH  - RIGHT hand: fast flick toward the enemy        (JUMP to dodge)
#  2. ENERGY BEAM - RIGHT hand: hold HIGH and still to charge,
#                   then swipe DOWN (Lv1 / Lv2)                      (DUCK to dodge)
#  3. SUPER       - BOTH hands swipe DOWN together -> shockwave
#                   along the ground, 8 s cooldown                   (JUMP to dodge)
# =====================================================================

DASH_MIN_X = 0.09           # right hand sideways flick this fast -> dash slash
CHARGE_MAX_Y = 0.42         # right hand higher than this and still -> charge
STILL_SPEED = 0.35          # slower than this counts as "still"
CHARGE_STEPS = (0.8, 1.6)   # seconds to reach beam Lv1 / Lv2
CHARGE_KEEP = 4.0           # a charge is lost after this many seconds unused
SUPER_WINDOW = 0.18         # both hands must swipe down within this many seconds
SLASH_DELAY = 0.10          # a slash waits this long in case the other hand joins for a SUPER
DASH_DMG = 12
BEAM_DMG = (10, 18)
SUPER_DMG = 20
DASH_REACH = 150
DASH_SECONDS = 0.20
DASH_SPEED = 1.4
DASH_COOLDOWN = 1.0
SUPER_COOLDOWN = 8.0
BEAM_SPEED = 0.9
WAVE_SPEED = 0.8

# keep the basic versions so the add-on can call them
_base_player_reset = Player.reset
_base_game_init = Game.__init__
_base_game_reset = Game.reset
_base_handle_player = Game.handle_player
_base_do_slash = Game.do_slash
_base_update = Game.update
_base_draw = Game.draw


def _skills_player_reset(self):
    _base_player_reset(self)
    self.pending_slash_at = None    # a slash waiting a moment in case it becomes a SUPER
    self.move_down_at = None        # when the left hand last swiped down
    self.super_ready = 0.0
    self.super_at = -10.0
    self.dash_until = 0.0
    self.dash_ready = 0.0
    self.dash_hit_done = True
    self.charge_level = 0
    self.charge_progress = 0.0
    self.still_since = None
    self.charge_reached = 0.0


def _skills_game_init(self, width, height):
    self.beams = []
    self.waves = []
    _base_game_init(self, width, height)


def _skills_game_reset(self):
    _base_game_reset(self)
    self.beams.clear()
    self.waves.clear()


def _skills_handle_player(self, p, hands, now, sens=1.0):
    # read how far each hand moved BEFORE the basic code stores the new positions
    moved = {}
    for role in ("move", "atk"):
        slot = p.hands[role]
        pos = hands.get(role)
        if pos is not None and slot.last is not None:
            dtm = max(1e-3, now - slot.last_time)
            moved[role] = (pos[0], pos[1], (pos[0] - slot.last[0]) * sens, (pos[1] - slot.last[1]) * sens, dtm)
    _base_handle_player(self, p, hands, now, sens)      # walk / jump / duck / slash as before
    alive = self.winner is None

    if "move" in moved:                                 # LEFT hand fast down = half of a SUPER
        x, y, dx, dy, dtm = moved["move"]
        if dtm <= SWIPE_MAX_SECONDS and alive and abs(dy) > abs(dx) * 1.2 and dy >= SWIPE_MIN_Y:
            p.move_down_at = now
            if (p.pending_slash_at is not None and now - p.pending_slash_at <= SUPER_WINDOW
                    and now >= p.super_ready):
                p.pending_slash_at = None
                self.do_super(p, now)

    if "atk" in moved:
        x, y, dx, dy, dtm = moved["atk"]
        ats = p.hands["atk"]
        if (dtm <= SWIPE_MAX_SECONDS and alive and p.pending_slash_at is None
                and now - ats.last_gesture > GESTURE_COOLDOWN and now - p.attack_started > ATTACK_SECONDS
                and abs(dx) > abs(dy) * 1.2 and abs(dx) >= DASH_MIN_X
                and (1 if dx > 0 else -1) == p.facing and now >= p.dash_ready):
            ats.last_gesture = now                      # skill 1: dash slash
            p.dash_until = now + DASH_SECONDS
            p.dash_ready = now + DASH_COOLDOWN
            p.dash_hit_done = False
            p.attack_started = now
            self.float_text(p, "DASH!", p.accent, now)
        speed = math.hypot(dx, dy) / dtm                # skill 2: charge while the right hand is high and still
        if speed < STILL_SPEED and y < CHARGE_MAX_Y and p.on_ground and not p.crouching and alive:
            if p.still_since is None:
                p.still_since = now
            held = now - p.still_since
            lvl = sum(1 for t in CHARGE_STEPS if held >= t)
            if lvl > p.charge_level:
                p.charge_level = lvl
                p.charge_reached = now
                self.float_text(p, f"CHARGE Lv{lvl}", p.accent, now)
            p.charge_progress = min(1.0, held / CHARGE_STEPS[-1])
        else:
            p.still_since = None
            p.charge_progress = p.charge_level / len(CHARGE_STEPS)

    if now - p.super_at < 0.4:                          # don't duck from the follow-through of a SUPER
        p.crouching = False
        p.low_since = None


def _skills_do_slash(self, p, now):
    """The basic code calls this when the right hand swipes down. Decide what it becomes."""
    if p.charge_level > 0:                                                         # skill 2: beam
        self.fire_beam(p, now)
    elif p.move_down_at is not None and now - p.move_down_at <= SUPER_WINDOW and now >= p.super_ready:
        self.do_super(p, now)                                                      # skill 3: super
    else:
        p.pending_slash_at = now                       # normal slash, a moment later


def _skills_try_hit(self, att, dfn, kind, dmg, now):
    grey = (230, 230, 230)
    if kind == "beam" and dfn.crouch_amt > 0.5:
        self.float_text(dfn, "DUCK!", grey, now)
        return False
    if kind in ("dash", "super") and not dfn.on_ground:
        self.float_text(dfn, "JUMPED!", grey, now)
        return False
    dfn.hp = max(0, dfn.hp - dmg)
    dfn.flash_until = now + 0.25
    dfn.x += att.facing * int(KNOCKBACK * self.scale)
    self.float_text(dfn, f"-{dmg}", (70, 70, 255), now)
    if dfn.hp <= 0 and self.winner is None:
        self.winner = att
    return True


def _skills_fire_beam(self, p, now):
    s = self.scale
    lvl = p.charge_level
    p.charge_level = 0
    p.charge_progress = 0.0
    p.still_since = None
    p.attack_started = now
    self.beams.append({"owner": p, "x": float(p.x + p.facing * int(70 * s)),
                       "y": self.ground_y - int(p.jump_offset) - int(130 * s),
                       "dir": p.facing, "lvl": lvl, "resolved": False})
    self.float_text(p, f"BEAM Lv{lvl}!", p.accent, now)


def _skills_do_super(self, p, now):
    s = self.scale
    p.super_ready = now + SUPER_COOLDOWN
    p.super_at = now
    p.move_down_at = None
    p.attack_started = now
    p.crouching = False
    self.waves.append({"owner": p, "x": float(p.x + p.facing * int(60 * s)), "dir": p.facing, "resolved": False})
    self.float_text(p, "SUPER!", p.accent, now)


def _skills_update(self, now, dt):
    s = self.scale
    for p in (self.p1, self.p2):
        opp = self.opponent(p)
        if p.pending_slash_at is not None and now - p.pending_slash_at >= SLASH_DELAY:
            p.pending_slash_at = None
            _base_do_slash(self, p, now)                                # the basic slash (duck dodges it)
        if p.charge_level > 0 and now - p.charge_reached > CHARGE_KEEP and p.still_since is None:
            p.charge_level = 0
            p.charge_progress = 0.0
        if now < p.dash_until:                                          # dash movement + hit
            p.x += int(p.facing * DASH_SPEED * self.w * dt)
            if not p.dash_hit_done and (opp.x - p.x) * p.facing <= DASH_REACH * s:
                p.dash_hit_done = True
                p.dash_until = now
                if self.winner is None:
                    self.try_hit(p, opp, "dash", DASH_DMG, now)
        else:
            p.dash_hit_done = True
    for b in self.beams:                                                # beams fly
        b["x"] += b["dir"] * BEAM_SPEED * self.w * dt
        if not b["resolved"] and self.winner is None:
            dfn = self.opponent(b["owner"])
            if (dfn.x - b["x"]) * b["dir"] <= int(25 * s):
                b["resolved"] = True
                if self.try_hit(b["owner"], dfn, "beam", BEAM_DMG[b["lvl"] - 1], now):
                    b["dead"] = True
    self.beams = [b for b in self.beams if not b.get("dead") and -50 < b["x"] < self.w + 50]
    for wv in self.waves:                                               # shockwaves roll
        wv["x"] += wv["dir"] * WAVE_SPEED * self.w * dt
        if not wv["resolved"] and self.winner is None:
            dfn = self.opponent(wv["owner"])
            if (dfn.x - wv["x"]) * wv["dir"] <= int(20 * s):
                wv["resolved"] = True
                if self.try_hit(wv["owner"], dfn, "super", SUPER_DMG, now):
                    wv["dead"] = True
    self.waves = [w for w in self.waves if not w.get("dead") and -80 < w["x"] < self.w + 80]
    _base_update(self, now, dt)


def _skills_draw(self, frame, now):
    _base_draw(self, frame, now)
    s, g = self.scale, self.ground_y
    thin = max(1, int(2 * s / 1.5))
    font = cv2.FONT_HERSHEY_SIMPLEX
    for wv in self.waves:                                               # super: spikes along the ground
        acc = wv["owner"].accent
        for i in range(4):
            bx = int(wv["x"] - wv["dir"] * i * 26 * s)
            hgt = int((70 - 15 * i) * s)
            pts = np.array([[bx - int(14 * s), g], [bx + int(14 * s), g], [bx, g - hgt]], np.int32)
            cv2.fillPoly(frame, [pts], acc if i % 2 == 0 else (240, 240, 250))
    for p in (self.p1, self.p2):                                        # charge rings
        cy = g - int(p.jump_offset) - int(110 * s * (1 - 0.38 * p.crouch_amt))
        if p.charge_level > 0:
            r = int((75 + 10 * math.sin(now * 12)) * s)
            col = p.accent if p.charge_level == 1 else (120, 120, 255)
            cv2.circle(frame, (p.x, cy), r, col, max(2, int((2 + 2 * p.charge_level) * s / 1.5)))
        elif p.still_since is not None and p.charge_progress > 0.05:
            cv2.circle(frame, (p.x, cy), int((30 + 45 * p.charge_progress) * s), p.accent, thin)
    for b in self.beams:                                                # beams
        bx, by = int(b["x"]), int(b["y"])
        r = int((16 if b["lvl"] == 1 else 26) * s)
        acc = b["owner"].accent
        cv2.line(frame, (bx - b["dir"] * int(70 * s), by), (bx, by), acc, max(2, r // 2))
        cv2.circle(frame, (bx, by), r, acc, -1)
        cv2.circle(frame, (bx, by), max(3, r // 2), (250, 250, 255), -1)
    bar_w, margin = int(self.w * 0.36), int(30 * s)                     # skill status under each HP bar
    y = int(18 * s) + int(16 * s) + int(40 * s)
    for p in (self.p1, self.p2):
        sup = "OK" if now >= p.super_ready else f"{int(p.super_ready - now) + 1}s"
        beam = f"Lv{p.charge_level}" if p.charge_level else ("..." if p.still_since is not None else "-")
        txt = f"DASH:{'OK' if now >= p.dash_ready else '..'}  BEAM:{beam}  SUPER:{sup}"
        (tw, _), _ = cv2.getTextSize(txt, font, .42 * s, max(1, int(s)))
        x0 = margin if p.pid == 1 else self.w - margin - tw
        cv2.putText(frame, txt, (x0, y), font, .42 * s, p.accent, max(1, int(s)))
    hint = "SKILLS: right hand flick to foe = DASH | hold right hand HIGH, then swipe DOWN = BEAM | both hands DOWN = SUPER"
    (tw, _), _ = cv2.getTextSize(hint, font, .36 * s, max(1, int(s)))
    cv2.putText(frame, hint, (self.w // 2 - tw // 2, int(126 * s)), font, .36 * s, (150, 230, 200), max(1, int(s)))


Player.reset = _skills_player_reset
Game.__init__ = _skills_game_init
Game.reset = _skills_game_reset
Game.handle_player = _skills_handle_player
Game.do_slash = _skills_do_slash
Game.try_hit = _skills_try_hit
Game.fire_beam = _skills_fire_beam
Game.do_super = _skills_do_super
Game.update = _skills_update
Game.draw = _skills_draw
# ======================= end of SKILLS ADD-ON =======================
