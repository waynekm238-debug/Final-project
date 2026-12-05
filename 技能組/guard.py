# =====================================================================
#  GUARD ADD-ON  (paste this whole block ABOVE the last two lines:
#      if __name__ == "__main__":
#          main()
#  If you also use the SKILLS ADD-ON, paste this one AFTER it.)
#
#  GUARD: raise BOTH hands slowly above your chest, close together, and hold still.
#         While guarding you take only 30% damage.
#         The SUPER shockwave (skills add-on) breaks the guard and does full damage.
# =====================================================================

GUARD_MAX_Y = 0.50          # both hands higher than this ...
GUARD_MAX_DX = 0.14         # ... this close together ...
GUARD_STILL = 0.60          # ... and slower than this -> guard
GUARD_HOLD = 0.12           # hold the pose this long before the guard is up
GUARD_RATIO = 0.3           # share of the damage that still gets through
GUARD_BREAK_LOCK = 1.0      # seconds you can't guard after a guard break

_g_base_player_reset = Player.reset
_g_base_handle_player = Game.handle_player
_g_base_update = Game.update
_g_base_draw = Game.draw


def _guard_player_reset(self):
    _g_base_player_reset(self)
    self.guarding = False
    self.guard_since = None
    self.guard_broken_at = -10.0


def _guard_apply(self, now, before):
    """Whoever was guarding before this step only keeps GUARD_RATIO of the damage they just took."""
    for p in (self.p1, self.p2):
        hp0, was_guarding = before[p]
        lost = hp0 - p.hp
        if lost <= 0 or not was_guarding or p.guard_broken_at == now:
            continue
        kept = max(1, round(lost * GUARD_RATIO))
        p.hp = hp0 - kept
        if p.hp > 0 and self.winner is self.opponent(p):
            self.winner = None
        for f in self.floaters:                         # turn "-8" into "GUARD -2"
            if f["t"] == now and f["text"].startswith("-") and abs(f["x"] - p.x) < 250 * self.scale:
                f["text"] = f"GUARD -{kept}"
                f["color"] = (230, 230, 230)


def _guard_handle_player(self, p, hands, now, sens=1.0):
    cur = {}                                            # where the hands are and how fast they move
    for role in ("move", "atk"):
        slot = p.hands[role]
        pos = hands.get(role)
        if pos is not None and slot.last is not None:
            dtm = max(1e-3, now - slot.last_time)
            speed = math.hypot((pos[0] - slot.last[0]) * sens, (pos[1] - slot.last[1]) * sens) / dtm
            cur[role] = (pos[0], pos[1], speed)
    pose = ("move" in cur and "atk" in cur and self.winner is None and p.on_ground and not p.crouching
            and now - p.guard_broken_at > GUARD_BREAK_LOCK
            and cur["move"][1] < GUARD_MAX_Y and cur["atk"][1] < GUARD_MAX_Y
            and abs(cur["move"][0] - cur["atk"][0]) < GUARD_MAX_DX
            and cur["move"][2] < GUARD_STILL and cur["atk"][2] < GUARD_STILL)
    if pose:
        if p.guard_since is None:
            p.guard_since = now
        p.guarding = now - p.guard_since >= GUARD_HOLD
    else:
        p.guard_since = None
        p.guarding = False

    charge_before = (getattr(p, "charge_level", 0), getattr(p, "charge_reached", 0.0))
    before = {q: (q.hp, q.guarding) for q in (self.p1, self.p2)}
    _g_base_handle_player(self, p, hands, now, sens)
    _guard_apply(self, now, before)
    if p.guarding and hasattr(p, "charge_level"):     # guarding never charges a beam
        p.charge_level, p.charge_reached = charge_before
        p.still_since = None


def _guard_update(self, now, dt):
    before = {q: (q.hp, q.guarding) for q in (self.p1, self.p2)}
    _g_base_update(self, now, dt)
    _guard_apply(self, now, before)


def _guard_draw(self, frame, now):
    _g_base_draw(self, frame, now)
    s, g = self.scale, self.ground_y
    font = cv2.FONT_HERSHEY_SIMPLEX
    for p in (self.p1, self.p2):
        if not p.guarding:
            continue
        cy = g - int(p.jump_offset) - int(110 * s)
        start, end = (-70, 70) if p.facing > 0 else (110, 250)
        center = (p.x + p.facing * int(45 * s), cy)
        cv2.ellipse(frame, center, (int(55 * s), int(105 * s)), 0, start, end, (240, 240, 250), max(3, int(5 * s / 1.5)))
        cv2.ellipse(frame, center, (int(45 * s), int(92 * s)), 0, start, end, p.accent, max(2, int(3 * s / 1.5)))
        (tw, _), _ = cv2.getTextSize("GUARD", font, .55 * s, max(1, int(2 * s / 1.5)))
        cv2.putText(frame, "GUARD", (p.x - tw // 2, g - int(p.jump_offset) - int(225 * s)),
                    font, .55 * s, (240, 240, 250), max(1, int(2 * s / 1.5)))
    hint = "GUARD: raise BOTH hands slowly, close together, hold still -> only 30% damage"
    (tw, _), _ = cv2.getTextSize(hint, font, .36 * s, max(1, int(s)))
    cv2.putText(frame, hint, (self.w // 2 - tw // 2, int(143 * s)), font, .36 * s, (230, 230, 240), max(1, int(s)))


Player.reset = _guard_player_reset
Game.handle_player = _guard_handle_player
Game.update = _guard_update
Game.draw = _guard_draw

if hasattr(Game, "try_hit"):                            # with the skills add-on: SUPER breaks the guard
    _g_base_try_hit = Game.try_hit

    def _guard_try_hit(self, att, dfn, kind, dmg, now):
        if kind == "super" and dfn.guarding:
            dfn.guarding = False
            dfn.guard_since = None
            dfn.guard_broken_at = now
            self.float_text(dfn, "GUARD BREAK!", (60, 60, 255), now)
        return _g_base_try_hit(self, att, dfn, kind, dmg, now)

    Game.try_hit = _guard_try_hit
# ======================== end of GUARD ADD-ON ========================
