"""手勢格鬥遊戲（兩台電腦連線版 hand_fighter_online.py）：技能的程式碼（節錄）

從 hand_fighter_online.py 原封不動地挑出來、按主題排好，方便閱讀和報告用。
這個檔案不能單獨執行：它用到的畫圖、音效、網路、鏡頭等其他部分還在 hand_fighter_online.py 裡。
Game 類別這裡只放了跟技能有關的方法（用 class Game: 包起來只是為了排版）。

內容：
  零、用到的設定值（各招式的名稱、傷害、冷卻、範圍、時間）
  一、技能是哪一招：各職業／武器的技能對照、冷卻、職業和武器的設定
  二、手臂動作觸發技能（遠程＝右手上甩、震地＝右手舉高、伸直＝衝刺／武士飛刀）
  三、放技能：檢查冷卻、分派到各種招式
  四、各職業專屬技能（忍者、武士、重裝戰士、法師）
  五、遠程招：劍氣、飛刀、火球、冰錐、雷射（飛出去、命中、被擋、反射）
  六、防禦招和震地類招式（護盾、格擋、火焰護體、冰牆、鏡面；震地、迴旋斬、火海…）
  七、技能造成的效果：防禦判定、受傷、燃燒、減速
"""

import math, random, time, tempfile
from collections import deque
from pathlib import Path
from urllib.request import urlretrieve


# ====================================================================================================
# 零、用到的設定值
# ====================================================================================================

MAP_W = 11.0                # the whole map is 11 units long ...
MAP_H = 4.0                 # ... and 4 units tall. All of it fits on the screen (1 unit = 140 px on 1920 x 1080)
PLAYER_W = 1.0              # a player is 1 unit wide (two players can't overlap) ...
PLAYER_H = 0.7              # ... and 0.7 units tall (shorter than the 0.8 gap under the 1-high ledges: you fit under)
                            # (as when the fighters were 1 tall); a higher one (a balcony) stops your head
CROUCH_H = 0.5              # ducking: the body is only 0.5 tall (normal slashes and air waves go over it,
                            # between two platforms you fall through; off the edge you fall)
PLATFORMS_SOLID = True      # platforms: jumping up under one you bump your head (get on from the side or from above);
SLASH_REACH_UP = 1.8        # a slash reaches a body this far above / below you (units)
JUMP_DODGE_HEIGHT = 0.5     # feet this high above where you stand (units) = you jumped OVER the low attacks:
                            # low slash, ground quake (and a ground sword wave, which is 0.5 tall)
LOW_DODGE_HEIGHT = JUMP_DODGE_HEIGHT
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
QUAKE_RANGE = 1.5           # the shock runs this far to each side of you (units); farther away it misses
# Skills in the AIR:  wave = flies at your height (the other one must DUCK, jumping doesn't help)
#                     quake = you slam straight down and the floor shakes when you land
#                     dash = you hang in the air while dashing;  shield / heal = the same as on the ground
AIR_QUAKE_DMG = 10
SLAM_SPEED = 16.0           # how fast you fall when slamming down (units per second)
KNOCKBACK = 0.2             # a hit pushes the other player back this far (units)
WEAPONS = {
    "longsword": {"zh": "長劍", "en": "LONGSWORD", "dmg": 1.0, "gap": 0.42, "reach": 1.0, "blade": 1.0,
                  "tip": "平衡型：傷害、速度、距離都普通，最好上手",
                  "tip_en": "Balanced: normal damage, speed and reach. Easy to use."},
    "katana": {"zh": "武士刀", "en": "KATANA", "dmg": 0.75, "gap": 0.30, "reach": 1.0, "blade": 1.0,
               "tip": "最快：0.30 秒就能再揮一刀，但每刀傷害少 25%",
               "tip_en": "Fastest: slash again after 0.30 s, but 25% less damage per hit."},
    "flame": {"zh": "火焰劍", "en": "FLAME SWORD", "dmg": 1.25, "gap": 0.58, "reach": 1.0, "blade": 1.0, "burn": True,
              "tip": "最重：傷害最高但揮得慢；打中會燒 2 秒（每 0.5 秒 -1）",
              "tip_en": "Heaviest: most damage but slow. A hit burns for 2 s (-1 every 0.5 s)."},
    "frost": {"zh": "冰霜劍", "en": "FROST SWORD", "dmg": 0.9, "gap": 0.45, "reach": 1.0, "blade": 1.0, "slow": True,
              "tip": "打中會冰凍：對手 1.5 秒內走路只剩一半速度",
              "tip_en": "A hit freezes: the other player walks at half speed for 1.5 s."},
    "energy": {"zh": "能量劍", "en": "ENERGY BLADE", "dmg": 0.85, "gap": 0.45, "reach": 1.4, "blade": 1.25,
               "tip": "最長：多砍到 0.4 格遠，但傷害少 15%",
               "tip_en": "Longest: reaches 0.4 units farther, but 15% less damage."},
}
BURN_EVERY = 0.5            # ... -1 every 0.5 s ...
BURN_TICKS = 4              # ... 4 times (2 s). Another hit starts the 2 s again (it doesn't add up).
# speed: walking speed x; hp: full HP; melee / ranged: damage x of close moves / flying moves;
# elem: what a hit does - wind (knocks far back), thunder (stuns), earth (guards), fire (burns)
CLASSES = {
    "knight": {"zh": "騎士", "en": "KNIGHT", "speed": 1.0, "hp": 100, "melee": 1.0, "ranged": 1.0, "elem": None,
               "tip": "什麼都平均，沒有元素", "tip_en": "Balanced, no element"},
    "ninja": {"zh": "忍者", "en": "NINJA", "speed": 1.5, "hp": 80, "melee": 0.85, "ranged": 0.85, "elem": "wind",
              "tip": "風：打中會把對手擊退得很遠", "tip_en": "Wind: hits knock the enemy far back"},
    "samurai": {"zh": "武士", "en": "SAMURAI", "speed": 1.2, "hp": 90, "melee": 1.15, "ranged": 1.0, "elem": "thunder",
                "tip": "雷：打中讓對手麻痺 0.4 秒不能走", "tip_en": "Thunder: hits stun for 0.4 s"},
    "heavy": {"zh": "重裝戰士", "en": "HEAVY", "speed": 0.7, "hp": 140, "melee": 1.2, "ranged": 1.0, "elem": "earth",
              "tip": "土：受到的傷害少 20%，不會被擊退", "tip_en": "Earth: takes 20% less damage, never pushed"},
    "mage": {"zh": "法師", "en": "MAGE", "speed": 1.0, "hp": 80, "melee": 0.8, "ranged": 1.4, "elem": "fire",
             "tip": "火：打中讓對手燃燒；左手 5 招全是自己的法術", "tip_en": "Fire: hits burn; 5 spells of its own"},
}
WIND_PUSH = 1.5             # ninja: a hit pushes this much more (times KNOCKBACK)
STUN_TIME = 0.4             # samurai: a hit stops the other player walking this long (s)
EARTH_GUARD = 0.8           # heavy: takes this much of the damage
# (the gestures stay the same; DASH and HEAL are the same for everyone)
WEAPON_MOVES = {
    "longsword": {"wave": "wave", "shield": "shield", "quake": "quake"},
    "katana": {"wave": "knife", "shield": "parry", "quake": "spin"},
    "flame": {"wave": "fireball", "shield": "aura", "quake": "blaze"},
    "frost": {"wave": "icicle", "shield": "icewall", "quake": "freeze"},
    "energy": {"wave": "laser", "shield": "mirror", "quake": "burst"},
}
MOVES = {   # en = the name on the HUD (6 letters at most), cd = cooldown (seconds)
    "wave": {"zh": "劍氣", "en": "WAVE", "cd": WAVE_COOLDOWN, "tip": "飛 4 格，10 傷害", "tip_en": "flies 4 units, 10 damage"},
    "shield": {"zh": "護盾", "en": "SHIELD", "cd": SHIELD_COOLDOWN, "tip": "1.5 秒擋下所有攻擊", "tip_en": "blocks everything 1.5 s"},
    "quake": {"zh": "震地", "en": "QUAKE", "cd": QUAKE_COOLDOWN, "tip": "身邊 1.5 格 8 傷害，跳起來躲", "tip_en": "8 damage 1.5 units around, jump it"},
    "dash": {"zh": "衝刺", "en": "DASH", "cd": DASH_COOLDOWN},
    "heal": {"zh": "治療", "en": "HEAL", "cd": HEAL_COOLDOWN},
    "knife": {"zh": "三把飛刀", "en": "KNIFE", "cd": 3.5, "tip": "頭的高度連丟 3 把，各 4 傷害", "tip_en": "3 knives at head height, 4 each"},
    "parry": {"zh": "見切", "en": "PARRY", "cd": 5.0, "tip": "0.7 秒內被打就擋下並反砍 10", "tip_en": "0.7 s: block a hit and cut back 10"},
    "spin": {"zh": "迴旋斬", "en": "SPIN", "cd": 7.0, "tip": "前後 1.2 格 9 傷害，蹲下躲", "tip_en": "hits front AND back 9, duck it"},
    "fireball": {"zh": "火球", "en": "FIRE", "cd": 4.0, "tip": "飛 5 格，8 傷害＋燒 2 秒", "tip_en": "flies 5 units, 8 + burns 2 s"},
    "aura": {"zh": "火焰護體", "en": "AURA", "cd": 7.0, "tip": "1.2 秒擋攻擊，砍你的人著火", "tip_en": "blocks 1.2 s, burns who cuts you"},
    "blaze": {"zh": "火海", "en": "BLAZE", "cd": 9.0, "tip": "身邊 2 格燒 2.5 秒，每 0.5 秒 -2", "tip_en": "floor burns 2 units, -2 / 0.5 s"},
    "icicle": {"zh": "冰錐", "en": "ICE", "cd": 3.5, "tip": "飛 4 格，6 傷害＋冰凍 2 秒", "tip_en": "flies 4 units, 6 + frozen 2 s"},
    "icewall": {"zh": "冰牆", "en": "WALL", "cd": 7.0, "tip": "面前冰牆 3 秒，擋招式和走路", "tip_en": "ice wall in front for 3 s"},
    "freeze": {"zh": "冰封大地", "en": "FREEZE", "cd": 8.0, "tip": "身邊 2 格 6 傷害＋冰凍 2.5 秒", "tip_en": "6 damage 2 units around + frozen"},
    "laser": {"zh": "雷射", "en": "LASER", "cd": 4.5, "tip": "一瞬間射到 6 格外，9 傷害", "tip_en": "instant beam 6 units, 9 damage"},
    "mirror": {"zh": "反射", "en": "MIRROR", "cd": 6.0, "tip": "1 秒內飛來的招式彈回去", "tip_en": "1 s: sends flying moves back"},
    "burst": {"zh": "能量爆發", "en": "BURST", "cd": 9.0, "tip": "0.6 秒後身邊 2 格爆炸 10", "tip_en": "0.6 s later explodes 2 units, 10"},
}
KNIFE_HEIGHT = CROUCH_H     # katana knives fly at head height: from 0.5 to 1.0 over the thrower's feet, so they hit
                            # the top half of a standing body and go over someone ducking (only 0.5 tall)
PROJECTILES = {     # the flying moves: damage, speed (units / s), how far, extras (height: flies this much higher)
    "wave": {"dmg": WAVE_DMG, "speed": WAVE_SPEED, "range": WAVE_RANGE},
    "knife": {"dmg": 4, "speed": 12.0, "range": 5.0, "count": 3, "every": 0.15,   # 3 knives, 0.15 s apart,
              "height": KNIFE_HEIGHT},                                                   # thrown from the head
    "fireball": {"dmg": 8, "speed": 9.0, "range": 5.0, "burn": True},
    "icicle": {"dmg": 6, "speed": 15.0, "range": 4.0, "slow": 2.0},
    "laser": {"dmg": 9, "speed": 40.0, "range": 6.0},
}
PARRY_TIME = 0.7            # katana PARRY: hit within 0.7 s -> blocked, and you cut back at once ...
SPIN_REACH = 1.2            # katana SPIN: hits this far past your body, in front AND behind ...
SPIN_DMG = 9                # ... (ducking dodges it, like a normal slash)
AURA_TIME = 1.2             # flame AURA: blocks everything this long; whoever slashes you catches fire
BLAZE_RANGE = 2.0           # flame BLAZE: the floor burns this far around you ...
BLAZE_TIME = 2.5            # ... this long ...
ICEWALL_TIME = 3.0          # frost ICE WALL: a solid wall of ice in front of you this long ...
ICEWALL_W = 0.4             # ... this wide ...
ICEWALL_H = 1.3             # ... and this tall (stops waves and walking, like stone)
FREEZE_RANGE = 2.0          # frost FREEZE: the floor freezes this far around you ...
FREEZE_DMG = 6              # ... 6 damage ...
AIR_FREEZE_DMG = 8          # ... (8 slammed down from the air) ...
FREEZE_SLOW = 2.5           # ... and they walk at half speed for 2.5 s (jump to dodge it)
MIRROR_TIME = 1.0           # energy MIRROR: flying moves bounce back for 1 s (slashes are blocked)
BURST_DELAY = 0.6           # energy BURST: charges 0.6 s, then explodes ...
BURST_RANGE = 2.0           # ... this far around you (up and down too: jumping doesn't help) ...
BURST_DMG = 10              # ... for this much
MAGE_MOVES = {"wave": "meteor", "shield": "ward", "quake": "chain", "dash": "blink", "heal": "drain"}
METEOR_DELAY = 0.9          # mage METEOR: lands this long after it is cast ...
METEOR_R = 0.7              # ... this wide around where they stood (plus half a body) ...
METEOR_DMG = 8              # ... for this much (x the mage's ranged 1.4)
WARD_TIME, WARD_HP = 4.0, 15    # mage WARD: soaks up this much damage for this long
CHAIN_STEPS = (1.2, 2.4, 3.6)   # mage CHAIN: lightning this far ahead ...
CHAIN_FIRST, CHAIN_GAP = 0.25, 0.2   # ... the first after 0.25 s, then every 0.2 s ...
CHAIN_R, CHAIN_DMG = 0.5, 5     # ... hitting this close (any height) for this much
BLINK_DIST = 3.0            # mage BLINK: teleport this far
DRAIN_RANGE, DRAIN_DMG = 3.0, 6     # mage DRAIN: from this close, take this much HP
CLASS_MOVES = {     # each class's own five skills on the SAME five gestures, each a different KIND of thing:
    #            push (wave)   fist up (shield)  fist down (quake)   fist swipe (dash)   open hand up (heal)
    # knight:    flies (weapon) blocks           ground around you   dash                heal
    "ninja": {"wave": "hook", "shield": "decoy", "quake": "smoke", "dash": "shadow", "heal": "haste"},
    #            pulls them     a log, behind    slows them          behind them         walk faster
    "samurai": {"wave": "iaido", "shield": "counter", "quake": "break", "dash": "knife", "heal": "focus"},
    #            cut through    cut back         breaks guards       3 throwing knives   cuts stronger
    "heavy": {"wave": "shove", "shield": "thorns", "quake": "launch", "dash": "throw", "heal": "giant"},
    #            knocks away    hurts who hits   throws them up      grab and throw      takes less
    "mage": MAGE_MOVES,
    #            meteor later   soaks damage     lightning in a row  teleport            takes their HP
}
CLASS_SKILLS = {m for ms in CLASS_MOVES.values() for m in ms.values()} - set(PROJECTILES)   # (cast(); not the flying ones)
DECOY_TIME, DECOY_BEHIND = 2.5, 0.9      # ninja DECOY: works this long; you appear this far behind them
HOOK_RANGE, HOOK_DMG, HOOK_HOLD = 4.5, 3, 0.3   # ninja HOOK
BREAK_RANGE, BREAK_DMG = 1.4, 13         # samurai BREAK (x1.15 = 15)
SHEATHE_TIME, SHEATHE_BONUS = 0.8, 2.0   # samurai SHEATHE: can't move this long; the next cut (within 4 s) x this
SHOVE_RANGE, SHOVE_PUSH, SHOVE_DMG = 1.8, 3.5, 5   # heavy SHOVE (x1.2 = 6)
THORNS_TIME, THORNS_DMG = 3.5, 6         # heavy THORNS
LAUNCH_R, LAUNCH_DMG, LAUNCH_UP = 3.5, 6, 1.5   # heavy LAUNCH: range, damage (x1.2 = 7), how high
THROW_REACH, THROW_DIST, THROW_DMG = 1.3, 3.0, 10   # heavy THROW (x1.2 = 12)
GIANT_TIME, GIANT_GUARD, GIANT_SIZE = 5.0, 0.6, 1.3   # heavy GIANT
SMOKE_TIME, SMOKE_R, SMOKE_SLOW = 3.0, 1.6, 0.5   # ninja SMOKE: how long, how wide, their walking speed in it
HASTE_TIME, HASTE_MULT = 5.0, 1.6        # ninja HASTE
IAIDO_DIST, IAIDO_DMG = 2.5, 12          # samurai IAIDO
COUNTER_TIME, COUNTER_DMG = 1.0, 10      # samurai COUNTER
FOCUS_TIME, FOCUS_MULT = 6.0, 1.3       # samurai FOCUS: cuts x1.3 for 6 s
JUMP_HEIGHT = 1.05          # a jump goes 1 unit up (just onto a surface 1 unit higher; the double jump: 1 more)
JUMP_GRAVITY = 20.0         # units per second per second
JUMP_RISE_SPEED = math.sqrt(2 * JUMP_GRAVITY * JUMP_HEIGHT)   # about 6.5 units per second, 0.65 s in the air
ARM_SLASH_BUFFER = 0.3      # a slash a moment before the sword is ready: it swings as soon as it is


# ====================================================================================================
# 一、技能是哪一招：各職業／武器的技能對照、冷卻、職業和武器的設定
# ====================================================================================================

def move_of(p, slot):
    """What this player's WAVE / SHIELD / QUAKE gesture does with their weapon (DASH / HEAL: the same for all).
    The ninja, samurai, heavy and mage have five skills of their own instead (CLASS_MOVES)."""
    cls = getattr(p, "cls", "knight")
    if cls in CLASS_MOVES:
        return CLASS_MOVES[cls].get(slot, slot)
    return WEAPON_MOVES.get(getattr(p, "weapon", "longsword"), WEAPON_MOVES["longsword"]).get(slot, slot)

def skill_cooldown(p, slot):
    return MOVES[move_of(p, slot)]["cd"]

def weapon_of(p):
    """The weapon a player holds (WEAPONS entry)."""
    return WEAPONS.get(getattr(p, "weapon", "longsword"), WEAPONS["longsword"])

def set_class(p, cls):
    """Change a player's character; the HP keeps the same share of the (new) full HP."""
    if cls not in CLASSES or cls == getattr(p, "cls", None):
        return
    old = max_hp(p)
    p.cls = cls
    if hasattr(p, "hp") and p.hp > 0:
        p.hp = max(1, int(round(p.hp * max_hp(p) / old)))

def max_hp(p):
    return class_of(p)["hp"]



# ====================================================================================================
# 二、手臂動作觸發技能（遠程＝右手上甩、震地＝右手舉高、伸直＝衝刺／武士飛刀）
# ====================================================================================================

class Game:  # (節錄：只有這一部分的方法)

    def arm_move(self, p, move, arg, now):
        """One arm move: "jump", "slash" (arg "down" / "right" / "left"), "wave", "quake", "dash" (arg +1 / -1)."""
        if self.winner is not None:
            return
        if move == "jump":
            if p.on_ground:
                p.jump_vy = JUMP_RISE_SPEED
                p.jump_at = now
                p.action = ("JUMP", now)
            elif p.air_jumps > 0 and not p.slam:                         # in the air: the double jump
                p.jump_vy = JUMP_RISE_SPEED
                p.air_jump_at = now
                p.air_jumps -= 1
                p.action = ("DOUBLE JUMP", now)
        elif move == "slash":
            if arg in ("right", "left"):                                 # turn that way for the swing
                p.face_dir = 1 if arg == "right" else -1
                p.face_until = now + max(0.35, weapon_of(p)["gap"])
                p.facing = p.face_dir
            wait = weapon_of(p)["gap"] - (now - p.attack_started)
            if wait <= 0:
                self.arm_slash(p, arg, now)
            elif wait <= ARM_SLASH_BUFFER:
                p.arm_buffer = (now + wait, arg)                         # (a moment early: as soon as it's ready)
        elif move == "wave":
            self.use_skill(p, "wave", p.facing, now)
        elif move == "quake":
            self.use_skill(p, "quake", 0, now)
        elif move == "dash":
            way = 1 if arg > 0 else -1
            if move_of(p, "dash") in PROJECTILES:                        # (samurai: knives - thrown the way you point)
                p.face_dir, p.face_until, p.facing = way, now + 0.6, way
            self.use_skill(p, "dash", way, now)



# ====================================================================================================
# 三、放技能：檢查冷卻、分派到各種招式
# ====================================================================================================

class Game:  # (節錄：只有這一部分的方法)

    def use_skill(self, p, skill, direction, now):
        """Fire a skill: the gesture slot "wave" / "shield" / "dash" / "heal" / "quake"; direction = dash way
        (+1 right, -1 left). WAVE / SHIELD / QUAKE do something else with each weapon (WEAPON_MOVES).
        (The hand version calls it from the left hand, the body version from body moves.) False if it can't now."""
        move = move_of(p, skill)
        label = MOVES[move]["en"]
        if now < p.skill_ready[skill]:                      # still cooling down (doesn't block other skills)
            p.skill_action = (f"{label} {p.skill_ready[skill] - now:.1f}s", now)
            return False
        if move == "heal" and p.hp >= max_hp(p):   # nothing to heal: don't waste it
            p.skill_action = ("HP FULL", now)
            return False
        reach = {"drain": DRAIN_RANGE, "hook": HOOK_RANGE, "shove": SHOVE_RANGE, "throw": THROW_REACH}.get(move)
        if reach is not None and abs(self.opponent(p).x - p.x) > reach + 1e-6:   # nothing in reach: don't waste it
            p.skill_action = ("TOO FAR", now)
            return False
        p.skill_used = now
        p.skill_ready[skill] = now + skill_cooldown(p, skill)
        p.skill_action = (label + "!", now)
        if move in PROJECTILES:                             # a flying move in any slot (samurai: knives on DASH)
            self.fire_projectile(p, move, now)
            return True
        if move in CLASS_SKILLS:                            # the classes' own skills
            self.cast(p, move, direction, now)
            return True
        if skill == "wave":
            self.fire_projectile(p, move, now)                           # (also the ninja's STAR, the heavy's ROCK)
        elif skill == "shield":
            self.guard(p, move, now)
        elif skill == "dash":
            p.dash_until = now + DASH_TIME
            p.dash_dir = direction
            p.dash_left = DASH_DIST
            self.float_text(p, "DASH!", p.accent, now)
        elif skill == "heal":
            p.hp = min(max_hp(p), p.hp + HEAL_HP)
            p.heal_fx = now
            self.float_text(p, f"+{HEAL_HP}", (120, 255, 140), now)
        else:
            self.ground_move(p, move, now)
        return True

    def free_spot(self, p, x_from, x_to):
        """How far along from x_from toward x_to this player can be put without going into a block."""
        y = p.ground + p.jump_offset
        half = PLAYER_W / 2
        for k in range(40):
            x = min(MAP_W - half, max(half, x_to + (x_from - x_to) * k / 39))
            if not any(t["kind"] not in ("lava", "platform") and t["x0"] < x + half and t["x1"] > x - half
                       and t["bottom"] < y + p.body_h - 1e-6 and t["top"] > y + 1e-6 for t in self.terrain):
                return x
        return x_from



# ====================================================================================================
# 四、各職業專屬技能（忍者、武士、重裝戰士、法師）
# ====================================================================================================

class Game:  # (節錄：只有這一部分的方法)

    def cast(self, p, move, direction, now):
        """The classes' own skills (CLASS_MOVES)."""
        opp = self.opponent(p)
        self.float_text(p, MOVES[move]["en"] + "!", p.accent, now)
        d = direction if direction in (-1, 1) else p.facing
        if move == "hook":                                # pull them right in front of you
            p.hook_fx, p.hook_to = now, opp.x
            if self.winner is None and abs((opp.ground + opp.jump_offset) - (p.ground + p.jump_offset)) < 2.0:
                why = self.defends(opp, "burst", now)
                if why:
                    self.float_text(opp, why, (230, 230, 230), now)
                else:
                    old = opp.x
                    x = self.free_spot(opp, p.x, p.x + p.facing * 0.9)
                    opp.x = opp.prev_x = x
                    opp.walk_left = 0.0
                    opp.follow_shift += x - old
                    opp.stun_until = max(opp.stun_until, now + HOOK_HOLD)
                    self.hit(p, opp, HOOK_DMG, now, push=False, how="ranged")
        elif move == "shadow":                              # appear right behind them
            old = p.x
            x = self.free_spot(p, opp.x, opp.x - opp.facing * 0.9)
            if abs(x - opp.x) < 0.5:                        # (no room behind them: stay)
                x = old
            p.puff_fx, p.puff_from = now, old
            p.x = p.prev_x = x
            p.walk_left = 0.0
            p.follow_shift += x - old
        elif move == "break":                               # a heavy cut that breaks guards
            p.break_fx = now
            if self.winner is None and 0 <= (opp.x - p.x) * p.facing <= BREAK_RANGE + PLAYER_W / 2 \
                    and abs((opp.ground + opp.jump_offset) - (p.ground + p.jump_offset)) < PLAYER_H:
                if now < opp.shield_until:
                    opp.shield_until = now                  # (the shield breaks)
                    self.float_text(opp, "BREAK!", (255, 255, 255), now)
                self.hit(p, opp, BREAK_DMG, now)
        elif move == "sheathe":
            p.root_until = now + SHEATHE_TIME
            p.step_until = now + 4.0
            p.walk_left = 0.0
        elif move == "focus":
            p.focus_until = now + FOCUS_TIME
        elif move == "shove":                               # a palm blast: knocks them far away
            p.shove_fx = now
            if self.winner is None and 0 <= (opp.x - p.x) * p.facing <= SHOVE_RANGE + PLAYER_W / 2 \
                    and abs((opp.ground + opp.jump_offset) - (p.ground + p.jump_offset)) < PLAYER_H:
                why = self.defends(opp, "burst", now)
                if why:
                    self.float_text(opp, why, (230, 230, 230), now)
                else:
                    self.hit(p, opp, SHOVE_DMG, now, push=False)
                    if class_of(opp)["elem"] != "earth":
                        old = opp.x
                        opp.x = opp.prev_x = self.free_spot(opp, opp.x, opp.x + p.facing * SHOVE_PUSH)
                        opp.follow_shift += opp.x - old
                        opp.stun_until = max(opp.stun_until, now + 0.25)
        elif move == "thorns":
            p.thorns_until = now + THORNS_TIME
        elif move == "launch":                              # a rock pillar throws them up
            p.launch_fx, p.launch_x = now, opp.x
            p.quake_fx = now
            if self.winner is None and abs(opp.x - p.x) <= LAUNCH_R:
                if opp.jump_offset > 0.05:
                    self.float_text(opp, "JUMP!", (230, 230, 230), now)
                else:
                    why = self.defends(opp, "quake", now)
                    if why:
                        self.float_text(opp, why, (230, 230, 230), now)
                    else:
                        self.hit(p, opp, LAUNCH_DMG, now, push=False)
                        opp.jump_vy = math.sqrt(2 * JUMP_GRAVITY * LAUNCH_UP)
                        opp.jump_offset = max(opp.jump_offset, 0.02)
                        opp.stun_until = max(opp.stun_until, now + 1.0)
        elif move == "throw":                               # grab and throw that way (shields don't help)
            d = direction if direction in (-1, 1) else -p.facing
            if self.winner is None and abs(opp.x - p.x) <= THROW_REACH + 1e-6 \
                    and abs((opp.ground + opp.jump_offset) - (p.ground + p.jump_offset)) < PLAYER_H:
                if now < opp.dash_until:
                    self.float_text(opp, "DODGE!", (230, 230, 230), now)
                else:
                    old = opp.x
                    opp.shield_until = min(opp.shield_until, now)
                    x = self.free_spot(opp, p.x, p.x + d * THROW_DIST)
                    p.throw_fx, p.throw_from = now, old
                    opp.x = opp.prev_x = x
                    opp.walk_left = 0.0
                    opp.follow_shift += x - old
                    opp.jump_vy = math.sqrt(2 * JUMP_GRAVITY * 0.6)
                    opp.jump_offset = max(opp.jump_offset, 0.02)
                    opp.stun_until = max(opp.stun_until, now + 0.6)
                    self.hit(p, opp, THROW_DMG, now, push=False)
        elif move == "giant":
            p.giant_until = now + GIANT_TIME
        elif move == "decoy":
            p.decoy_until = now + DECOY_TIME
        elif move == "smoke":
            p.smoke_x, p.smoke_until = p.x, now + SMOKE_TIME
        elif move == "haste":
            p.haste_until = now + HASTE_TIME
        elif move == "counter":
            p.counter_until = now + COUNTER_TIME
        elif move == "iaido":                               # a flash forward; whoever is on the way is cut
            old = p.x
            x = self.free_spot(p, old, old + p.facing * IAIDO_DIST)
            feet, ofeet = p.ground + p.jump_offset, opp.ground + opp.jump_offset
            lo, hi = min(old, x) - PLAYER_W / 2, max(old, x) + PLAYER_W / 2
            p.slash_fx, p.slash_from = now, old
            p.x = p.prev_x = x
            p.walk_left = 0.0
            p.follow_shift += x - old
            if self.winner is None and lo <= opp.x <= hi and ofeet < feet + PLAYER_H and ofeet + opp.body_h > feet:
                why = self.defends(opp, "normal", now)
                if why:
                    self.float_text(opp, why, (230, 230, 230), now)
                else:
                    self.hit(p, opp, IAIDO_DMG, now)
        elif move == "meteor":                                # lands where they stand now
            self.spells.append({"kind": "meteor", "owner": p.pid, "x": opp.x, "level": opp.ground, "at": now + METEOR_DELAY,
                                "born": now, "done": False})
        elif move == "chain":
            for k, d in enumerate(CHAIN_STEPS):
                x = p.x + p.facing * d
                if 0.0 <= x <= MAP_W:
                    self.spells.append({"kind": "bolt", "owner": p.pid, "x": x, "level": self.support(x, MAP_H),
                                        "at": now + CHAIN_FIRST + k * CHAIN_GAP, "born": now, "done": False})
        elif move == "ward":
            p.ward_hp, p.ward_until = WARD_HP, now + WARD_TIME
        elif move == "blink":
            d = direction if direction in (-1, 1) else p.facing
            old, y = p.x, p.ground + p.jump_offset
            half = PLAYER_W / 2
            for k in range(30):                             # as far as BLINK_DIST, but not into a block
                x = min(MAP_W - half, max(half, old + d * (BLINK_DIST - 0.1 * k)))
                if not any(t["kind"] not in ("lava", "platform") and t["x0"] < x + half and t["x1"] > x - half
                           and t["bottom"] < y + p.body_h - 1e-6 and t["top"] > y + 1e-6 for t in self.terrain):
                    break
            else:
                x = old
            p.blink_fx, p.blink_from = now, old
            p.x = p.prev_x = x
            p.walk_left = 0.0
            p.follow_shift += x - old                       # (hand-follow walking: don't walk straight back)
        elif move == "drain":
            p.drain_fx = now
            if self.winner is None:
                why = self.defends(opp, "burst", now)
                if why:
                    self.float_text(opp, why, (230, 230, 230), now)
                else:
                    before = opp.hp
                    self.hit(p, opp, DRAIN_DMG, now, push=False, how="tick")
                    got = before - opp.hp
                    if got > 0:
                        p.hp = min(max_hp(p), p.hp + got)
                        p.heal_fx = now
                        self.float_text(p, f"+{got}", (120, 255, 140), now)

    def update_spells(self, now):
        """Mage METEOR / CHAIN strikes land (they stay a moment longer for drawing)."""
        keep = []
        for sp in self.spells:
            if not sp["done"] and now >= sp["at"]:
                sp["done"] = True
                p = self.players.get(sp["owner"])
                opp = self.opponent(p) if p else None
                if opp is not None and self.winner is None:
                    feet = opp.ground + opp.jump_offset
                    if sp["kind"] == "meteor":
                        near = abs(opp.x - sp["x"]) <= METEOR_R + PLAYER_W / 2 and sp["level"] - 0.3 <= feet <= sp["level"] + 1.5
                        dmg, kind = METEOR_DMG, "burst"
                    else:
                        near, dmg, kind = abs(opp.x - sp["x"]) <= CHAIN_R + PLAYER_W / 2 - 0.15, CHAIN_DMG, "burst"
                    if near:
                        why = self.defends(opp, kind, now)
                        if why:
                            self.float_text(opp, why, (230, 230, 230), now)
                        else:
                            self.hit(p, opp, dmg, now, push=sp["kind"] == "meteor", how="ranged")
                if sp["kind"] == "meteor":
                    p.quake_fx = now                                     # (a thud: shakes the screen, a sound)
            if now < sp["at"] + 0.45:
                keep.append(sp)
        self.spells = keep



# ====================================================================================================
# 五、遠程招：劍氣、飛刀、火球、冰錐、雷射（飛出去、命中、被擋、反射）
# ====================================================================================================

class Game:  # (節錄：只有這一部分的方法)

    def fire_projectile(self, p, move, now):
        """WAVE gesture: the weapon's flying move (sword wave, throwing knives, fireball, icicle, laser).
        It flies at your height: fired from the ground jump over it, fired from the air duck under it.
        (Katana knives fly at your HEAD: duck under them.)"""
        spec = PROJECTILES.get(move, PROJECTILES["wave"])
        air = p.jump_offset >= WAVE_DODGE_HEIGHT
        x = p.x + p.facing * 0.6
        for k in range(spec.get("count", 1)):
            self.waves.append({"owner": p.pid, "x": x, "x0": x, "dir": p.facing, "born": now, "passed": False,
                               "h": round(p.jump_offset + spec.get("height", 0.0), 4), "air": air, "level": round(p.ground, 4),
                               "kind": move, "start": now + k * spec.get("every", 0.0)})
        self.float_text(p, ("AIR " if air else "") + MOVES[move]["en"] + "!", p.accent, now)

    def update_waves(self, now, dt):
        alive = []
        for wv in self.waves:
            if now < wv.get("start", 0.0):                               # (knives 2 and 3: not thrown yet)
                alive.append(wv)
                continue
            spec = PROJECTILES.get(wv.get("kind", "wave"), PROJECTILES["wave"])
            x_old = wv["x"]
            wv["x"] += wv["dir"] * spec["speed"] * dt
            end = wv.setdefault("x0", x_old) + wv["dir"] * spec["range"]
            if (wv["x"] - end) * wv["dir"] >= 0:                         # flew its whole range: last frame
                wv["x"] = end
                wv["done"] = True
            level = wv.get("level", 0.0)
            w_lo = level + wv.get("h", 0.0)                              # the wave: from w_lo up to w_hi (0.5 tall)
            w_hi = w_lo + WAVE_H
            if any(t["kind"] != "lava" and (t["kind"] != "platform" or PLATFORMS_SOLID) and t["x0"] <= wv["x"] <= t["x1"]
                   and t["top"] > w_lo + 1e-6 and t["bottom"] < w_hi - 1e-6 for t in self.terrain):
                continue                                                 # hit stone / ice: gone (flies through platforms)
            owner, target = self.players[wv["owner"]], self.players[3 - wv["owner"]]
            lo, hi = min(x_old, wv["x"]), max(x_old, wv["x"])
            if not wv["passed"] and lo <= target.x + PLAYER_W / 2 and hi >= target.x - PLAYER_W / 2:   # reached the body
                feet = target.ground + target.jump_offset
                touches = feet < w_hi - 1e-6 and feet + target.body_h > w_lo + 1e-6
                if self.winner is None and touches and now < target.mirror_until:   # energy MIRROR: it flies back
                    wv["dir"], wv["owner"], wv["x0"], wv["born"] = -wv["dir"], target.pid, wv["x"], now
                    wv.pop("done", None)
                    self.float_text(target, "REFLECT!", target.accent, now)
                    alive.append(wv)
                    continue
                if self.winner is not None:
                    why = "-"
                elif touches:                                            # the wave touches the body
                    why = self.defends(target, "wave", now)                     # (shield / dash still save you)
                elif target.jump_offset > 0.0 and feet >= w_hi - 1e-6:
                    why = "JUMP!"                                        # jumped over it (0.5 high is enough)
                elif target.body_h <= CROUCH_H and feet + PLAYER_H > w_lo + 1e-6:
                    why = "DUCK!"                                        # ducked under it
                else:
                    why = "-"                                            # on another level: it flies past
                if why is None:
                    self.hit(owner, target, spec["dmg"], now, how="ranged")
                    if spec.get("burn"):
                        self.apply_burn(owner, target, now)
                    if spec.get("slow"):
                        self.apply_slow(target, spec["slow"], now)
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



# ====================================================================================================
# 六、防禦招和震地類招式（護盾、格擋、火焰護體、冰牆、鏡面；震地、迴旋斬、火海…）
# ====================================================================================================

class Game:  # (節錄：只有這一部分的方法)

    def guard(self, p, move, now):
        """SHIELD gesture: the weapon's defence (shield, parry, flame aura, ice wall, mirror)."""
        if move == "parry":
            p.parry_until = now + PARRY_TIME
        elif move == "aura":
            p.shield_until = p.aura_until = now + AURA_TIME
        elif move == "mirror":
            p.shield_until = p.mirror_until = now + MIRROR_TIME
        elif move == "icewall":
            self.make_icewall(p, now)
        else:
            p.shield_until = now + SHIELD_TIME
        self.float_text(p, MOVES[move]["en"] + "!", p.accent, now)

    def make_icewall(self, p, now):
        """Frost ICE WALL: a solid block of ice right in front of you (on the floor under you) for ICEWALL_TIME.
        Someone standing there is pushed out of it, away from you."""
        a = p.x + p.facing * (PLAYER_W / 2 + 0.05)
        a, b = sorted((a, a + p.facing * ICEWALL_W))
        if b > MAP_W:
            a, b = MAP_W - ICEWALL_W, MAP_W
        if a < 0.0:
            a, b = 0.0, ICEWALL_W
        wall = {"kind": "ice", "x0": a, "x1": b, "top": p.ground + ICEWALL_H, "bottom": p.ground, "until": now + ICEWALL_TIME}
        self.terrain.append(wall)
        opp = self.opponent(p)
        feet = opp.ground + opp.jump_offset
        if a - PLAYER_W / 2 < opp.x < b + PLAYER_W / 2 and feet < wall["top"] and feet + opp.body_h > wall["bottom"]:
            x = b + PLAYER_W / 2 + 0.01 if p.facing > 0 else a - PLAYER_W / 2 - 0.01
            if PLAYER_W / 2 <= x <= MAP_W - PLAYER_W / 2:
                opp.x = opp.prev_x = x

    def ground_move(self, p, move, now):
        """QUAKE gesture: the weapon's move on the floor (quake, spin, blaze, freeze, burst)."""
        if move == "spin":
            self.spin(p, now)
            return
        p.quake_move = move
        if move == "burst":                                 # charges up around you, then explodes (in the air too)
            p.quake_at = now + BURST_DELAY
            p.quake_delay, p.quake_range, p.quake_dmg = BURST_DELAY, BURST_RANGE, BURST_DMG
            self.float_text(p, "BURST!", p.accent, now)
            return
        p.quake_range = {"freeze": FREEZE_RANGE, "blaze": BLAZE_RANGE}.get(move, QUAKE_RANGE)
        p.quake_delay = QUAKE_DELAY
        if not p.on_ground:                                 # in the air: slam straight down, the move on landing
            p.slam = True
            p.jump_vy = -SLAM_SPEED
            p.dash_until = min(p.dash_until, now)
            p.dash_left = 0.0
            p.quake_dmg = {"freeze": AIR_FREEZE_DMG}.get(move, AIR_QUAKE_DMG)
            self.float_text(p, "SLAM!", p.accent, now)
        else:
            p.quake_at = now + QUAKE_DELAY                  # lands in a moment: the other one can still jump
            p.quake_dmg = {"freeze": FREEZE_DMG}.get(move, QUAKE_DMG)
            self.float_text(p, MOVES[move]["en"] + "!", p.accent, now)

    def spin(self, p, now):
        """Katana SPIN: one turn on the spot, hits in front AND behind (duck to dodge it, like a slash)."""
        p.spin_fx = now
        p.attack_started, p.attack_kind = now, "normal"
        self.float_text(p, "SPIN!", p.accent, now)
        opp = self.opponent(p)
        dy = abs((opp.ground + opp.jump_offset) - (p.ground + p.jump_offset))
        if self.winner is None and abs(opp.x - p.x) <= PLAYER_W + SPIN_REACH and dy <= SLASH_REACH_UP:
            why = self.defends(opp, "normal", now)
            if why:
                self.float_text(opp, why, (230, 230, 230), now)
                self.melee_blocked(p, opp, why, now)
            else:
                self.hit(p, opp, SPIN_DMG, now, push=False)
                opp.x += (1 if opp.x >= p.x else -1) * KNOCKBACK

    def land_move(self, p, now):
        """A QUAKE-gesture move lands: the floor shakes (quake, freeze), catches fire (blaze) or it explodes (burst)."""
        p.quake_at = -10.0
        p.quake_fx = now
        opp = self.opponent(p)
        move = p.quake_move
        if move == "blaze":                                 # the floor burns for a while (update() does the damage)
            p.blaze_x, p.blaze_level = p.x, p.ground
            p.blaze_until, p.blaze_next = now + BLAZE_TIME, now
            return
        if self.winner is not None:
            return
        if move == "burst":                                 # a ball around you: up and down too
            dy = abs((opp.ground + opp.jump_offset) - (p.ground + p.jump_offset))
            reach, kind = abs(opp.x - p.x) - PLAYER_W / 2 <= p.quake_range and dy <= p.quake_range, "burst"
        else:
            reach, kind = abs(opp.x - p.x) - PLAYER_W / 2 <= p.quake_range, "quake"   # the shock reaches them
        if not reach:
            return
        why = self.defends(opp, kind, now)
        if why is None:
            self.hit(p, opp, p.quake_dmg, now, push=False)
            if move == "freeze":
                self.apply_slow(opp, FREEZE_SLOW, now)
        else:
            self.float_text(opp, why, (230, 230, 230), now)



# ====================================================================================================
# 七、技能造成的效果：防禦判定、受傷、燃燒、減速
# ====================================================================================================

class Game:  # (節錄：只有這一部分的方法)

    def defends(self, opp, kind, now):
        """Why opp is NOT hit by this attack (the text to show), or None if it hits.
        kind: "normal" / "jump" / "low" slash, "wave", "quake" or "burst" (jumping doesn't help)."""
        if now < opp.dash_until:
            return "DODGE!"                                 # dashing: nothing hits
        if now < opp.shield_until:
            return "BLOCK!"                                 # shield (and flame aura / energy mirror): blocks everything
        if now < opp.parry_until:
            return "PARRY!"                                 # katana parry: blocks it (a slash gets cut back)
        if kind == "normal" and opp.body_h <= CROUCH_H:
            return "DUCK!"                                  # ducking (0.5 tall) dodges a normal slash
        if kind == "low" and opp.jump_offset >= LOW_DODGE_HEIGHT:
            return "JUMP!"                                  # only jumping 0.5 high dodges a low slash
        if kind == "quake" and opp.jump_offset >= QUAKE_DODGE_HEIGHT:
            return "JUMP!"                                  # 0.5 in the air when the floor shakes
        return None                                         # (sword waves: update_waves checks the 0.5-tall wave vs the body)

    def hit(self, p, opp, dmg, now, push=True, how="melee"):
        """p hits opp. how: "melee", "ranged" (a flying move) or "tick" (burning floor / fire: no class bonus)."""
        mine = class_of(p) if p is not opp else CLASSES["knight"]
        if p is not opp and how != "tick" and self.winner is None:
            if now < opp.decoy_until:                                    # ninja DECOY: a log takes it, you get behind
                opp.decoy_until = -10.0
                old = opp.x
                x = self.free_spot(opp, p.x, p.x - p.facing * DECOY_BEHIND)
                opp.decoy_fx, opp.decoy_from = now, old
                opp.x = opp.prev_x = x
                opp.walk_left = 0.0
                opp.follow_shift += x - old
                self.float_text(opp, "DECOY!", opp.accent, now)
                return
            if now < opp.counter_until:                                  # samurai COUNTER: nothing, and cut back
                opp.counter_until = -10.0
                opp.slash_fx, opp.slash_from = now, opp.x
                self.float_text(opp, "COUNTER!", opp.accent, now)
                self.hit(opp, p, COUNTER_DMG, now)
                return
            if how == "melee" and now < p.step_until:                    # samurai SHEATHE: this cut x2
                dmg *= SHEATHE_BONUS
                p.step_until = -10.0
            if how == "melee" and now < p.focus_until:                 # samurai FOCUS: cuts x1.3
                dmg *= FOCUS_MULT
        if how != "tick":
            dmg = dmg * mine["ranged" if how == "ranged" else "melee"]
        if class_of(opp)["elem"] == "earth":                              # heavy: guards, never pushed
            dmg *= EARTH_GUARD
            push = False
        if now < getattr(opp, "giant_until", -10.0):                     # heavy GIANT
            dmg *= GIANT_GUARD
        thorns = now < getattr(opp, "thorns_until", -10.0) and how == "melee" and p is not opp
        if thorns:                                                       # heavy THORNS: half, and it hurts back
            dmg *= 0.5
        dmg = max(1, int(round(dmg)))
        if now < getattr(opp, "ward_until", -10.0) and opp.ward_hp > 0:  # mage WARD soaks it up first
            soak = min(dmg, opp.ward_hp)
            opp.ward_hp -= soak
            dmg -= soak
            if dmg <= 0:
                self.float_text(opp, "WARD!", (255, 170, 220), now)
                return
        opp.hp = max(0, opp.hp - dmg)
        opp.flash_until = now + 0.25
        elem = mine["elem"] if how != "tick" else None
        if push:
            opp.x += p.facing * KNOCKBACK * (1.0 + WIND_PUSH if elem == "wind" else 1.0)
        if thorns and self.winner is None:
            self.float_text(p, "THORNS!", opp.accent, now)
            self.hit(opp, p, THORNS_DMG, now, push=False, how="tick")
            if class_of(p)["elem"] != "earth":
                old = p.x
                p.x = p.prev_x = self.free_spot(p, p.x, p.x - p.facing * 1.0)
                p.follow_shift += p.x - old
        if elem and opp.hp > 0:
            opp.elem_fx, opp.elem_at = elem, now                          # (a flash in the element's colour)
            if elem == "thunder":
                opp.stun_until = max(getattr(opp, "stun_until", -10.0), now + STUN_TIME)
                opp.walk_left = 0.0
            elif elem == "fire" and self.winner is None:
                self.apply_burn(p, opp, now)
        self.float_text(opp, f"-{dmg}", (70, 70, 255), now)
        if opp.hp <= 0:
            self.winner = p

    def apply_burn(self, by, target, now):
        """Set target on fire: -1 every 0.5 s, 4 times (another burn starts the 2 s again, it doesn't add up)."""
        if target.hp <= 0 or self.winner is not None:
            return
        if target.burn_left <= 0:
            target.burn_next = now + BURN_EVERY
        target.burn_left = BURN_TICKS
        target.burn_until = target.burn_next + (BURN_TICKS - 1) * BURN_EVERY
        target.burn_by = by.pid

    def apply_slow(self, target, secs, now):
        """Freeze target: walks at half speed for secs."""
        if target.hp <= 0 or self.winner is not None:
            return
        if now >= target.slow_until:
            self.float_text(target, "FROZEN!", (255, 225, 160), now)
        target.slow_until = max(target.slow_until, now + secs)

