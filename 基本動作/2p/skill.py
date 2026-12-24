"""技能的程式碼（從 hand_fighter_online.py 原樣摘出來的片段，方便看和改；不能單獨執行）

  零、技能的數值：冷卻、傷害、距離、時間；每個技能的名字和說明（MOVES）；
      每把武器／每個角色用哪些技能（WEAPON_MOVES、CLASS_MOVES）；飛行道具（PROJECTILES）
  一、手勢：右手往上甩 = 遠程技能（wave 格）、右手往左折 = 每個角色各自的技能（FOLD_SLOT）
  二、手臂辨識裡「右手」的部分（ArmControl.update 的後半：揮刀、往上甩、往左折）
  三、Game 類別裡的技能：收到手勢後放哪個技能、各角色技能的效果、飛刀／火球／冰錐／雷射、劍氣、護盾
  四、技能的畫法：飛行道具、雷電、護盾罩、火焰光環、鏡面、格擋、魔法陣、煙霧、各角色特效

要調整技能強弱：改「零」裡的數字（傷害 DMG、冷卻 cd / COOLDOWN、距離 RANGE / DIST、時間 TIME）。
改完記得貼回 hand_fighter_online.py 同樣的位置。
"""


# ====================================================================================================
# 零、技能的數值、名字和每個角色的技能表
# ====================================================================================================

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
QUAKE_RANGE = 1.5           # the shock runs this far to each side of you (units); farther away it misses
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
ATTACK_SECONDS = 0.42       # time between slashes (was 0.55)
SLASH_REACH = 1.0           # the sword reaches this far past the front of your body (units): 1 unit
KNOCKBACK = 0.2             # a hit pushes the other player back this far (units)

# ---------- weapons (each player picks one before every fight: the weapon screen) ----------
# dmg = times the slash damage (8 / jump 12 / low 8), gap = seconds between slashes, reach = units past the body,
# blade = how long the sword is drawn. "longsword" is the old sword: exactly the same as before.
WEAPON_ORDER = ("longsword", "katana", "flame", "frost", "energy")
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
BURN_DMG = 1                # flame sword: a hit burns ...
BURN_EVERY = 0.5            # ... -1 every 0.5 s ...
BURN_TICKS = 4              # ... 4 times (2 s). Another hit starts the 2 s again (it doesn't add up).
FROST_TIME = 1.5            # frost sword: a hit slows the other player's walking ...
FROST_SLOW = 0.5            # ... to half speed for 1.5 s


def weapon_of(p):
    """The weapon a player holds (WEAPONS entry)."""
    return WEAPONS.get(getattr(p, "weapon", "longsword"), WEAPONS["longsword"])


def slash_damage(p, kind):
    """Damage of this player's slash: "normal", "jump" or "low", times the weapon's damage."""
    base = {"jump": JUMP_SLASH_DMG, "low": LOW_SLASH_DMG}.get(kind, SLASH_DMG)
    return max(1, int(round(base * weapon_of(p)["dmg"])))


# ---------- characters: each has its own walking speed, HP, strength and element ----------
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
CLASS_ORDER = ("knight", "ninja", "samurai", "heavy", "mage")
CLASS_PICKS = {1: "knight", 2: "knight"}   # picked on the weapon screen (W / S, up / down)
ELEM_COLORS = {"wind": (190, 235, 150), "thunder": (90, 235, 255), "earth": (70, 130, 175), "fire": (40, 120, 255)}
WIND_PUSH = 1.5             # ninja: a hit pushes this much more (times KNOCKBACK)
STUN_TIME = 0.4             # samurai: a hit stops the other player walking this long (s)
EARTH_GUARD = 0.8           # heavy: takes this much of the damage


def class_of(p):
    return CLASSES.get(getattr(p, "cls", "knight"), CLASSES["knight"])


def max_hp(p):
    return class_of(p)["hp"]


def next_class(p, settings=None):
    """K / L in the fight: this player's next character (the HP keeps its share; remembered for next time)."""
    cls = CLASS_ORDER[(CLASS_ORDER.index(getattr(p, "cls", "knight")) + 1) % len(CLASS_ORDER)]
    set_class(p, cls)
    CLASS_PICKS[p.pid] = HELP_CLASSES[p.pid] = cls
    if settings is not None:
        settings[f"c{p.pid}"] = cls
    return cls


def set_class(p, cls):
    """Change a player's character; the HP keeps the same share of the (new) full HP."""
    if cls not in CLASSES or cls == getattr(p, "cls", None):
        return
    old = max_hp(p)
    p.cls = cls
    if hasattr(p, "hp") and p.hp > 0:
        p.hp = max(1, int(round(p.hp * max_hp(p) / old)))


# ---------- weapon moves: the WAVE / SHIELD / QUAKE gestures do something else with each weapon ----------
# (the gestures stay the same; DASH and HEAL are the same for everyone)
WEAPON_MOVES = {
    "longsword": {"wave": "wave", "shield": "shield", "quake": "quake"},
    "katana": {"wave": "knife", "shield": "parry", "quake": "spin"},
    "flame": {"wave": "fireball", "shield": "aura", "quake": "blaze"},
    "frost": {"wave": "icicle", "shield": "icewall", "quake": "freeze"},
    "energy": {"wave": "laser", "shield": "mirror", "quake": "burst"},
}
SLOT_GESTURES = {"wave": ("左手推", "PUSH"), "shield": ("握拳舉", "FIST UP"), "quake": ("握拳砸", "FIST DOWN"),
                 "dash": ("握拳揮", "SWIPE"), "heal": ("張開舉", "HAND UP")}
MOVES = {   # en = the name on the HUD (6 letters at most), cd = cooldown (seconds)
    "wave": {"zh": "劍氣", "en": "WAVE", "cd": WAVE_COOLDOWN, "tip": "飛 4 格，10 傷害", "tip_en": "flies 4 units, 10 damage"},
    "shield": {"zh": "護盾", "en": "SHIELD", "cd": SHIELD_COOLDOWN, "tip": "1.5 秒擋下所有攻擊", "tip_en": "blocks everything 1.5 s"},
    "quake": {"zh": "震地", "en": "QUAKE", "cd": QUAKE_COOLDOWN, "tip": "身邊 1.5 格 8 傷害，跳起來躲", "tip_en": "8 damage 1.5 units around, jump it"},
    "dash": {"zh": "衝刺", "en": "DASH", "cd": DASH_COOLDOWN},
    "heal": {"zh": "治療", "en": "HEAL", "cd": HEAL_COOLDOWN},
    "knife": {"zh": "三把飛刀", "en": "KNIFE", "cd": 3.5, "tip": "一次扇形丟出 3 把（往上、平、往下），各 4 傷害", "tip_en": "3 knives in a fan (up, level, down), 4 each"},
    "parry": {"zh": "見切", "en": "PARRY", "cd": 5.0, "tip": "0.7 秒內被打就擋下並反砍 10", "tip_en": "0.7 s: block a hit and cut back 10"},
    "spin": {"zh": "迴旋斬", "en": "SPIN", "cd": 7.0, "tip": "前後 1.2 格 9 傷害，蹲下躲", "tip_en": "hits front AND back 9, duck it"},
    "fireball": {"zh": "火球", "en": "FIRE", "cd": 4.0, "tip": "拋物線丟出，落地爆炸（周圍 1 格），8 傷害＋燒 2 秒", "tip_en": "lobbed: bursts where it lands, 8 + burns 2 s"},
    "aura": {"zh": "火焰護體", "en": "AURA", "cd": 7.0, "tip": "1.2 秒擋攻擊，砍你的人著火", "tip_en": "blocks 1.2 s, burns who cuts you"},
    "blaze": {"zh": "火海", "en": "BLAZE", "cd": 9.0, "tip": "身邊 2 格燒 2.5 秒，每 0.5 秒 -2", "tip_en": "floor burns 2 units, -2 / 0.5 s"},
    "icicle": {"zh": "冰刺", "en": "ICE", "cd": 3.5, "tip": "地上一路冒出冰刺 4.5 格，6 傷害＋冰凍 2 秒（跳過去躲）", "tip_en": "ice spikes burst along the floor, 6 + frozen (jump)"},
    "icewall": {"zh": "冰牆", "en": "WALL", "cd": 7.0, "tip": "面前冰牆 3 秒，擋招式和走路", "tip_en": "ice wall in front for 3 s"},
    "freeze": {"zh": "冰封大地", "en": "FREEZE", "cd": 8.0, "tip": "身邊 2 格 6 傷害＋冰凍 2.5 秒", "tip_en": "6 damage 2 units around + frozen"},
    "laser": {"zh": "雷射", "en": "LASER", "cd": 4.5, "tip": "先瞄準 0.35 秒（出現細線），再整條射穿 6 格，9 傷害", "tip_en": "aims 0.35 s (a thin line), then a 6-unit beam, 9"},
    "mirror": {"zh": "反射", "en": "MIRROR", "cd": 6.0, "tip": "1 秒內飛來的招式彈回去", "tip_en": "1 s: sends flying moves back"},
    "burst": {"zh": "能量爆發", "en": "BURST", "cd": 9.0, "tip": "0.6 秒後身邊 2 格爆炸 10", "tip_en": "0.6 s later explodes 2 units, 10"},
}
KNIFE_HEIGHT = CROUCH_H     # katana knives fly at head height: from 0.5 to 1.0 over the thrower's feet, so they hit
                            # the top half of a standing body and go over someone ducking (only 0.5 tall)
PROJECTILES = {     # the flying moves: damage, speed (units / s), how far, extras (height: flies this much higher)
    "wave": {"dmg": WAVE_DMG, "speed": WAVE_SPEED, "range": WAVE_RANGE},
    # each flies its OWN way (not just another colour):
    "knife": {"dmg": 4, "speed": 12.0, "range": 5.0, "count": 3, "fan": 1.6,       # KNIVES: 3 at once in a fan from the
              "height": KNIFE_HEIGHT, "size": 0.18},                             # head: up, straight, down (small)
    "fireball": {"dmg": 8, "speed": 6.0, "range": 7.0, "burn": True, "lob": 5.5,     # FIREBALL: thrown in an arc, bursts
                 "boom": 1.1},                                                   # where it lands (1.1 around: no ducking)
    "icicle": {"dmg": 6, "speed": 9.0, "range": 4.5, "slow": 2.0, "ground": True},  # ICE: spikes burst up out of the
                                                                                 # floor in a line (jump over them)
    "laser": {"dmg": 9, "speed": 0.0, "range": 6.0, "charge": 0.35, "beam": 0.15, "height": 0.25},  # LASER: aims
}                                                                     # 0.35 s (a thin line shows where), then hits all along it
FIREBALL_GRAVITY = 12.0     # the fireball's arc
ICE_SPIKE_H = 0.6           # the ice spikes: this tall (feet above them = jumped over)
PARRY_TIME = 0.7            # katana PARRY: hit within 0.7 s -> blocked, and you cut back at once ...
PARRY_DMG = 10              # ... for this much
SPIN_REACH = 1.2            # katana SPIN: hits this far past your body, in front AND behind ...
SPIN_DMG = 9                # ... (ducking dodges it, like a normal slash)
AURA_TIME = 1.2             # flame AURA: blocks everything this long; whoever slashes you catches fire
BLAZE_RANGE = 2.0           # flame BLAZE: the floor burns this far around you ...
BLAZE_TIME = 2.5            # ... this long ...
BLAZE_DMG = 2               # ... -2 ...
BLAZE_EVERY = 0.5           # ... every 0.5 s to anyone standing in it (jump over it)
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
MOVE_COLOURS = {"freeze": (255, 225, 160), "blaze": (30, 140, 255)}   # shock on the floor (others: team colour)


# ---------- the mage: five spells of its own on all five left-hand gestures (whatever the staff) ----------
MAGE_MOVES = {"wave": "meteor", "shield": "ward", "quake": "chain", "dash": "blink", "heal": "drain"}
MOVES.update({
    "meteor": {"zh": "隕石術", "en": "METEOR", "cd": 5.0, "tip": "0.9 秒後隕石砸在對手站的位置，8 傷害（走開就躲掉）",
               "tip_en": "0.9 s later a meteor hits where they stood, 8 (move away)"},
    "ward": {"zh": "魔力屏障", "en": "WARD", "cd": 9.0, "tip": "4 秒內吸收 15 點傷害",
             "tip_en": "4 s: soaks up 15 damage"},
    "chain": {"zh": "連鎖閃電", "en": "CHAIN", "cd": 7.0, "tip": "前方 1.2、2.4、3.6 格依序落雷，各 5 傷害（跳也躲不掉）",
              "tip_en": "lightning 1.2, 2.4, 3.6 ahead, 5 each (jumping won't help)"},
    "blink": {"zh": "閃現", "en": "BLINK", "cd": 3.0, "tip": "瞬間移動 3 格，可以穿過對手",
              "tip_en": "teleport 3 units, even past them"},
    "drain": {"zh": "生命吸取", "en": "DRAIN", "cd": 10.0, "tip": "3 格內吸對手 6 血補給自己",
              "tip_en": "within 3 units: take 6 HP from them"},
})
MOVES["dash"].update({"tip": "往那邊衝 5 格，衝的時候打不到你", "tip_en": "dash 5 units, nothing hits you"})
MOVES["heal"].update({"tip": "回復 15 HP", "tip_en": "get 15 HP back"})
METEOR_DELAY = 0.9          # mage METEOR: lands this long after it is cast ...
METEOR_R = 0.7              # ... this wide around where they stood (plus half a body) ...
METEOR_DMG = 8              # ... for this much (x the mage's ranged 1.4)
WARD_TIME, WARD_HP = 4.0, 15    # mage WARD: soaks up this much damage for this long
CHAIN_STEPS = (1.2, 2.4, 3.6)   # mage CHAIN: lightning this far ahead ...
CHAIN_FIRST, CHAIN_GAP = 0.25, 0.2   # ... the first after 0.25 s, then every 0.2 s ...
CHAIN_R, CHAIN_DMG = 0.5, 5     # ... hitting this close (any height) for this much
BLINK_DIST = 3.0            # mage BLINK: teleport this far
FOLLOW_STUCK = 0.6          # hand-follow walking: more than this short of the DASH / BLINK spot = blocked there
DRAIN_RANGE, DRAIN_DMG = 3.0, 6     # mage DRAIN: from this close, take this much HP


# ---------- the ninja, samurai and heavy: five skills of their own too (the knight: the weapon's moves) ----------
MOVES.update({
    "decoy": {"zh": "替身術", "en": "DECOY", "cd": 8.0, "tip": "2.5 秒內被打到：換成木頭，你閃到對手背後",
              "tip_en": "2.5 s: a hit only hits a log; you appear behind them"},
    "smoke": {"zh": "煙霧彈", "en": "SMOKE", "cd": 9.0, "tip": "身邊 1.6 格煙霧 3 秒，對手在裡面走路變一半慢",
              "tip_en": "smoke 1.6 around you for 3 s: they walk at half speed in it"},
    "haste": {"zh": "疾走", "en": "HASTE", "cd": 12.0, "tip": "5 秒內走路快 1.6 倍", "tip_en": "walk x1.6 for 5 s"},
    "iaido": {"zh": "居合斬", "en": "IAIDO", "cd": 6.0, "tip": "瞬間往前斬 2.5 格，路上的對手 12 傷害",
              "tip_en": "flash 2.5 units ahead, cutting who's in the way for 12"},
    "counter": {"zh": "心眼", "en": "COUNTR", "cd": 7.0, "tip": "1 秒內被打：完全不痛，反砍 10",
                "tip_en": "1 s: a hit does nothing and you cut back 10"},
})
MOVES.update({
    "hook": {"zh": "鎖鏈鉤", "en": "HOOK", "cd": 6.0, "tip": "4.5 格內把對手拉到面前，3 傷害＋定住 0.3 秒",
             "tip_en": "pulls them right in front of you (4.5 range), 3 + held 0.3 s"},
    "shadow": {"zh": "影步", "en": "SHADOW", "cd": 4.0, "tip": "瞬間繞到對手背後", "tip_en": "appear right behind them"},
    "break": {"zh": "破甲斬", "en": "BREAK", "cd": 6.0, "tip": "前方 1.4 格重劈 15，護盾擋不住還會被打破",
              "tip_en": "heavy cut 1.4 ahead, 15: shields can't stop it, they break"},
    "sheathe": {"zh": "納刀", "en": "SHEATH", "cd": 6.0, "tip": "收刀蓄力 0.8 秒不能動，下一刀傷害 ×2",
                "tip_en": "sheathe 0.8 s (can't move): the next cut x2"},
    "focus": {"zh": "鬥氣", "en": "FOCUS", "cd": 12.0, "tip": "6 秒內刀的傷害 ×1.3", "tip_en": "cuts x1.3 for 6 s"},
    "shove": {"zh": "震掌", "en": "SHOVE", "cd": 5.0, "tip": "前方 1.8 格一掌把對手打飛 3.5 格，6 傷害",
              "tip_en": "palm blast 1.8 ahead: knocks them 3.5 away, 6"},
    "thorns": {"zh": "尖刺甲", "en": "THORNS", "cd": 9.0, "tip": "3.5 秒內被砍只痛一半，砍你的人反受 6 並被彈開",
               "tip_en": "3.5 s: cuts do half, and who cuts you takes 6 and bounces off"},
    "launch": {"zh": "地裂衝", "en": "LAUNCH", "cd": 8.0, "tip": "3.5 格內地上的對手被石柱頂飛，7 傷害＋1 秒不能動（跳起來躲）",
               "tip_en": "a rock pillar throws them up (3.5, on the ground): 7, held 1 s (jump it)"},
    "throw": {"zh": "過肩摔", "en": "THROW", "cd": 5.0, "tip": "抓住 1.3 格內的對手往那邊摔 3 格，12 傷害（護盾擋不住）",
              "tip_en": "grab them (1.3) and throw them 3 that way: 12, shields don't help"},
    "giant": {"zh": "巨人化", "en": "GIANT", "cd": 14.0, "tip": "5 秒內身體變大，受到的傷害只剩 6 成",
              "tip_en": "5 s: you grow, damage to you x0.6"},
})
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
# each class fires its five skills with its own left-hand gestures: (hand shape, motion)
# shapes: open (palm), fist, point (only the index finger up), v (index + middle up)
# motions: fwd (pushed toward the enemy), back (pulled back toward you), side (swiped left or right: that way),
#          up (raised), down (slammed down)
_KNIGHT_GESTURES = {"wave": ("open", "fwd"), "shield": ("fist", "up"), "quake": ("fist", "down"),
                    "dash": ("fist", "side"), "heal": ("open", "up")}
CLASS_GESTURES = {c: _KNIGHT_GESTURES for c in ("knight", "ninja", "samurai", "heavy", "mage")}   # the same hand moves
USE_SIGNS = False           # ☝ / ✌ left-hand signs (not used now: every class uses the same five gestures)
SHAPE_NAMES = {"open": ("張開", "open hand"), "fist": ("握拳", "fist"), "point": ("只伸食指", "index finger up"),
               "v": ("比 YA（食指＋中指）", "V sign")}
MOTION_NAMES = {"fwd": ("往對手推", "pushed toward them"), "back": ("往自己拉回", "pulled back to you"),
                "side": ("往左或往右快揮", "swiped left / right"), "up": ("往上舉", "raised up"), "down": ("往下砸", "slammed down")}


SHAPE_SHORT = {"open": "張開", "fist": "握拳", "point": "食指", "v": "比YA"}
MOTION_SHORT = {"fwd": "推", "back": "拉回", "side": "左右揮", "up": "舉", "down": "砸"}


def gesture_of(cls, slot):
    return CLASS_GESTURES.get(cls, CLASS_GESTURES["knight"])[slot]


def gesture_name(cls, slot, zh=True, short=False):
    """How to fire this skill, in words: 'left hand ✌ V sign, raised up'."""
    shape, motion = gesture_of(cls, slot)
    if zh:
        return f"{SHAPE_SHORT[shape]}{MOTION_SHORT[motion]}" if short else \
            f"左手{SHAPE_NAMES[shape][0]}{MOTION_NAMES[motion][0]}"
    return f"{SHAPE_NAMES[shape][1]} {MOTION_NAMES[motion][1]}" if short else \
        f"Left {SHAPE_NAMES[shape][1]}, {MOTION_NAMES[motion][1]}"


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


def move_of(p, slot):
    """What this player's WAVE / SHIELD / QUAKE gesture does with their weapon (DASH / HEAL: the same for all).
    The ninja, samurai, heavy and mage have five skills of their own instead (CLASS_MOVES)."""
    cls = getattr(p, "cls", "knight")
    if cls in CLASS_MOVES:
        return CLASS_MOVES[cls].get(slot, slot)
    return WEAPON_MOVES.get(getattr(p, "weapon", "longsword"), WEAPON_MOVES["longsword"]).get(slot, slot)


def skill_cooldown(p, slot):
    return MOVES[move_of(p, slot)]["cd"]


def skill_label(p, slot):
    """The name on the HUD for this player's skill slot (WAVE / FIRE / LASER ...)."""
    return MOVES[move_of(p, slot)]["en"]


# ====================================================================================================
# 一、手勢對應哪個技能格
# ====================================================================================================

ARM_SKILLS = ("wave", "dash")   # the skills the arms can do (the HUD shows these): ranged (flick up), dash (fold left)
FOLD_SLOT = {"knight": "shield", "ninja": "shield", "mage": "shield", "samurai": "dash", "heavy": "dash"}
                                # the fold's skill: not a dash for everyone - the knight's weapon guard (shield / parry /
                                # flame aura / ice wall / mirror), the ninja's decoy log, the mage's ward; the samurai's
                                # knives, the heavy's grab-and-throw


def arm_slots(p_or_cls):
    """The two arm skills' slots for this player (or class): (flick up, fold left)."""
    cls = p_or_cls if isinstance(p_or_cls, str) else getattr(p_or_cls, "cls", "knight")
    return ("wave", FOLD_SLOT.get(cls, "dash"))


# ====================================================================================================
# 二、ArmControl.update 裡右手的部分（原本在 class ArmControl 的 update() 裡面，所以有縮排）
# ====================================================================================================

        # ---- RIGHT arm: the sword and all the skills ----
        if R is not None:
            ys, xs = window(4, a["slash_look"]), window(3, a["slash_look"])
            top = max(ys) if ys else R[1]
            drop = top - R[1]
            right_by = R[0] - min(xs) if xs else 0.0
            left_by = max(xs) - R[0] if xs else 0.0
            side = right_by if right_by >= left_by else -left_by
            up, up_speed = rise_of(4, a["slash_look"])
            want = []
            st = getattr(self, "steady", 0.0)                            # 防手抖: a shaking hand is no swing -
            if st > 0:                                                   # bigger moves, in one clean direction
                drop -= a["shake_more"] * st
                side = math.copysign(max(0.0, abs(side) - a["shake_more"] * st), side)
                if straightness(a["slash_look"] + 0.1) < min(0.85, a["shake_straight"] + 0.03 * st):
                    drop, side = 0.0, 0.0
                Rc = getattr(self, "r_calm", None)                       # arm held out flat: a real swing is big
                if Rc is not None and Rc[0] >= a["flat_out"] * 0.8 and abs(Rc[1]) <= a["flat_level"] + 0.1:
                    drop -= a["flat_swing"]
                    side = math.copysign(max(0.0, abs(side) - a["flat_swing"]), side)
            if top >= a["slash_from"] and drop >= a["slash_drop"] / sens and -self.rvy >= a["slash_vmin"] / sens:
                E = getattr(self, "re", None)                            # the elbow held up and out, only the forearm
                hook = (a["hook_on"] and E is not None and E[0] >= a["hook_elbow_out"] / sens and E[1] >= a["hook_elbow_up"]
                        and abs(getattr(self, "revy", 0.0)) < a["hook_elbow_still"] * abs(self.rvy))   # down: a HOOK
                want.append((drop * sens / a["slash_drop"], "hook" if hook else "down"))
            if top >= a["slash_side_from"] and abs(side) >= a["slash_side"] / sens and abs(self.rvx) >= a["slash_side_vmin"] / sens:
                way = "right" if side > 0 and self.rvx > 0 else "left" if side < 0 and self.rvx < 0 else None
                E = getattr(self, "re", None)                            # the elbow held out, only the forearm turning:
                if (way and E is not None and E[0] >= a["fold_elbow"] / sens     # folding (or unfolding), not a slash
                        and abs(getattr(self, "revx", 0.0)) < a["fold_elbow_still"] * abs(self.rvx)):
                    way = None
                if way:
                    want.append((abs(side) * sens / a["slash_side"], way))
            if up < a["wave_rise"] * 0.5 / sens:
                self.wave_armed = True                                   # (the flick is over: can do it again)
            if (up >= a["wave_rise"] / sens and up_speed >= a["wave_vmin"] / sens and R[1] >= a["wave_top"]
                    and now - self.last_chop >= a["wave_after_chop"] and self.wave_armed):
                want.append((up * sens / a["wave_rise"], "wave"))
            kind = max(want)[1] if want else None
            back = {"right": "left", "left": "right"}.get(self.last_kind)
            if kind is not None and kind == back and now - self.last_slash < a["slash_return"]:
                kind = None                                              # (the hand coming back after a side slash)
            if abs(self.rvy) < a["slash_vmin"] * 0.3 / sens and abs(self.rvx) < a["slash_side_vmin"] * 0.3 / sens:
                self.r_armed = True
            if kind is not None and self.r_armed and kind == self.r_kind:
                self.r_count += 1
            else:
                self.r_count = 1 if (kind is not None and self.r_armed) else 0
            self.r_kind = kind
            if self.r_count >= a["slash_frames"]:
                if kind == "wave":
                    self._event("wave", 0, now)
                    self.quake_armed = self.wave_armed = False           # (the hand up after a wave: not a quake)
                elif kind == "hook":                                     # the forearm hooked down: the QUAKE slot
                    self._event("quake", 0, now)
                    self.last_chop = now
                else:
                    self._event("slash", kind, now)
                    self.last_slash, self.last_kind = now, kind
                    self.dash_after_slash = True                         # (a slash's arm stays out: not a dash yet)
                    if kind == "down":
                        self.last_chop = now
                self.r_armed, self.r_count = False, 0
            # held poses (the hand kept still): over the head = QUAKE; straight out to a side = DASH that way
            still = math.hypot(self.rvx, self.rvy) <= a["hold_still"] / sens
            over = R[1] >= a["quake_up"] / sens
            if R[1] < a["quake_up"] * 0.5:
                self.quake_armed = True                                  # (brought down: can do it again)
            if over and still and self.quake_armed and a["quake_pose"]:
                self.quake_since = self.quake_since if self.quake_since is not None else now
                if now - self.quake_since >= a["quake_hold"]:
                    self._event("quake", 0, now)
                    self.quake_armed, self.quake_since = False, None
            else:
                self.quake_since = None
            E = getattr(self, "re", None)                                # FLAT: the arm held out flat to the right
            st = self.steady                                             # (防手抖: a calmer hand, more leeway)
            kk = min(0.9, a["smooth"] + 0.05 * st)
            Rs = getattr(self, "r_calm", None)
            Rs = R if Rs is None else (kk * Rs[0] + (1 - kk) * R[0], kk * Rs[1] + (1 - kk) * R[1])
            self.r_calm = Rs
            calm = still or math.hypot(self.rvx, self.rvy) <= a["hold_still"] * (1.0 + 0.25 * st) / sens
            after = getattr(self, "dash_after_slash", False)            # (just slashed: only a really straight arm)
            flat = (a["flat_on"] and Rs[0] >= (a["dash_out_slash"] if after else a["flat_out"]) / sens
                    and abs(Rs[1]) <= a["flat_level"] + 0.04 * st and (E is None or Rs[0] - E[0] >= a["flat_fore"])
                    and R[0] >= a["flat_out"] * 0.75 / sens and abs(R[1]) <= a["flat_level"] + 0.3)   # (the hand IS there now)
            if Rs[0] < a["flat_out"] * 0.5:
                self.flat_armed = True                                   # (brought back in: can do it again)
            if flat and calm and getattr(self, "flat_armed", True):
                self.flat_since = getattr(self, "flat_since", None) or now
                self.flat_seen = now
                if now - self.flat_since >= a["flat_hold"]:
                    self._event("quake", 0, now)
                    self.flat_armed, self.flat_since = False, None
            elif now - getattr(self, "flat_seen", -10.0) > 0.03 * st:    # (a wobble shorter than this: keep counting)
                self.flat_since = None
            way = 0
            out_need = (a["dash_out_slash"] if after else a["dash_out"]) / sens
            across_need = (a["dash_across_slash"] if after else a["dash_across"]) / sens
            if abs(R[1]) <= a["dash_level"]:
                if R[0] >= out_need:
                    way = 1                                              # out to the right
                elif R[0] <= -across_need:
                    way = -1                                             # across the chest, to the left shoulder
            if way == 0 and abs(R[0]) < a["dash_out"] * 0.5:
                self.dash_armed = True                                   # (brought back in: can do it again)
                self.dash_after_slash = False
            if way and still and self.dash_armed and a["dash_pose"]:
                if self.dash_since is None or self.dash_way != way:
                    self.dash_since, self.dash_way = now, way
                if now - self.dash_since >= a["dash_hold"]:
                    self._event("dash", way, now)
                    self.dash_armed, self.dash_since = False, None
                    self.dash_after_slash = False
            else:
                self.dash_since = None
            E = getattr(self, "re", None)                                # FOLD: elbow out right, forearm folded left
            folded = (E is not None and E[0] >= a["fold_elbow"] / sens and E[0] - R[0] >= a["fold_in"] / sens
                      and abs(R[1] - E[1]) <= a["fold_level"] and R[1] >= a["fold_low"] and E[1] >= a["fold_low"])
            if E is None or E[0] - R[0] < a["fold_back"]:
                self.fold_armed = True                                   # (unfolded: can do it again)
            if folded and getattr(self, "fold_armed", True):
                self.fold_since = getattr(self, "fold_since", None) or now
                if now - self.fold_since >= a["fold_hold"]:
                    self._event("fold", 0, now)
                    self.fold_armed, self.fold_since = False, None
            else:
                self.fold_since = None
            self.info.update(drop=drop, side=side, up=up, rx=R[0], ry=R[1])
        return self.output(now)


# ====================================================================================================
# 三、Game 類別裡的技能（原本是 class Game 裡面的方法，所以有縮排）
# ====================================================================================================

class Game:   # (只列出跟技能有關的方法)

    def arm_move(self, p, move, arg, now):
        """One arm move: "jump", "slash" (arg "down" / "right" / "left"), "wave", "quake", "dash" (arg +1 / -1),
        "fold" (the right forearm folded left: the knives, thrown the way you face)."""
        if self.winner is not None:
            return
        if move == "jump":
            jumped = False
            side = self.wall_side(p)
            if side and now - getattr(p, "wall_jump_at", -10.0) >= WALL_JUMP_GAP and not p.slam:   # WALL JUMP
                p.jump_vy = JUMP_RISE_SPEED
                p.air_jump_at = p.wall_jump_at = now
                p.air_jumps = AIR_JUMPS                                  # (the double jump is back)
                p.leap_dir, p.leap_at, p.leap_speed = -side, now, WALL_LEAP_SPEED
                p.facing = p.face_dir = -side
                p.face_until = now + 0.3
                p.action = ("WALL JUMP", now)
                return
            if p.on_ground:
                p.jump_vy = JUMP_RISE_SPEED
                p.jump_at = now
                p.action = ("JUMP", now)
                jumped = True
            elif p.air_jumps > 0 and not p.slam:                         # in the air: the double jump
                p.jump_vy = JUMP_RISE_SPEED
                p.air_jump_at = now
                p.action = ("DOUBLE JUMP" if p.air_jumps == AIR_JUMPS else "TRIPLE JUMP", now)
                p.air_jumps -= 1
                jumped = True
            if jumped and (arg or p.action[0] == "JUMP"):              # (a straight double jump keeps any carry)
                p.leap_dir = 1 if arg and arg > 0 else -1 if arg and arg < 0 else 0   # up-right / up-left: a leap
                p.leap_at, p.leap_speed = now, LEAP_SPEED
        elif move == "leap":                                             # the jump flick turned out slanted
            if now - getattr(p, "leap_at", -10.0) < 0.35 and not getattr(p, "leap_dir", 0):
                p.leap_dir = 1 if arg > 0 else -1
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
            if move_of(p, "dash") in PROJECTILES:                        # (knives: the fold throws them, not this)
                return
            self.use_skill(p, "dash", 1 if arg > 0 else -1, now)
        elif move == "fold":                                             # right forearm folded left: the arm skill
            slot = arm_slots(p)[1]
            if slot != "dash":                                           # (a guard: the weapon's / decoy / ward)
                self.use_skill(p, slot, p.facing, now)
                return
            if move_of(p, "dash") in PROJECTILES:
                self.use_skill(p, "dash", p.facing, now)                 # (knives: at the one you face)
            else:
                v = getattr(p, "arm_v", 0.0)                             # (a dash: the way you walk; standing: forward)
                self.use_skill(p, "dash", (1 if v > 0 else -1) if abs(v) > 0.05 else p.facing, now)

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
            if entry[3] in ("point", "v"):
                return entry[3]
            for sign in ("point", "v"):                     # a sign seen in a good part of the move
                if shapes.count(sign) >= max(1, 0.3 * len(shapes)):
                    return sign
            if entry[3] == "fist" or ("fist" in shapes and "open" not in shapes):
                return "fist"
            return "open"

        table = CLASS_GESTURES.get(getattr(p, "cls", "knight"), CLASS_GESTURES["knight"])

        def slot_for(shape, motions):                       # which skill (if any) is this shape + motion
            for sl, (sh, mo) in table.items():
                if sh == shape and mo in motions:
                    return sl
            return None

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
            if max(to_right, to_left) > 1.5 * abs(w[1] - start[2]) * sens:   # (knight: fist = dash, open = wave)
                skill = slot_for(shape_at(start), ("side", "fwd" if direction == p.facing else "back"))
        rise, fall = (low_y - w[1]) * sens, (w[1] - high_y) * sens
        if skill is None and rise >= SKILL_RAISE_Y:         # raised up (knight: fist = shield, open = heal)
            start = [e for e in hist if e[2] >= low_y - 0.015][-1]
            if rise > abs(w[0] - start[1]) * sens:
                skill = slot_for(shape_at(start), ("up",))
        if skill is None and fall >= SKILL_RAISE_Y:         # slammed down (knight: fist = ground quake)
            start = [e for e in hist if e[2] <= high_y + 0.015][-1]
            if fall > abs(w[0] - start[1]) * sens:
                skill = slot_for(shape_at(start), ("down",))
        if skill is None:
            return
        while len(hist) > 1:                                # used up: the next move starts from where the hand is now
            hist.popleft()
        motion = table[skill][1]
        axis = "side" if motion in ("side", "fwd", "back") else "updown"
        way = direction if axis == "side" else (+1 if motion == "down" else -1)
        last_t, last_axis, last_way = p.left_move
        if now - last_t < RETURN_WINDOW and last_axis == axis and last_way == -way:
            return                                          # the hand coming back after the last skill move
        p.left_move = (now, axis, way)
        if axis == "updown":                                # up / down: is the left hand just following the right?
            mh = p.hands["main"].pos_hist
            ys = [e[2] for e in mh]
            right_up = len(ys) > 1 and max(ys) - ys[-1] >= 0.04
            right_down = len(ys) > 1 and ys[-1] - min(ys) >= 0.04
            followed = now - p.main_move_at < BOTH_HANDS_WINDOW and p.main_move_dir == way   # quake = down (+1)
            if followed or (right_down if way > 0 else right_up):
                return                                      # both hands moved the same way: only the jump / duck counts
        self.use_skill(p, skill, direction, now)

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
                    self.hit(p, opp, HOOK_DMG, now, push=False, how="ranged", fx="hook")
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
                self.hit(p, opp, BREAK_DMG, now, fx="smash")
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
                    self.hit(p, opp, SHOVE_DMG, now, push=False, fx="shove")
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
                        self.hit(p, opp, LAUNCH_DMG, now, push=False, fx="launch")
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
                    self.hit(p, opp, THROW_DMG, now, push=False, fx="throw")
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
                    self.hit(p, opp, IAIDO_DMG, now, fx="iaido")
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
                    self.hit(p, opp, DRAIN_DMG, now, push=False, how="tick", fx="drain")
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
                            self.hit(p, opp, dmg, now, push=sp["kind"] == "meteor", how="ranged", fx=sp["kind"])
                if sp["kind"] == "meteor":
                    p.quake_fx = now                                     # (a thud: shakes the screen, a sound)
            if now < sp["at"] + 0.45:
                keep.append(sp)
        self.spells = keep

    def fire_projectile(self, p, move, now):
        """WAVE gesture: the weapon's flying move (sword wave, throwing knives, fireball, icicle, laser).
        It flies at your height: fired from the ground jump over it, fired from the air duck under it.
        (Katana knives fly at your HEAD: duck under them.)"""
        spec = PROJECTILES.get(move, PROJECTILES["wave"])
        air = p.jump_offset >= WAVE_DODGE_HEIGHT
        x = p.x + p.facing * 0.6
        n = spec.get("count", 1)
        for k in range(n):
            wv = {"owner": p.pid, "x": x, "x0": x, "dir": p.facing, "born": now, "passed": False,
                  "h": round(p.jump_offset + spec.get("height", 0.0), 4), "air": air, "level": round(p.ground, 4),
                  "kind": move, "start": now + k * spec.get("every", 0.0)}
            if spec.get("fan"):                                          # knives: one up, one straight, one down
                wv["vy"] = spec["fan"] * (k - (n - 1) / 2)
            if spec.get("lob"):                                          # fireball: thrown up in an arc from the chest
                wv["vy"], wv["h"] = spec["lob"], round(p.jump_offset + 0.35, 4)
            if spec.get("ground"):                                       # ice: along the floor under you
                wv["h"], wv["air"] = 0.0, False
            self.waves.append(wv)
        self.float_text(p, ("AIR " if air else "") + MOVES[move]["en"] + "!", p.accent, now)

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

    def _strike(self, wv, spec, target, now):
        """A flying move reached target: the mirror, a defence, or the hit. True = it hit (or was used up)."""
        owner = self.players[wv["owner"]]
        if self.winner is not None:
            return False
        why = self.defends(target, "burst" if spec.get("lob") else "wave", now)
        if why:
            self.float_text(target, why, (230, 230, 230), now)
            return False
        self.hit(owner, target, spec["dmg"], now, how="ranged", fx=wv.get("kind", "wave"))
        if spec.get("burn"):
            self.apply_burn(owner, target, now)
        if spec.get("slow"):
            self.apply_slow(target, spec["slow"], now)
        return True

    def update_laser(self, wv, spec, now):
        """LASER: a thin aiming line for spec charge s, then the beam: everything along it at that height is hit
        (stone / ice stop it; the mirror blocks it). Kept a moment to be drawn."""
        fire = wv["born"] + spec["charge"]
        if now < fire:
            return True
        if not wv.get("fired"):
            wv["fired"] = now
            lo, hi = wv.get("level", 0.0) + wv.get("h", 0.0), wv.get("level", 0.0) + wv.get("h", 0.0) + 0.35
            end = wv["x0"] + wv["dir"] * spec["range"]
            for t in self.terrain:                                       # the beam stops at stone / ice
                if t["kind"] in ("lava", "platform") or t["top"] <= lo or t["bottom"] >= hi:
                    continue
                edge = t["x0"] if wv["dir"] > 0 else t["x1"]
                if (edge - wv["x0"]) * wv["dir"] > 0 and (edge - end) * wv["dir"] < 0:
                    end = edge
            wv["x"] = end
            target = self.players[3 - wv["owner"]]
            feet = target.ground + target.jump_offset
            a, b = sorted((wv["x0"], end))
            if (a - PLAYER_W / 2 <= target.x <= b + PLAYER_W / 2 and feet < hi and feet + target.body_h > lo):
                if now < target.mirror_until:
                    self.float_text(target, "BLOCK!", target.accent, now)
                else:
                    self._strike(wv, spec, target, now)
        return now - wv["fired"] < spec["beam"]

    def update_fireball(self, wv, spec, now, dt):
        """FIREBALL: flies in an arc; bursts where it lands (or on a body, or a wall): everyone within spec boom
        is hit - ducking doesn't help, only being away (or on another level)."""
        y_old = wv.get("level", 0.0) + wv["h"]
        wv["x"] += wv["dir"] * spec["speed"] * dt
        wv["vy"] -= FIREBALL_GRAVITY * dt
        wv["h"] = round(wv["h"] + wv["vy"] * dt, 4)
        y = wv.get("level", 0.0) + wv["h"]
        target = self.players[3 - wv["owner"]]
        feet = target.ground + target.jump_offset
        floor = max([0.0] + [s["top"] for s in self.terrain if s["kind"] != "lava" and s["x0"] <= wv["x"] <= s["x1"]
                             and s["top"] <= y_old + 0.05])             # (the surface under it: it lands on top)
        if wv["vy"] > 0:
            floor = -1.0                                                 # (going up: it passes up through platforms)
        touch = abs(target.x - wv["x"]) < PLAYER_W / 2 + 0.15 and feet - 0.15 < y < feet + target.body_h + 0.15
        wall = any(s["kind"] not in ("lava", "platform") and s["x0"] <= wv["x"] <= s["x1"] and s["bottom"] < y < s["top"]
                   for s in self.terrain)
        if not (touch or wall or y <= floor or not (0.0 <= wv["x"] <= MAP_W)):
            return now - wv["born"] < 4.0
        y = max(y, floor)
        if now < target.mirror_until and touch:                          # the mirror sends it back up
            wv["dir"], wv["owner"], wv["vy"] = -wv["dir"], target.pid, spec["lob"] * 0.7
            self.float_text(target, "REFLECT!", target.accent, now)
            return True
        r = spec["boom"]
        near = abs(target.x - wv["x"]) <= r + PLAYER_W / 2 and feet - 0.3 <= y <= feet + target.body_h + r * 0.6
        if near:
            self._strike(wv, spec, target, now)
        self.waves_new.append({"owner": wv["owner"], "x": wv["x"], "x0": wv["x"], "dir": wv["dir"], "born": now,
                               "passed": True, "h": round(y - wv.get("level", 0.0), 4), "level": wv.get("level", 0.0),
                               "kind": "boom", "air": False})
        return False

    def update_ice_spikes(self, wv, spec, now, dt):
        """ICE: the front of a line of spikes runs along the floor (where it was cast); a body standing on that
        floor where the spikes burst up is hit - jump over them. A step or wall in the way stops them."""
        x_old = wv["x"]
        wv["x"] += wv["dir"] * spec["speed"] * dt
        end = wv["x0"] + wv["dir"] * spec["range"]
        level = wv.get("level", 0.0)
        if any(t["kind"] not in ("lava", "platform") and t["x0"] <= wv["x"] <= t["x1"] and t["top"] > level + 0.05
               for t in self.terrain) or not (0.0 <= wv["x"] <= MAP_W):
            wv["stop"] = wv.get("stop", now)
        if (wv["x"] - end) * wv["dir"] >= 0:
            wv["x"] = end
            wv["stop"] = wv.get("stop", now)
        if wv.get("stop"):
            wv["x"] = x_old if wv["stop"] == now else wv["x"]
            return now - wv["stop"] < 0.4                                # (the last spikes sink back)
        target = self.players[3 - wv["owner"]]
        lo, hi = min(x_old, wv["x"]), max(x_old, wv["x"])
        if not wv["passed"] and lo <= target.x + PLAYER_W / 2 and hi >= target.x - PLAYER_W / 2:
            feet = target.ground + target.jump_offset
            if abs(target.ground - level) < 0.05 and feet < level + ICE_SPIKE_H:
                if self._strike(wv, spec, target, now):
                    wv["passed"] = True
            elif target.jump_offset > 0 and abs(target.ground - level) < 0.05:
                self.float_text(target, "JUMP!", (230, 230, 230), now)
                wv["passed"] = True
        return True

    def update_waves(self, now, dt):
        alive = []
        self.waves_new = []                                              # (fireball bursts made this frame)
        for wv in self.waves:
            if now < wv.get("start", 0.0):                               # (knives 2 and 3: not thrown yet)
                alive.append(wv)
                continue
            spec = PROJECTILES.get(wv.get("kind", "wave"), PROJECTILES["wave"])
            kind = wv.get("kind", "wave")
            if kind == "boom":                                           # (a fireball's burst: only drawn, a moment)
                if now - wv["born"] < 0.45:
                    alive.append(wv)
                continue
            if spec.get("charge"):                                       # LASER: aim, then the beam
                if self.update_laser(wv, spec, now):
                    alive.append(wv)
                continue
            if spec.get("lob"):                                          # FIREBALL: an arc, then a burst
                if self.update_fireball(wv, spec, now, dt):
                    alive.append(wv)
                continue
            if spec.get("ground"):                                       # ICE: spikes running along the floor
                if self.update_ice_spikes(wv, spec, now, dt):
                    alive.append(wv)
                continue
            if "vy" in wv:                                               # (knives in a fan: up / straight / down)
                wv["h"] = round(wv["h"] + wv["vy"] * dt, 4)
                if wv["h"] < -0.05 or wv["h"] > MAP_H:
                    continue                                             # (into the floor / out of sight)
            x_old = wv["x"]
            wv["x"] += wv["dir"] * spec["speed"] * dt
            end = wv.setdefault("x0", x_old) + wv["dir"] * spec["range"]
            if (wv["x"] - end) * wv["dir"] >= 0:                         # flew its whole range: last frame
                wv["x"] = end
                wv["done"] = True
            level = wv.get("level", 0.0)
            w_lo = level + wv.get("h", 0.0)                              # the wave: from w_lo up to w_hi (0.5 tall)
            w_hi = w_lo + spec.get("size", WAVE_H)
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
                    self.hit(owner, target, spec["dmg"], now, how="ranged", fx=wv.get("kind", "wave"))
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
                        and a.get("kind", "wave") in ("wave", "knife") and b.get("kind", "wave") in ("wave", "knife") \
                        and abs(a.get("level", 0.0) + a.get("h", 0.0) - b.get("level", 0.0) - b.get("h", 0.0)) < WAVE_H \
                        and (a["x"] - b["x"]) * a["dir"] >= -0.15:
                    a["gone"] = b["gone"] = True
                    self.floaters.append({"text": "CLASH!", "x": (a["x"] + b["x"]) / 2, "y": a.get("level", 0.0) + 1.3, "t": now,
                                          "color": (255, 255, 255)})
        self.waves = [wv for wv in alive if not wv.get("gone")] + self.waves_new


# ====================================================================================================
# 四、技能的畫法
# ====================================================================================================




def draw_knife(frame, cx, cy, d, U, fs, accent, outline=(40, 36, 48)):
    """A throwing knife (kunai) flying point first: steel leaf blade, wrapped grip, ring at the end, a streak behind.
    (cx, cy) = the middle of the knife, d = +1 flying right / -1 left."""
    k = 1.15 * U

    def at(x, y):
        return (int(cx + d * x * k), int(cy + y * k))
    for i, (a, b) in enumerate(((0.75, 0.30), (0.62, 0.30), (0.48, 0.30))):      # speed streak (the owner's colour)
        y = (i - 1) * 0.035
        cv2.line(frame, at(-a, y), at(-b, y), tuple(int(c * (0.35 + 0.2 * i)) for c in accent),
                 max(1, int(2 * fs)), cv2.LINE_AA)
    cv2.line(frame, at(-0.05, 0), at(-0.22, 0), outline, max(3, int(0.075 * k)), cv2.LINE_AA)   # grip
    for x in (-0.09, -0.14, -0.19):                                                 # wrapping
        cv2.line(frame, at(x - 0.015, -0.03), at(x + 0.015, 0.03), accent, max(1, int(2 * fs)), cv2.LINE_AA)
    cv2.circle(frame, at(-0.265, 0), max(2, int(0.045 * k)), (205, 210, 220), max(1, int(2 * fs)), cv2.LINE_AA)  # ring
    blade = np.array([at(0.33, 0), at(0.08, -0.085), at(-0.04, -0.03), at(-0.04, 0.03), at(0.08, 0.085)], np.int32)
    cv2.fillPoly(frame, [blade], (205, 210, 220), cv2.LINE_AA)                     # steel
    cv2.polylines(frame, [blade], True, outline, max(1, int(1.5 * fs)), cv2.LINE_AA)
    cv2.line(frame, at(-0.02, 0), at(0.29, 0), (255, 255, 255), max(1, int(1.5 * fs)), cv2.LINE_AA)   # the edge shining


def draw_special_projectile(frame, game, wv, now):
    """The flying moves that don't just fly: a fireball's BURST, the ICE spikes along the floor, the LASER (its thin
    aiming line, then the beam)."""
    U, sx, sy = game.U, game.sx, game.sy
    aa = cv2.LINE_AA
    kind, d = wv["kind"], wv["dir"]
    level = wv.get("level", 0.0)
    col = game.players[wv["owner"]].accent
    if kind == "boom":                                                   # a ball of fire swelling and fading
        a = min(1.0, (now - wv["born"]) / 0.45)
        cx, cy = sx(wv["x"]), sy(level + wv.get("h", 0.0) + 0.3)
        if have_fx_tex():                                                # (pictures: fire, a flash, smoke rising)
            R = PROJECTILES["fireball"]["boom"] * U
            draw_tex(frame, "smoke_09", cx, cy - int(a * 0.5 * U), R * (1.2 + 1.2 * a), (50, 50, 60), 0.6 * (1 - a), mode="over")
            draw_tex(frame, "fire_01", cx, cy, R * (1.0 + 1.4 * a), (30, 120, 255), 1.0 - a, rot=a * 90)
            draw_tex(frame, "fire_02", cx, cy, R * (0.8 + 1.0 * a), (60, 200, 255), 1.0 - a, rot=-a * 120)
            draw_tex(frame, "flare_01", cx, cy, R * 2.5 * (1 - a * 0.5), (160, 235, 255), max(0.0, 1 - 2 * a))
            return
        r = int(PROJECTILES["fireball"]["boom"] * U * (0.35 + 0.75 * (1 - (1 - a) ** 3)))
        got = _fx_layer(frame, [(cx - r, cy - r), (cx + r, cy + r)], 0.2 * U)
        if got is not None:
            layer, x0, y0 = got
            fade = 1.0 - a
            c = (cx - x0, cy - y0)
            cv2.circle(layer, c, r, (0, int(70 * fade), int(200 * fade)), -1, aa)
            cv2.circle(layer, c, int(r * 0.7), (int(30 * fade), int(150 * fade), int(255 * fade)), -1, aa)
            cv2.circle(layer, c, int(r * 0.4 * fade + 1), (int(170 * fade), int(240 * fade), int(255 * fade)), -1, aa)
            cv2.ellipse(layer, (c[0], c[1] + int(0.3 * U)), (int(r * 1.2), max(1, int(r * 0.22))), 0, 0, 360,
                        (int(40 * fade), int(160 * fade), int(255 * fade)), max(1, int(0.05 * U)), aa)
            _fx_add(frame, layer, x0, y0, blur=max(3, int(0.15 * U)))
        rnd = random.Random(int(wv["x"] * 1000))
        for k in range(10):                                              # flying embers
            ang = rnd.uniform(-math.pi, 0)
            dist = r * (0.6 + 0.9 * a) * rnd.uniform(0.7, 1.2)
            p = (int(cx + math.cos(ang) * dist), int(cy + math.sin(ang) * dist + a * a * 0.4 * U))
            cv2.circle(frame, p, max(1, int(0.035 * U * (1 - a))), (90, 220, 255), -1, aa)
        return
    if kind == "icicle":                                                 # spikes bursting up along the floor
        spec = PROJECTILES["icicle"]
        step = 0.28
        dist = abs(wv["x"] - wv["x0"])
        stop = wv.get("stop")
        n = int(dist / step) + 1
        for k in range(n):
            dd = k * step
            erupt = wv["born"] + dd / spec["speed"]
            age = now - erupt
            if age < 0:
                continue
            up = min(1.0, age / 0.07)
            down = max(0.0, (age - 0.3) / 0.25)
            if stop is not None:
                down = max(down, (now - stop) / 0.4)
            hgt = ICE_SPIKE_H * up * max(0.0, 1.0 - down) * (0.8 + 0.4 * ((k * 37) % 7) / 7)
            if hgt <= 0.02:
                continue
            x = wv["x0"] + d * dd
            bx, by = sx(x), sy(level)
            w = int(0.11 * U)
            lean = int(d * 0.06 * U)
            tip = (bx + lean, sy(level + hgt))
            pts = np.array([(bx - w, by), tip, (bx + w, by)], np.int32)
            cv2.fillPoly(frame, [pts], (250, 215, 160), aa)
            cv2.fillPoly(frame, [np.array([(bx, by), tip, (bx + w, by)], np.int32)], (215, 160, 95), aa)
            cv2.polylines(frame, [pts], True, (255, 245, 230), max(1, int(0.012 * U)), aa)
        return
    if kind == "laser":                                                  # aim, then the beam
        spec = PROJECTILES["laser"]
        y = sy(level + wv.get("h", 0.0) + 0.17)
        x0 = sx(wv["x0"])
        ec = _mix(ELECTRIC, col, 0.35)
        fired = wv.get("fired")
        if fired is None:                                                # AIMING: sparks spiral in, a crackling line
            a = min(1.0, (now - wv["born"]) / spec["charge"])
            x1 = sx(wv["x0"] + d * spec["range"])
            if int(now * 30) % 2 == 0 or a > 0.6:
                cv2.line(frame, (x0, y), (x1, y), _sc(ec, 0.5 + 0.5 * a), max(1, int(0.012 * U)), aa)
            for j in range(10):                                          # sparks drawn in toward the muzzle
                ang = j * 0.63 + now * 9
                r = (1.0 - ((now * 2.5 + j / 10) % 1.0)) * 0.6 * U
                cv2.circle(frame, (x0 + int(math.cos(ang) * r), y + int(math.sin(ang) * r)), max(1, int(0.03 * U)),
                           ELECTRIC_HOT, -1, aa)
            draw_tex(frame, "flare_01", x0, y, (0.6 + 1.2 * a) * U, ec, 0.5 + 0.5 * a)
            if a > 0.3:                                                  # little arcs at the muzzle
                ang = random.Random(int(now * 30)).uniform(0, 2 * math.pi)
                draw_lightning(frame, (x0, y), (x0 + math.cos(ang) * 0.35 * U, y + math.sin(ang) * 0.35 * U), U, ec,
                               width=0.5, seed=int(now * 30), branches=0, glow=False)
            return
        a = min(1.0, (now - fired) / spec["beam"])                       # THE BEAM
        x1 = sx(wv["x"])
        fade = 1.0 - a
        th = max(3, int(0.24 * U * (1.0 - 0.5 * a) * (0.9 + 0.1 * math.sin(now * 90))))
        xs = np.linspace(x0, x1, 24)
        wob = [y + int(math.sin(i * 1.3 + now * 70) * 0.025 * U) for i in range(24)]
        pts = np.array(list(zip(xs.astype(int), wob)), np.int32)
        got = _fx_layer(frame, [(min(x0, x1), y - th * 3), (max(x0, x1), y + th * 3)], 0.3 * U)
        if got is not None:
            layer, lx, ly = got
            cv2.polylines(layer, [pts - np.array([lx, ly], np.int32)], False, _sc(ec, 0.9 * fade), th * 3, aa)
            _fx_add(frame, layer, lx, ly, blur=max(5, int(0.35 * U)))
        cv2.polylines(frame, [pts], False, _sc(ec, fade), th, aa)
        cv2.polylines(frame, [pts], False, _sc(ELECTRIC_HOT, fade), max(2, th // 2), aa)
        cv2.polylines(frame, [pts], False, (255, 255, 255), max(1, th // 5), aa)
        rnd = random.Random(int(now * 30))
        for j in range(3):                                               # lightning twisting along the beam
            s0 = rnd.uniform(0.0, 0.6)
            p0 = (x0 + (x1 - x0) * s0, y + rnd.uniform(-1, 1) * th)
            p1 = (x0 + (x1 - x0) * min(1.0, s0 + rnd.uniform(0.2, 0.4)), y + rnd.uniform(-1, 1) * th * 1.5)
            draw_lightning(frame, p0, p1, U, ec, width=0.5, seed=rnd.random(), branches=1, fade=fade, glow=False)
        draw_tex(frame, "flare_01", x0, y, 1.6 * U, ec, fade)            # muzzle flash and the far end burning
        draw_tex(frame, "star_09", x1, y, 1.3 * U * (1 + a), ELECTRIC_HOT, fade)


def draw_lightning(frame, p0, p1, U, col=ELECTRIC, width=1.0, seed=None, branches=3, fade=1.0, glow=True):
    """A forked lightning bolt from p0 to p1 (pixels): a wide blurred glow, the coloured bolt, a white-hot core,
    and thinner branches forking off it. seed: the same shape while it stays the same (change it to flicker)."""
    rnd = random.Random(hash(seed) if isinstance(seed, tuple) else seed)
    main = _bolt_path(p0, p1, rnd)
    paths = [(main, 1.0)]
    for _ in range(branches):                                            # forks off the main bolt
        i = rnd.randrange(len(main) // 5, max(len(main) // 5 + 1, len(main) * 4 // 5))
        a = main[i]
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        ang = math.atan2(dy, dx) + rnd.choice((-1, 1)) * rnd.uniform(0.4, 1.1)
        ln = math.hypot(dx, dy) * rnd.uniform(0.2, 0.45)
        paths.append((_bolt_path(a, (a[0] + math.cos(ang) * ln, a[1] + math.sin(ang) * ln), rnd, depth=4), 0.5))
    w = max(1.0, 0.03 * U * width) * fade
    if glow:
        xs = [p[0] for pth, _ in paths for p in pth]
        ys = [p[1] for pth, _ in paths for p in pth]
        got = _fx_layer(frame, list(zip(xs, ys)), 0.35 * U)
        if got is not None:
            layer, x0, y0 = got
            for pth, k in paths:
                arr = np.array([(int(x) - x0, int(y) - y0) for x, y in pth], np.int32)
                cv2.polylines(layer, [arr], False, _sc(col, 0.55 * fade), max(2, int(w * 6 * k)), cv2.LINE_AA)
            h, ww = layer.shape[:2]                                      # (a wide soft glow, blurred at half size)
            small = cv2.resize(layer, (max(1, ww // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
            kk = max(3, int(0.18 * U)) | 1
            small = cv2.GaussianBlur(small, (kk, kk), 0)
            layer = cv2.add(cv2.resize(small, (ww, h)), cv2.GaussianBlur(layer, (5, 5), 0))
            frame[y0:y0 + h, x0:x0 + ww] = cv2.add(frame[y0:y0 + h, x0:x0 + ww], layer)
    for pth, k in paths:
        arr = np.array([(int(x), int(y)) for x, y in pth], np.int32)
        cv2.polylines(frame, [arr], False, _sc(col, fade), max(1, int(w * 2 * k)), cv2.LINE_AA)
        cv2.polylines(frame, [arr], False, _sc(ELECTRIC_HOT, fade), max(1, int(w * k)), cv2.LINE_AA)


def draw_electrocuted(frame, X, feet, U, now, k=1.0, col=ELECTRIC):
    """Little arcs crawling over a body (shocked): short bolts between points on it, new ones every frame."""
    rnd = random.Random(int(now * 40))
    for _ in range(3):
        a = (X + rnd.uniform(-0.3, 0.3) * U, feet - rnd.uniform(0.05, 0.75) * U)
        ang = rnd.uniform(0, 2 * math.pi)
        ln = rnd.uniform(0.2, 0.45) * U
        b = (a[0] + math.cos(ang) * ln, a[1] + math.sin(ang) * ln)
        draw_lightning(frame, a, b, U, col, width=0.6, seed=rnd.random(), branches=1, fade=k, glow=False)
    g = _glow_roi(frame, X, feet - int(0.4 * U), int(0.5 * U), int(0.6 * U), U)
    if g is not None:
        layer, x0, y0, o = g
        cv2.ellipse(layer, o((X, feet - int(0.4 * U))), (int(0.35 * U), int(0.5 * U)), 0, 0, 360,
                    _sc(col, 0.35 * k * (0.6 + 0.4 * rnd.random())), -1, cv2.LINE_AA)
        _fx_add(frame, layer, x0, y0, blur=max(5, int(0.3 * U)))


def fx_shield_dome(frame, X, cy, U, col, now, left):
    """SHIELD: a dome of light: a faint filled bubble, a honeycomb on it, a bright rim, a shine turning round."""
    blink = 1.0 if left > 0.4 else (0.35 if int(now * 14) % 2 else 1.0)
    rx, ry = int(0.62 * U), int(0.7 * U)
    got = _glow_roi(frame, X, cy, rx, ry, U)
    if got is None:
        return
    layer, x0, y0, o = got
    c = o((X, cy))
    cv2.ellipse(layer, c, (rx, ry), 0, 0, 360, _sc(col, 0.22 * blink), -1, cv2.LINE_AA)
    mask = np.zeros(layer.shape[:2], np.uint8)
    cv2.ellipse(mask, c, (rx - 2, ry - 2), 0, 0, 360, 255, -1)
    grid = np.zeros_like(layer)
    hs = max(4, int(0.16 * U))                                           # the honeycomb
    for j in range(-6, 7):
        for i in range(-6, 7):
            hx = c[0] + int(i * hs * 1.5)
            hy = c[1] + int((j + (0.5 if i % 2 else 0)) * hs * 1.73)
            pts = np.array([(hx + int(math.cos(a) * hs), hy + int(math.sin(a) * hs)) for a in np.arange(6) * math.pi / 3],
                           np.int32)
            cv2.polylines(grid, [pts], True, _sc(col, 0.45 * blink), 1, cv2.LINE_AA)
    grid[mask == 0] = 0
    cv2.add(layer, grid, dst=layer)
    cv2.ellipse(layer, c, (rx, ry), 0, 0, 360, _sc(col, blink), max(2, int(0.05 * U)), cv2.LINE_AA)
    a0 = (now * 160) % 360                                               # the shine going round
    cv2.ellipse(layer, c, (rx, ry), 0, a0, a0 + 70, _sc((255, 255, 255), blink), max(2, int(0.04 * U)), cv2.LINE_AA)
    cv2.ellipse(layer, (c[0] - rx // 3, c[1] - ry // 2), (rx // 4, ry // 8), -30, 0, 360, _sc((255, 255, 255), 0.5 * blink),
                -1, cv2.LINE_AA)
    _fx_add(frame, layer, x0, y0, blur=max(3, int(0.1 * U)))
    draw_tex(frame, "circle_03", X, cy, 1.6 * U, _sc(col, blink), 0.7, stretch=1.12)


def fx_fire_aura(frame, X, feet, U, now):
    """Flame AURA: tongues of fire licking up all round the body, embers flying off."""
    rx, top = int(0.6 * U), feet - int(1.35 * U)
    got = _glow_roi(frame, X, (feet + top) // 2, rx + int(0.2 * U), (feet - top) // 2 + int(0.3 * U), U)
    if got is None:
        return
    layer, x0, y0, o = got
    for ring, (col, hk, wk) in enumerate((((0, 50, 200), 1.0, 1.0), ((0, 130, 255), 0.75, 0.75), ((90, 220, 255), 0.45, 0.5))):
        for k in range(14):
            ph = now * (7 + ring) + k * 1.7
            bx = X + int((k / 13 - 0.5) * 2 * rx * 0.95)
            base = feet - int(0.05 * U)
            h = int((0.6 + 0.55 * (1 - abs(k / 13 - 0.5) * 2)) * U * hk * (0.75 + 0.25 * math.sin(ph)))
            w = int(0.13 * U * wk)
            sway = int(math.sin(ph * 1.3) * 0.08 * U)
            pts = np.array([o((bx - w, base)), o((bx + sway, base - h)), o((bx + w, base))], np.int32)
            cv2.fillPoly(layer, [pts], col, cv2.LINE_AA)
    _fx_add(frame, layer, x0, y0, blur=max(3, int(0.12 * U)))
    if have_fx_tex():                                                    # (pictures: flames rising all round)
        for k in range(7):
            ph = (now * 1.8 + k / 7) % 1.0
            fx_ = X + int((k / 6 - 0.5) * 1.1 * U)
            draw_tex(frame, "flame_05" if k % 2 else "flame_06", fx_, feet - int((0.35 + 0.6 * ph) * U), 0.55 * U,
                     (30, 140, 255), (1 - ph) * 0.9, stretch=1.6)
    rnd = random.Random(int(now * 8))
    for k in range(6):                                                   # embers
        ph = (now * 1.5 + k / 6) % 1.0
        ex = X + int(math.sin(k * 2.3 + now) * rx)
        ey = feet - int((0.3 + 1.4 * ph) * U)
        cv2.circle(frame, (ex, ey), max(1, int(0.035 * U * (1 - ph))), (120, 230, 255), -1, cv2.LINE_AA)


def fx_mirror_prism(frame, X, cy, U, col, now):
    """Energy MIRROR: a big crystal turning round you (two points, a ring of six facets), glassy faces lit as they
    turn towards you, bright edges and sparkles."""
    r, h = 0.66 * U, 0.95 * U
    got = _glow_roi(frame, X, cy, int(r) + 6, int(h) + 6, U)
    if got is None:
        return
    layer, x0, y0, o = got
    angs = [now * 1.4 + k * math.pi / 3 for k in range(6)]
    ring = [(X + math.cos(a) * r, cy - 0.15 * U + math.sin(a) * 0.12 * U) for a in angs]   # (tilted a little)
    top, bot = (X, cy - h), (X, cy + h * 0.85)
    faces = []
    for k in range(6):
        a, b = angs[k], angs[(k + 1) % 6]
        lit = math.sin((a + b) / 2)                                     # > 0: turned towards you
        for apex in (top, bot):
            faces.append((lit, (ring[k], ring[(k + 1) % 6], apex), apex is top))
    for lit, tri, up in sorted(faces, key=lambda f: f[0]):
        pts = np.array([o(p) for p in tri], np.int32)
        k = (0.1 + 0.35 * max(0.0, lit)) * (1.0 if up else 0.75)
        cv2.fillPoly(layer, [pts], _sc(col, k), cv2.LINE_AA)
        if lit > -0.2:
            cv2.polylines(layer, [pts], True, _sc(col, 0.4 + 0.6 * max(0.0, lit)), max(1, int(0.02 * U)), cv2.LINE_AA)
    for k in range(6):                                                   # sparkles on the facets in front
        if math.sin(angs[k]) > 0.3:
            px, py = o(ring[k])
            s = max(2, int(0.09 * U * (0.5 + 0.5 * math.sin(now * 9 + k))))
            cv2.line(layer, (px - s, py), (px + s, py), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.line(layer, (px, py - s), (px, py + s), (255, 255, 255), 1, cv2.LINE_AA)
    _fx_add(frame, layer, x0, y0, blur=max(3, int(0.08 * U)))


def fx_parry(frame, X, feet, facing, U, now):
    """Katana PARRY: the blade held ready - a crescent of cold light in front, petals drifting, a glint."""
    cx, cy = X + facing * int(0.35 * U), feet - int(0.7 * U)
    got = _glow_roi(frame, cx, cy, int(0.6 * U), int(0.8 * U), U)
    if got is None:
        return
    layer, x0, y0, o = got
    a0, a1 = (-75, 75) if facing > 0 else (105, 255)
    pulse = 0.7 + 0.3 * math.sin(now * 12)
    cv2.ellipse(layer, o((cx, cy)), (int(0.4 * U), int(0.7 * U)), 0, a0, a1, _sc((255, 240, 230), pulse),
                max(3, int(0.07 * U)), cv2.LINE_AA)
    cv2.ellipse(layer, o((cx, cy)), (int(0.32 * U), int(0.62 * U)), 0, a0, a1, _sc((255, 200, 160), 0.5 * pulse),
                max(2, int(0.04 * U)), cv2.LINE_AA)
    _fx_add(frame, layer, x0, y0, blur=max(3, int(0.12 * U)))
    for k in range(5):                                                   # petals drifting down slowly
        ph = (now * 0.6 + k / 5) % 1.0
        px = cx + int(math.sin(now * 2 + k * 1.9) * 0.5 * U)
        py = feet - int((1.4 - 1.3 * ph) * U)
        ang = (now * 200 + k * 70) % 360
        cv2.ellipse(frame, (px, py), (max(2, int(0.05 * U)), max(1, int(0.025 * U))), ang, 0, 360, (200, 170, 255), -1, cv2.LINE_AA)
    tw = int((0.07 + 0.07 * abs(math.sin(now * 16))) * U)
    gx, gy = cx + facing * int(0.38 * U), cy - int(0.3 * U)
    cv2.line(frame, (gx - tw, gy), (gx + tw, gy), (255, 255, 255), max(1, int(0.02 * U)), cv2.LINE_AA)
    cv2.line(frame, (gx, gy - tw), (gx, gy + tw), (255, 255, 255), max(1, int(0.02 * U)), cv2.LINE_AA)


def fx_magic_circle(frame, X, feet, U, col, now, k=1.0):
    """Mage WARD: a magic circle turning on the floor under you (rings, runes, a six-pointed star), glowing."""
    rx, ry = int(0.75 * U), int(0.2 * U)
    got = _glow_roi(frame, X, feet, rx + 4, ry + 4, U)
    if got is None:
        return
    layer, x0, y0, o = got
    c = o((X, feet))
    br = 0.45 + 0.55 * k
    for rr, w in ((1.0, 2), (0.82, 1), (0.5, 1)):
        cv2.ellipse(layer, c, (int(rx * rr), max(1, int(ry * rr))), 0, 0, 360, _sc(col, br), max(1, int(w * 0.02 * U)), cv2.LINE_AA)
    for j in range(16):                                                  # runes between the rings
        a = now * 0.8 + j * math.pi / 8
        p0 = (c[0] + int(math.cos(a) * rx * 0.86), c[1] + int(math.sin(a) * ry * 0.86))
        p1 = (c[0] + int(math.cos(a + 0.12) * rx * 0.96), c[1] + int(math.sin(a + 0.12) * ry * 0.96))
        cv2.line(layer, p0, p1, _sc(col, br), max(1, int(0.02 * U)), cv2.LINE_AA)
    for tri in (0, 1):                                                   # the star
        pts = [(c[0] + int(math.cos(-now * 1.2 + tri * math.pi / 3 + j * 2 * math.pi / 3) * rx * 0.8),
                c[1] + int(math.sin(-now * 1.2 + tri * math.pi / 3 + j * 2 * math.pi / 3) * ry * 0.8)) for j in range(3)]
        cv2.polylines(layer, [np.array(pts, np.int32)], True, _sc(col, br), max(1, int(0.02 * U)), cv2.LINE_AA)
    _fx_add(frame, layer, x0, y0, blur=max(3, int(0.06 * U)))
    draw_tex(frame, "magic_02", X, feet, 1.7 * U, _sc(col, br), 0.8, rot=now * 40, stretch=0.27)
    for j in range(4):                                                   # motes rising from it
        ph = (now * 0.7 + j / 4) % 1.0
        a = j * 1.6 + now * 0.5
        cv2.circle(frame, (X + int(math.cos(a) * rx * 0.7), feet - int(ph * 1.3 * U)), max(1, int(0.03 * U * (1 - ph))),
                   _sc(col, 1.0), -1, cv2.LINE_AA)


def fx_shove_wave(frame, X, feet, facing, U, a):
    """Heavy SHOVE: a wall of pushed air: a glowing curved front, rings behind it, dust and speed lines."""
    cx = X + facing * int((0.5 + 1.4 * a) * U)
    cy = feet - int(0.55 * U)
    got = _glow_roi(frame, cx, cy, int(0.8 * U), int(0.9 * U), U)
    if got is not None:
        layer, x0, y0, o = got
        fade = 1.0 - a
        a0, a1 = (-80, 80) if facing > 0 else (100, 260)
        for j, (rk, kk) in enumerate(((1.0, 1.0), (0.75, 0.55), (0.5, 0.3))):
            cc = o((cx - facing * int(j * 0.18 * U), cy))
            cv2.ellipse(layer, cc, (int((0.25 + 0.2 * a) * U * rk), int((0.6 + 0.3 * a) * U * rk)), 0, a0, a1,
                        _sc((235, 240, 255), fade * kk), max(2, int(0.09 * U * fade)), cv2.LINE_AA)
        for j in range(5):                                               # speed lines
            ly = cy + int((j - 2) * 0.2 * U)
            p0 = o((cx - facing * int((0.4 + 0.1 * j % 2) * U), ly))
            p1 = o((cx - facing * int(1.0 * U), ly))
            cv2.line(layer, p0, p1, _sc((220, 220, 235), 0.6 * fade), max(1, int(0.02 * U)), cv2.LINE_AA)
        _fx_add(frame, layer, x0, y0, blur=max(3, int(0.1 * U)))
    for j in range(4):                                                   # dust kicked up along the floor
        dx = cx - facing * int((0.2 + 0.25 * j) * U)
        r = max(2, int((0.1 + 0.12 * a) * U))
        _blend_ellipse(frame, (dx, feet - r // 2), (r, max(2, r // 2)), (165, 165, 172), 0.5 * (1.0 - a))


def fx_glow_path(frame, pts, col, width, U, core=True):
    """A glowing line along pts (a blurred halo under a bright core)."""
    if len(pts) < 2:
        return
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    got = _fx_layer(frame, list(zip(xs, ys)), width * 2 + 0.2 * U)
    if got is None:
        return
    layer, x0, y0 = got
    arr = np.array([(int(x) - x0, int(y) - y0) for x, y in pts], np.int32)
    cv2.polylines(layer, [arr], False, _sc(col, 0.8), max(2, int(width * 2.2)), cv2.LINE_AA)
    _fx_add(frame, layer, x0, y0, blur=max(3, int(width * 3)))
    arr2 = np.array([(int(x), int(y)) for x, y in pts], np.int32)
    cv2.polylines(frame, [arr2], False, col, max(1, int(width)), cv2.LINE_AA)
    if core:
        cv2.polylines(frame, [arr2], False, (255, 255, 255), max(1, int(width * 0.4)), cv2.LINE_AA)


def fx_wave_glow(frame, cx, cy, d, U, col):
    """The sword wave: a glowing filled crescent under the drawn one."""
    got = _glow_roi(frame, cx, cy, int(0.5 * U), int(0.5 * U), U)
    if got is None:
        return
    layer, x0, y0, o = got
    a0, a1 = (-80, 80) if d > 0 else (100, 260)
    c = o((cx, cy))
    cv2.ellipse(layer, c, (int(0.2 * U), int(WAVE_H / 2 * U * 1.1)), 0, a0, a1, _sc(col, 0.9), -1, cv2.LINE_AA)
    cv2.ellipse(layer, (c[0] - d * int(0.08 * U), c[1]), (int(0.16 * U), int(WAVE_H / 2 * U)), 0, a0, a1, (0, 0, 0), -1,
                cv2.LINE_AA)
    for k in range(1, 4):                                                # a trail of light behind it
        cv2.ellipse(layer, (c[0] - d * int(k * 0.14 * U), c[1]), (int(0.16 * U), int(WAVE_H / 2 * U * (1 - 0.15 * k))), 0,
                    a0, a1, _sc(col, 0.45 / k), max(2, int(0.05 * U)), cv2.LINE_AA)
    _fx_add(frame, layer, x0, y0, blur=max(3, int(0.12 * U)))


def draw_status(frame, x, feet, U, now, burning=False, frozen=False):
    """Burning (flame sword) / frozen (frost sword) around a fighter. U = 1 unit in pixels."""
    if burning:
        for k in range(6):
            ph = (now * 2.0 + k / 6.0) % 1.0
            px = x + int((k - 2.5) * 0.12 * U + math.sin(now * 9 + k) * 0.04 * U)
            py = feet - int((0.1 + 1.4 * ph) * U)
            r = max(2, int((1 - ph) * 0.07 * U))
            cv2.circle(frame, (px, py), r, (20, 110 + int(120 * (1 - ph)), 255), -1, cv2.LINE_AA)
    if frozen:
        cv2.ellipse(frame, (x, feet), (max(4, int(0.5 * U)), max(2, int(0.1 * U))), 0, 0, 360,
                    (255, 225, 165), max(2, int(U / 40)), cv2.LINE_AA)
        for k in range(4):                      # snowflakes going round
            a = now * 2.2 + k * math.pi / 2
            px, py = x + int(math.cos(a) * 0.45 * U), feet - int((0.7 + 0.35 * math.sin(a)) * U)
            r = max(2, int(0.06 * U))
            for d in range(3):
                b = d * math.pi / 3
                cv2.line(frame, (px - int(r * math.cos(b)), py - int(r * math.sin(b))),
                         (px + int(r * math.cos(b)), py + int(r * math.sin(b))), (255, 240, 210), max(1, int(U / 60)), cv2.LINE_AA)


def draw_spell(frame, game, sp, now):
    """A mage METEOR (a red ring where it will land, the rock falling, then a blast) or a CHAIN bolt."""
    aa = cv2.LINE_AA
    U = game.U
    X, Y = game.sx(sp["x"]), game.sy(sp["level"])
    if sp["kind"] == "meteor":
        if now < sp["at"]:
            k = 1.0 - (sp["at"] - now) / METEOR_DELAY
            rx = int((METEOR_R + PLAYER_W / 2) * U)
            pulse = 0.5 + 0.5 * math.sin(now * (10 + 20 * k))
            _blend_ellipse(frame, (X, Y), (rx, max(3, int(0.12 * U))), _danger_col(), 0.2 + 0.35 * k * pulse)
            if FX_ON:                                                    # a burning magic circle where it will land
                fx_magic_circle(frame, X, Y, U, (40, 80, 255), now * 2, 0.4 + 0.6 * k)
            else:
                cv2.ellipse(frame, (X, Y), (rx, max(3, int(0.12 * U))), 0, 0, 360, _danger_col(), max(1, int(0.03 * U)), aa)
            if k > 0.45:                                                 # the rock coming down
                f = (k - 0.45) / 0.55
                cy = int(-0.6 * U + (Y + 0.6 * U) * f * f)
                cx = X - int((1.0 - f) * 1.5 * U)
                for j in range(5, 0, -1):
                    cv2.circle(frame, (cx - int(j * 0.14 * U), cy - int(j * 0.2 * U)), max(2, int((0.22 - j * 0.03) * U)),
                               (40, 120 + j * 20, 255), -1, aa)
                cv2.circle(frame, (cx, cy), max(3, int(0.25 * U)), (60, 70, 90), -1, aa)
                cv2.circle(frame, (cx, cy), max(3, int(0.25 * U)), (40, 140, 255), max(1, int(0.04 * U)), aa)
        else:
            a = (now - sp["at"]) / 0.45
            _blend_ellipse(frame, (X, Y - int(0.3 * U)), (int((0.6 + 0.9 * a) * U), int((0.4 + 0.5 * a) * U)),
                           (40, 150, 255), 0.6 * (1.0 - a))
            for j in range(8):
                ang = j * math.pi / 7
                r = (0.4 + 1.0 * a) * U
                cv2.circle(frame, (X + int(math.cos(ang) * r), Y - int(math.sin(ang) * r * 0.7)), max(1, int(0.06 * U * (1 - a))),
                           (60, 200, 255), -1, aa)
    else:                                                                # a lightning bolt from the top of the screen
        if now < sp["at"]:
            k = 1.0 - (sp["at"] - now) / (sp["at"] - sp["born"] + 1e-6)
            cv2.ellipse(frame, (X, Y), (int(CHAIN_R * U), max(2, int(0.08 * U))), 0, 0, 360, (90, 235, 255),
                        max(1, int(0.025 * U)), aa)
            _blend_ellipse(frame, (X, Y), (int(CHAIN_R * U), max(2, int(0.08 * U))), (90, 235, 255), 0.15 + 0.3 * k)
        else:
            a = (now - sp["at"]) / 0.45
            if a < 0.6:
                pts, y = [], 0
                rnd = random.Random(int(sp["x"] * 1000) + int(now * 30))
                while y < Y:
                    pts.append((X + rnd.randint(-int(0.18 * U), int(0.18 * U)), y))
                    y += int(0.35 * U)
                pts.append((X, Y))
                arr = np.array(pts, np.int32)
                cv2.polylines(frame, [arr], False, (90, 235, 255), max(3, int(0.14 * U * (1 - a))), aa)
                cv2.polylines(frame, [arr], False, (255, 255, 255), max(1, int(0.05 * U)), aa)
            _blend_ellipse(frame, (X, Y), (int((0.4 + 0.5 * a) * U), int(0.15 * U)), (90, 235, 255), 0.5 * (1 - a))


def draw_smoke(frame, game, p, now):
    """The ninja's SMOKE: thick grey cloud, drawn in front of the fighters (you can't see who is in it)."""
    if now >= p.smoke_until:
        return
    U = game.U
    grow = min(1.0, (now - (p.smoke_until - SMOKE_TIME)) / 0.25)        # (puffs out quickly)
    fade = min(1.0, (p.smoke_until - now) / 0.5)                         # (thins out at the end)
    sx, sy = game.sx(p.smoke_x), game.sy(p.ground)
    _blend_ellipse(frame, (sx, sy - int(0.75 * U)), (int(SMOKE_R * U * grow), int(0.95 * U * grow)), (150, 145, 145), 0.55 * fade)
    rnd = random.Random(int(p.smoke_x * 100))
    for k in range(18):
        ox = rnd.uniform(-1.0, 1.0) * SMOKE_R * 0.9
        oy = rnd.uniform(0.1, 1.5)
        r = rnd.uniform(0.4, 0.7) * grow
        cx = sx + int((ox + 0.12 * math.sin(now * 1.3 + k)) * U)
        cy = sy - int((oy + 0.06 * math.sin(now * 1.7 + k)) * U)
        shade = 160 + (k % 3) * 18
        _blend_ellipse(frame, (cx, cy), (int(r * U), int(r * 0.8 * U)), (shade, shade - 4, shade - 6), 0.42 * fade)


def in_smoke(p, now):
    """Is this ninja inside their own SMOKE (hidden)?"""
    return now < getattr(p, "smoke_until", -10.0) and abs(p.x - p.smoke_x) < SMOKE_R - 0.1


def draw_class_fx(frame, game, p, X, feet, U, fs, now):
    """The ninja's, samurai's and heavy's skills on screen."""
    aa = cv2.LINE_AA
    gy = lambda x: game.sy(game.support(x, p.ground + p.jump_offset + 0.05))
    if 0 <= now - p.decoy_fx < 0.6:                                     # DECOY: a log where you were, a puff
        a = (now - p.decoy_fx) / 0.6
        lx, ly = game.sx(p.decoy_from), feet - int(0.35 * U)
        cv2.ellipse(frame, (lx, ly), (int(0.3 * U), int(0.13 * U)), 15, 0, 360, (40, 80, 120), -1, aa)
        cv2.ellipse(frame, (lx + int(0.25 * U), ly - int(0.06 * U)), (int(0.07 * U), int(0.12 * U)), 15, 0, 360, (90, 150, 200), -1, aa)
        _blend_ellipse(frame, (lx, ly - int(0.2 * U)), (int((0.4 + 0.5 * a) * U), int((0.5 + 0.4 * a) * U)), (235, 235, 235),
                       0.55 * (1 - a))
    if now < p.decoy_until:                                             # DECOY ready: a faint copy beside you
        off = int(0.12 * U * (1 if int(now * 8) % 2 else -1))
        cv2.ellipse(frame, (X + off, feet - int(0.55 * U)), (int(0.35 * U), int(0.62 * U)), 0, 0, 360, p.accent, 1, aa)
    if now < p.haste_until:                                             # HASTE: green streaks at the feet
        for k in range(3):
            y = feet - int((0.1 + 0.25 * k) * U)
            ln = int((0.3 + 0.2 * math.sin(now * 20 + k)) * U)
            cv2.line(frame, (X - p.facing * int(0.3 * U), y), (X - p.facing * (int(0.3 * U) + ln), y), (150, 235, 160),
                     max(1, int(3 * fs)), aa)
    if now < p.counter_until:                                           # COUNTER: a calm blue ring
        cv2.ellipse(frame, (X, feet - int(0.55 * U)), (int(0.55 * U), int(0.7 * U)), 0, 0, 360, (255, 220, 150),
                    max(1, int(3 * fs)), aa)
    if 0 <= now - p.slash_fx < 0.3:                                     # IAIDO / COUNTER: one white cut
        a = (now - p.slash_fx) / 0.3
        x0 = game.sx(p.slash_from) if abs(p.slash_from - p.x) > 0.2 else X - p.facing * int(0.8 * U)
        x1 = X + p.facing * int(0.6 * U)
        y = feet - int(0.6 * U)
        if FX_ON:                                                       # a glowing cut and the wind of it
            fx_glow_path(frame, [(x0, y + int(0.1 * U)), (x1, y - int(0.1 * U))], p.accent, max(2, int(0.08 * U * (1 - a))), U)
            for j in range(3):
                ly = y + int((j - 1) * 0.22 * U)
                cv2.line(frame, (x0 + p.facing * int(0.3 * U * j), ly), (x1 - p.facing * int(0.4 * U), ly),
                         _sc((255, 255, 255), 0.6 * (1 - a)), 1, aa)
        else:
            cv2.line(frame, (x0, y + int(0.1 * U)), (x1, y - int(0.1 * U)), p.accent, max(2, int(10 * fs * (1 - a))), aa)
            cv2.line(frame, (x0, y + int(0.1 * U)), (x1, y - int(0.1 * U)), (255, 255, 255), max(1, int(4 * fs * (1 - a))), aa)
    if now < p.focus_until:                                           # FOCUS: a red flicker round you
        k = 0.5 + 0.5 * math.sin(now * 10)
        _blend_ellipse(frame, (X, feet - int(0.55 * U)), (int(0.5 * U), int(0.75 * U)), (60, 60, 230), 0.12 + 0.1 * k)
    if 0 <= now - p.hook_fx < 0.3:                                      # HOOK: a chain to them
        a = (now - p.hook_fx) / 0.3
        opp = game.opponent(p)
        ox = game.sx(opp.x)
        y0, y1 = feet - int(0.6 * U), game.sy(opp.ground + opp.jump_offset) - int(0.6 * U)
        n = 12
        if FX_ON:                                                       # a glowing wind trail under the chain
            fx_glow_path(frame, [(X, y0), (ox, y1)], (150, 235, 160), max(2, int(0.05 * U * (1 - a))), U, core=False)
        for k in range(n):
            t = k / (n - 1)
            px, py = int(X + (ox - X) * t), int(y0 + (y1 - y0) * t + math.sin(t * math.pi) * 0.12 * U)
            cv2.ellipse(frame, (px, py), (max(2, int(0.07 * U)), max(1, int(0.035 * U))), 90 * (k % 2), 0, 360,
                        (200, 200, 215), max(1, int(0.02 * U)), aa)
        cv2.fillPoly(frame, [np.array([(ox, y1 - int(0.12 * U)), (ox + int(0.1 * U), y1), (ox, y1 + int(0.12 * U)),
                                       (ox - int(0.04 * U), y1)], np.int32)], (220, 225, 235), aa)   # the hook
    if 0 <= now - p.puff_fx < 0.45:                                     # SHADOW: black smoke where you were and are
        a = (now - p.puff_fx) / 0.45
        for x0 in (game.sx(p.puff_from), X):
            _blend_ellipse(frame, (x0, feet - int(0.5 * U)), (int(0.4 * U * (1 + a)), int(0.6 * U * (1 + 0.3 * a))),
                           (40, 30, 45), 0.6 * (1 - a))
    if 0 <= now - p.break_fx < 0.3:                                     # BREAK: a big overhead arc
        a = (now - p.break_fx) / 0.3
        c = (X + p.facing * int(0.5 * U), feet - int(0.6 * U))
        a0, a1 = (-100, 40) if p.facing > 0 else (140, 280)
        cv2.ellipse(frame, c, (int(0.9 * U), int(0.9 * U)), 0, a0, a1, (255, 255, 255), max(2, int(12 * fs * (1 - a))), aa)
        cv2.ellipse(frame, c, (int(0.9 * U), int(0.9 * U)), 0, a0, a1, p.accent, max(1, int(5 * fs * (1 - a))), aa)
    if FX_ON and 0 <= now - p.shove_fx < 0.35:
        fx_shove_wave(frame, X, feet, p.facing, U, (now - p.shove_fx) / 0.35)
    elif 0 <= now - p.shove_fx < 0.35:                                  # SHOVE: a ring of air pushed out
        a = (now - p.shove_fx) / 0.35
        c = (X + p.facing * int((0.5 + 1.3 * a) * U), feet - int(0.55 * U))
        cv2.ellipse(frame, c, (int((0.15 + 0.2 * a) * U), int((0.5 + 0.3 * a) * U)), 0, 0, 360, (230, 230, 240),
                    max(2, int(8 * fs * (1 - a))), aa)
    if now < p.thorns_until:                                            # THORNS: spikes all round
        for k in range(10):
            ang = k * math.pi / 5 + now
            cx, cy = X + int(math.cos(ang) * 0.5 * U), feet - int(0.55 * U) + int(math.sin(ang) * 0.65 * U)
            tx, ty = X + int(math.cos(ang) * 0.72 * U), feet - int(0.55 * U) + int(math.sin(ang) * 0.88 * U)
            cv2.line(frame, (cx, cy), (tx, ty), (150, 170, 190), max(2, int(4 * fs)), aa)
    if 0 <= now - p.launch_fx < 0.6:                                    # LAUNCH: a rock pillar shoots up
        a = (now - p.launch_fx) / 0.6
        lx, ly = game.sx(p.launch_x), game.sy(game.support(p.launch_x, MAP_H))
        h = int(1.3 * U * min(1.0, a * 4) * (1 - max(0.0, a - 0.6) / 0.4))
        if h > 2:
            pts = np.array([(lx - int(0.3 * U), ly), (lx - int(0.18 * U), ly - h), (lx, ly - h - int(0.2 * U)),
                            (lx + int(0.18 * U), ly - h), (lx + int(0.3 * U), ly)], np.int32)
            cv2.fillPoly(frame, [pts], (85, 100, 115), aa)
            cv2.polylines(frame, [pts], True, (45, 55, 65), max(1, int(3 * fs)), aa)
    if 0 <= now - p.throw_fx < 0.4:                                     # THROW: the arc they flew
        a = (now - p.throw_fx) / 0.4
        opp = game.opponent(p)
        x0, x1 = game.sx(p.throw_from), game.sx(opp.x)
        pts = [(int(x0 + (x1 - x0) * t), int(feet - 0.6 * U - math.sin(t * math.pi) * 1.2 * U)) for t in np.linspace(0, 1, 12)]
        if FX_ON:                                                       # a glowing arc, dust where they land
            fx_glow_path(frame, pts, p.accent, max(2, int(0.07 * U * (1 - a))), U)
            for j in range(3):
                r = max(2, int((0.12 + 0.2 * a) * U))
                _blend_ellipse(frame, (x1 + (j - 1) * r, feet - r // 3), (r, max(2, r // 2)), (165, 165, 172), 0.5 * (1 - a))
        else:
            cv2.polylines(frame, [np.array(pts, np.int32)], False, (200, 220, 240), max(1, int(5 * fs * (1 - a))), aa)


def draw_mage_fx(frame, game, p, X, feet, U, fs, now):
    """The mage's WARD bubble, BLINK flash and DRAIN beam (and the other classes' skills: draw_class_fx)."""
    draw_class_fx(frame, game, p, X, feet, U, fs, now)
    aa = cv2.LINE_AA
    if now < p.ward_until and p.ward_hp > 0:                            # WARD: a pink bubble, thinner as it soaks up
        k = p.ward_hp / WARD_HP
        if FX_ON:
            fx_magic_circle(frame, X, feet, U, (255, 150, 235), now, k)
        c = (X, feet - int(0.55 * U))
        ax = (int(0.62 * U), int(0.72 * U))
        _blend_ellipse(frame, c, ax, (255, 150, 230), 0.12 + 0.12 * k)
        cv2.ellipse(frame, c, ax, (now * 60) % 360, 0, 360, (255, 170, 240), max(1, int(4 * fs * k + 1)), aa)
        for j in range(3):                                               # little runes going round it
            a = now * 2.0 + j * 2.09
            cv2.circle(frame, (c[0] + int(math.cos(a) * ax[0]), c[1] + int(math.sin(a) * ax[1])), max(2, int(0.05 * U)),
                       (255, 230, 255), -1, aa)
    if 0 <= now - p.blink_fx < 0.35:                                     # BLINK: sparkles where you were and are
        a = (now - p.blink_fx) / 0.35
        for x0 in (game.sx(p.blink_from), X):
            _blend_ellipse(frame, (x0, feet - int(0.5 * U)), (int(0.4 * U * (1 + a)), int(0.6 * U * (1 + a * 0.3))),
                           (255, 140, 220), 0.45 * (1 - a))
            for j in range(6):
                ang = j * 1.05 + a * 3
                cv2.circle(frame, (x0 + int(math.cos(ang) * 0.45 * U * (0.5 + a)), feet - int(0.5 * U) + int(math.sin(ang) * 0.6 * U * (0.5 + a))),
                           max(1, int(0.05 * U * (1 - a))), (255, 235, 255), -1, aa)
    if 0 <= now - p.drain_fx < 0.5:                                      # DRAIN: a green beam from them to you
        a = (now - p.drain_fx) / 0.5
        opp = game.opponent(p)
        ox, oy = game.sx(opp.x), game.sy(opp.ground + opp.jump_offset) - int(0.55 * U)
        pts = []
        for j in range(13):
            t = j / 12
            pts.append((int(ox + (X - ox) * t), int(oy + (feet - int(0.55 * U) - oy) * t + math.sin(t * 9 + now * 20) * 0.12 * U)))
        cv2.polylines(frame, [np.array(pts, np.int32)], False, (120, 255, 140), max(2, int(5 * fs * (1 - a))), aa)
        t = min(1.0, a * 1.4)
        cv2.circle(frame, (int(ox + (X - ox) * t), int(oy + (feet - int(0.55 * U) - oy) * t)), max(2, int(0.1 * U)),
                   (200, 255, 210), -1, aa)
