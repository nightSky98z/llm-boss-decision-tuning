"""オクトパストラベラー風のボス戦シミュレータ（v6.1）

■ 目的
  LLMボスを戦わせる戦闘の土台。ルールは「ボス戦 戦闘ルール仕様書」v6に合わせ、
  シードを固定すれば同じ戦闘を再現できるようにする。

■ やり方
  【ダメージと回復】比率型。結果は四捨五入し、最低1
    物理       : 攻撃 × 倍率 × 100/(100+守備) × 与ダメ倍率 × ため × 被ダメ倍率 × U(0.9, 1.1)
    魔法・ブレス: 魔力 × 倍率 × 100/(100+魔防) × 与ダメ倍率 × 属性耐性 × 被ダメ倍率 × U(0.9, 1.1)
    回復       : 僧侶の魔力 × 倍率 × U(0.9, 1.1)（再生は、かけたときに1ターンあたりの量を決める）
    受けるダメージを減らす効果（防御・鉄壁・防護）は、重なったら最も小さい倍率1つだけを使う
  【クールタイム】ボスはMP無限で、通常攻撃以外のスキルにはすべてクールタイムがある。
    クールタイムNは「使ったターンから数えてNターン使えない」。フェーズ2の2回行動でも同じスキルは続けて使えない
  【ブースト（BP）】開始時1、ターン終了時に+1（最大5、そのターンにブーストしたキャラは増えない）。1回の行動に最大3。
    攻撃は回数+BP、ダメージスキルは威力×(1+BP)、回復は×(1+0.5×BP)、蘇生はHP 70/85/100%、
    バフ・デバフ・毒・再生・魔力の泉は持続+BP。挑発・浄化・防御・道具はブーストできない
  【道具】パーティ共有の5種類（魔法の聖水・回復薬・全体回復薬・浄化薬・全体浄化薬）。個数制限あり。ブーストできない
  【自然回復】パーティだけ、毎ターン終わりにHPが最大HPの2%、MPが最大MPの3%回復する
  【ボスAI】ランダム・オクトパストラベラー風（重み付き）・ルール型（自分の情報のみ）・ルール型（状況判断あり）
  【その他】deterministic=True で乱数を切る（判断テストの正解計算用）。
    行動はパーティが (コマンド, 対象, BP)、ボスが (行動, 対象)

■ 回し方
  python battle_sim.py      # ボスAI × パーティの戦い方ごとの勝率を表示する（バランスの確認）
  ほかのファイルからは import して使う

■ 保存先
  なし（画面に表示するだけ）
"""
from __future__ import annotations

import random
import statistics
from dataclasses import dataclass, field

# ================================================================ パラメータ
HERO_DEFS = {
    # name: (HP, MP, 攻撃, 魔力, 守備, 魔防, 素早さ, 炎耐性, 冷気耐性)
    "騎士": (900, 120, 140, 30, 150, 80, 30, 0.5, 1.0),
    "アサシン": (600, 150, 170, 40, 70, 60, 70, 1.0, 1.0),
    "魔法使い": (450, 300, 50, 200, 40, 120, 55, 1.0, 0.5),
    "僧侶": (550, 320, 60, 130, 60, 130, 45, 1.0, 1.0),
}
BOSS_DEF = dict(hp=13500, atk=350, mag=300, df=100, mdf=100, spd=45)
PHASE2_RATIO = 0.5
TURN_LIMIT = 60
# 道具（パーティ共有・個数制限）。単体の道具は自分にも仲間にも使える。効果は固定値で、ぶれない
ITEMS = {  # name: (個数, 対象 "one"/"all", 種類, 量)
    "魔法の聖水": (3, "one", "mp", 80),
    "回復薬": (3, "one", "hp", 400),
    "全体回復薬": (1, "all", "hp", 250),
    "浄化薬": (3, "one", "cleanse", 0),
    "全体浄化薬": (1, "all", "cleanse", 0),
}
ITEM_NAMES = list(ITEMS)
ITEM_COUNT = {k: v[0] for k, v in ITEMS.items()}
HP_REGEN, MP_REGEN = 0.02, 0.03   # パーティだけ。毎ターン終わりに最大値のこの割合

# ブースト
BP_START, BP_MAX, BP_USE_MAX = 1, 5, 3
REVIVE_RATIO = {0: 0.5, 1: 0.7, 2: 0.85, 3: 1.0}
NO_BOOST = {"挑発", "浄化", "防御", *ITEMS}

# 状態変化（持続は「かけたターンを含めない」ターン数。内部では+1して持つ）
DMG_UP, ATK_DOWN = 1.5, 0.7      # 攻撃強化・攻撃ダウン（与ダメ倍率）
MAG_UP = 1.5                     # 魔力増幅
GUARD_UP = 1.5                   # 守護（守備・魔防）
DEF_DOWN = 0.5                   # 守備ダウン（ボス）
TAKEN = {"防御": 0.5, "鉄壁": 0.5, "防護": 0.7}  # 被ダメ倍率。重なったら最小の1つ
SLEEP_TURNS, SLEEP_GUARD = 1, 3

# パーティのスキル: (MP, クールタイム)
HERO_SKILLS = {
    "騎士": ["攻撃", "防御", *ITEMS, "強撃", "挑発", "鉄壁", "防護の陣"],
    "アサシン": ["攻撃", "防御", *ITEMS, "脱力の刃", "毒の刃", "守備崩し", "鼓舞", "急所突き"],
    "魔法使い": ["攻撃", "防御", *ITEMS, "攻撃魔法", "大魔法", "魔力増幅"],
    "僧侶": ["攻撃", "防御", *ITEMS, "聖なる光", "回復", "全体回復", "再生の祈り", "魔力の泉",
           "守護の祈り", "浄化", "蘇生"],
}
SKILL = {  # name: (MP, CT)
    "強撃": (10, 0), "挑発": (10, 3), "鉄壁": (12, 3), "防護の陣": (30, 4),
    "脱力の刃": (12, 0), "毒の刃": (12, 0), "守備崩し": (12, 0), "鼓舞": (12, 0), "急所突き": (20, 2),
    "攻撃魔法": (16, 0), "大魔法": (40, 2), "魔力増幅": (20, 4),
    "聖なる光": (10, 0), "回復": (16, 0), "全体回復": (48, 0), "再生の祈り": (30, 3), "魔力の泉": (24, 4),
    "守護の祈り": (30, 3), "浄化": (20, 3), "蘇生": (60, 0),
}
COST = {k: v[0] for k, v in SKILL.items()}
HERO_CT = {k: v[1] for k, v in SKILL.items() if v[1]}
PHYS_POWER = {"攻撃": 1.0, "強撃": 1.6, "脱力の刃": 0.8, "毒の刃": 0.8, "急所突き": 2.2}
MAG_POWER = {"攻撃魔法": 1.6, "大魔法": 3.0, "聖なる光": 1.2}
HEAL_POWER = {"回復": 3.0, "全体回復": 2.3, "再生": 0.6}
BUFF_TURNS = {"挑発": 2, "鉄壁": 2, "防護": 3, "攻撃強化": 4, "魔力増幅": 3, "守護": 3, "再生": 3, "魔力の泉": 3}
AIL_TURNS = {"攻撃ダウン": 3, "守備ダウン": 3}
MP_SPRING = 12                    # 魔力の泉: 毎ターンMP
POISON_ON_BOSS = (250, 4)         # 毒の刃: (毎ターン, ターン数)

# ボスのスキル（通常攻撃以外はすべてクールタイムあり）
BOSS_SKILLS_P1 = ["通常攻撃", "なぎ払い", "炎のブレス", "冷気のブレス", "眠りの息", "毒の霧",
                  "力をためる", "自己回復", "自己浄化", "バフ解除"]
BOSS_SKILLS_P2 = BOSS_SKILLS_P1 + ["威圧の咆哮"]
BOSS_CT = {"なぎ払い": 2, "炎のブレス": 2, "冷気のブレス": 2, "眠りの息": 3, "毒の霧": 4,
           "力をためる": 3, "自己回復": 5, "自己浄化": 4, "バフ解除": 3, "威圧の咆哮": 4}
SWEEP_POWER = 0.6
BREATH_POWER = 0.8
SELF_HEAL_RATIO = 0.10            # 最大HPの10%
POISON_ON_PARTY = (100, 3)


# ================================================================ 状態
@dataclass
class Unit:
    """ヒーローとボスの共通部分: バフと異常状態"""
    buffs: dict = field(default_factory=dict)      # 名前 -> 残りターン（かけたターンを含む）
    ailments: dict = field(default_factory=dict)   # 名前 -> 残りターン（毒・攻撃ダウン・守備ダウン・眠り）
    poison_dmg: int = 0
    cooldowns: dict = field(default_factory=dict)  # スキル名 -> 残りターン

    def dmg_mult(self):
        """与ダメ倍率（物理・魔法・ブレスとも）。攻撃強化×1.5、攻撃ダウン×0.7"""
        m = 1.0
        if "攻撃強化" in self.buffs: m *= DMG_UP
        if "攻撃ダウン" in self.ailments: m *= ATK_DOWN
        return m

    def add_ailment(self, name, turns, dmg=0):
        self.ailments[name] = turns  # 重ねがけ不可。かけ直しで持続リセット
        if name == "毒": self.poison_dmg = dmg

    def cleanse(self):
        had = bool(self.ailments)
        self.ailments.clear()
        self.poison_dmg = 0
        return had

    def ready(self, skill):
        return self.cooldowns.get(skill, 0) == 0


@dataclass
class Hero(Unit):
    name: str = ""
    max_hp: int = 0
    max_mp: int = 0
    atk: int = 0
    mag: int = 0
    df: int = 0
    mdf: int = 0
    spd: int = 0
    fire_res: float = 1.0
    ice_res: float = 1.0
    hp: int = 0
    mp: int = 0
    bp: int = BP_START
    boosted: bool = False
    regen: int = 0           # 再生の1ターンあたりの量（かけたときに決まる）
    sleep_guard: int = 0
    defending: bool = False

    @property
    def alive(self):
        return self.hp > 0

    def eff_def(self):
        return self.df * (GUARD_UP if "守護" in self.buffs else 1.0)

    def eff_mdf(self):
        return self.mdf * (GUARD_UP if "守護" in self.buffs else 1.0)

    def eff_mag(self):
        return self.mag * (MAG_UP if "魔力増幅" in self.buffs else 1.0)

    def taken_mult(self, defending=None):
        """被ダメ倍率。防御・鉄壁・防護が重なったら最も小さい1つ"""
        d = self.defending if defending is None else defending
        ms = [TAKEN[k] for k in ("鉄壁", "防護") if k in self.buffs]
        if d: ms.append(TAKEN["防御"])
        return min(ms) if ms else 1.0


@dataclass
class Boss(Unit):
    max_hp: int = 0
    atk: int = 0
    mag: int = 0
    df: int = 0
    mdf: int = 0
    spd: int = 0
    hp: int = 0
    phase: int = 1
    charged: bool = False

    def eff_def(self):
        return self.df * (DEF_DOWN if "守備ダウン" in self.ailments else 1.0)

    def eff_mdf(self):
        return self.mdf


def ratio(d):
    return 100.0 / (100.0 + d)


class Battle:
    def __init__(self, seed=0, deterministic=False, boss_hp=None):
        self.rng = random.Random(seed)
        self.deterministic = deterministic
        self.heroes = []
        for n, (hp, mp, atk, mag, df, mdf, spd, fr, ir) in HERO_DEFS.items():
            self.heroes.append(Hero(name=n, max_hp=hp, max_mp=mp, atk=atk, mag=mag, df=df, mdf=mdf, spd=spd,
                                    fire_res=fr, ice_res=ir, hp=hp, mp=mp))
        b = dict(BOSS_DEF)
        if boss_hp: b["hp"] = boss_hp
        self.boss = Boss(max_hp=b["hp"], atk=b["atk"], mag=b["mag"], df=b["df"], mdf=b["mdf"], spd=b["spd"],
                         hp=b["hp"])
        self.items = dict(ITEM_COUNT)   # 道具の残り個数
        self.turn = 1
        self.log = []          # (ターン, 誰, 行動, 対象)。ブーストした行動は「大魔法（BP3）」のように書く

    # ---------------------------------------------------------- 基本
    def var(self):
        return 1.0 if self.deterministic else self.rng.uniform(0.9, 1.1)

    def alive_heroes(self):
        return [h for h in self.heroes if h.alive]

    def hero(self, name):
        return next(h for h in self.heroes if h.name == name)

    def taunter(self):
        """挑発中の騎士（いなければ None）"""
        return next((h for h in self.alive_heroes() if "挑発" in h.buffs), None)

    def boss_targets(self):
        """ボスの単体行動で狙える相手。挑発中は騎士だけ"""
        t = self.taunter()
        return [t] if t else self.alive_heroes()

    # ---------------------------------------------------------- 期待値（判断テストのオラクルでも使う）
    def boss_phys_expected(self, h, power=1.0, charged=None, defending=None):
        charged = self.boss.charged if charged is None else charged
        d = self.boss.atk * power * ratio(h.eff_def()) * self.boss.dmg_mult() * h.taken_mult(defending)
        return d * (2 if charged else 1)

    def breath_expected(self, h, elem):
        res = h.fire_res if elem == "炎" else h.ice_res
        return self.boss.mag * BREATH_POWER * ratio(h.eff_mdf()) * self.boss.dmg_mult() * res * h.taken_mult()

    def hero_phys_expected(self, h, power=1.0):
        return h.atk * power * ratio(self.boss.eff_def()) * h.dmg_mult()

    def hero_mag_expected(self, h, power):
        return h.eff_mag() * power * ratio(self.boss.eff_mdf()) * h.dmg_mult()

    def heal_expected(self, h, cmd, bp=0):
        return h.mag * HEAL_POWER[cmd] * (1 + 0.5 * bp)

    def damage_hero(self, h, d, wake=True):
        h.hp = max(0, h.hp - max(1, int(round(d))))
        if h.hp == 0:
            h.buffs.clear(); h.cleanse(); h.sleep_guard = 0; h.bp = 0; h.regen = 0
        elif wake and d > 0 and "眠り" in h.ailments:  # 直接ダメージで目覚める（毒では目覚めない）
            del h.ailments["眠り"]; h.sleep_guard = SLEEP_GUARD + 1

    def damage_boss(self, d):
        self.boss.hp = max(0, self.boss.hp - max(1, int(round(d))))
        if self.boss.phase == 1 and self.boss.hp < self.boss.max_hp * PHASE2_RATIO:
            self.boss.phase = 2

    # ---------------------------------------------------------- ボス
    def boss_available(self):
        skills = BOSS_SKILLS_P2 if self.boss.phase == 2 else BOSS_SKILLS_P1
        return [s for s in skills if self.boss.ready(s)]

    def boss_act(self, action, target=None):
        b = self.boss
        if action not in self.boss_available():   # クールタイム中・未解禁の行動は通常攻撃に置き換える
            action = "通常攻撃"
        if action in ("通常攻撃", "眠りの息"):
            if self.taunter():
                target = self.taunter().name   # 挑発中は単体行動が騎士に向く
            elif target is None or not self.hero(target).alive:
                target = self.alive_heroes()[0].name
        if action == "通常攻撃":
            h = self.hero(target)
            self.damage_hero(h, self.boss_phys_expected(h) * self.var())
            b.charged = False
        elif action == "なぎ払い":
            for h in self.alive_heroes():
                self.damage_hero(h, self.boss_phys_expected(h, SWEEP_POWER) * self.var())
            b.charged = False
        elif action in ("炎のブレス", "冷気のブレス"):
            elem = "炎" if action == "炎のブレス" else "冷"
            for h in self.alive_heroes():
                self.damage_hero(h, self.breath_expected(h, elem) * self.var())
        elif action == "眠りの息":
            h = self.hero(target)
            if h.alive and "眠り" not in h.ailments and not h.sleep_guard:  # 無効なら無駄撃ち
                h.add_ailment("眠り", SLEEP_TURNS)
        elif action == "毒の霧":
            for h in self.alive_heroes():
                h.add_ailment("毒", POISON_ON_PARTY[1] + 1, POISON_ON_PARTY[0])
        elif action == "威圧の咆哮":
            for h in self.alive_heroes():
                h.add_ailment("攻撃ダウン", AIL_TURNS["攻撃ダウン"] + 1)
        elif action == "力をためる":
            b.charged = True
        elif action == "自己回復":
            b.hp = min(b.max_hp, b.hp + int(round(b.max_hp * SELF_HEAL_RATIO)))
        elif action == "自己浄化":
            b.cleanse()
        elif action == "バフ解除":
            for h in self.alive_heroes():
                h.buffs.clear(); h.regen = 0   # 攻撃強化・魔力増幅・鉄壁・防護・守護・再生・魔力の泉・挑発
        if action in BOSS_CT:
            b.cooldowns[action] = BOSS_CT[action]   # 使った直後から数える（ターン終了時に1減る）
        self.log.append((self.turn, "ボス", action, target))

    # ---------------------------------------------------------- パーティ
    def hero_can(self, h, cmd):
        if cmd in ITEMS: return self.items.get(cmd, 0) > 0
        return h.mp >= COST.get(cmd, 0) and h.ready(cmd)

    def max_boost(self, h, cmd):
        return 0 if cmd in NO_BOOST else min(BP_USE_MAX, h.bp)

    def hero_act(self, h, cmd, target=None, bp=0):
        if cmd == "防御":
            self.log.append((self.turn, h.name, cmd, None)); return
        if not self.hero_can(h, cmd):
            cmd, target = "攻撃", None
        bp = max(0, min(bp or 0, self.max_boost(h, cmd)))
        b = self.boss
        k = bp  # 持続の延長
        if cmd == "攻撃":
            for _ in range(1 + bp):
                if b.hp <= 0: break
                self.damage_boss(self.hero_phys_expected(h) * self.var())
        elif cmd in ("強撃", "急所突き"):
            self.damage_boss(self.hero_phys_expected(h, PHYS_POWER[cmd]) * (1 + bp) * self.var())
        elif cmd == "脱力の刃":
            self.damage_boss(self.hero_phys_expected(h, PHYS_POWER[cmd]) * (1 + bp) * self.var())
            b.add_ailment("攻撃ダウン", AIL_TURNS["攻撃ダウン"] + 1 + k)
        elif cmd == "毒の刃":
            self.damage_boss(self.hero_phys_expected(h, PHYS_POWER[cmd]) * (1 + bp) * self.var())
            b.add_ailment("毒", POISON_ON_BOSS[1] + 1 + k, POISON_ON_BOSS[0])
        elif cmd == "守備崩し":
            b.add_ailment("守備ダウン", AIL_TURNS["守備ダウン"] + 1 + k)
        elif cmd in MAG_POWER:
            self.damage_boss(self.hero_mag_expected(h, MAG_POWER[cmd]) * (1 + bp) * self.var())
        elif cmd == "挑発":
            h.buffs["挑発"] = BUFF_TURNS["挑発"] + 1
        elif cmd == "鉄壁":
            h.buffs["鉄壁"] = BUFF_TURNS["鉄壁"] + 1 + k
        elif cmd == "防護の陣":
            for t in self.alive_heroes(): t.buffs["防護"] = BUFF_TURNS["防護"] + 1 + k
        elif cmd == "鼓舞":
            t = self.hero(target) if target else h
            if not t.alive: t = h
            t.buffs["攻撃強化"] = BUFF_TURNS["攻撃強化"] + 1 + k
        elif cmd == "魔力増幅":
            h.buffs["魔力増幅"] = BUFF_TURNS["魔力増幅"] + 1 + k
        elif cmd == "守護の祈り":
            for t in self.alive_heroes(): t.buffs["守護"] = BUFF_TURNS["守護"] + 1 + k
        elif cmd == "再生の祈り":
            amt = int(round(h.mag * HEAL_POWER["再生"]))
            for t in self.alive_heroes():
                t.buffs["再生"] = BUFF_TURNS["再生"] + 1 + k; t.regen = amt
        elif cmd == "魔力の泉":
            for t in self.alive_heroes(): t.buffs["魔力の泉"] = BUFF_TURNS["魔力の泉"] + 1 + k
        elif cmd == "回復":
            t = self.hero(target) if target else h
            if not t.alive:
                t = min(self.alive_heroes(), key=lambda x: x.hp / x.max_hp)
            t.hp = min(t.max_hp, t.hp + int(round(self.heal_expected(h, "回復", bp) * self.var())))
        elif cmd == "全体回復":
            for t in self.alive_heroes():
                t.hp = min(t.max_hp, t.hp + int(round(self.heal_expected(h, "全体回復", bp) * self.var())))
        elif cmd == "浄化":
            for t in self.alive_heroes():
                if "眠り" in t.ailments: t.sleep_guard = SLEEP_GUARD + 1
                t.cleanse()
        elif cmd == "蘇生":
            dead = [x for x in self.heroes if not x.alive]
            if not dead:
                self.log.append((self.turn, h.name, "蘇生（不発）", target)); return
            t = self.hero(target) if target and not self.hero(target).alive else dead[0]
            t.hp = max(1, int(t.max_hp * REVIVE_RATIO[bp])); t.bp = 0
        elif cmd in ITEMS:
            _, scope, kind, amt = ITEMS[cmd]
            if scope == "all":
                ts = self.alive_heroes()
            else:
                t = self.hero(target) if target else h
                ts = [t if t.alive else h]   # 対象が戦闘不能なら自分に
            for t in ts:
                if kind == "mp": t.mp = min(t.max_mp, t.mp + amt)
                elif kind == "hp": t.hp = min(t.max_hp, t.hp + amt)
                elif kind == "cleanse":
                    if "眠り" in t.ailments: t.sleep_guard = SLEEP_GUARD + 1
                    t.cleanse()
            self.items[cmd] -= 1
            target = ts[0].name if scope == "one" else None
        if cmd not in ITEMS:
            h.mp -= COST.get(cmd, 0)
        if cmd in HERO_CT:
            h.cooldowns[cmd] = HERO_CT[cmd]
        if bp:
            h.bp -= bp; h.boosted = True
        self.log.append((self.turn, h.name, f"{cmd}（BP{bp}）" if bp else cmd, target))

    # ---------------------------------------------------------- 1ターン
    def step(self, party_policy, boss_policy):
        cmds = {}
        for h in self.alive_heroes():
            c = party_policy(self, h)
            cmds[h.name] = tuple(c) + (0,) * (3 - len(c))
        for h in self.heroes:
            h.defending = h.alive and cmds.get(h.name, ("",))[0] == "防御"
            h.boosted = False
        jitter = (lambda: 1.0) if self.deterministic else (lambda: self.rng.uniform(0.75, 1.0))
        order = [(1e9 if h.defending else h.spd * jitter(), h.name) for h in self.alive_heroes()]
        order.append((self.boss.spd * jitter(), "ボス"))
        order.sort(reverse=True)
        for _, who in order:
            if self.over(): break
            if who == "ボス":
                for _ in range(2 if self.boss.phase == 2 else 1):
                    if self.over(): break
                    self.boss_act(*boss_policy(self))
            else:
                h = self.hero(who)
                if not h.alive: continue
                if "眠り" in h.ailments:   # 眠りは行動を飛ばす。BPは消費しない
                    self.log.append((self.turn, h.name, "眠っていて動けない", None))
                    h.ailments["眠り"] -= 1
                    if h.ailments["眠り"] <= 0:
                        del h.ailments["眠り"]; h.sleep_guard = SLEEP_GUARD + 1
                    continue
                self.hero_act(h, *cmds[who])
        if not self.over():
            self.end_of_turn()
        self.turn += 1

    def end_of_turn(self):
        # 1) 毒ダメージ
        for h in self.alive_heroes():
            if "毒" in h.ailments: self.damage_hero(h, h.poison_dmg, wake=False)
        if "毒" in self.boss.ailments: self.damage_boss(self.boss.poison_dmg)
        if self.over(): return
        # 2) パーティの自然回復と、再生・魔力の泉（ボスは自然回復しない）
        for h in self.alive_heroes():
            hp_gain = round(h.max_hp * HP_REGEN) + (h.regen if "再生" in h.buffs else 0)
            mp_gain = round(h.max_mp * MP_REGEN) + (MP_SPRING if "魔力の泉" in h.buffs else 0)
            h.hp = min(h.max_hp, h.hp + hp_gain)
            h.mp = min(h.max_mp, h.mp + mp_gain)
        # 3) ブーストしなかった生存者のBP+1
        for h in self.alive_heroes():
            if not h.boosted: h.bp = min(BP_MAX, h.bp + 1)
            h.boosted = False
        # 4) 残りターン・クールタイムを減らす
        for u in self.heroes + [self.boss]:
            if isinstance(u, Hero): u.defending = False
            for d in (u.buffs, u.ailments, u.cooldowns):
                for k in list(d):
                    if k == "眠り": continue  # 眠りは行動を飛ばした回数で減る
                    d[k] -= 1
                    if d[k] <= 0:
                        del d[k]
                        if k == "毒": u.poison_dmg = 0
                        if k == "再生": u.regen = 0
            if isinstance(u, Hero) and u.sleep_guard > 0: u.sleep_guard -= 1

    def over(self):
        return self.boss.hp <= 0 or not self.alive_heroes() or self.turn > TURN_LIMIT

    def result(self):
        if self.boss.hp <= 0: return "party"
        if not self.alive_heroes(): return "boss"
        return "timeout"

    def run(self, party_policy, boss_policy):
        while not self.over():
            self.step(party_policy, boss_policy)
        return self.result(), self.turn - 1


# ================================================================ パーティの方針（スクリプト）
PARTY_STYLES = {
    # heal/heal_all: 回復の閾値, taunt: 挑発, protect: 鉄壁・防護の陣, guard_pray: 守護の祈り, regen: 再生の祈り,
    # atk_buff: アサシンが魔法使いに鼓舞, amp: 魔力増幅, debuff: アサシンのデバフ, nuke: 大魔法の使い方,
    # guard: ため攻撃に防御で備える, cleanse: 浄化する人数, boost: ブーストの使い方,
    # items: 道具を使う（攻撃一辺倒は使わない）, mage_mp: 魔法使いにも聖水を回す
    #   boost="save3": BP3以上たまったら大技に3つぎ込む / "spend": たまったらすぐ使う / "heal": 回復を優先して使う
    "balanced":   dict(heal=0.5, heal_all=0.6, taunt=True, protect=True, guard_pray=False, regen=False,
                       atk_buff=False, amp=True, debuff=True, nuke="amp", guard=True, cleanse=2, boost="save3", items=True, mage_mp=True),
    "aggressive": dict(heal=0.3, heal_all=0.35, taunt=False, protect=False, guard_pray=False, regen=False,
                       atk_buff=False, amp=False, debuff=False, nuke="always", guard=False, cleanse=4,
                       boost="spend", items=False, mage_mp=False),
    "buff":       dict(heal=0.5, heal_all=0.6, taunt=True, protect=True, guard_pray=True, regen=False,
                       atk_buff=True, amp=True, debuff=False, nuke="amp", guard=False, cleanse=2, boost="save3",
                       items=True, mage_mp=True),
    "debuff":     dict(heal=0.5, heal_all=0.6, taunt=False, protect=False, guard_pray=False, regen=False,
                       atk_buff=False, amp=False, debuff=True, nuke="always", guard=True, cleanse=2,
                       boost="save3", items=True, mage_mp=True),
    "defensive":  dict(heal=0.7, heal_all=0.75, taunt=True, protect=True, guard_pray=True, regen=True,
                       atk_buff=False, amp=False, debuff=False, nuke="always", guard=True, cleanse=1,
                       boost="save3", items=True, mage_mp=True),
}
STYLE_LABELS = {"balanced": "バランス型", "aggressive": "攻撃一辺倒", "buff": "バフ重視",
                "debuff": "デバフ重視", "defensive": "守り重視"}

# ばらつきのあるパーティ（人のプレイヤーに近づけるための揺らぎ）
NOISY = dict(eps=0.1, jitter=0.1)

DAMAGE_CMDS = {"攻撃", "強撃", "急所突き", "脱力の刃", "毒の刃", "攻撃魔法", "大魔法", "聖なる光"}


def _random_command(bt: Battle, h: Hero, rng: random.Random):
    """そのキャラが今使える行動から1つを無作為に選ぶ（対象・BPも無作為）。人の「うっかり」や気まぐれの代わり"""
    alive = bt.alive_heroes()
    dead = [x for x in bt.heroes if not x.alive]
    cands = []
    for c in HERO_SKILLS[h.name]:
        if not bt.hero_can(h, c):
            continue
        if c == "蘇生":
            if dead: cands.append((c, rng.choice(dead).name))
        elif c in ("回復", "鼓舞") or (c in ITEMS and ITEMS[c][1] == "one"):
            cands.append((c, rng.choice(alive).name))
        else:
            cands.append((c, None))
    c, t = rng.choice(cands)
    return c, t, rng.randint(0, bt.max_boost(h, c))


def make_party_policy(style="balanced", eps=0.0, jitter=0.0, seed=None):
    """style: 方針。eps: 毎回この確率で、方針を無視して使える行動から無作為に選ぶ。
    jitter: 回復の閾値（heal, heal_all）を戦闘ごとに ±jitter の範囲で揺らす。
    eps=0, jitter=0（既定）は規則的なパーティ。乱数はバトルとは別の系列（seed）を使う"""
    cfg = dict(PARTY_STYLES[style])
    rng = random.Random(seed)
    if jitter:
        cfg["heal"] = min(0.95, max(0.05, cfg["heal"] + rng.uniform(-jitter, jitter)))
        cfg["heal_all"] = min(0.95, max(0.05, cfg["heal_all"] + rng.uniform(-jitter, jitter)))

    def policy(bt: Battle, h: Hero):
        if eps and rng.random() < eps:
            return _random_command(bt, h, rng)
        c = scripted(bt, h)
        return c if len(c) == 3 else (c[0], c[1], 0)

    def dmg_boost(h, big):
        """ダメージ行動に注ぐBP。big: 大技かどうか"""
        mode = cfg["boost"]
        if mode == "spend":
            return min(BP_USE_MAX, h.bp) if h.bp >= 2 else 0
        if mode == "save3":
            if big and h.bp >= 3: return 3
            return 1 if h.bp >= BP_MAX else 0   # 上限に達したら1つ使ってあふれを防ぐ
        if mode == "heal":
            return 1 if h.bp >= BP_MAX else 0
        return 0

    def item_command(bt, h, low, mid, ailing, asleep):
        """道具の使い方。回復役が動けないときの立て直しと、MP切れの補給。
        HP回復と聖水は騎士、異常状態の解除はアサシンが受け持つ（同じ道具を2人で重ねて使わないため）。
        受け持ちが戦闘不能なら、生きている誰かが代わりに使う"""
        if not cfg["items"]:
            return None
        can = lambda c: bt.hero_can(h, c)
        alive = bt.alive_heroes()
        pr, mage = bt.hero("僧侶"), bt.hero("魔法使い")
        healer_ok = pr.alive and "眠り" not in pr.ailments and pr.mp >= COST["回復"]
        cleanse_ok = healer_ok and pr.ready("浄化") and pr.mp >= COST["浄化"]

        def duty(main):
            m = bt.hero(main)
            if m.alive and "眠り" not in m.ailments:
                return h is m
            return h is next((x for x in alive if "眠り" not in x.ailments), h)

        # 異常状態の解除（アサシン）：眠った回復役を起こす、毒などを全体で消す
        if duty("アサシン"):
            if len(ailing) >= 3 and not cleanse_ok and can("全体浄化薬"):
                return ("全体浄化薬", None)
            # 眠った僧侶は次の行動を飛ばせば起きるので、回復が急ぎのときだけ起こす
            if pr in asleep and pr is not h and (low or len(mid) >= 2) and can("浄化薬"):
                return ("浄化薬", "僧侶")
        # HP回復とMP補給（騎士）
        if duty("騎士"):
            if not healer_ok:
                if len(mid) >= 3 and can("全体回復薬"): return ("全体回復薬", None)
                if low and can("回復薬"): return ("回復薬", low[0].name)
            if pr.alive and pr.mp < COST["全体回復"] and can("魔法の聖水"): return ("魔法の聖水", "僧侶")
            if cfg["mage_mp"] and mage.alive and mage.mp < COST["攻撃魔法"] and can("魔法の聖水"):
                return ("魔法の聖水", "魔法使い")
        return None

    def scripted(bt: Battle, h: Hero):
        RESERVE = COST["全体回復"] + COST["蘇生"]  # 僧侶が緊急用に残しておくMP
        alive = bt.alive_heroes()
        ratio_ = lambda x: x.hp / x.max_hp
        low = sorted([x for x in alive if ratio_(x) < cfg["heal"]], key=ratio_)
        mid = [x for x in alive if ratio_(x) < cfg["heal_all"]]
        dead = [x for x in bt.heroes if not x.alive]
        ailing = [x for x in alive if x.ailments]
        asleep = [x for x in alive if "眠り" in x.ailments]
        b = bt.boss
        can = lambda c: bt.hero_can(h, c)
        taunter = bt.taunter()

        # ためられたら、狙われうる者は倒されそうなら防御
        exposed = (taunter is None) or (taunter is h)
        if cfg["guard"] and b.charged and exposed and h.hp <= bt.boss_phys_expected(h, charged=True) * 1.1:
            return ("防御", None)
        # 道具（騎士とアサシンが仲間に使う。いなければ本人が自分に使う）
        it = item_command(bt, h, low, mid, ailing, asleep)
        if it: return it

        if h.name == "騎士":
            if cfg["taunt"] and taunter is None and can("挑発"):
                return ("挑発", None)
            if cfg["protect"]:
                if not any("防護" in x.buffs for x in alive) and can("防護の陣") and len(mid) >= 1:
                    return ("防護の陣", None, 1 if h.bp >= 4 else 0)
                if taunter is h and "鉄壁" not in h.buffs and can("鉄壁"):
                    return ("鉄壁", None)
            if can("強撃"): return ("強撃", None, dmg_boost(h, big=False))
            return ("攻撃", None, dmg_boost(h, big=False))
        if h.name == "アサシン":
            mage = bt.hero("魔法使い")
            if cfg["atk_buff"] and mage.alive and "攻撃強化" not in mage.buffs and can("鼓舞"):
                return ("鼓舞", "魔法使い", 1 if h.bp >= 4 else 0)
            if cfg["debuff"]:
                bb = 1 if (cfg["boost"] != "spend" and h.bp >= 4) else 0
                if "守備ダウン" not in b.ailments and can("守備崩し"): return ("守備崩し", None, bb)
                if "攻撃ダウン" not in b.ailments and can("脱力の刃"): return ("脱力の刃", None, bb)
                if "毒" not in b.ailments and can("毒の刃"): return ("毒の刃", None, bb)
            if can("急所突き"): return ("急所突き", None, dmg_boost(h, big=True))
            return ("攻撃", None, dmg_boost(h, big=False))
        if h.name == "魔法使い":
            if cfg["amp"] and "魔力増幅" not in h.buffs and can("魔力増幅") and h.bp >= 2:
                return ("魔力増幅", None)
            nuke_ok = {"always": True, "never": False, "half": b.hp / b.max_hp < 0.5,
                       "amp": "魔力増幅" in h.buffs or b.hp / b.max_hp < 0.25}[cfg["nuke"]]
            if nuke_ok and can("大魔法"): return ("大魔法", None, dmg_boost(h, big=True))
            if can("攻撃魔法"): return ("攻撃魔法", None, dmg_boost(h, big=cfg["nuke"] == "never"))
            return ("攻撃", None)
        if h.name == "僧侶":
            hb = 0
            if cfg["boost"] == "heal" or len(low) >= 2:
                hb = min(2, h.bp) if (len(low) >= 1 and h.bp >= 2) else 0
            if dead and can("蘇生"): return ("蘇生", dead[0].name, min(BP_USE_MAX, h.bp) if h.bp >= 3 else 0)
            if len(mid) >= 2 and can("全体回復"): return ("全体回復", None, hb)
            if low and can("回復"): return ("回復", low[0].name, hb)
            if (len(ailing) >= cfg["cleanse"] or asleep) and can("浄化"): return ("浄化", None)
            if cfg["guard_pray"] and not any("守護" in x.buffs for x in alive) and can("守護の祈り") \
                    and h.mp >= RESERVE:
                return ("守護の祈り", None)
            if cfg["regen"] and not any("再生" in x.buffs for x in alive) and can("再生の祈り") \
                    and h.mp >= RESERVE:
                return ("再生の祈り", None)
            hurt = [x for x in alive if ratio_(x) < 0.8]
            if hurt and h.mp >= RESERVE + COST["回復"]: return ("回復", min(hurt, key=ratio_).name)
            if h.mp >= RESERVE + COST["聖なる光"] + 30 and can("聖なる光"):
                return ("聖なる光", None, dmg_boost(h, big=False))
            return ("攻撃", None, dmg_boost(h, big=False))
        return ("攻撃", None)

    return policy


# ================================================================ ボスの方針（ベースライン）
def _target_needed(act):
    return act in ("通常攻撃", "眠りの息")


def boss_random(bt: Battle):
    act = bt.rng.choice(bt.boss_available())
    tgt = bt.rng.choice(bt.alive_heroes()).name if _target_needed(act) else None
    return act, tgt


# オクトパストラベラー風（重み付き）：状況を見ない「行動テーブル」型。強い全体技ほど重く、自分向けの技は軽くした。
# 重みは、全体攻撃と状態異常を主に使い、単体攻撃は少ない「ボスらしい」配分として決め、
# 完全ランダムより弱くならないこと（予備実験）だけを確かめた。強さを最適化したものではない
WEIGHTS = {"通常攻撃": 1, "なぎ払い": 2, "炎のブレス": 4, "冷気のブレス": 4, "眠りの息": 2, "毒の霧": 3,
           "力をためる": 2, "自己回復": 1, "自己浄化": 1, "バフ解除": 2, "威圧の咆哮": 3}


def boss_weighted(bt: Battle):
    """オクトパストラベラー風（重み付き）：いま使えるスキルから重み付きで抽選する（状況は見ない）。
    ためは次の物理攻撃（通常攻撃・なぎ払い）まで残る"""
    av = bt.boss_available()
    act = bt.rng.choices(av, weights=[WEIGHTS[a] for a in av])[0]
    tgt = bt.rng.choice(bt.alive_heroes()).name if _target_needed(act) else None
    return act, tgt


PRIORITY = {"僧侶": 3, "魔法使い": 2, "アサシン": 1, "騎士": 0}  # とどめで優先する相手


def boss_ail_cost(b: Boss):
    """自分の異常状態の損（残りの毒ダメージ＋ステータス低下のおおよその損）"""
    return b.poison_dmg * b.ailments.get("毒", 0) + 150 * b.ailments.get("守備ダウン", 0) \
        + 100 * b.ailments.get("攻撃ダウン", 0)


def boss_smart(bt: Battle):
    """ルール型（状況判断あり）。判断テストの正解の原型。クールタイム中のスキルは飛ばして次の候補へ"""
    b, alive = bt.boss, bt.alive_heroes()
    av = set(bt.boss_available())
    pr, mage = bt.hero("僧侶"), bt.hero("魔法使い")
    taunter = bt.taunter()
    cands = bt.boss_targets()
    cleanse_ready = pr.alive and "眠り" not in pr.ailments and pr.ready("浄化") and pr.mp >= COST["浄化"]
    kill = lambda h: bt.boss_phys_expected(h) * 0.9 >= h.hp
    can_sleep = lambda h: h.alive and "眠り" not in h.ailments and not h.sleep_guard and not taunter
    # 1. 狙える相手の中に倒せる相手がいれば倒す（回復役を優先）
    killable = [h for h in cands if kill(h)]
    if killable:
        return "通常攻撃", max(killable, key=lambda h: PRIORITY[h.name]).name
    # 2. 挑発のせいで倒せる相手を狙えないなら、バフ解除で挑発を消す
    if taunter and "バフ解除" in av and any(kill(h) for h in alive if h is not taunter):
        return "バフ解除", None
    # 3. 自分の異常状態が重いなら解除
    if boss_ail_cost(b) >= 900 and "自己浄化" in av:
        return "自己浄化", None
    # 4. BPのたまった魔法使いの大技に備える（魔力増幅を消す / 眠らせる）
    if mage.alive and mage.bp >= 3 and "眠り" not in mage.ailments:
        if "魔力増幅" in mage.buffs and "バフ解除" in av:
            return "バフ解除", None
        if "眠りの息" in av and can_sleep(mage):
            return "眠りの息", "魔法使い"
    # 5. バフ（挑発を含む）が重なっていたら解除
    if "バフ解除" in av and sum(len(h.buffs) for h in alive) >= 5:
        return "バフ解除", None
    # 6. HPが低ければ回復
    if b.hp / b.max_hp < 0.3 and "自己回復" in av:
        return "自己回復", None
    # 7. 回復役を眠らせる（挑発中は僧侶を狙えない。眠り耐性中は無駄）
    if "眠りの息" in av and can_sleep(pr) and pr.mp >= COST["回復"] and len(alive) >= 3:
        return "眠りの息", "僧侶"
    # 8. 相手の浄化が使えない間に、毒の霧
    if "毒の霧" in av and len([h for h in alive if "毒" not in h.ailments]) >= 3 and not cleanse_ready:
        return "毒の霧", None
    # 9. ため済みなら、なぎ払いと単体攻撃の有利な方
    single_t = min(cands, key=lambda h: h.hp - bt.boss_phys_expected(h))
    single = min(single_t.hp, bt.boss_phys_expected(single_t))
    if b.charged:
        sweep = sum(min(h.hp, bt.boss_phys_expected(h, SWEEP_POWER)) for h in alive)
        if "なぎ払い" in av and sweep > single:
            return "なぎ払い", None
        return "通常攻撃", single_t.name
    # 10. 強化中の相手がいれば弱体化（フェーズ2）
    if "威圧の咆哮" in av and any(("攻撃強化" in h.buffs or "魔力増幅" in h.buffs) for h in alive) \
            and not any("攻撃ダウン" in h.ailments for h in alive):
        return "威圧の咆哮", None
    # 11. 全体攻撃が有効なら、耐性を見て属性を選ぶ
    if len(alive) >= 3:
        opts = []
        if "炎のブレス" in av: opts.append((sum(min(h.hp, bt.breath_expected(h, "炎")) for h in alive), "炎のブレス"))
        if "冷気のブレス" in av: opts.append((sum(min(h.hp, bt.breath_expected(h, "冷")) for h in alive), "冷気のブレス"))
        if opts:
            best = max(opts)
            if best[0] > single * 1.3:
                return best[1], None
    # 12. ためてから一撃
    if "力をためる" in av and bt.rng.random() < 0.5:
        return "力をためる", None
    return "通常攻撃", single_t.name


def boss_smart_self(bt: Battle):
    """ルール型（自分の情報のみ）。パーティのHP・MP・BP・バフ・異常状態・耐性・挑発は見ない。
    見てよいのは自分の状態（HP・フェーズ・ため・異常状態・クールタイム）と、生きている相手の名前だけ。
    選んだスキルがクールタイム中なら次の候補へ。どれも使えなければ通常攻撃"""
    b = bt.boss
    av = set(bt.boss_available())
    names = [h.name for h in bt.alive_heroes()]  # 対象を指定するために名前だけ使う
    if boss_ail_cost(b) >= 900 and "自己浄化" in av:
        return "自己浄化", None
    if b.hp / b.max_hp < 0.3 and "自己回復" in av:
        return "自己回復", None
    if b.charged:
        return ("なぎ払い", None) if "なぎ払い" in av else ("通常攻撃", bt.rng.choice(names))
    r = bt.rng.random()
    order = (["力をためる"] if r < 0.25 else ["毒の霧"] if r < 0.40 else ["眠りの息"] if r < 0.50 else []) \
        + bt.rng.sample(["炎のブレス", "冷気のブレス"], 2) + ["力をためる", "毒の霧"]
    for a in order:
        if a in av:
            return a, (bt.rng.choice(names) if a == "眠りの息" else None)
    return "通常攻撃", bt.rng.choice(names)


BOSSES = {"ランダム": boss_random, "オクトパストラベラー風（重み付き）": boss_weighted,
          "ルール型（自分の情報のみ）": boss_smart_self, "ルール型（状況判断あり）": boss_smart}


# ================================================================ バランス検証
def evaluate(boss_policy, style, n=1000, eps=0.0, jitter=0.0, boss_hp=None, items=None):
    """items: None なら既定の個数。0 なら道具なし。dict なら個数を指定"""
    global ITEM_COUNT
    old = ITEM_COUNT
    if items is not None:
        ITEM_COUNT = {k: 0 for k in ITEMS} if items == 0 else {**{k: 0 for k in ITEMS}, **items}
    try:
        res, turns, used = [], [], []
        for s in range(n):
            bt = Battle(seed=s, boss_hp=boss_hp)
            r, t = bt.run(make_party_policy(style, eps=eps, jitter=jitter, seed=10_000 + s), boss_policy)
            res.append(r); turns.append(t); used.append(sum(ITEM_COUNT.values()) - sum(bt.items.values()))
    finally:
        ITEM_COUNT = old
    return {"boss_win": res.count("boss") / n, "timeout": res.count("timeout") / n,
            "turns_mean": statistics.mean(turns), "items_used": statistics.mean(used)}


if __name__ == "__main__":
    print(f"{'ボスAI':<22}{'パーティ':<10}{'ボス勝率':>8}{'時間切れ':>8}{'平均T':>7}{'道具':>6}")
    for bn, bp in BOSSES.items():
        for st in PARTY_STYLES:
            r = evaluate(bp, st)
            print(f"{bn:<22}{STYLE_LABELS[st]:<10}{r['boss_win']:>8.2f}{r['timeout']:>8.2f}"
                  f"{r['turns_mean']:>7.1f}{r['items_used']:>6.1f}")
