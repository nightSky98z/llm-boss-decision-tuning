"""real版のボス戦シミュレータ：battle_sim.py に、実際のゲームに近い要素を足したもの

■ 目的
  主な結果が、乱数の少ない元のルールに頼っていないかを確かめるため、会心や命中のぶれがある戦闘を作る。

■ やり方
  RealBattle は battle_sim.Battle を継いで、次の要素を足す。要素はそれぞれ切れ、すべて切る
  （RealBattle(features=set())）と battle_sim.Battle とまったく同じ戦闘になる。
  【足した要素（FEATURES）】
    crit    会心の一撃：物理攻撃のダメージ1回ごとに会心率で1.5倍
              ボス 通常攻撃10%・なぎ払い5% ／ アサシン15%（急所突き40%） ／ ほか5%
    hit     命中と回避：外れるとダメージ0で、眠りも覚めない。パーティへ95%（アサシンへは85%）、ボスへ95%
    ailment 状態異常の成功率：ボス→パーティ 眠り80%（騎士へは50%）・毒90%・攻撃ダウン90%、パーティ→ボス 85%
    spread  振れ幅：ダメージと回復量の振れ幅を ±10% から ±15% にする
    order   行動順の表示：このターンにまだ動いていないキャラを pending_actors() で返す（ルールは変えない）
  パーティの操作のばらつき（5%の確率で使える行動から無作為に選ぶ）は party_policy_real の側で入れる。
  魔法・ブレス・回復・道具は、会心も外れもしない。会心と外れは、外れを先に判定する。
  【ボスのHP】要素を入れるとルール型ボスの勝率が下がるので、REAL_BOSS_HP で戻す（tune で選んだ値）
  【期待値とばらつき】phys_dist（1回の物理ダメージの平均・ふだんの幅・会心のときの幅）・
    kill_prob（1回の物理攻撃で倒せる確率）・boss_attack_kill_prob（ボスの通常攻撃で倒せる確率）

■ 回し方
  python real/battle_sim_real.py          # 元とreal版で、ルール型ボスの勝率を比べる
  python real/battle_sim_real.py tune     # ボスHPを選び直す
  ほかのファイルからは import real_env の後に import して使う

■ 保存先
  なし（画面に表示するだけ）
"""
from __future__ import annotations

import random
import statistics
import sys

import real_env  # noqa: F401  以前のファイル（親フォルダ）を読めるようにする
import battle_sim as B

BaseBattle = B.Battle   # 元の Battle（real_env.install で battle_sim.Battle が差し替わっても、こちらは元のまま）

FEATURES = frozenset({"crit", "hit", "ailment", "spread", "order"})

CRIT_MULT = 1.5
BOSS_CRIT = {"通常攻撃": 0.10, "なぎ払い": 0.05}
HERO_CRIT = {"騎士": 0.05, "アサシン": 0.15, "魔法使い": 0.05, "僧侶": 0.05}
SKILL_CRIT = {"急所突き": 0.40}
PHYS_CMDS = {"攻撃", "強撃", "急所突き", "脱力の刃", "毒の刃"}
BOSS_PHYS = {"通常攻撃", "なぎ払い"}

HIT_ON_HERO = {"アサシン": 0.85}          # それ以外は HIT_DEFAULT
HIT_DEFAULT = 0.95
HIT_ON_BOSS = 0.95

# 成功率を70%前後にすると、ボスへの弱体に頼るパーティ（バランス型・デバフ重視・切り替え型）だけが大きく弱くなり、
# ボスHPでそろえられなかった（ルール型ボスの勝率が+17〜+26ポイント）。そのため穏やかな値にした
AIL_ON_HERO = {"眠り": 0.80, "毒": 0.90, "攻撃ダウン": 0.90}
SLEEP_ON_KNIGHT = 0.50
AIL_ON_BOSS = 0.85

SPREAD_REAL = 0.15                        # 元のルールでは 0.10
PARTY_EPS = 0.05                          # パーティの操作のばらつき
REAL_BOSS_HP = 13000
# ボスHPの選び方：ルール型ボスの勝率の4パーティ平均が元とそろう値（各500戦で、元 53.3%、HP13000 52.5%）。
# パーティごとのずれは残る（バフ重視が下がり、ほかが上がる）。バフ重視は物理攻撃が多く、会心の恩恵が大きいため


def hero_crit_rate(name, cmd):
    return SKILL_CRIT.get(cmd, HERO_CRIT.get(name, 0.0))


def hit_on_hero(name):
    return HIT_ON_HERO.get(name, HIT_DEFAULT)


class RealBattle(BaseBattle):
    def __init__(self, seed=0, deterministic=False, boss_hp=None, features=FEATURES):
        feats = frozenset(features) if not deterministic else frozenset()
        if boss_hp is None and feats:
            boss_hp = REAL_BOSS_HP
        super().__init__(seed=seed, deterministic=deterministic, boss_hp=boss_hp)
        self.features = feats
        self._phys = None            # ("boss", 行動) か ("hero", キャラ名, コマンド)。物理攻撃の処理中だけ
        self._missed = False         # パーティの物理攻撃が外れたか（脱力・毒の状態異常を止める）
        self.crit_log, self.miss_log, self.resist_log = [], [], []

    # ---------------------------------------------------------- 振れ幅
    def var(self):
        if "spread" in self.features:
            return self.rng.uniform(1 - SPREAD_REAL, 1 + SPREAD_REAL)
        return super().var()

    # ---------------------------------------------------------- 命中・会心
    def damage_hero(self, h, d, wake=True):
        if self._phys and self._phys[0] == "boss":
            act = self._phys[1]
            if "hit" in self.features and self.rng.random() >= hit_on_hero(h.name):
                self.miss_log.append((self.turn, "ボス", act, h.name))
                return
            if "crit" in self.features and self.rng.random() < BOSS_CRIT.get(act, 0.0):
                self.crit_log.append((self.turn, "ボス", act, h.name))
                d *= CRIT_MULT
        super().damage_hero(h, d, wake)

    def damage_boss(self, d):
        if self._phys and self._phys[0] == "hero":
            _, name, cmd = self._phys
            if "hit" in self.features and self.rng.random() >= HIT_ON_BOSS:
                self.miss_log.append((self.turn, name, cmd, "ボス"))
                self._missed = True
                return
            if "crit" in self.features and self.rng.random() < hero_crit_rate(name, cmd):
                self.crit_log.append((self.turn, name, cmd, "ボス"))
                d *= CRIT_MULT
        super().damage_boss(d)

    # ---------------------------------------------------------- 状態異常の成功率
    def _wrap_ailments(self, units, chance):
        """units の add_ailment を一時的に差し替える。chance(unit, 状態異常名) が成功率"""
        rng = self.rng

        def wrap(u):
            orig = u.add_ailment

            def add(name, turns, dmg=0):
                p = chance(u, name)
                if p >= 1.0 or rng.random() < p:
                    orig(name, turns, dmg)
                else:
                    self.resist_log.append((self.turn, getattr(u, "name", "ボス"), name))
            return add

        for u in units:
            u.add_ailment = wrap(u)

    @staticmethod
    def _unwrap(units):
        for u in units:
            u.__dict__.pop("add_ailment", None)

    # ---------------------------------------------------------- 行動
    def boss_act(self, action, target=None):
        if action in BOSS_PHYS and action in self.boss_available():
            self._phys = ("boss", action)
        heroes = list(self.heroes)
        if "ailment" in self.features:
            def chance(h, name):
                if name == "眠り" and h.name == "騎士":
                    return SLEEP_ON_KNIGHT
                return AIL_ON_HERO.get(name, 1.0)
            self._wrap_ailments(heroes, chance)
        try:
            super().boss_act(action, target)
        finally:
            self._phys = None
            self._unwrap(heroes)

    def hero_act(self, h, cmd, target=None, bp=0):
        if cmd in PHYS_CMDS and self.hero_can(h, cmd):
            self._phys = ("hero", h.name, cmd)
        self._missed = False
        b = self.boss
        if "ailment" in self.features or "hit" in self.features:
            def chance(u, name):
                if self._missed:                       # 外れた攻撃の状態異常はかからない
                    return 0.0
                return AIL_ON_BOSS if "ailment" in self.features else 1.0
            self._wrap_ailments([b], chance)
        try:
            super().hero_act(h, cmd, target, bp)
        finally:
            self._phys = None
            self._missed = False
            self._unwrap([b])

    # ---------------------------------------------------------- 行動順の表示
    def pending_actors(self):
        """このターンにまだ動いていないパーティのキャラ（ボスの後に動く）。order が切ってあれば None"""
        if "order" not in self.features:
            return None
        done = {who for t, who, _, _ in self.log if t == self.turn}
        return [h.name for h in self.alive_heroes() if h.name not in done]


# ================================================================ パーティの動き（操作のばらつき）
def party_policy_real(party, seed, eps=PARTY_EPS):
    """閉ループと同じパーティの動き（llm_closed_loop_memo.party_policy）に、操作のばらつき eps を入れたもの"""
    if party == "switch":   # ターン5でバフ重視→デバフ重視
        from llm_battle import make_switch_policy
        return make_switch_policy("buff", "debuff", 5, eps, 0.0, 10_000 + seed)
    return B.make_party_policy(party, eps, 0.0, 10_000 + seed)


# ================================================================ 期待値とばらつき
def _spread(features=FEATURES):
    return SPREAD_REAL if "spread" in features else 0.10


def phys_dist(base, crit, hit=1.0, features=FEATURES):
    """base = 振れ幅・会心・命中を除いた1回のダメージ（battle_sim の *_expected と同じ）。
    返り値: 平均（外れ・会心込み）, ふだんの最小, ふだんの最大, 会心の最小, 会心の最大"""
    s = _spread(features)
    c = crit if "crit" in features else 0.0
    h = hit if "hit" in features else 1.0
    mean = base * h * (1 + c * (CRIT_MULT - 1))
    return mean, base * (1 - s), base * (1 + s), base * (1 - s) * CRIT_MULT, base * (1 + s) * CRIT_MULT


def _p_at_least(base, hp, s):
    if base <= 0:
        return 0.0
    lo, hi = base * (1 - s), base * (1 + s)
    if hp <= lo:
        return 1.0
    if hp > hi:
        return 0.0
    return (hi - hp) / (hi - lo)


def kill_prob(base, crit, hp, hit=1.0, features=FEATURES):
    """1回の物理攻撃で hp 以上のダメージになる確率（命中・会心・振れ幅を含む）"""
    s = _spread(features)
    c = crit if "crit" in features else 0.0
    h = hit if "hit" in features else 1.0
    return h * ((1 - c) * _p_at_least(base, hp, s) + c * _p_at_least(base * CRIT_MULT, hp, s))


def boss_attack_kill_prob(bt: B.Battle, h):
    feats = getattr(bt, "features", FEATURES)
    return kill_prob(bt.boss_phys_expected(h), BOSS_CRIT["通常攻撃"], h.hp, hit_on_hero(h.name), feats)


# ================================================================ 評価
def evaluate(boss_policy, party, n=1000, boss_hp=None, features=FEATURES, eps=None, seed0=0):
    """ルール型などのボスの勝率。eps=None なら、要素があるとき PARTY_EPS、ないとき 0"""
    eps = (PARTY_EPS if features else 0.0) if eps is None else eps
    wins, turns = 0, []
    for s in range(seed0, seed0 + n):
        bt = RealBattle(seed=s, boss_hp=boss_hp, features=features)
        res, t = bt.run(party_policy_real(party, s, eps), boss_policy)
        wins += res == "boss"
        turns.append(t)
    return wins / n, statistics.mean(turns)


def _check_same_as_original(n=30):
    for s in range(n):
        a = BaseBattle(seed=s)
        ra, _ = a.run(B.make_party_policy("balanced", 0, 0, 10_000 + s), B.boss_smart)
        b = RealBattle(seed=s, features=set())
        rb, _ = b.run(B.make_party_policy("balanced", 0, 0, 10_000 + s), B.boss_smart)
        assert ra == rb and a.log == b.log, f"シード{s}で元と違う"
    print(f"要素をすべて切ると元と同じ戦闘になる（{n}戦で確認）")


if __name__ == "__main__":
    parties = ["balanced", "buff", "debuff", "switch"]
    if len(sys.argv) > 1 and sys.argv[1] == "tune":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 600
        base = [evaluate(B.boss_smart, p, n, features=set())[0] for p in parties]
        print("元:", " ".join(f"{p} {w:.1%}" for p, w in zip(parties, base)))
        for hp in range(12000, 14001, 250):
            r = [evaluate(B.boss_smart, p, n, boss_hp=hp)[0] for p in parties]
            gap = sum(abs(a - b) for a, b in zip(r, base)) / len(parties)
            print(f"HP{hp}: " + " ".join(f"{p} {w:.1%}" for p, w in zip(parties, r)) + f"  平均のずれ {gap:.1%}")
        sys.exit()
    _check_same_as_original()
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    print(f"\nルール型ボス（状況判断あり）の勝率  各{n}戦")
    print(f"{'パーティ':<10}{'元':>8}{'real版':>8}{'平均ターン（real版）':>14}")
    for p in parties:
        w0, _ = evaluate(B.boss_smart, p, n, features=set())
        w1, t1 = evaluate(B.boss_smart, p, n)
        print(f"{p:<10}{w0:>8.1%}{w1:>8.1%}{t1:>14.1f}")
    print(f"元はボスHP13500・ばらつきなし、real版はボスHP{REAL_BOSS_HP}・全要素・パーティのばらつき{PARTY_EPS:.0%}")
