"""行動履歴から対策を立てたときの伸びしろの確認

■ 目的
  対策メモの実験の前に、「パーティの行動履歴を読む価値がそもそもあるか」と
  「どのパーティ相手なら差が出るか」を、LLMを使わずに見積もる。

■ やり方
  LLMの代わりに、履歴を数えて決まった対策を足すだけの代理ボスを使う。
  対策はターン4・7・10…の頭で作り直す（LLMのメモと同じタイミング）。
  対策の行動がクールタイム中なら、元のボスAIに任せる。

■ 回し方
  python headroom.py

■ 保存先
  なし（画面に表示するだけ）
"""
from __future__ import annotations

import statistics
import sys
from collections import Counter

import battle_sim as B

MEMO_EVERY = 3
DEBUFFS = {"脱力の刃", "毒の刃", "守備崩し"}
HEALS = {"回復", "全体回復"}


# ---------------------------------------------------------------- 切り替え型パーティ
def make_switch_policy(first="balanced", second="buff", switch_turn=5, eps=0.0, jitter=0.0, seed=None):
    p1 = B.make_party_policy(first, eps, jitter, seed)
    p2 = B.make_party_policy(second, eps, jitter, None if seed is None else seed + 1)
    return lambda bt, h: (p1 if bt.turn < switch_turn else p2)(bt, h)




PARTIES = {
    "バランス型": lambda: B.make_party_policy("balanced"),
    "バフ重視": lambda: B.make_party_policy("buff"),
    "デバフ重視": lambda: B.make_party_policy("debuff"),
    "守り重視": lambda: B.make_party_policy("defensive"),
    "攻撃一辺倒": lambda: B.make_party_policy("aggressive"),
    "切り替え（バランス→バフ）": lambda: make_switch_policy("balanced", "buff", 5),
    "切り替え（バフ→デバフ）": lambda: make_switch_policy("buff", "debuff", 5),
}


# ---------------------------------------------------------------- 対策メモ（代理）
def make_memo(bt: B.Battle) -> dict:
    """直近3ターンのパーティの行動を数えて、傾向を決める（LLMの対策メモの代わり）"""
    t0 = bt.turn
    c = Counter(a.partition("（BP")[0] for (t, who, a, _) in bt.log if who != "ボス" and t0 - MEMO_EVERY <= t < t0)
    return {
        "buffer": c["鼓舞"] + c["魔力増幅"] >= 1,   # 魔法使いを強化してから大魔法
        "debuffer": sum(c[a] for a in DEBUFFS) >= 2,
        "healer": sum(c[a] for a in HEALS) >= 2,
        "taunter": c["挑発"] >= 1,
    }


def with_memo(base):
    """base のボスAIに、対策メモに沿った行動を上乗せする"""
    state = {"memo": None, "made_at": None}

    def policy(bt: B.Battle):
        if bt.turn > MEMO_EVERY and (bt.turn - 1) % MEMO_EVERY == 0 and state["made_at"] != bt.turn:
            state["memo"], state["made_at"] = make_memo(bt), bt.turn
        m = state["memo"]
        if m is None:
            return base(bt)
        b, alive = bt.boss, bt.alive_heroes()
        av = set(bt.boss_available())
        taunter = bt.taunter()
        cands = bt.boss_targets()
        # とどめは常に優先（基のAIが判断できる場合）
        kill = [h for h in cands if bt.boss_phys_expected(h) * 0.9 >= h.hp]
        if kill and base is B.boss_smart:
            return base(bt)
        # 対策1: 鼓舞・魔力増幅してくる → 強化が付いたらすぐ消す
        if m["buffer"] and "バフ解除" in av and any(("攻撃強化" in h.buffs or "魔力増幅" in h.buffs) for h in alive):
            return "バフ解除", None
        # 対策2: デバフを重ねてくる → 早めに自己浄化
        if m["debuffer"] and "自己浄化" in av and (len(b.ailments) >= 2 or "守備ダウン" in b.ailments):
            return "自己浄化", None
        # 対策3: 回復が多い → 回復役を眠らせる
        pr = bt.hero("僧侶")
        if m["healer"] and "眠りの息" in av and not taunter and pr.alive and "眠り" not in pr.ailments \
                and not pr.sleep_guard:
            return "眠りの息", "僧侶"
        # 対策4: 挑発してくる → 挑発中は全体攻撃
        if m["taunter"] and taunter and len(alive) >= 3:
            if b.charged and "なぎ払い" in av:
                return "なぎ払い", None
            opts = [(sum(bt.breath_expected(h, "炎" if a == "炎のブレス" else "冷") for h in alive), a)
                    for a in ("炎のブレス", "冷気のブレス") if a in av]
            if opts:
                return max(opts)[1], None
        return base(bt)

    return policy


def winrate(boss_factory, party_factory, n):
    """party_factory はシードを受け取ってもよい（ばらつきありのパーティ用）"""
    wins, turns = 0, []
    for s in range(n):
        bt = B.Battle(seed=s)
        try:
            party = party_factory(10_000 + s)
        except TypeError:
            party = party_factory()
        r, t = bt.run(party, boss_factory())
        wins += r == "boss"
        turns.append(t)
    return wins / n, statistics.mean(turns)


def noisy_compare(n):
    """規則的なパーティと、ばらつきのあるパーティで、対策の効果を比べる（ボスHPなどは同じ）"""
    e, j = B.NOISY["eps"], B.NOISY["jitter"]
    parties = {
        "バランス型": lambda e, j: (lambda seed: B.make_party_policy("balanced", e, j, seed)),
        "バフ重視": lambda e, j: (lambda seed: B.make_party_policy("buff", e, j, seed)),
        "切り替え（バフ→デバフ）": lambda e, j: (lambda seed: make_switch_policy("buff", "debuff", 5, e, j, seed)),
    }
    print(f"\n## 規則的 vs ばらつきあり（ε={e}、回復の閾値±{j}）。基のボスAI: ルール型（状況判断あり）")
    print(f"{'パーティ':<22}{'規則的 なし':>10}{'あり':>6}{'差':>7}{'ばらつき なし':>12}{'あり':>6}{'差':>7}")
    for pn, mk in parties.items():
        row = []
        for (ee, jj) in [(0, 0), (e, j)]:
            w0, _ = winrate(lambda: B.boss_smart, mk(ee, jj), n)
            w1, _ = winrate(lambda: with_memo(B.boss_smart), mk(ee, jj), n)
            row += [w0, w1, (w1 - w0) * 100]
        print(f"{pn:<22}{row[0]:>10.0%}{row[1]:>6.0%}{row[2]:>+6.0f}pt{row[3]:>12.0%}{row[4]:>6.0%}{row[5]:>+6.0f}pt")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    if "--noisy" in sys.argv:
        noisy_compare(n)
        sys.exit()
    bases = {"オクトパストラベラー風（重み付き）": B.boss_weighted, "ルール型（状況判断あり）": B.boss_smart}
    print(f"各{n}戦（シード0〜{n-1}、両条件で同じシード）")
    for bn, base in bases.items():
        print(f"\n## 基のボスAI: {bn}")
        print(f"{'パーティ':<22}{'メモなし':>8}{'メモあり':>8}{'差':>8}")
        for pn, pf in PARTIES.items():
            w0, _ = winrate(lambda: base, pf, n)
            w1, _ = winrate(lambda: with_memo(base), pf, n)
            print(f"{pn:<22}{w0:>8.0%}{w1:>8.0%}{(w1 - w0) * 100:>+7.0f}pt")
