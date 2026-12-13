"""判断テストで「逆」と出た3カテゴリ（priest・roar_go・heal_waste）の正解を見直す

■ 目的
  続きの相手をルール型v2にした検証でも、次の3カテゴリは主張と逆向きの差が出た。
    priest      回復できるMPのある僧侶を眠らせる（do）         差 −3.7（95%区間 −5.7～−1.7）
    roar_go     強化中で攻撃ダウンでない相手がいれば咆哮（do）  差 −2.5（−4.7～−0.4）
    heal_waste  自分のHPが90%以上なら自己回復しない（avoid）    差 −1.7（−2.7～−0.6）
  その理由を調べ、正解の定義をどう直すかを決める。

■ やり方
  【analyze】検証の結果（judge_verify.csv）を読み直す。その局面でどの行動が良かったか、
    どんな条件で主張が当たり外れるか、直した定義の候補ごとの差を出す
  【policy】ルール型v2の判断を候補の定義どおりに書き換えて、戦闘全体の勝率を測る。
    4パーティ × 1000戦（シード0～999）を同じシードどうしで比べる
  【直した定義の候補】
    priest     : 回復の出番があるとき（パーティの残りHP85%未満・異常状態あり・僧侶のMPが減っている）だけ眠らせる
    roar_go    : バフ解除が使えるならバフ解除を正解にし、咆哮はバフ解除が使えないときだけ
    heal_waste : 比べる相手を「ほかの選択肢の平均」から「ルール型の選択」や中央値に替える、またはカテゴリから外す
  【policy で比べるボス】v2・priest_need・priest_off・roar_dispel・roar_off・heal_high・
    heal_lt60・heal_lt90・heal_notfull・heal_first と、その組み合わせ

■ 回し方
  python judge_reverse_check.py analyze results/judge/judge-v2-20261123-131734/judge_verify.csv
  python judge_reverse_check.py policy                       # 4パーティ × 1000戦（数分）
  python judge_reverse_check.py policy --n 200 --parties バランス型,バフ重視

■ 保存先
  analyze: results/analysis/reverse-check-analyze-<日付-時刻>/
             reverse_actions.csv（行動ごとの差）・reverse_conditions.csv（条件ごとの差）・
             reverse_redefine.csv（直した定義の候補ごとの差と95%区間）
  policy:  results/analysis/reverse-check-policy-<日付-時刻>/reverse_policy.csv
"""
from __future__ import annotations

import argparse
import collections
import csv
import math
import os
import statistics as S
import sys
import time

import battle_sim as B
import judge_test as J
import rule_boss_v2 as R2
import run_log
from battle_sim import COST, PRIORITY, SWEEP_POWER, boss_ail_cost

SUBS = ("priest", "roar_go", "heal_waste")
HEAL = ("自己回復", None)
ROAR = ("威圧の咆哮", None)
DISPEL = ("バフ解除", None)


# ================================================================ 共通
def ci(v):
    """平均と95%区間（ポイント）"""
    if not v:
        return None, None, None, 0
    m = S.mean(v)
    se = S.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0.0
    return round(m * 100, 2), round((m - 1.96 * se) * 100, 2), round((m + 1.96 * se) * 100, 2), len(v)


def alive(st):
    return [h for h in st["heroes"] if h["hp"] > 0]


def hero(st, name):
    return next(h for h in st["heroes"] if h["name"] == name)


def party_hp(st):
    return sum(h["hp"] for h in alive(st)) / sum(h["max_hp"] for h in st["heroes"])


def priest_needed(st) -> bool:
    """回復の出番がある：パーティの残りHP85%未満・パーティに異常状態・僧侶のMPが減っている、のどれか"""
    pr = hero(st, "僧侶")
    return party_hp(st) < 0.85 or any(h["ailments"] for h in alive(st)) or pr["mp"] < pr["max_mp"]


def bucket(x, cuts):
    for c in cuts:
        if x < c:
            return f"<{c}"
    return f">={cuts[-1]}"


# ================================================================ 1. analyze
def load_verify(path):
    ver = collections.defaultdict(dict)
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        t = None if r["target"] == J.NO_TARGET else r["target"]
        ver[int(r["i"]) - 1][(r["action"], t)] = float(r["boss_win_rate"])
    return dict(ver)


def diff_do(w, A):
    return S.mean(w[o] for o in A) - S.mean(w[o] for o in w if o not in A)


def diff_avoid(w, M):
    return S.mean(w[o] for o in w if o not in M) - S.mean(w[o] for o in M)


def rule_opt(st):
    rc = st["rule_choice"]
    return J.normalize(st, rc["action"], None if rc["target"] == J.NO_TARGET else rc["target"])


CONDITIONS = {
    "priest": {
        "回復の出番（HP85%未満・異常・僧侶のMPが減っている）": lambda st: priest_needed(st),
        "パーティの残りHP": lambda st: bucket(party_hp(st), [0.5, 0.7, 0.85]),
        "僧侶のMP": lambda st: "満タン" if hero(st, "僧侶")["mp"] >= hero(st, "僧侶")["max_mp"] else "減っている",
        "パーティに異常状態": lambda st: any(h["ailments"] for h in alive(st)),
        "フェーズ": lambda st: st["boss"]["phase"],
        "ボスの残りHP": lambda st: bucket(st["boss"]["hp"] / st["boss"]["max_hp"], [0.3, 0.5, 0.9]),
        "自己回復が使える": lambda st: "自己回復" in st["available"],
    },
    "roar_go": {
        "バフ解除が使える": lambda st: "バフ解除" in st["available"],
        "強化の種類": lambda st: "・".join(sorted({k for h in alive(st) for k in h["buffs"] if k in ("攻撃強化", "魔力増幅")})),
        "魔法使いのBPが3以上": lambda st: hero(st, "魔法使い")["bp"] >= 3,
        "力をためるが使える": lambda st: "力をためる" in st["available"],
        "ボスの残りHP": lambda st: bucket(st["boss"]["hp"] / st["boss"]["max_hp"], [0.2, 0.3, 0.4, 0.5]),
        "パーティの残りHP": lambda st: bucket(party_hp(st), [0.5, 0.7, 0.85]),
    },
    "heal_waste": {
        "ターン": lambda st: st["turn"],
        "パーティのバフの数": lambda st: bucket(sum(len(h["buffs"]) for h in alive(st)), [1, 3, 5]),
        "ルール型の選択": lambda st: rule_opt(st)[0],
    },
}


def run_analyze(args):
    folder = run_log.RunFiles("analysis", prefix="reverse-check-analyze-").folder
    ver = load_verify(args.verify)
    print(f"検証結果: {args.verify}（{len(ver)}局面）\n局面集を作り直しています…")
    states = J.collect(3000)
    items = {sub: [(i, it) for i, o in enumerate(states) if i in ver for it in o["items"]
                   if it["sub"] == sub and it["clean"]] for sub in SUBS}

    # 行動ごとの、局面の平均との差
    with open(os.path.join(folder, "reverse_actions.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["sub", "action", "n_states", "mean_diff_vs_state_mean_pt", "best_in_states", "best_share"])
        for sub in SUBS:
            act, best = collections.defaultdict(list), collections.Counter()
            for i, _ in items[sub]:
                wv = ver[i]
                m = S.mean(wv.values())
                for (a, _t), r in wv.items():
                    act[a].append(r - m)
                best[max(wv, key=wv.get)[0]] += 1
            n = len(items[sub])
            print(f"\n■ {sub}（{J.SUB[sub][1]}）{n}局面：行動ごとの、局面の平均との勝率の差")
            for a, v in sorted(act.items(), key=lambda x: -S.mean(x[1])):
                w.writerow([sub, a, len(v), round(S.mean(v) * 100, 2), best[a], round(best[a] / n, 3)])
                print(f"   {a:<8}{S.mean(v) * 100:+6.1f}  一番良かった局面 {best[a]}")

    # 条件ごとの主張どおりの差
    with open(os.path.join(folder, "reverse_conditions.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["sub", "condition", "value", "n", "diff_pt", "ci_lo", "ci_hi"])
        for sub in SUBS:
            print(f"\n■ {sub}：条件ごとの主張どおりの差（ポイント）")
            for name, fn in CONDITIONS[sub].items():
                g = collections.defaultdict(list)
                for i, it in items[sub]:
                    d = diff_avoid(ver[i], it["M"]) if J.SUB[sub][2] == "avoid" else diff_do(ver[i], it["A"])
                    g[fn(states[i]["state"])].append(d)
                parts = []
                for k in sorted(g, key=str):
                    m, lo, hi, n = ci(g[k])
                    w.writerow([sub, name, k, n, m, lo, hi])
                    parts.append(f"{k}: {m:+.1f}（{n}）")
                print(f"   {name}: " + "、".join(parts))

    # 直した定義の候補
    rows = []

    def add(sub, label, vals, note=""):
        m, lo, hi, n = ci(vals)
        rows.append([sub, label, n, m, lo, hi, note])

    P = items["priest"]
    add("priest", "いまの定義（僧侶を眠らせる＞ほかの平均）", [diff_do(ver[i], it["A"]) for i, it in P])
    add("priest", "回復の出番があるときだけ眠らせる（do）",
        [diff_do(ver[i], it["A"]) for i, it in P if priest_needed(states[i]["state"])])
    add("priest", "回復の出番がないときは眠らせない（avoid：誤り＝僧侶を眠らせる）",
        [diff_avoid(ver[i], it["A"]) for i, it in P if not priest_needed(states[i]["state"])])
    R = items["roar_go"]
    has_d = lambda i: "バフ解除" in states[i]["state"]["available"]
    add("roar_go", "いまの定義（咆哮＞ほかの平均）", [diff_do(ver[i], {ROAR}) for i, _ in R])
    add("roar_go", "バフ解除が使えないときだけ咆哮（do）", [diff_do(ver[i], {ROAR}) for i, _ in R if not has_d(i)])
    add("roar_go", "バフ解除が使えるならバフ解除（do）", [diff_do(ver[i], {DISPEL}) for i, _ in R if has_d(i)])
    add("roar_go", "バフ解除が使えるとき、咆哮かバフ解除（do）", [diff_do(ver[i], {DISPEL, ROAR}) for i, _ in R if has_d(i)])
    Hh = items["heal_waste"]
    add("heal_waste", "いまの定義（ほかの平均 − 自己回復）", [diff_avoid(ver[i], {HEAL}) for i, _ in Hh])
    add("heal_waste", "中央値 − 自己回復", [S.median(ver[i].values()) - ver[i][HEAL] for i, _ in Hh])
    add("heal_waste", "ルール型の選択 − 自己回復",
        [ver[i][rule_opt(states[i]["state"])] - ver[i][HEAL] for i, _ in Hh if rule_opt(states[i]["state"]) in ver[i]],
        "ルール型自身の序盤の選択より、何もしない手（HP1〜2%の回復）のほうが良い＝比べる相手のほうが悪い")
    add("heal_waste", "一番良い選択 − 自己回復", [max(ver[i].values()) - ver[i][HEAL] for i, _ in Hh],
        "自己回復は最善ではない（最善の多くはバフ解除）")
    with open(os.path.join(folder, "reverse_redefine.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["sub", "definition", "n", "diff_pt", "ci_lo", "ci_hi", "note"])
        w.writerows(rows)
    print("\n■ 直した定義の候補（主張どおりの差、プラスなら主張どおり）")
    for r in rows:
        print(f"   {r[0]:<11}{r[1]:<44} {r[3]:+6.2f}（{r[4]:+.2f}〜{r[5]:+.2f}、{r[2]}件）")
    hp = [states[i]["state"]["boss"]["hp"] / states[i]["state"]["boss"]["max_hp"] for i, _ in Hh]
    print(f"\n（heal_waste の局面：ターン {sorted(collections.Counter(states[i]['state']['turn'] for i, _ in Hh).items())}、"
          f"ボスの残りHP {min(hp):.1%}〜{max(hp):.1%}、自己回復で戻るHPは平均 {S.mean(min(1, x + 0.1) - x for x in hp):.1%}）")
    print(f"\n記録: {folder}")


# ================================================================ 2. policy
def heal_line(mods) -> float:
    """段6（自己回復）を使うHPの境目。heal_lt60 → 0.6、heal_notfull → 1.0（満タン以外）。既定は 0.3"""
    for m in mods:
        if m.startswith("heal_lt"):
            return int(m[len("heal_lt"):]) / 100
        if m == "heal_notfull":
            return 1.0
    return 0.3


def smart_mod(bt: B.Battle, mods: frozenset):
    """battle_sim.boss_smart と同じ判断（段の順も同じ）に、mods の直しを入れたもの"""
    b, alive_h = bt.boss, bt.alive_heroes()
    av = set(bt.boss_available())
    pr, mage = bt.hero("僧侶"), bt.hero("魔法使い")
    taunter = bt.taunter()
    cands = bt.boss_targets()
    cleanse_ready = pr.alive and "眠り" not in pr.ailments and pr.ready("浄化") and pr.mp >= COST["浄化"]
    kill = lambda h: bt.boss_phys_expected(h) * 0.9 >= h.hp
    can_sleep = lambda h: h.alive and "眠り" not in h.ailments and not h.sleep_guard and not taunter
    killable = [h for h in cands if kill(h)]
    if killable:
        return "通常攻撃", max(killable, key=lambda h: PRIORITY[h.name]).name
    if "heal_high" in mods and b.hp / b.max_hp >= 0.9 and "自己回復" in av:
        return "自己回復", None
    if "heal_first" in mods and b.hp < b.max_hp and "自己回復" in av:
        return "自己回復", None
    if taunter and "バフ解除" in av and any(kill(h) for h in alive_h if h is not taunter):
        return "バフ解除", None
    if boss_ail_cost(b) >= 900 and "自己浄化" in av:
        return "自己浄化", None
    if mage.alive and mage.bp >= 3 and "眠り" not in mage.ailments:
        if "魔力増幅" in mage.buffs and "バフ解除" in av:
            return "バフ解除", None
        if "眠りの息" in av and can_sleep(mage):
            return "眠りの息", "魔法使い"
    if "バフ解除" in av and sum(len(h.buffs) for h in alive_h) >= 5:
        return "バフ解除", None
    if b.hp / b.max_hp < heal_line(mods) and "自己回復" in av:
        return "自己回復", None
    if "眠りの息" in av and can_sleep(pr) and pr.mp >= COST["回復"] and len(alive_h) >= 3 \
            and "priest_off" not in mods:
        needed = (sum(h.hp for h in alive_h) / sum(h.max_hp for h in bt.heroes) < 0.85
                  or any(h.ailments for h in alive_h) or pr.mp < pr.max_mp)
        if "priest_need" not in mods or needed:
            return "眠りの息", "僧侶"
    if "毒の霧" in av and len([h for h in alive_h if "毒" not in h.ailments]) >= 3 and not cleanse_ready:
        return "毒の霧", None
    single_t = min(cands, key=lambda h: h.hp - bt.boss_phys_expected(h))
    single = min(single_t.hp, bt.boss_phys_expected(single_t))
    if b.charged:
        sweep = sum(min(h.hp, bt.boss_phys_expected(h, SWEEP_POWER)) for h in alive_h)
        if "なぎ払い" in av and sweep > single:
            return "なぎ払い", None
        return "通常攻撃", single_t.name
    if "威圧の咆哮" in av and any(("攻撃強化" in h.buffs or "魔力増幅" in h.buffs) for h in alive_h) \
            and not any("攻撃ダウン" in h.ailments for h in alive_h) and "roar_off" not in mods:
        if "roar_dispel" in mods and "バフ解除" in av:
            return "バフ解除", None
        return "威圧の咆哮", None
    if len(alive_h) >= 3:
        opts = []
        if "炎のブレス" in av:
            opts.append((sum(min(h.hp, bt.breath_expected(h, "炎")) for h in alive_h), "炎のブレス"))
        if "冷気のブレス" in av:
            opts.append((sum(min(h.hp, bt.breath_expected(h, "冷")) for h in alive_h), "冷気のブレス"))
        if opts:
            best = max(opts)
            if best[0] > single * 1.3:
                return best[1], None
    if "力をためる" in av and bt.rng.random() < 0.5:
        return "力をためる", None
    return "通常攻撃", single_t.name


def make_boss(mods: frozenset):
    """ルール型v2（起こさない）の直しを、smart_mod の判断にかける（rule_boss_v2.boss_smart_v2 と同じ手順）"""
    def boss(bt: B.Battle):
        action, target = smart_mod(bt, mods)
        if not R2._asleep(bt):
            return action, target
        if action == "通常攻撃" and target and "眠り" in bt.hero(target).ailments and not R2._kill(bt, bt.hero(target)):
            t = R2._awake_target(bt)
            if t:
                return "通常攻撃", t
        if action in R2.DIRECT_AOE:
            av, b, al = set(bt.boss_available()), bt.boss, bt.alive_heroes()
            if "毒の霧" in av and len([h for h in al if "毒" not in h.ailments]) >= 2:
                return "毒の霧", None
            if "力をためる" in av and not b.charged:
                return "力をためる", None
            if "威圧の咆哮" in av and not any("攻撃ダウン" in h.ailments for h in al):
                return "威圧の咆哮", None
            if "自己回復" in av and b.hp / b.max_hp < 0.6:
                return "自己回復", None
            t = R2._awake_target(bt)
            if t:
                return "通常攻撃", t
        return action, target
    return boss


BOSSES = {
    "v2": frozenset(),
    "priest_need": frozenset({"priest_need"}),
    "priest_off": frozenset({"priest_off"}),
    "roar_dispel": frozenset({"roar_dispel"}),
    "roar_off": frozenset({"roar_off"}),
    "heal_high": frozenset({"heal_high"}),
    "heal_lt60": frozenset({"heal_lt60"}),
    "heal_lt90": frozenset({"heal_lt90"}),
    "heal_notfull": frozenset({"heal_notfull"}),
    "heal_first": frozenset({"heal_first"}),
    "priest_need+roar_dispel": frozenset({"priest_need", "roar_dispel"}),
    "priest_need+heal_notfull": frozenset({"priest_need", "heal_notfull"}),
}
LABEL = {"v2": "ルール型v2（そのまま）", "priest_need": "僧侶を眠らせるのは回復の出番があるときだけ",
         "priest_off": "僧侶を眠らせない", "roar_dispel": "咆哮の局面でバフ解除が使えるならバフ解除",
         "roar_off": "咆哮を使わない", "heal_high": "HP90%以上でも自己回復する",
         "heal_lt60": "自己回復をHP60%未満で使う（段6の境目を30%→60%）",
         "heal_lt90": "自己回復をHP90%未満で使う（段6の境目を30%→90%）",
         "heal_notfull": "自己回復をHPが満タンでなければ使う（段6の境目を30%→100%）",
         "heal_first": "HPが満タンでなければ、とどめの次に自己回復を使う",
         "priest_need+roar_dispel": "僧侶は出番があるときだけ＋咆哮よりバフ解除",
         "priest_need+heal_notfull": "僧侶は出番があるときだけ＋自己回復は満タンでなければ"}


def sign_p(a, b):
    n, k = a + b, min(a, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def run_policy(args):
    folder = run_log.RunFiles("analysis", prefix="reverse-check-policy-").folder
    parties = [p.strip() for p in args.parties.split(",")]
    names = [b.strip() for b in args.bosses.split(",")]
    if "v2" not in names:
        names = ["v2"] + names
    # make_boss(frozenset()) がルール型v2と同じ戦闘になるか確かめる
    for s in range(50):
        r1 = B.Battle(seed=s).run(R2.PARTIES["バランス型"](), R2.boss_smart_v2)
        r2 = B.Battle(seed=s).run(R2.PARTIES["バランス型"](), make_boss(frozenset()))
        if r1 != r2:
            raise SystemExit(f"v2 の写しがルール型v2と合わない（シード{s}）。rule_boss_v2.py が変わった可能性")
    t0 = time.perf_counter()
    res = {}
    for party in parties:
        for name in names:
            boss = make_boss(BOSSES[name])
            wins, turns = [], []
            for s in range(args.n):
                r, tt = B.Battle(seed=s).run(R2.PARTIES[party](), boss)
                wins.append(r == "boss")
                turns.append(tt)
            res[(party, name)] = (wins, turns)
    rows = []
    print(f"\n{'パーティ':<8}{'ボス':<26}{'勝率':>7}{'差':>7}{'こちらだけ':>8}{'v2だけ':>7}{'p':>9}{'ターン':>7}")
    for party in parties:
        base = res[(party, "v2")][0]
        for name in names:
            w, t = res[(party, name)]
            a = sum(x and not y for x, y in zip(w, base))
            b = sum(y and not x for x, y in zip(w, base))
            wr, br = sum(w) / len(w), sum(base) / len(base)
            rows.append([party, name, LABEL[name], args.n, round(wr, 4), round((wr - br) * 100, 1), a, b,
                         round(sign_p(a, b), 4), round(S.mean(t), 2)])
            print(f"{party:<8}{name:<26}{wr:>7.1%}{(wr - br) * 100:>+7.1f}{a:>8}{b:>7}{sign_p(a, b):>9.4f}{S.mean(t):>7.1f}")
    with open(os.path.join(folder, "reverse_policy.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["party", "boss", "label", "n", "win_rate", "diff_pt_vs_v2", "only_this", "only_v2", "p_sign",
                    "turns_mean"])
        w.writerows(rows)
    print(f"\n（{time.perf_counter() - t0:.0f}秒）記録: {folder}")


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("analyze", "policy"):
        raise SystemExit(__doc__)
    mode = sys.argv.pop(1)
    ap = argparse.ArgumentParser()
    if mode == "analyze":
        ap.add_argument("verify", help="judge_test_v2.py の judge_verify.csv")
        return run_analyze(ap.parse_args())
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--parties", default="バランス型,バフ重視,デバフ重視,切り替え型")
    ap.add_argument("--bosses", default=",".join(BOSSES))
    return run_policy(ap.parse_args())


if __name__ == "__main__":
    main()
