"""ルール型v2（起こさない）：ルール型の「眠らせた相手を直接攻撃で起こしてしまう」弱点だけを直した版

■ 目的
  判断テストの検証で続きを戦わせる相手を、眠りの判断を正しく生かせるルール型にする。
  これまでの実験の局面は今のルール型で作ってあるので、今のルール型（battle_sim.boss_smart）とは別に用意する。

■ やり方
  今のルール型の判断の後に一段だけ足す。眠っている相手がいるとき、
  - その相手への通常攻撃は、倒せる場合（とどめ）を除いて、眠っていない相手への通常攻撃に替える
  - 全体攻撃（なぎ払い・炎のブレス・冷気のブレス）は、次の順で最初に使えるものに替える
      毒の霧（毒でない相手が2人以上）→ 力をためる → 威圧の咆哮（攻撃ダウンの相手がいない）
      → 自己回復（HP60%未満）→ 眠っていない相手への通常攻撃
  眠りは1回休むだけで、直接ダメージで目覚めると3ターンは眠りが効かなくなる。
  起こすと眠りの息の1手が無駄になり、次の眠りも封じられるため。
  import すると、battle_sim.BOSSES に「ルール型v2（起こさない）」が加わる。

■ 回し方
  python rule_boss_v2.py              # 今のルール型と並べて勝率を測る（6パーティ × 1000戦）
  python rule_boss_v2.py --n 200      # 早く見たいとき
  ほかのファイルからは import して使う（rule_boss_v2.boss_smart_v2）

■ 保存先
  results/balance/balance-v2-<日付-時刻>/balance.csv（パーティ×ボスごとの勝率・平均ターン・眠りの回数など）
"""
from __future__ import annotations

import argparse
import csv
import statistics
import time

import battle_sim as B
import llm_battle as LB
import run_log

DIRECT_AOE = ("なぎ払い", "炎のブレス", "冷気のブレス")
NAME = "ルール型v2（起こさない）"


def _asleep(bt: B.Battle):
    return [h for h in bt.alive_heroes() if "眠り" in h.ailments]


def _kill(bt: B.Battle, h) -> bool:
    return bt.boss_phys_expected(h) * 0.9 >= h.hp   # boss_smart と同じ「倒せる」の基準


def _awake_target(bt: B.Battle):
    others = [h for h in bt.boss_targets() if "眠り" not in h.ailments]
    return min(others, key=lambda h: h.hp - bt.boss_phys_expected(h)).name if others else None


def boss_smart_v2(bt: B.Battle):
    """ルール型v2（起こさない）。判断は boss_smart と同じで、眠っている相手を直接攻撃しないように直す"""
    action, target = B.boss_smart(bt)
    if not _asleep(bt):
        return action, target
    if action == "通常攻撃" and target and "眠り" in bt.hero(target).ailments and not _kill(bt, bt.hero(target)):
        t = _awake_target(bt)
        if t:
            return "通常攻撃", t
    if action in DIRECT_AOE:
        av, b, alive = set(bt.boss_available()), bt.boss, bt.alive_heroes()
        if "毒の霧" in av and len([h for h in alive if "毒" not in h.ailments]) >= 2:
            return "毒の霧", None
        if "力をためる" in av and not b.charged:
            return "力をためる", None
        if "威圧の咆哮" in av and not any("攻撃ダウン" in h.ailments for h in alive):
            return "威圧の咆哮", None
        if "自己回復" in av and b.hp / b.max_hp < 0.6:
            return "自己回復", None
        t = _awake_target(bt)
        if t:
            return "通常攻撃", t
    return action, target


B.BOSSES[NAME] = boss_smart_v2

PARTIES = {"バランス型": lambda: B.make_party_policy("balanced"),
           "バフ重視": lambda: B.make_party_policy("buff"),
           "デバフ重視": lambda: B.make_party_policy("debuff"),
           "切り替え型": lambda: LB.make_switch_policy("buff", "debuff", 5),
           "守り重視": lambda: B.make_party_policy("defensive"),
           "攻撃一辺倒": lambda: B.make_party_policy("aggressive")}


def measure(boss, party, n):
    """勝率・平均ターン・1戦あたりの眠りの息の回数・眠っている相手への直接攻撃の回数"""
    wins, turns, sleeps, hits = 0, [], 0, 0
    for s in range(n):
        bt = B.Battle(seed=s)
        cnt = {"sleep": 0, "hit": 0}

        def pol(b):
            asleep = {h.name for h in _asleep(b)}
            a, t = boss(b)
            if asleep:
                if a in DIRECT_AOE:
                    cnt["hit"] += len(asleep)
                elif a == "通常攻撃":
                    tgt = b.taunter().name if b.taunter() else t
                    cnt["hit"] += tgt in asleep
            cnt["sleep"] += a == "眠りの息"
            return a, t

        bt.run(PARTIES[party](), pol)
        wins += all(h.hp <= 0 for h in bt.heroes)
        turns.append(bt.turn - 1)
        sleeps += cnt["sleep"]
        hits += cnt["hit"]
    return wins / n, statistics.mean(turns), sleeps / n, hits / n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1000, help="パーティごとの戦闘数（シード0から）")
    ap.add_argument("--parties", default=",".join(PARTIES), help="カンマ区切り")
    args = ap.parse_args()
    rf = run_log.RunFiles("balance", prefix="balance-v2-")
    t0 = time.time()
    rows = []
    print(f"{'パーティ':<8} {'ボス':<20} 勝率    平均ターン  眠りの息/戦  眠っている相手への直接攻撃/戦")
    for party in args.parties.split(","):
        for name, boss in [("ルール型（状況判断あり）", B.boss_smart), (NAME, boss_smart_v2)]:
            w, t, s, h = measure(boss, party, args.n)
            rows.append([party, name, args.n, round(w, 4), round(t, 2), round(s, 3), round(h, 3)])
            print(f"{party:<8} {name:<20} {w * 100:5.1f}%  {t:6.1f}     {s:6.2f}       {h:6.2f}")
    with open(rf.path("balance.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["party", "boss", "battles", "boss_win_rate", "mean_turns", "sleep_breath_per_battle",
                    "hits_on_sleeping_per_battle"])
        w.writerows(rows)
    rf.write_meta(args, extra={"boss_v2": NAME})
    print(f"\n完了（{time.time() - t0:.0f}秒）: {rf.folder}")


if __name__ == "__main__":
    main()
