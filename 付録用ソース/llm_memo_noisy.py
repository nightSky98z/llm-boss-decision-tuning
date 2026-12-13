"""対策メモの実験を、ばらつきのあるパーティでも回す

■ 目的
  RQ5の仮説：パーティの行動が規則的なほど対策メモの効果が大きく、ばらつきのある（人に近い）パーティでは小さくなる。
  パーティだけを「ばらつきあり」に替えて同じ実験を回し、規則的なパーティでの効果と比べる。

■ やり方
  llm_memo_variants.py をそのまま使い、パーティだけを差し替える。
  【ばらつきのあるパーティ（battle_sim.NOISY と同じ）】
    (1) 毎回10%の確率で、方針を無視して、使える行動とBPを無作為に選ぶ
    (2) 回復の閾値を、戦闘ごとに±0.1の範囲で揺らす
    パーティの乱数は戦闘の乱数と別の系列（シード 10000＋戦闘のシード）。ほかの条件は規則的なときと同じ
  【rule】ルール型ボスの勝率を、規則的・ばらつきありで比べる（相手の強さがどれだけ変わるかの目安）
  【effect】対策メモの効果（memo − none）を、規則的とばらつきありで比べる（同じシードどうし）

■ 回し方（llama.cpp のサーバを先に起動しておく）
  python llm_memo_noisy.py --label 4B-Q4                   # none と memo、3パーティ×100戦（4Bで約2時間）
  python llm_memo_noisy.py --label 4B-Q4 --parties switch --n 1 --verbose   # 中身を見る
  python llm_memo_noisy.py rule                            # 4パーティ × 1000戦（サーバ不要）
  python llm_memo_noisy.py effect --regular <memo-variants のフォルダ> ... --noisy <memo-noisy のフォルダ> ...

■ 保存先
  本番:   results/<label>/memo-noisy-<日付-時刻>/（llm_memo_variants.py と同じ。meta.json にばらつきの設定）
  比較:   results/compare/memo-noisy-compare-<日付-時刻>/
  rule:   results/analysis/memo-noisy-rule-<日付-時刻>/rule_winrate.csv
  effect: results/compare/memo-noisy-effect-<日付-時刻>/
            effect_winrate.csv（規則性×パーティごとの勝率と効果）・effect_diff.csv（効果の差。プラスなら仮説どおり）
"""
from __future__ import annotations

import argparse
import builtins
import csv
import glob
import math
import os
import random
import re
import sys
import types
from collections import defaultdict

import battle_sim as B
import rule_boss_v2 as R2
import run_log
import llm_closed_loop_memo as M
import llm_memo_variants as V
from llm_battle import make_switch_policy

EPS, JITTER = B.NOISY["eps"], B.NOISY["jitter"]
DEFAULT_VARIANTS = "none,memo"
DEFAULT_PARTIES = "balanced,buff,switch"
PARTY_LABEL = {"balanced": "バランス型", "buff": "バフ重視", "debuff": "デバフ重視", "switch": "切り替え型",
               "defensive": "守り重視", "aggressive": "攻撃一辺倒"}

_regular_party_policy = M.party_policy


def noisy_party_policy(party, seed):
    """llm_closed_loop_memo.party_policy と同じシードで、ばらつきだけを入れる"""
    if party == "switch":
        return make_switch_policy("buff", "debuff", 5, EPS, JITTER, 10_000 + seed)
    return B.make_party_policy(party, EPS, JITTER, 10_000 + seed)


def _install():
    """llm_memo_variants の実行を「ばらつきのあるパーティ」に替える"""
    M.party_policy = noisy_party_policy
    orig = run_log.RunFiles

    def files(label, prefix=""):
        prefix = {"memo-variants-": "memo-noisy-", "compare-": "memo-noisy-compare-"}.get(prefix, prefix)
        rf = orig(label, prefix=prefix)
        orig_meta = rf.write_meta

        def write_meta(args, url=None, extra=None, summary=None):
            extra = dict(extra or {})
            extra["party_noise"] = {"eps": EPS, "jitter": JITTER,
                                    "note": "毎回eps の確率で無作為な行動とBP、回復の閾値を戦闘ごとに±jitter"}
            return orig_meta(args, url, extra=extra, summary=summary)

        rf.write_meta = write_meta
        return rf

    V.run_log = types.SimpleNamespace(RunFiles=files)
    V.print = lambda *a, **k: builtins.print(
        *[str(x).replace("python llm_memo_variants.py --compare", "python llm_memo_noisy.py --compare") for x in a], **k)


# ================================================================ rule：ルール型ボスの勝率
def run_rule(args):
    folder = run_log.RunFiles("analysis", prefix="memo-noisy-rule-").folder
    parties = [p.strip() for p in args.parties.split(",")]
    bosses = {"ルール型（状況判断あり）": B.boss_smart, R2.NAME: R2.boss_smart_v2}
    rows = []
    print(f"{'パーティ':<8}{'ボス':<22}{'規則的':>8}{'ばらつき':>9}{'差':>7}")
    for party in parties:
        for bname, boss in bosses.items():
            res = {}
            for kind, pol in (("regular", _regular_party_policy), ("noisy", noisy_party_policy)):
                w = sum(B.Battle(seed=s).run(pol(party, s), boss)[0] == "boss" for s in range(args.n))
                res[kind] = w / args.n
            rows.append([party, PARTY_LABEL.get(party, party), bname, args.n, round(res["regular"], 4),
                         round(res["noisy"], 4), round((res["noisy"] - res["regular"]) * 100, 1)])
            print(f"{PARTY_LABEL.get(party, party):<8}{bname:<22}{res['regular']:>8.1%}{res['noisy']:>9.1%}"
                  f"{(res['noisy'] - res['regular']) * 100:>+7.1f}")
    with open(os.path.join(folder, "rule_winrate.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["party", "party_label", "boss", "n", "win_regular", "win_noisy", "diff_pt"])
        w.writerows(rows)
    print(f"\n（シード0〜{args.n - 1}。閉ループのLLMと同じパーティの作り方）\n記録: {folder}")


# ================================================================ effect：RQ5の検証
def load_loops(folders, cond):
    """loop_<パーティ>_<条件>.csv を読み、(パーティ, やり方) → {シード: ボスが勝ったか}"""
    out = defaultdict(dict)
    for fo in folders:
        for p in glob.glob(os.path.join(fo, "loop_*.csv")):
            name = os.path.basename(p)
            m = re.match(r"loop_([a-z]+)_(.+)\.csv$", name)
            if not m or name.endswith(".calls.csv"):
                continue
            party, c = m.groups()
            base, v = V.parse_cond(c)
            if base != cond:
                continue
            for r in csv.DictReader(open(p, encoding="utf-8-sig")):
                if "seed" in r and "boss_win" in r:
                    out[(party, v)][int(r["seed"])] = r["boss_win"] == "True"
    return out


def mean_ci(d):
    n = len(d)
    m = sum(d) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1)) if n > 1 else 0.0
    h = 1.96 * sd / math.sqrt(n)
    return m, m - h, m + h


def flip_p(d, iters=20000, seed=0):
    nz = [x for x in d if x != 0]
    if not nz:
        return 1.0
    obs = abs(sum(nz))
    rng = random.Random(seed)
    hit = sum(abs(sum(x if rng.random() < 0.5 else -x for x in nz)) >= obs - 1e-9 for _ in range(iters))
    return (hit + 1) / (iters + 1)


def run_effect(args):
    folder = run_log.RunFiles("compare", prefix="memo-noisy-effect-").folder
    data = {"regular": load_loops(args.regular, args.cond), "noisy": load_loops(args.noisy, args.cond)}
    parties = [p for p in M.PARTIES if all((p, v) in data[k] for k in data for v in (args.a, args.b))]
    if not parties:
        raise SystemExit(f"規則的・ばらつきありの両方に、{args.a} と {args.b} がそろったパーティがありません")
    print(f"比べるやり方: {args.a} − {args.b}（条件 {args.cond}）\nパーティ: {'・'.join(PARTY_LABEL[p] for p in parties)}")
    win_rows, diff_rows = [], []
    pooled = defaultdict(list)
    print(f"\n{'パーティ':<8}{'規則性':<8}{'戦':>5}{args.b:>8}{args.a:>8}{'効果':>8}{'aだけ':>6}{'bだけ':>6}{'p':>8}")
    effects = {}
    for party in parties:
        for kind in ("regular", "noisy"):
            A, Bv = data[kind][(party, args.a)], data[kind][(party, args.b)]
            seeds = sorted(set(A) & set(Bv))
            n = len(seeds)
            wa, wb = sum(A[s] for s in seeds), sum(Bv[s] for s in seeds)
            oa = sum(A[s] and not Bv[s] for s in seeds)
            ob = sum(Bv[s] and not A[s] for s in seeds)
            p = V.sign_p(oa, ob)
            effects[(party, kind)] = {s: int(A[s]) - int(Bv[s]) for s in seeds}
            label = "規則的" if kind == "regular" else "ばらつき"
            win_rows.append([party, PARTY_LABEL[party], kind, n, round(wb / n, 4), round(wa / n, 4),
                             round((wa - wb) / n * 100, 1), oa, ob, round(p, 4)])
            print(f"{PARTY_LABEL[party]:<8}{label:<8}{n:>5}{wb / n:>8.1%}{wa / n:>8.1%}{(wa - wb) / n * 100:>+8.1f}"
                  f"{oa:>6}{ob:>6}{p:>8.4f}")
        er, en = effects[(party, "regular")], effects[(party, "noisy")]
        common = sorted(set(er) & set(en))
        d = [er[s] - en[s] for s in common]
        pooled["all"] += d
        m, lo, hi = mean_ci(d)
        diff_rows.append([party, PARTY_LABEL[party], len(d), round(sum(er[s] for s in common) / len(d) * 100, 1),
                          round(sum(en[s] for s in common) / len(d) * 100, 1), round(m * 100, 1), round(lo * 100, 1),
                          round(hi * 100, 1), round(flip_p(d), 4)])
    d = pooled["all"]
    m, lo, hi = mean_ci(d)
    er_all = sum(r[3] * r[2] for r in diff_rows) / len(d)
    en_all = sum(r[4] * r[2] for r in diff_rows) / len(d)
    diff_rows.append(["all", "すべて", len(d), round(er_all, 1), round(en_all, 1), round(m * 100, 1),
                      round(lo * 100, 1), round(hi * 100, 1), round(flip_p(d), 4)])
    print(f"\n■ 対策メモの効果の差（規則的 − ばらつきあり。プラスなら「規則的なほど効く」という仮説どおり）")
    for r in diff_rows:
        print(f"  {r[1]:<8} 効果 規則的 {r[3]:+.1f} ／ ばらつき {r[4]:+.1f} → 差 {r[5]:+.1f}"
              f"（95%区間 {r[6]:+.1f}〜{r[7]:+.1f}、p={r[8]:.4f}、{r[2]}戦の対）")
    with open(os.path.join(folder, "effect_winrate.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["party", "party_label", "regularity", "n", f"win_{args.b}", f"win_{args.a}", "effect_pt",
                    f"only_{args.a}", f"only_{args.b}", "p_sign"])
        w.writerows(win_rows)
    with open(os.path.join(folder, "effect_diff.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["party", "party_label", "n_pairs", "effect_regular_pt", "effect_noisy_pt", "diff_pt", "ci_lo",
                    "ci_hi", "p_flip"])
        w.writerows(diff_rows)
    with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as f:
        import json
        json.dump({"command": "llm_memo_noisy.py effect " + " ".join(sys.argv[1:]), "args": vars(args),
                   "note": "効果＝a の勝率 − b の勝率。効果の差は、同じシードどうしの (aの勝ち−bの勝ち) を規則的と"
                           "ばらつきありで引いたものの平均。95%区間は正規近似、p は符号反転検定（20000回）。"
                           "規則的とばらつきありでは同じシードでも別の戦闘になるので、対はシードをそろえるためだけのもの"},
                  f, ensure_ascii=False, indent=1)
    print(f"\n記録: {folder}")


# ================================================================ 起動
def main():
    if len(sys.argv) > 1 and sys.argv[1] == "rule":
        sys.argv.pop(1)
        ap = argparse.ArgumentParser(description="ルール型ボスの勝率を、規則的・ばらつきありで比べる")
        ap.add_argument("--n", type=int, default=1000)
        ap.add_argument("--parties", default="balanced,buff,debuff,switch")
        return run_rule(ap.parse_args())
    if len(sys.argv) > 1 and sys.argv[1] == "effect":
        sys.argv.pop(1)
        ap = argparse.ArgumentParser(description="対策メモの効果を、規則的・ばらつきありで比べる（RQ5）")
        ap.add_argument("--regular", nargs="+", required=True, help="規則的なパーティの memo-variants- フォルダ")
        ap.add_argument("--noisy", nargs="+", required=True, help="ばらつきのあるパーティの memo-noisy- フォルダ")
        ap.add_argument("--a", default="memo", help="効果を測るやり方（既定 memo）")
        ap.add_argument("--b", default="none", help="比べる相手（既定 none）")
        ap.add_argument("--cond", default="nl-facts")
        return run_effect(ap.parse_args())
    if not any(a.startswith("--variants") for a in sys.argv):
        sys.argv += ["--variants", DEFAULT_VARIANTS]
    if not any(a.startswith("--parties") for a in sys.argv) and "--compare" not in sys.argv:
        sys.argv += ["--parties", DEFAULT_PARTIES]
    _install()
    V.main()


if __name__ == "__main__":
    main()
