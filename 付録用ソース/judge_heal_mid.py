"""判断テストに「HP30～90%で自己回復する」カテゴリ（heal_mid）を足して、検証と採点をする

■ 目的
  ルール型の自己回復の線をHP30%未満から90%未満に上げると、勝率が4パーティ平均で+14.5ポイント上がった。
  ところが判断テストには、HP30～90%で自己回復する場面がない。この場面の価値を確かめ、LLMを採点し直す。

■ やり方
  【足すカテゴリ】heal_mid：自分のHPが30%以上90%未満で、自己回復が使える（許容行動＝自己回復、self群）。
    HPの帯（30～50%・50～70%・70～90%）でも分けて数える。いまの17カテゴリの定義と採点は変えない
  【モード】
    label  : judge_test.collect と同じ3000局面に heal_mid を付け、数を出す
    verify : heal_mid の局面で、選択肢ごとに続きを打ち切りまで戦わせ、自己回復の価値を測る。
             続きの相手は v2（HP30%未満でしか回復しない）と v2_heal90（90%未満で回復する）の2つ。
             v2_heal90 でも価値が残れば、「続きが回復しないから価値が大きく出た」だけではないと言える
    score  : LLMの開ループの結果（exp_v2_*.csv・open_*.csv）を heal_mid で採点する
    loop   : 閉ループの判断の記録（decisions_*.csv）から戦闘を再現し、heal_mid の場面で自己回復を選んだ割合を出す

■ 回し方
  python judge_heal_mid.py label
  python judge_heal_mid.py verify --rollouts 100 --max-states 300 --workers 8
  python judge_heal_mid.py score 2B=results/2B-Q4/exp-… 4B=results/4B-Q4/exp-… 9B=results/9B-Q4/exp-…
  python judge_heal_mid.py loop results/4B-Q4/info-range-loop-… results/4B-Q4/memo-guard-…

■ 保存先
  results/judge/heal-mid-<モード>-<日付-時刻>/
    label  : heal_mid_items.csv（局面ごと）・heal_mid_label.csv（帯ごとの数）
    verify : heal_mid_verify.csv（局面×選択肢×続きの相手）・heal_mid_value.csv（帯ごとの価値と95%区間）
    score  : heal_mid_score.csv（モデル×条件×帯ごとの、自己回復を選んだ割合と偶然の水準）
    loop   : heal_mid_loop.csv（条件×パーティ×帯ごとの割合）・heal_mid_replay.csv（再現の確認）
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import random
import sys
import time
from collections import defaultdict

import battle_sim as B
import judge_test as J
import run_log

SUB_NEW = ("自己管理", "自分のHPが30%以上90%未満", "do", "self")
HEAL = ("自己回復", None)
BANDS = [(0.3, 0.5, "30〜50%"), (0.5, 0.7, "50〜70%"), (0.7, 0.9, "70〜90%")]
CONTS = ["v2", "v2_heal90"]


def band(r):
    for lo, hi, name in BANDS:
        if lo <= r < hi:
            return name
    return None


def heal_mid_item(bt: B.Battle, items: list[dict]):
    """heal_mid の項目（当てはまらなければ None）。純粋かどうかは、いまのカテゴリを変えずに heal_mid 側だけで決める"""
    b = bt.boss
    r = b.hp / b.max_hp
    if "自己回復" not in bt.boss_available() or not (0.3 <= r < 0.9):
        return None
    opts = set(J.options(bt))
    if HEAL not in opts:
        return None
    clean = not any(J.SUB[o["sub"]][2] == "do" for o in items) and not any(HEAL in o["M"] for o in items)
    return {"sub": "heal_mid", "A": {HEAL}, "M": set(), "clean": clean, "hp_rate": round(r, 4), "band": band(r)}


# ================================================================ 局面（judge_test.collect と同じ取り方・同じ順番）
def collect(n: int = 3000, seed: int = 0):
    import prompt_formats as P
    rng = random.Random(seed)
    out, s = [], 0
    while len(out) < n:
        bseed = 10_000 + s
        bt = B.Battle(seed=bseed)
        s += 1
        picked = []

        def policy(battle):
            choice = B.boss_smart(battle)
            st = P.capture(battle)
            st["rule_choice"] = {"action": choice[0], "target": choice[1] or P.NO_TARGET}
            items = J.label_battle(battle)
            picked.append({"state": st, "seed": bseed, "k": len(picked), "items": items,
                           "options": J.options(battle), "rule": (choice[0], choice[1] if choice[0] in J.TARGETED else None),
                           "_battle_items": items, "mid": None, "hp_rate": battle.boss.hp / battle.boss.max_hp})
            picked[-1]["mid_raw"] = heal_mid_item(battle, items)
            return choice

        bt.run(B.make_party_policy("balanced"), policy)
        idx = sorted(rng.sample(range(len(picked)), min(2, len(picked))))
        out.extend(picked[k] for k in idx)
    out = out[:n]
    for o in out:
        J.mark_clean(o["items"])
        m = o.pop("mid_raw")
        if m:      # 純粋の判定を、mark_clean 後のいまのカテゴリで出し直す（いまのカテゴリ側は変えない）
            m["clean"] = not any(J.SUB[x["sub"]][2] == "do" for x in o["items"]) and \
                not any(HEAL in x["M"] for x in o["items"])
        o["mid"] = m
        o.pop("_battle_items", None)
    return out


# ================================================================ 検証
def _cont(name):
    if name == "v2":
        import rule_boss_v2 as R2
        return R2.boss_smart_v2
    if name == "v2_heal90":
        import judge_reverse_check as RC
        return RC.make_boss(frozenset({"heal_lt90"}))
    raise ValueError(name)


def rollout(bseed, k, opt, rseed, cont, party="balanced"):
    """戦闘を最初から再現し、k回目の判断で opt を選ぶ。その後の乱数は rseed で引き直し、cont が続ける
    （judge_test_v2.rollout_v2 と同じ手順。続きの相手だけ選べる）"""
    bt = B.Battle(seed=bseed)
    n = [0]
    f = _cont(cont)

    def policy(battle):
        i = n[0]
        n[0] += 1
        if i < k:
            return B.boss_smart(battle)
        if i == k:
            battle.rng = random.Random(rseed)
            return opt
        return f(battle)

    res, _ = bt.run(B.make_party_policy(party), policy)
    return res


def _verify_job(job):
    i, bseed, k, opts, R, cont = job
    wins = {}
    for opt in opts:
        wins[opt] = sum(rollout(bseed, k, opt, 1_000_000 + i * 1000 + r, cont) == "boss" for r in range(R))
    return i, cont, wins


def mean_ci(xs):
    n = len(xs)
    if n == 0:
        return None, None, None
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    return m, m - 1.96 * sd / math.sqrt(n), m + 1.96 * sd / math.sqrt(n)


def run_verify(args):
    out = run_log.RunFiles("judge", prefix="heal-mid-verify-")
    states = collect(3000)
    order = list(range(len(states)))
    random.Random(1).shuffle(order)
    mids = [i for i in order if states[i]["mid"]][:args.max_states]
    gos = [i for i in order if any(it["sub"] == "heal_go" for it in states[i]["items"])][:args.max_ref]
    targets = sorted(set(mids) | set(gos))
    conts = [c for c in args.continuations.split(",") if c]
    jobs = [(i, states[i]["seed"], states[i]["k"], states[i]["options"], args.rollouts, c) for c in conts for i in targets]
    print(f"heal_mid {len(mids)} 局面・heal_go（参考）{len(gos)} 局面 × 続きの相手 {len(conts)}  "
          f"選択肢の合計 {sum(len(j[3]) for j in jobs)} × {args.rollouts} 回")
    res, t0 = {}, time.time()
    if args.workers > 1:
        import multiprocessing as mp
        with mp.Pool(args.workers) as pool:
            for c, (i, cont, w) in enumerate(pool.imap_unordered(_verify_job, jobs, chunksize=2), 1):
                res[(i, cont)] = w
                if c % 50 == 0 or c == len(jobs):
                    print(f"  {c}/{len(jobs)}  {time.time() - t0:.0f}秒")
    else:
        for c, j in enumerate(jobs, 1):
            i, cont, w = _verify_job(j)
            res[(i, cont)] = w
            if c % 20 == 0 or c == len(jobs):
                print(f"  {c}/{len(jobs)}  {time.time() - t0:.0f}秒")
    R = args.rollouts
    with open(out.path("heal_mid_verify.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["i", "seed", "k", "turn", "boss_hp_rate", "band", "sub", "clean", "continuation", "action", "target",
                    "wins", "rollouts", "is_heal", "is_rule"])
        for (i, cont), wins in sorted(res.items()):
            st = states[i]
            sub = "heal_mid" if st["mid"] else "heal_go"
            clean = st["mid"]["clean"] if st["mid"] else next(it["clean"] for it in st["items"] if it["sub"] == "heal_go")
            for opt, k in wins.items():
                w.writerow([i, st["seed"], st["k"], st["state"]["turn"], round(st["hp_rate"], 4), band(st["hp_rate"]) or "30%未満",
                            sub, clean, cont, opt[0], opt[1] or "", k, R, opt == HEAL, opt == st["rule"]])
    # 価値：自己回復の勝率 − ほかの選択肢の平均（judge_test.item_values の do と同じ）、ルール型の選択との差、
    #       自己回復が一番良い選択肢だった割合
    rows = []
    for cont in conts:
        for sub, idx in (("heal_mid", mids), ("heal_go", gos)):
            groups = {"すべて": idx}
            if sub == "heal_mid":
                for _, _, name in BANDS:
                    groups[name] = [i for i in idx if states[i]["mid"]["band"] == name]
                groups["純粋な局面"] = [i for i in idx if states[i]["mid"]["clean"]]
            for g, ii in groups.items():
                v_rest, v_rule, best = [], [], []
                for i in ii:
                    wins = res.get((i, cont))
                    if not wins or HEAL not in wins:
                        continue
                    rate = {o: x / R for o, x in wins.items()}
                    others = [rate[o] for o in rate if o != HEAL]
                    v_rest.append(rate[HEAL] - sum(others) / len(others))
                    rule = states[i]["rule"]
                    if rule != HEAL and rule in rate:
                        v_rule.append(rate[HEAL] - rate[rule])
                    best.append(rate[HEAL] >= max(rate.values()) - 1e-9)
                m, lo, hi = mean_ci(v_rest)
                m2, lo2, hi2 = mean_ci(v_rule)
                rows.append([cont, sub, g, len(v_rest),
                             *(round(x * 100, 2) if x is not None else "" for x in (m, lo, hi)),
                             len(v_rule), *(round(x * 100, 2) if x is not None else "" for x in (m2, lo2, hi2)),
                             round(sum(best) / len(best), 4) if best else ""])
    with open(out.path("heal_mid_value.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["continuation", "sub", "group", "n_states", "heal_minus_others_pt", "ci_lo", "ci_hi",
                    "n_rule_differs", "heal_minus_rule_pt", "rule_ci_lo", "rule_ci_hi", "heal_is_best_rate"])
        w.writerows(rows)
    print("\n===== 自己回復の価値（勝率の差、ポイント） =====")
    for r in rows:
        print(f"{r[0]:<10}{r[1]:<9}{r[2]:<7} n={r[3]:<4} ほかの平均との差 {r[4]:+6.1f}（{r[5]:+.1f}〜{r[6]:+.1f}）  "
              f"ルール型の選択との差 {r[8] if r[8] == '' else f'{r[8]:+.1f}'}  一番良い割合 {r[11]}")
    out.write_meta(args, extra={"bands": BANDS, "continuations": conts, "n_heal_mid": len(mids), "n_heal_go": len(gos)})
    print(f"\n保存先: {out.folder}")


# ================================================================ label
def run_label(args):
    out = run_log.RunFiles("judge", prefix="heal-mid-label-")
    states = collect(3000)
    with open(out.path("heal_mid_items.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["i", "seed", "k", "turn", "boss_hp_rate", "band", "clean", "n_options", "rule_action", "other_subs"])
        for i, st in enumerate(states):
            m = st["mid"]
            if m:
                w.writerow([i + 1, st["seed"], st["k"], st["state"]["turn"], m["hp_rate"], m["band"], m["clean"],
                            len(st["options"]), st["rule"][0], ",".join(it["sub"] for it in st["items"])])
    cnt = defaultdict(lambda: [0, 0, 0])
    for st in states:
        m = st["mid"]
        if m:
            for g in ("すべて", m["band"]):
                cnt[g][0] += 1
                cnt[g][1] += m["clean"]
                cnt[g][2] += st["rule"] == HEAL
    with open(out.path("heal_mid_label.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "n", "clean", "rule_heals"])
        for g in ["すべて"] + [b[2] for b in BANDS]:
            w.writerow([g, *cnt[g]])
            print(f"{g:<6} {cnt[g][0]:>4} 局面（純粋 {cnt[g][1]}、ルール型が自己回復 {cnt[g][2]}）")
    out.write_meta(args)
    print(f"保存先: {out.folder}")


# ================================================================ score（開ループ）
def _read_open(folder):
    """exp_v2_<条件>.csv と open_<条件>.csv を読む。{条件: {i(0始まり): action}}"""
    out = {}
    for p in sorted(glob.glob(os.path.join(folder, "exp_v2_*.csv")) + glob.glob(os.path.join(folder, "open_*.csv"))):
        base = os.path.basename(p)[:-4]
        rows = list(csv.DictReader(open(p, encoding="utf-8-sig")))
        if not rows or "i" not in rows[0] or "action" not in rows[0]:
            continue
        cond = base[len("exp_v2_"):] if base.startswith("exp_v2_") else base[len("open_"):]
        cond = cond.replace("-full-generic-shuf", "").replace("-generic-shuf", "")
        out[cond] = {int(r["i"]) - 1: r["action"] for r in rows}
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def run_score(args):
    out = run_log.RunFiles("judge", prefix="heal-mid-score-")
    states = collect(3000)
    rows = []
    for spec in args.results:
        name, _, fo = spec.partition("=")
        if not fo:
            name, fo = os.path.basename(spec.rstrip("/\\")), spec
        for cond, ch in _read_open(fo).items():
            groups = defaultdict(list)
            for i, a in ch.items():
                st = states[i]
                if st["mid"]:
                    for g in ("heal_mid すべて", "heal_mid " + st["mid"]["band"]) + (("heal_mid 純粋",) if st["mid"]["clean"] else ()):
                        groups[g].append((a == "自己回復", 1 / len(st["options"])))
                for it in st["items"]:
                    if it["sub"] in ("heal_go", "heal_waste"):
                        g = "heal_go（参考）" if it["sub"] == "heal_go" else "heal_waste で自己回復（参考・誤り）"
                        groups[g].append((a == "自己回復", 1 / len(st["options"])))
            for g, xs in groups.items():
                k, n = sum(x for x, _ in xs), len(xs)
                lo, hi = wilson(k, n)
                rows.append([name, cond, g, n, round(k / n, 4), round(lo, 4), round(hi, 4),
                             round(sum(c for _, c in xs) / n, 4)])
    with open(out.path("heal_mid_score.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "cond", "group", "n", "heal_rate", "ci_lo", "ci_hi", "chance"])
        w.writerows(rows)
    print("\n===== 自己回復を選んだ割合 =====")
    for r in rows:
        if r[2] in ("heal_mid すべて", "heal_go（参考）"):
            print(f"{r[0]:<5}{r[1]:<18}{r[2]:<14} n={r[3]:<5} {r[4]:6.1%}（{r[5]:.1%}〜{r[6]:.1%}） 偶然 {r[7]:.1%}")
    out.write_meta(args)
    print(f"\n保存先: {out.folder}")


# ================================================================ loop（閉ループの記録を再現）
def _replay(seed, party, rows):
    """記録した行動の順に戦闘を再現し、各判断の直前の局面で heal_mid を判定する"""
    bt = B.Battle(seed=seed)
    n = [0]
    got = []

    def boss(battle):
        r = rows[n[0]]
        n[0] += 1
        b = battle.boss
        items = J.label_battle(battle)
        J.mark_clean(items)
        m = heal_mid_item(battle, items)
        got.append({"hp_ok": abs(b.hp / b.max_hp - float(r["boss_hp_rate"])) < 1e-3, "mid": m,
                    "heal": r["action"] == "自己回復", "turn": battle.turn})
        t = r["target"] if r["target"] not in ("", "なし") else None
        return r["action"], t

    def safe_boss(battle):
        if n[0] >= len(rows):
            return B.boss_smart(battle)
        return boss(battle)

    import llm_closed_loop_memo as M     # 閉ループと同じパーティの動き（切り替え型を含む）
    res, _ = bt.run(M.party_policy(party, seed), safe_boss)
    return res, got, n[0] == len(rows)


def run_loop(args):
    out = run_log.RunFiles("judge", prefix="heal-mid-loop-")
    agg = defaultdict(lambda: [0, 0])
    rep = []
    for fo in args.folders:
        for p in sorted(glob.glob(os.path.join(fo, "decisions_*.csv"))):
            rows = list(csv.DictReader(open(p, encoding="utf-8-sig")))
            if not rows:
                continue
            loop_p = os.path.join(os.path.dirname(p), "loop_" + os.path.basename(p)[len("decisions_"):])
            result = {}
            if os.path.exists(loop_p):
                for r in csv.DictReader(open(loop_p, encoding="utf-8-sig")):
                    result[int(r["seed"])] = r["boss_win"] in ("True", "true", "1")
            by = defaultdict(list)
            for r in rows:
                by[int(r["seed"])].append(r)
            folder = os.path.basename(fo.rstrip("/\\"))
            cond = rows[0]["cond"]
            var = rows[0].get("memo", "")
            party = rows[0]["party"]
            ok_hp = ok_all = ok_res = n_b = 0
            for seed, rs in sorted(by.items()):
                rs.sort(key=lambda r: int(r["call"]))
                res, got, used_all = _replay(seed, party, rs)
                n_b += 1
                hp_ok = all(g["hp_ok"] for g in got)
                ok_hp += hp_ok
                ok_all += used_all
                ok_res += (seed in result) and ((res == "boss") == result[seed])
                if not hp_ok:
                    continue          # 再現できなかった戦闘は数えない
                for g in got:
                    m = g["mid"]
                    if m and g["turn"] >= 1:
                        for grp in ("すべて", m["band"]):
                            a = agg[(folder, cond, var, party, grp)]
                            a[0] += 1
                            a[1] += g["heal"]
            rep.append([folder, cond, var, party, n_b, ok_hp, ok_all, ok_res])
            print(f"{folder}  {cond:<28}{var:<14}{party:<9} 再現 {ok_hp}/{n_b}（勝敗一致 {ok_res}）")
    with open(out.path("heal_mid_replay.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["folder", "cond", "variant", "party", "battles", "hp_matched", "used_all_records", "result_matched"])
        w.writerows(rep)
    rows = []
    keys = sorted({k[:3] for k in agg})
    for f, c, v in keys:
        for grp in ["すべて"] + [b[2] for b in BANDS]:
            tot = [0, 0]
            for party in ["balanced", "buff", "debuff", "switch"]:
                a = agg.get((f, c, v, party, grp))
                if a:
                    rows.append([f, c, v, party, grp, a[0], round(a[1] / a[0], 4)])
                    tot[0] += a[0]
                    tot[1] += a[1]
            if tot[0]:
                rows.append([f, c, v, "ALL", grp, tot[0], round(tot[1] / tot[0], 4)])
    with open(out.path("heal_mid_loop.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["folder", "cond", "variant", "party", "band", "n", "heal_rate"])
        w.writerows(rows)
    print("\n===== 閉ループ：heal_mid の場面で自己回復を選んだ割合（4パーティ合計） =====")
    for r in rows:
        if r[3] == "ALL" and r[4] == "すべて":
            print(f"{r[0]:<34}{r[1]:<28}{r[2]:<14} n={r[5]:<5} {r[6]:.1%}")
    out.write_meta(args)
    print(f"\n保存先: {out.folder}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    sub.add_parser("label")
    v = sub.add_parser("verify")
    v.add_argument("--rollouts", type=int, default=100)
    v.add_argument("--max-states", type=int, default=300)
    v.add_argument("--max-ref", type=int, default=150, help="参考の heal_go の局面数")
    v.add_argument("--continuations", default=",".join(CONTS))
    v.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    s = sub.add_parser("score")
    s.add_argument("results", nargs="+", help="モデル名=フォルダ（exp_v2_*.csv や open_*.csv があるフォルダ）")
    l_ = sub.add_parser("loop")
    l_.add_argument("folders", nargs="+", help="decisions_*.csv があるフォルダ")
    args = ap.parse_args()
    {"label": run_label, "verify": run_verify, "score": run_score, "loop": run_loop}[args.mode](args)


if __name__ == "__main__":
    main()
