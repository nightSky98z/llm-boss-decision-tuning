"""RQ1の仮説「正確な計算が要る判断では生の数値が勝る」を、判断テストのカテゴリごとに確かめる

■ 目的
  状態表現の抽象度（生の値・離散化・計算済み）の効き目が、判断の種類によって違うかを調べる。

■ やり方
  judge_test.py と同じ3000局面を作り直し、実験の結果（exp_v2_*.csv）を採点する。
  同じモデル・同じ形式の中で、raw・disc・calc を局面ごとの対で比べる。
  【カテゴリのまとまり】
    計算が要る       : とどめ・属性選択・回復役の妨害（離散化するとHP・MPが段階になり、正確に比べられない）
    閾値が段階と一致 : 自己管理のHP（30%未満・90%以上。離散化の境目と一致する）
    数値に関係しない : そのほかのカテゴリ（対照）

■ 回し方
  python judge_rq1_numbers.py <exp_v2_*.csv を含むフォルダ> ...

■ 保存先
  results/judge/rq1-numbers-<日付-時刻>/
    rq1_pairs.csv        モデル×形式×カテゴリごとの正答率と対の検定（disc−raw、calc−raw）
    rq1_groups.csv       カテゴリのまとまりごとに集めたもの
    rq1_kill_detail.csv  とどめの局面で、倒せる相手・倒せない相手・全体攻撃を選んだ割合
"""
from __future__ import annotations

import csv
import math
import os
import sys
import time
from collections import defaultdict

import judge_test as J
import run_log

GROUP = {
    "kill": "計算が要る", "element": "計算が要る", "priest": "計算が要る", "priest_nomp": "計算が要る",
    "heal_go": "閾値が段階と一致", "heal_waste": "閾値が段階と一致",
}
GROUP_ORDER = ["計算が要る", "閾値が段階と一致", "数値に関係しない"]


def group(sub):
    return GROUP.get(sub, "数値に関係しない")


def binom_two_sided(k, n):
    """符号検定（McNemar の正確検定）。k: 片方だけ正解の数、n: 食い違った局面の数"""
    if n == 0:
        return 1.0
    k = min(k, n - k)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def correct(it, ch):
    kind = J.SUB[it["sub"]][2]
    return (ch in it["A"]) if kind == "do" else (ch not in it["M"])


def choices(states, rows):
    out = []
    for i, o in enumerate(states):
        r = rows[i]
        st = o["state"]
        if int(r.get("i", i + 1)) != i + 1 or int(r.get("turn", st["turn"])) != st["turn"]:
            raise SystemExit(f"{i + 1}行目の局面が合わない")
        t = r.get("target") or J.NO_TARGET
        out.append(J.normalize(st, r["action"], None if t == J.NO_TARGET else t))
    return out


def main():
    paths = sys.argv[1:]
    if not paths:
        raise SystemExit(__doc__)
    rf = run_log.RunFiles("judge", prefix="rq1-numbers-")
    print(f"保存先: {rf.folder}")
    t0 = time.time()
    states = J.collect(3000)
    print(f"局面 {len(states)} 件（{time.time() - t0:.0f}秒）")
    res = J.read_results(paths)
    # 条件名 "4B-Q4 nl-raw-full-generic-shuf" → (モデル, 形式, 抽象度)
    conds = {}
    for name, rows in res.items():
        label, cond = name.split(" ", 1)
        parts = cond.split("-")
        fmt, abst = parts[0], parts[1]
        if len(rows) != len(states):
            print(f"  ! {name}: 行数が違うので飛ばす")
            continue
        conds[(label, fmt, abst)] = choices(states, rows)
    print("条件:", ", ".join(f"{a}/{b}/{c}" for a, b, c in sorted(conds)))

    items = [(i, it) for i, o in enumerate(states) for it in o["items"] if it["clean"]]
    models = sorted({k[0] for k in conds})
    fmts = ["json", "lines", "nl"]

    pair_rows, group_rows = [], []
    for model in models:
        for cmp_abst in ("disc", "calc", "facts"):
            for fmt in fmts + ["(3形式の合計)"]:
                fs = fmts if fmt.startswith("(") else [fmt]
                fs = [f for f in fs if (model, f, "raw") in conds and (model, f, cmp_abst) in conds]
                if not fs:
                    continue
                stat = defaultdict(lambda: [0, 0, 0, 0, 0])   # sub -> [n, raw正, 比較正, rawだけ正, 比較だけ正]
                for f in fs:
                    cr, cc = conds[(model, f, "raw")], conds[(model, f, cmp_abst)]
                    for i, it in items:
                        a, b = correct(it, cr[i]), correct(it, cc[i])
                        for key in (it["sub"], "G:" + group(it["sub"])):
                            s = stat[key]
                            s[0] += 1; s[1] += a; s[2] += b; s[3] += a and not b; s[4] += b and not a
                for key, (n, a, b, oa, ob) in stat.items():
                    row = [model, fmt, f"{cmp_abst}−raw", n, round(a / n, 4), round(b / n, 4),
                           round((b - a) / n * 100, 2), oa, ob, round(binom_two_sided(ob, oa + ob), 4)]
                    if key.startswith("G:"):
                        group_rows.append([key[2:]] + row)
                    else:
                        pair_rows.append([key, J.SUB[key][0], J.SUB[key][1], J.SUB[key][2], group(key)] + row)

    hdr = ["model", "format", "comparison", "n", "raw_correct", "other_correct", "diff_pt",
           "only_raw_correct", "only_other_correct", "p_mcnemar"]
    with open(rf.path("rq1_pairs.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["sub", "category", "situation", "kind", "group"] + hdr)
        order = {s: j for j, s in enumerate(J.SUB_ORDER)}
        pair_rows.sort(key=lambda r: (r[5], r[7], GROUP_ORDER.index(r[4]), order[r[0]], r[6]))
        w.writerows(pair_rows)
    with open(rf.path("rq1_groups.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["group"] + hdr)
        group_rows.sort(key=lambda r: (r[1], r[3], GROUP_ORDER.index(r[0]), r[2]))
        w.writerows(group_rows)

    # とどめの中身：倒せる相手を通常攻撃／倒せない相手を通常攻撃／全体攻撃で倒す／そのほか
    with open(rf.path("rq1_kill_detail.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["model", "format", "abst", "n", "attack_killable", "attack_not_killable", "area_kill", "other"])
        kitems = [(i, it) for i, it in items if it["sub"] == "kill"]
        for key in sorted(conds):
            ch = conds[key]
            c = [0, 0, 0, 0]
            for i, it in kitems:
                x = ch[i]
                if x in it["A"] and x[0] == "通常攻撃":
                    c[0] += 1
                elif x in it["M"]:
                    c[1] += 1
                elif x in it["A"]:
                    c[2] += 1
                else:
                    c[3] += 1
            n = len(kitems)
            w.writerow([*key, n, *(round(v / n, 4) for v in c)])
    import argparse
    rf.write_meta(argparse.Namespace(paths=paths),
                  extra={"conditions": [list(k) for k in sorted(conds)], "clean_items": len(items)})
    print(f"完了（{time.time() - t0:.0f}秒）")


if __name__ == "__main__":
    main()
