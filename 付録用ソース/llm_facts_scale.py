"""モデルの大きさの実験：2Bにも判断の材料を足し、小さいモデルほど恩恵が大きいかを確かめる

■ 目的
  RQ2：小さいモデルほど、自分で読み取れないことを判断の材料で補ってもらえるので、恩恵が大きいか。
  2Bで「判断の材料すべて」と「なし」を回し、2B・4B・9Bの恩恵（2つの差）を同じ局面・同じシードどうしで比べる。

■ やり方
  llm_facts_ablation.py と同じ流れ（open・loop・compare）に、モデルどうしを比べる sizes を足した。
  【やり方（variant）】none（判断の材料すべて）・nofacts（なし＝計算済み）。既定は none,nofacts
  【sizes】モデルごとの一致率・7カテゴリの正答率・勝率と、恩恵のモデル間の差（小さいモデル − 大きいモデル）を出す。
    モデルどうしは、両方にあるパーティ・シードの戦どうしで比べる

■ 回し方（llama.cpp のサーバを、4B・9B と同じ起動オプションで、モデルだけ2Bにして起動しておく）
  python llm_facts_scale.py open --label 2B-Q4 --limit 30          # 下見（1～2分）
  python llm_facts_scale.py open --label 2B-Q4                     # 3000局面 × 2（20～25分前後）
  python llm_facts_scale.py loop --label 2B-Q4                     # 4パーティ×100戦 × 2（2時間前後）
  python llm_facts_scale.py sizes --open 2B=<フォルダ> 4B=<フォルダ> 9B=<フォルダ> ^
                                  --loop 2B=<フォルダ> 4B=<フォルダ> 9B=<フォルダ1>,<フォルダ2>
  （モデルは小さい順に書く。1つのモデルのフォルダが複数あるときはカンマでつなぐ）

■ 保存先
  open:    results/<label>/facts-scale-open-<日付-時刻>/
  loop:    results/<label>/facts-scale-loop-<日付-時刻>/（中身は llm_memo_variants.py と同じ）
  compare: results/compare/facts-scale-compare-<日付-時刻>/
  sizes:   results/compare/facts-scale-sizes-<日付-時刻>/
             sizes_open.csv（モデルごとの開ループの指標と恩恵）・sizes_open_judge.csv（カテゴリごとの恩恵）・
             sizes_loop.csv（パーティごとの勝率と恩恵）・sizes_diff.csv（恩恵のモデル間の差）
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
import types

import llm_facts_keep as KP        # noqa: F401  keep_ail_kill も使えるようにする（import だけ）
import llm_facts_ablation as FA    # やり方の一覧・open・loop の本体
import llm_memo_variants as V
import judge_test as J
import prompt_formats as P
import llm_closed_loop_memo as M
import run_log
from llm_experiment import reorder

DEFAULT = "none,nofacts"
V.DEFAULT_VARIANTS = DEFAULT

# ---------------------------------------------------------------- 保存先の名前を facts-scale- にする
FA.run_log = types.SimpleNamespace(
    RunFiles=lambda label, prefix="": run_log.RunFiles(
        label, prefix=prefix.replace("facts-ablation-", "facts-scale-").replace("facts-keep-", "facts-scale-")))


# ================================================================ sizes：モデルどうしを比べる
def parse_models(pairs):
    out = []
    for p in pairs or []:
        if "=" not in p:
            raise SystemExit(f"「モデル名=フォルダ」の形で書いてください: {p}")
        name, fs = p.split("=", 1)
        out.append((name.strip(), [f.strip() for f in fs.split(",") if f.strip()]))
    return out


def sign_p(a, b):
    return FA.sign_p(a, b)


def mean_ci(d):
    n = len(d)
    if n == 0:
        return 0.0, 0.0, 0.0
    m = sum(d) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1)) if n > 1 else 0.0
    h = 1.96 * sd / math.sqrt(n)
    return m, m - h, m + h


def flip_p(d, iters=20000, seed=0):
    """対の差 d の平均が0かどうかの符号反転検定（両側）。差が0の対は結果に関わらないので除く"""
    nz = [x for x in d if x != 0]
    if not nz:
        return 1.0
    obs = abs(sum(nz))
    rng = random.Random(seed)
    hit = 0
    for _ in range(iters):
        s = sum(x if rng.random() < 0.5 else -x for x in nz)
        if abs(s) >= obs - 1e-9:
            hit += 1
    return (hit + 1) / (iters + 1)


def load_open(folders, v, states):
    """open_<やり方>.csv を読み、局面番号 → (選んだ行動, 有効か, プロンプトのトークン数)"""
    got = {}
    for f in folders:
        p = os.path.join(f, f"open_{v}.csv")
        if not os.path.exists(p):
            continue
        for r in csv.DictReader(open(p, encoding="utf-8-sig")):
            i = int(r["i"]) - 1
            st = reorder(states[i]["state"], "shuffle", i)
            a = r["action"] if r["action"] != "（無効）" else ""
            t = r["target"] if r["target"] not in ("", P.NO_TARGET) else None
            got[i] = (J.normalize(st, a, t), r["valid"] == "True", int(r["prompt_tokens"] or 0))
    if not got:
        raise SystemExit(f"open_{v}.csv が見つかりません: {folders}")
    return got


def open_part(models, va, vb, w_sum, w_judge, diffs):
    states = J.collect(3000)
    data = {}
    for name, fs in models:
        data[name] = (load_open(fs, va, states), load_open(fs, vb, states))
    common = sorted(set.intersection(*[set(a) & set(b) for a, b in data.values()]))
    print(f"\n■ 開ループ：すべてのモデル・やり方で回っている局面 {len(common)}件")
    rules = {}
    for i in common:
        st = reorder(states[i]["state"], "shuffle", i)
        rc = st["rule_choice"]
        rules[i] = J.normalize(st, rc["action"], rc["target"])
    ver = [(i, k) for i in common for k, it in enumerate(states[i]["items"]) if it["clean"] and it["sub"] in FA.VERIFIED]

    per = {}   # モデル → 局面ごとの恩恵（一致）・項目ごとの恩恵（7カテゴリ）
    print(f"{'モデル':<6}{'無効(すべて/なし)':>18}{'一致率 すべて':>12}{'なし':>8}{'恩恵':>8}{'p':>9}"
          f"{'7カテゴリ すべて':>15}{'なし':>8}{'恩恵':>8}{'p':>9}")
    for name, _ in models:
        A, B = data[name]
        n = len(common)
        ag_a = [A[i][0] == rules[i] for i in common]
        ag_b = [B[i][0] == rules[i] for i in common]
        vc_a = [FA.correct(states[i]["items"][k], A[i][0]) for i, k in ver]
        vc_b = [FA.correct(states[i]["items"][k], B[i][0]) for i, k in ver]
        oa, ob = sum(x and not y for x, y in zip(ag_a, ag_b)), sum(y and not x for x, y in zip(ag_a, ag_b))
        ca, cb = sum(x and not y for x, y in zip(vc_a, vc_b)), sum(y and not x for x, y in zip(vc_a, vc_b))
        inv_a = 1 - sum(A[i][1] for i in common) / n
        inv_b = 1 - sum(B[i][1] for i in common) / n
        ra, rb = sum(ag_a) / n, sum(ag_b) / n
        m = len(ver)
        va_, vb_ = sum(vc_a) / m, sum(vc_b) / m
        row = [name, n, round(inv_a, 4), round(inv_b, 4), round(ra, 4), round(rb, 4), round((ra - rb) * 100, 2),
               oa, ob, round(sign_p(oa, ob), 4), round(ra / rb, 3) if rb else "",
               m, round(va_, 4), round(vb_, 4), round((va_ - vb_) * 100, 2), ca, cb, round(sign_p(ca, cb), 4),
               round(sum(A[i][2] for i in common) / n, 1), round(sum(B[i][2] for i in common) / n, 1)]
        w_sum.writerow(row)
        print(f"{name:<6}{inv_a:>9.1%}/{inv_b:<8.1%}{ra:>12.1%}{rb:>8.1%}{row[6]:>+8.1f}{row[9]:>9.4f}"
              f"{va_:>15.1%}{vb_:>8.1%}{row[14]:>+8.1f}{row[17]:>9.4f}")
        per[name] = ([int(x) - int(y) for x, y in zip(ag_a, ag_b)], [int(x) - int(y) for x, y in zip(vc_a, vc_b)])

        for sub in J.SUB_ORDER:
            pairs = [(FA.correct(it, A[i][0]), FA.correct(it, B[i][0]))
                     for i in common for it in states[i]["items"] if it["sub"] == sub and it["clean"]]
            if not pairs:
                continue
            k = len(pairs)
            ka, kb = sum(x for x, _ in pairs), sum(y for _, y in pairs)
            oa2, ob2 = sum(x and not y for x, y in pairs), sum(y and not x for x, y in pairs)
            w_judge.writerow([name, sub, *J.SUB[sub][:3], sub in FA.VERIFIED, k, round(ka / k, 4), round(kb / k, 4),
                              round((ka - kb) / k * 100, 2), oa2, ob2, round(sign_p(oa2, ob2), 4)])

    for x in range(len(models)):
        for y in range(x + 1, len(models)):
            sx, sy = models[x][0], models[y][0]
            for metric, idx, unit in (("一致率", 0, "局面"), ("確かめた7カテゴリ", 1, "項目")):
                d = [a - b for a, b in zip(per[sx][idx], per[sy][idx])]
                m, lo, hi = mean_ci(d)
                diffs.append(["開ループ", metric, f"{sx}−{sy}", unit, len(d),
                              round(sum(per[sx][idx]) / len(d) * 100, 2), round(sum(per[sy][idx]) / len(d) * 100, 2),
                              round(m * 100, 2), round(lo * 100, 2), round(hi * 100, 2), round(flip_p(d), 4), ""])


def load_loop(folders, v):
    """loop_<パーティ>_nl-facts-<やり方>-shuf.csv を読み、(パーティ, シード) → 1戦の結果"""
    got = {}
    for f in folders:
        for party in M.PARTIES:
            for suf in ("-shuf", ""):
                p = os.path.join(f, f"loop_{party}_nl-facts-{v}{suf}.csv")
                if not os.path.exists(p):
                    continue
                for r in csv.DictReader(open(p, encoding="utf-8-sig")):
                    got[(party, int(r["seed"]))] = {
                        "win": r["boss_win"] == "True", "turns": float(r["turns"] or 0),
                        "calls": int(r["calls"] or 0), "invalid": int(r["invalid"] or 0)}
    if not got:
        raise SystemExit(f"loop_*_nl-facts-{v}*.csv が見つかりません: {folders}")
    return got


def loop_part(models, va, vb, w_loop, diffs):
    data = {name: (load_loop(fs, va), load_loop(fs, vb)) for name, fs in models}
    keys = {name: set(a) & set(b) for name, (a, b) in data.items()}
    parties = {name: sorted({p for p, _ in k}, key=M.PARTIES.index) for name, k in keys.items()}
    common_keys = sorted(set.intersection(*keys.values()), key=lambda k: (M.PARTIES.index(k[0]), k[1]))
    common_parties = sorted({p for p, _ in common_keys}, key=M.PARTIES.index)
    print(f"\n■ 閉ループ：すべてのモデルにあるパーティ = {'・'.join(common_parties) or 'なし'}（{len(common_keys)}戦の対）")
    print(f"{'モデル':<6}{'パーティ':<14}{'戦':>5}{'勝率 すべて':>11}{'なし':>8}{'恩恵':>8}{'p':>9}{'無効(すべて/なし)':>18}")

    def summarize(name, label, ks):
        A, B = data[name]
        n = len(ks)
        wa, wb = sum(A[k]["win"] for k in ks), sum(B[k]["win"] for k in ks)
        oa = sum(A[k]["win"] and not B[k]["win"] for k in ks)
        ob = sum(B[k]["win"] and not A[k]["win"] for k in ks)
        ia = sum(A[k]["invalid"] for k in ks) / max(1, sum(A[k]["calls"] for k in ks))
        ib = sum(B[k]["invalid"] for k in ks) / max(1, sum(B[k]["calls"] for k in ks))
        ta, tb = sum(A[k]["turns"] for k in ks) / n, sum(B[k]["turns"] for k in ks) / n
        row = [name, label, n, round(wa / n, 4), round(wb / n, 4), round((wa - wb) / n * 100, 2), oa, ob,
               round(sign_p(oa, ob), 4), round(ia, 4), round(ib, 4), round(ta, 2), round(tb, 2)]
        w_loop.writerow(row)
        print(f"{name:<6}{label:<14}{n:>5}{wa / n:>11.1%}{wb / n:>8.1%}{row[5]:>+8.1f}{row[8]:>9.4f}"
              f"{ia:>9.1%}/{ib:<8.1%}")

    for name, _ in models:
        for party in parties[name]:
            summarize(name, party, sorted(k for k in keys[name] if k[0] == party))
        summarize(name, "すべて", sorted(keys[name]))
        if common_keys and set(parties[name]) != set(common_parties):
            summarize(name, "共通", common_keys)

    for x in range(len(models)):
        for y in range(x + 1, len(models)):
            sx, sy = models[x][0], models[y][0]
            ks = sorted(keys[sx] & keys[sy], key=lambda k: (M.PARTIES.index(k[0]), k[1]))
            if not ks:
                continue
            ax, bx = data[sx]
            ay, by = data[sy]
            bx_ = [int(ax[k]["win"]) - int(bx[k]["win"]) for k in ks]
            by_ = [int(ay[k]["win"]) - int(by[k]["win"]) for k in ks]
            d = [a - b for a, b in zip(bx_, by_)]
            m, lo, hi = mean_ci(d)
            diffs.append(["閉ループ", "勝率", f"{sx}−{sy}", "戦", len(d),
                          round(sum(bx_) / len(d) * 100, 2), round(sum(by_) / len(d) * 100, 2),
                          round(m * 100, 2), round(lo * 100, 2), round(hi * 100, 2), round(flip_p(d), 4),
                          "・".join(sorted({p for p, _ in ks}, key=M.PARTIES.index))])


def run_sizes(args):
    t0 = time.perf_counter()
    om, lm = parse_models(args.open), parse_models(args.loop)
    if not om and not lm:
        raise SystemExit("--open か --loop に「モデル名=フォルダ」を書いてください")
    folder = run_log.RunFiles("compare", prefix="facts-scale-sizes-").folder
    print(f"保存先: {folder}\n比べるやり方: {args.a}（{FA.LABEL.get(args.a, args.a)}） − {args.b}（{FA.LABEL.get(args.b, args.b)}）")
    diffs = []
    if om:
        with open(os.path.join(folder, "sizes_open.csv"), "w", newline="", encoding="utf-8-sig") as f1, \
                open(os.path.join(folder, "sizes_open_judge.csv"), "w", newline="", encoding="utf-8-sig") as f2:
            w1, w2 = csv.writer(f1), csv.writer(f2)
            w1.writerow(["model", "n", "invalid_a", "invalid_b", "agree_a", "agree_b", "benefit_pt", "only_a",
                         "only_b", "p_sign", "ratio_a_over_b", "verified7_n", "verified7_a", "verified7_b",
                         "verified7_benefit_pt", "v7_only_a", "v7_only_b", "v7_p_sign", "prompt_tokens_a",
                         "prompt_tokens_b"])
            w2.writerow(["model", "sub", "category", "situation", "kind", "verified", "n", "a_correct",
                         "b_correct", "benefit_pt", "only_a", "only_b", "p_sign"])
            open_part(om, args.a, args.b, w1, w2, diffs)
    if lm:
        with open(os.path.join(folder, "sizes_loop.csv"), "w", newline="", encoding="utf-8-sig") as f3:
            w3 = csv.writer(f3)
            w3.writerow(["model", "party", "n", "win_a", "win_b", "benefit_pt", "only_a", "only_b", "p_sign",
                         "invalid_a", "invalid_b", "turns_a", "turns_b"])
            loop_part(lm, args.a, args.b, w3, diffs)
    with open(os.path.join(folder, "sizes_diff.csv"), "w", newline="", encoding="utf-8-sig") as f4:
        w4 = csv.writer(f4)
        w4.writerow(["loop", "metric", "models", "unit", "n", "benefit_first_pt", "benefit_second_pt",
                     "diff_pt", "ci_lo", "ci_hi", "p_flip", "parties"])
        w4.writerows(diffs)
    if diffs:
        print("\n■ 恩恵のモデル間の差（前のモデル − 後のモデル。プラスなら前のモデルのほうが恩恵が大きい）")
        for r in diffs:
            print(f"  {r[0]} {r[1]:<10} {r[2]:<8} 恩恵 {r[5]:+.1f} 対 {r[6]:+.1f} → 差 {r[7]:+.1f}"
                  f"（95%区間 {r[8]:+.1f}〜{r[9]:+.1f}、p={r[10]:.4f}、{r[4]}{r[3]}）")
    meta = {"command": "llm_facts_scale.py sizes " + " ".join(sys.argv[1:]), "args": vars(args),
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "seconds": round(time.perf_counter() - t0, 1),
            "note": "恩恵 = a の正答率（勝率） − b の正答率（勝率）。モデル間の差は、同じ局面（項目・戦）どうしの対の差の平均で、"
                    "95%区間は正規近似、p は符号反転検定（20000回）"}
    with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    print(f"\n記録: {folder}")


# ================================================================ 起動
def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("open", "loop", "compare", "sizes"):
        raise SystemExit(__doc__)
    if sys.argv[1] == "sizes":
        sys.argv.pop(1)
        ap = argparse.ArgumentParser(description="判断の材料の恩恵を、モデルの大きさで比べる（サーバ不要）")
        ap.add_argument("--open", nargs="*", default=[], help="モデル名=open のフォルダ（小さい順）")
        ap.add_argument("--loop", nargs="*", default=[], help="モデル名=loop のフォルダ（小さい順）")
        ap.add_argument("--a", default="none", help="恩恵を測るやり方（既定 none＝判断の材料すべて）")
        ap.add_argument("--b", default="nofacts", help="比べる相手（既定 nofacts＝判断の材料なし）")
        return run_sizes(ap.parse_args())
    if sys.argv[1] in ("open", "loop") and not any(a.startswith("--variants") for a in sys.argv):
        sys.argv += ["--variants", DEFAULT]
    if sys.argv[1] != "open":
        install = FA._install_loop

        def _install():
            install()
            import builtins
            V.print = lambda *a, **k: builtins.print(
                *[str(x).replace("python llm_memo_variants.py --compare", "python llm_facts_scale.py compare")
                  .replace("python llm_facts_ablation.py compare", "python llm_facts_scale.py compare") for x in a],
                **k)
        FA._install_loop = _install
    FA.main()


if __name__ == "__main__":
    main()
