"""モデルの大きさと対策メモ：対策メモの効果と的外れ度を2B・4B・9Bで比べる

■ 目的
  RQ5の仮説：小さいモデルほど対策が的外れになり、効果が小さい（大きいモデルほど効く）。

■ やり方
  実行は llm_memo_variants.py をそのまま使う。プロンプト・メモの書かせ方・パーティは4Bの実験と同じ。
  【やり方】none（メモなし）・memo（傾向＋対策）・trend（傾向だけ）。4Bは memo-variants の結果を使う
  【効果】同じシードどうしの勝率の差（メモ − メモなし）。モデル間の効果の差も同じ（パーティ, シード）どうしで比べる
  【的外れ度】メモの「傾向」を、ボスがそのとき読んだ行動履歴と突き合わせる
    言及の正しさ（書いた行動を、書いたキャラが実際に使っていた割合）・履歴にない行動の割合・
    拾えた割合（履歴で多かった行動の上位3つのうち、書いた割合）・書式の失敗
  【対策の中身（memo）】相手に合う手を書いた割合・自己管理を後回しにした割合・眠りの息の読み違い
  【的外れと効果】1戦のメモの言及の正しさで上半分・下半分に分け、それぞれの効果を比べる

■ 回し方（モデルごとにサーバを立て直して回す）
  python llm_memo_scale.py --label 9B-Q4 --parties switch --n 1 --verbose   # 下見
  python llm_memo_scale.py --label 9B-Q4 --parties balanced,buff            # 4パーティを2回に分けて
  python llm_memo_scale.py --label 9B-Q4 --parties debuff,switch
  python llm_memo_scale.py --compare 2B=<フォルダ> 2B=<フォルダ> 4B=<フォルダ> 4B=<フォルダ> 9B=<フォルダ> 9B=<フォルダ>

■ 保存先
  実行:  results/<label>/memo-scale-<日付-時刻>/（llm_memo_variants.py と同じファイル）
  比較:  results/compare/memo-scale-compare-<日付-時刻>/
           scale_winrate.csv・scale_effect.csv・scale_effect_models.csv（効果のモデル間の差）・
           scale_memo_quality.csv（的外れ度と対策の中身）・scale_quality_effect.csv・scale_memo_examples.csv
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import re
import sys
import types
from collections import Counter, defaultdict

import llm_memo_variants as V
import run_log

DEFAULT = "none,memo,trend"
MODELS_ORDER = ["2B", "4B", "9B"]
PARTIES = ["balanced", "buff", "debuff", "switch"]
PARTY_JA = {"balanced": "バランス型", "buff": "バフ重視", "debuff": "デバフ重視", "switch": "切り替え型", "ALL": "4パーティ合計"}

HEROES = ["騎士", "アサシン", "魔法使い", "僧侶"]
BOSS_ACTIONS = ["自己回復", "自己浄化", "バフ解除", "炎のブレス", "冷気のブレス", "なぎ払い", "眠りの息", "力をためる",
                "毒の霧", "威圧の咆哮", "通常攻撃"]
# パーティの行動（履歴に出る名前）。「攻撃」「防御」は一般語（防御バフ・防御が高い など）と区別できないので数えない
HERO_ACTIONS = ["攻撃魔法", "挑発", "回復", "鉄壁", "魔力増幅", "大魔法", "強撃", "急所突き", "浄化", "守備崩し",
                "聖なる光", "脱力の刃", "鼓舞", "毒の刃", "全体回復", "守護の祈り", "防護の陣", "蘇生",
                "全体浄化薬", "魔法の聖水", "回復薬", "全体回復薬", "浄化薬"]
_ACT_SORTED = sorted(HERO_ACTIONS, key=len, reverse=True)
DEFER_RE = r"(自己回復|自己浄化|バフ解除)[^。]{0,12}?(後回し|控え|温存|必要時|必要な時|必要になったら|最後|様子)"
SLEEP_MISREAD = r"眠りの息[^。]*?(覚醒|起きて|眠っていない|全員.*?(起き|覚醒))"


# ================================================================ 実行（llm_memo_variants をフォルダ名だけ変えて使う）
def _install():
    V.DEFAULT_VARIANTS = DEFAULT

    def files(label, prefix=""):
        return run_log.RunFiles(label, prefix="memo-scale-" if prefix.startswith("memo-variants") else prefix)

    V.run_log = types.SimpleNamespace(RunFiles=files)
    V.__doc__ = __doc__
    import builtins
    V.print = lambda *a, **k: builtins.print(
        *[str(x).replace("llm_memo_variants.py --compare ", "llm_memo_scale.py --compare <モデル名>=")
          .replace("llm_memo_variants.py", "llm_memo_scale.py") for x in a], **k)


# ================================================================ 読み込み
def _load(specs):
    """'2B=フォルダ' の並び → wins[(model, variant, party)][seed]、memos[(model, variant, party)]"""
    wins, memos = defaultdict(dict), defaultdict(list)
    for spec in specs:
        model, _, fo = spec.partition("=")
        if not fo:
            raise SystemExit(f"--compare は モデル名=フォルダ の形で渡してください: {spec}")
        for p in glob.glob(os.path.join(fo, "loop_*.csv")):
            if os.path.basename(p) == "loop_summary.csv":
                continue
            rs = list(csv.DictReader(open(p, encoding="utf-8-sig")))
            if not rs or rs[0].get("boss") != "llm" or "seed" not in rs[0]:
                continue
            base, v = V.parse_cond(rs[0]["cond"])
            if base != "nl-facts":
                continue
            key = (model, v, rs[0]["party"])
            for r in rs:
                wins[key][int(r["seed"])] = r["boss_win"] in ("True", "true", "1")
            mp = os.path.join(os.path.dirname(p), "memos_" + os.path.basename(p)[5:-4] + ".jsonl")
            if os.path.exists(mp):
                memos[key] += [json.loads(x) for x in open(mp, encoding="utf-8") if x.strip()]
    return wins, memos


# ================================================================ メモの採点
def parse_history(user: str):
    """メモのプロンプトの「# パーティの行動履歴」→ {キャラ: Counter(行動)}"""
    if "# パーティの行動履歴" not in user:
        return {}
    block = user.split("# パーティの行動履歴", 1)[1]
    block = block.split("\n#", 1)[0]
    hist = {}
    for line in block.strip().split("\n")[1:]:
        if ":" not in line:
            continue
        who, acts = line.split(":", 1)
        c = Counter()
        for it in acts.split("、"):
            a = re.sub(r"^\s*T\d+\s*", "", it.strip())
            a = re.sub(r"（.*?）", "", a).split("→")[0].strip()
            if a:
                c[a] += 1
        hist[who.strip()] = c
    return hist


def mentions(text: str):
    """傾向の文 → [(行動, 同じ節に書かれたキャラの集合)]。ボスの行動名は先に消す"""
    t = text or ""
    for b in sorted(BOSS_ACTIONS, key=len, reverse=True):
        t = t.replace(b, "　")
    out = []
    for clause in re.split(r"[。、，,；;\n]", t):
        heroes = {h for h in HEROES if h in clause}
        rest = clause
        for a in _ACT_SORTED:
            if a in rest:
                out.append((a, heroes))
                rest = rest.replace(a, "　")
    return out


def score_memo(m):
    hist = parse_history(m.get("user", ""))
    trend = m.get("傾向") or ""
    plan = m.get("対策") or ""
    ok = bool(m.get("ok", True)) and bool(trend.strip())
    res = {"ok": ok, "trend_len": len(trend), "n_mention": 0, "correct": 0, "phantom": 0, "recall": None,
           "plan_buff": "バフ解除" in plan, "plan_cleanse": "自己浄化" in plan,
           "defer": bool(re.search(DEFER_RE, plan + "。" + trend)),
           "sleep_misread": bool(re.search(SLEEP_MISREAD, plan + "。" + trend))}
    if not ok or not hist:
        return res
    used_by = defaultdict(set)
    total = Counter()
    for who, c in hist.items():
        for a, k in c.items():
            used_by[a].add(who)
            total[a] += k
    for a, heroes in mentions(trend):
        res["n_mention"] += 1
        if a not in used_by:
            res["phantom"] += 1
        elif not heroes or heroes & used_by[a]:
            res["correct"] += 1
    top = [a for a, _ in total.most_common() if a in HERO_ACTIONS][:3]
    if top:
        res["recall"] = sum(a in trend for a in top) / len(top)
    return res


# ================================================================ 統計
def mean_ci(xs):
    n = len(xs)
    if n == 0:
        return None, None, None
    m = sum(xs) / n
    if n < 2:
        return m, None, None
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    return m, m - 1.96 * sd / math.sqrt(n), m + 1.96 * sd / math.sqrt(n)


def r4(x):
    return round(x, 4) if isinstance(x, float) else x


def pt(x):
    return round(x * 100, 2) if x is not None else ""


def compare(specs):
    out = run_log.RunFiles("compare", prefix="memo-scale-compare-")
    wins, memos = _load(specs)
    models = [m for m in MODELS_ORDER if any(k[0] == m for k in wins)] + \
        sorted({k[0] for k in wins} - set(MODELS_ORDER))
    variants = [v for v in ["none", "memo", "trend"] if any(k[1] == v for k in wins)]
    print(f"モデル: {models}  やり方: {variants}")

    # --- 勝率
    with open(out.path("scale_winrate.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "variant", "party", "n", "wins", "win_rate"])
        for m in models:
            for v in variants:
                tot = [0, 0]
                for p in PARTIES:
                    d = wins.get((m, v, p), {})
                    if d:
                        w.writerow([m, v, PARTY_JA[p], len(d), sum(d.values()), r4(sum(d.values()) / len(d))])
                        tot[0] += len(d)
                        tot[1] += sum(d.values())
                if tot[0]:
                    w.writerow([m, v, PARTY_JA["ALL"], tot[0], tot[1], r4(tot[1] / tot[0])])

    # --- 効果（同じシードどうし）
    def diffs(m, v, parties):
        out_ = {}
        for p in parties:
            a, b = wins.get((m, v, p), {}), wins.get((m, "none", p), {})
            for s in set(a) & set(b):
                out_[(p, s)] = int(a[s]) - int(b[s])
        return out_

    eff_rows = []
    print("\n===== 効果（やり方 − メモなし、同じシードどうし、ポイント） =====")
    for m in models:
        for v in [x for x in variants if x != "none"]:
            for p in PARTIES + ["ALL"]:
                d = diffs(m, v, PARTIES if p == "ALL" else [p])
                if not d:
                    continue
                xs = list(d.values())
                mu, lo, hi = mean_ci(xs)
                a, b = sum(x > 0 for x in xs), sum(x < 0 for x in xs)
                eff_rows.append([m, v, PARTY_JA[p], len(xs), pt(mu), pt(lo), pt(hi), a, b, r4(V.sign_p(a, b))])
                if p == "ALL":
                    print(f"{m:<4}{v:<6} n={len(xs):<4} {mu * 100:+6.1f}（{lo * 100:+.1f}〜{hi * 100:+.1f}）"
                          f"  p={V.sign_p(a, b):.4f}")
    with open(out.path("scale_effect.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "variant", "party", "n_pairs", "effect_pt", "ci_lo", "ci_hi", "only_variant_wins",
                    "only_none_wins", "p_sign"])
        w.writerows(eff_rows)

    # --- 効果のモデル間の差（同じパーティ・シードどうし）
    mrows = []
    for v in [x for x in variants if x != "none"]:
        for i, m1 in enumerate(models):
            for m2 in models[i + 1:]:
                for p in PARTIES + ["ALL"]:
                    ps = PARTIES if p == "ALL" else [p]
                    d1, d2 = diffs(m1, v, ps), diffs(m2, v, ps)
                    ks = sorted(set(d1) & set(d2))
                    if not ks:
                        continue
                    mu, lo, hi = mean_ci([d1[k] - d2[k] for k in ks])
                    mrows.append([v, f"{m1} − {m2}", PARTY_JA[p], len(ks), pt(mu), pt(lo), pt(hi)])
    with open(out.path("scale_effect_models.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "comparison", "party", "n_pairs", "effect_diff_pt", "ci_lo", "ci_hi"])
        w.writerows(mrows)

    # --- メモの的外れ度
    scored = {k: [(mm, score_memo(mm)) for mm in ms] for k, ms in memos.items()}
    qrows = []
    print("\n===== メモの的外れ度（4パーティ合計） =====")
    for m in models:
        for v in [x for x in variants if x != "none"]:
            for p in PARTIES + ["ALL"]:
                items = [x for pp in (PARTIES if p == "ALL" else [p]) for x in scored.get((m, v, pp), [])]
                if not items:
                    continue
                n = len(items)
                okk = [s for _, s in items if s["ok"]]
                nm = sum(s["n_mention"] for s in okk)
                rec = [s["recall"] for s in okk if s["recall"] is not None]
                plan_ok = [s for mm, s in items if s["ok"] and v == "memo"]
                pb = [s["plan_buff"] for mm, s in items if s["ok"] and v == "memo" and mm.get("party") in ("buff", "switch")]
                pc = [s["plan_cleanse"] for mm, s in items
                      if s["ok"] and v == "memo" and (mm.get("party") == "debuff" or
                                                     (mm.get("party") == "switch" and int(mm.get("turn", 0)) >= 7))]
                row = [m, v, PARTY_JA[p], n, r4(1 - len(okk) / n),
                       r4(sum(s["trend_len"] for s in okk) / len(okk)) if okk else "",
                       r4(nm / len(okk)) if okk else "",
                       r4(sum(s["correct"] for s in okk) / nm) if nm else "",
                       r4(sum(s["phantom"] for s in okk) / nm) if nm else "",
                       r4(sum(rec) / len(rec)) if rec else "",
                       r4(sum(pb) / len(pb)) if pb else "", r4(sum(pc) / len(pc)) if pc else "",
                       r4(sum(s["defer"] for s in plan_ok) / len(plan_ok)) if plan_ok else "",
                       r4(sum(s["sleep_misread"] for _, s in items if s["ok"]) / len(okk)) if okk else ""]
                qrows.append(row)
                if p == "ALL":
                    print(f"{m:<4}{v:<6} メモ{n:<5} 書式の失敗 {row[4]:.1%}  言及の正しさ {row[7] if row[7] == '' else f'{row[7]:.1%}'}"
                          f"  履歴にない行動 {row[8] if row[8] == '' else f'{row[8]:.1%}'}  拾えた割合 {row[9] if row[9] == '' else f'{row[9]:.1%}'}")
    with open(out.path("scale_memo_quality.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "variant", "party", "memos", "format_fail_rate", "trend_chars", "mentions_per_memo",
                    "mention_correct_rate", "phantom_action_rate", "top3_recall", "plan_buff_dispel_rate（バフ重視・切り替え）",
                    "plan_self_cleanse_rate（デバフ重視・切り替え後）", "defer_rate", "sleep_misread_rate"])
        w.writerows(qrows)

    # --- 的外れ度と効果：1戦ごとの言及の正しさで上下に分ける
    erows = []
    for m in models:
        for v in [x for x in variants if x != "none"]:
            per = []
            for p in PARTIES:
                by_seed = defaultdict(lambda: [0, 0])
                for mm, s in scored.get((m, v, p), []):
                    if s["ok"] and s["n_mention"]:
                        by_seed[int(mm["seed"])][0] += s["correct"]
                        by_seed[int(mm["seed"])][1] += s["n_mention"]
                a, b = wins.get((m, v, p), {}), wins.get((m, "none", p), {})
                for sd, (c, n) in by_seed.items():
                    if sd in a and sd in b:
                        per.append((c / n, int(a[sd]) - int(b[sd]), p))
            if len(per) < 4:
                continue
            per.sort(key=lambda x: x[0])
            half = len(per) // 2
            for name, part in (("言及の正しさ 下半分", per[:half]), ("言及の正しさ 上半分", per[half:])):
                mu, lo, hi = mean_ci([x[1] for x in part])
                erows.append([m, v, name, len(part), r4(sum(x[0] for x in part) / len(part)), pt(mu), pt(lo), pt(hi)])
    with open(out.path("scale_quality_effect.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "variant", "group", "battles", "mean_mention_correct", "effect_pt", "ci_lo", "ci_hi"])
        w.writerows(erows)

    # --- メモの例（同じシード・同じパーティ・同じターンで並べる）
    ex = []
    for p in PARTIES:
        for turn in (7, 13):
            for v in ("memo", "trend"):
                for m in models:
                    for mm, s in scored.get((m, v, p), []):
                        if int(mm["seed"]) == 0 and int(mm["turn"]) == turn:
                            ex.append([PARTY_JA[p], turn, v, m, mm.get("傾向", ""), mm.get("対策", ""),
                                       s["n_mention"], s["correct"], s["phantom"]])
                            break
    with open(out.path("scale_memo_examples.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["party", "turn", "variant", "model", "trend", "plan", "mentions", "correct", "phantom"])
        w.writerows(ex)
    out.write_meta(types.SimpleNamespace(compare=specs))
    print(f"\n保存先: {out.folder}\n  scale_winrate.csv・scale_effect.csv・scale_effect_models.csv・"
          f"scale_memo_quality.csv・scale_quality_effect.csv・scale_memo_examples.csv")


def main():
    if "--compare" in sys.argv:
        i = sys.argv.index("--compare")
        return compare([a for a in sys.argv[i + 1:] if not a.startswith("--")])
    _install()
    if not any(a.startswith("--variants") for a in sys.argv):
        sys.argv += ["--variants", DEFAULT]
    V.main()


if __name__ == "__main__":
    main()
