"""情報の範囲：ボスに見せる情報を「自分のみ」から「自分とパーティの両方」に広げると、判断はどう変わるか

■ 目的
  RQ4：見せる情報の範囲で判断はどう変わるか。LLMはパーティの情報を実際に使えているか。
  仮説：パーティの情報が要るカテゴリでだけ正答率が上がる。小さいモデルほど伸びが小さい。

■ やり方
  【条件（--conds。形式-抽象度-範囲）】
    nl-facts-full : 自然言語・判断の材料あり・自分とパーティの両方（これまでの nl-facts と同じ）
    nl-facts-self : 自分の情報のみ。パーティは「詳しい状態は見えない。立っているのは～」だけ。
                    判断の材料は自分についての4項目（残りHP・自己回復・異常状態・自己浄化）だけを残す
    nl-calc-full・nl-calc-self : 判断の材料なしの両方／自分のみ
  自分の情報のみのときは、単体行動の対象を生きている相手から選ばせる（挑発中はゲームが騎士に向け直す）。
  【カテゴリの群】self：自己管理の4つ（自分の情報だけで答えられる）、party：それ以外の13。
    情報の利用度 ＝ party の伸び（両方 − 自分のみ） − self の伸び
  【モード】open（開ループ）・loop（閉ループ、4B・nl-facts の両方／自分のみ）・rule（ルール型の勝率）・compare

■ 回し方（llama.cpp のサーバを先に起動しておく）
  python llm_info_range.py open --label 4B-Q4                 # 3000局面 × 4条件（4Bで約50分）
  python llm_info_range.py open --label 4B-Q4 --resume results/4B-Q4/info-range-open-<日付-時刻>
  python llm_info_range.py loop --label 4B-Q4 --parties balanced,buff   # 4パーティを2回に分けて
  python llm_info_range.py rule                               # ルール型（自分のみ／状況判断あり）。サーバ不要
  python llm_info_range.py compare --open 2B=<フォルダ> 4B=<フォルダ> 9B=<フォルダ> --loop <フォルダ> ...

■ 保存先
  open:    results/<label>/info-range-open-<日付-時刻>/   open_<条件>.csv・meta.json
  loop:    results/<label>/info-range-loop-<日付-時刻>/   llm_memo_variants.py と同じ形
  rule:    results/rule/info-range-rule-<日付-時刻>/      rule_winrate.csv
  compare: results/compare/info-range-compare-<日付-時刻>/
             info_open.csv（モデル×条件の指標）・info_groups.csv（群ごとの伸びと情報の利用度）・
             info_judge.csv（カテゴリごとの伸び）・info_models.csv（伸びのモデル間の差）・info_loop.csv（閉ループ）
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
import types
import urllib.error
from collections import defaultdict

import prompt_facts as PF          # 抽象度 "facts" が使えるようになる
import prompt_formats as P
import battle_sim as B
import judge_test as J
import llm_experiment as E
import llm_closed_loop_memo as M
import llm_memo_variants as V
import run_log
from llm_battle import chat
from llm_experiment import reorder

CONDS = ["nl-facts-full", "nl-facts-self", "nl-calc-full", "nl-calc-self"]
COND_LABEL = {"nl-facts-full": "判断の材料あり・両方", "nl-facts-self": "判断の材料あり・自分のみ",
              "nl-calc-full": "判断の材料なし・両方", "nl-calc-self": "判断の材料なし・自分のみ"}
VERIFIED = ["kill", "taunt", "sleep_waste", "heal_go", "cleanse_go", "nuke", "dispel_go"]
GROUP = {k: v[3] for k, v in J.SUB.items()}          # self / party


# ================================================================ 自分の情報のみのときの判断の材料
def self_fact_keys(names):
    return {"あなたの残りHP", names.skill("自己回復"), "あなたの異常状態", names.skill("自己浄化")}


def _wrap_self(render, fmt):
    """abst="facts" かつ info="self" のときだけ、自分についての判断の材料を残す。ほかはこれまでと同じ"""
    def f(st, names, abst, info):
        if not (abst == PF.ABST_FACTS and info == "self"):
            return render(st, names, abst, info)
        base = render(st, names, "calc", "self")
        keys = self_fact_keys(names)
        fs = [(k, v) for k, v in PF.facts(st, names) if k in keys]
        head, last = base.rsplit("\n", 1)
        if fmt == "nl":
            mid = "判断の材料として、" + "。".join(f"{k}は{v}" for k, v in fs) + "。"
        elif fmt == "json":
            obj = json.loads(base)
            acts = obj.pop("使える行動")
            obj["判断の材料"] = {k: v for k, v in fs}
            obj["使える行動"] = acts
            return json.dumps(obj, ensure_ascii=False, indent=1)
        else:
            mid = "判断の材料:\n" + "\n".join(f"- {k}: {v}" for k, v in fs)
        return head + "\n" + mid + "\n" + last
    f._info_self_wrapped = True
    f._facts_wrapped = True
    return f


for _fmt, _r in list(P.RENDER.items()):
    if not getattr(_r, "_info_self_wrapped", False):
        P.RENDER[_fmt] = _wrap_self(_r, _fmt)


def split_cond(c):
    f, a, i = c.split("-")
    return f, a, i


def correct(it, ch):
    return (ch in it["A"]) if J.SUB[it["sub"]][2] == "do" else (ch not in it["M"])


def sign_p(a, b):
    n, k = a + b, min(a, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


# ================================================================ open
FIELDS = ["i", "turn", "action", "target", "valid", "agree", "sec", "prompt_tokens", "output"]


def run_open(args):
    conds = [c for c in args.conds.split(",") if c]
    for c in conds:
        if c not in CONDS:
            raise SystemExit(f"--conds の書き方が違います: {c}（{'・'.join(CONDS)}）")
    t0 = time.perf_counter()
    states = J.collect(3000)
    idx = list(range(len(states)))[:args.limit] if args.limit else list(range(len(states)))
    names = P.Names("generic")
    folder = args.resume or run_log.RunFiles(args.label, prefix="info-range-open-").folder
    print(("続きから: " if args.resume else "保存先: ") + folder)
    choice, fhs, ws = {c: {} for c in conds}, {}, {}
    for c in conds:
        p = os.path.join(folder, f"open_{c}.csv")
        if args.resume and os.path.exists(p):
            for r in csv.DictReader(open(p, encoding="utf-8-sig")):
                choice[c][int(r["i"]) - 1] = True
            fhs[c] = open(p, "a", newline="", encoding="utf-8-sig")
            ws[c] = csv.DictWriter(fhs[c], fieldnames=FIELDS)
        else:
            fhs[c] = open(p, "w", newline="", encoding="utf-8-sig")
            ws[c] = csv.DictWriter(fhs[c], fieldnames=FIELDS)
            ws[c].writeheader()
    todo = [i for i in idx if not all(i in choice[c] for c in conds)]
    print(f"局面: {len(idx)}件（残り {len(todo)}件）／ 条件: {conds}")
    t1 = time.perf_counter()
    stopped = False
    try:
        for n_done, i in enumerate(todo, 1):
            st = reorder(states[i]["state"], "shuffle", i)
            rc = st["rule_choice"]
            rule = J.normalize(st, rc["action"], rc["target"])
            for c in conds:
                if i in choice[c]:
                    continue
                f, a, info = split_cond(c)
                try:
                    r = E.query(args.url, P.build_prompt(st, f, a, info, "generic"), args.timeout, 64)
                except (urllib.error.URLError, TimeoutError) as e:
                    print(f"サーバに接続できません: {e}\n続きから回すとき: --resume {folder}")
                    stopped = True
                    break
                action, target = P.parse_output(r["out"], names)
                valid = E.is_valid(st, action, target, info)
                ch = J.normalize(st, action, target)
                choice[c][i] = True
                ws[c].writerow({"i": i + 1, "turn": st["turn"], "action": action if valid else "（無効）",
                                "target": (target or P.NO_TARGET) if valid else "", "valid": valid,
                                "agree": ch == rule, "sec": round(r["sec"], 3),
                                "prompt_tokens": r["prompt_tokens"], "output": r["raw"]})
            if stopped:
                break
            if n_done % 50 == 0 or n_done == len(todo):
                for fh in fhs.values():
                    fh.flush()
                el = time.perf_counter() - t1
                print(f"[{n_done:>4}/{len(todo)}] 経過{el / 60:.1f}分 残り約{el / n_done * (len(todo) - n_done) / 60:.0f}分")
    finally:
        for fh in fhs.values():
            fh.close()
    meta = {"command": "llm_info_range.py " + " ".join(sys.argv[1:]), "args": vars(args), "conds": conds,
            "minutes_this_run": round((time.perf_counter() - t0) / 60, 1),
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "server": E.server_info(args.url) if hasattr(E, "server_info") else None,
            "self_fact_keys": sorted(self_fact_keys(names))}
    with open(os.path.join(folder, "meta.json" if not args.resume else "meta_resume.json"), "w",
              encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1, default=str)
    print(f"\n記録: {folder}\n比べるとき: python llm_info_range.py compare --open {args.label.split('-')[0]}={folder}")


# ================================================================ loop
LOOP_VARIANTS = ["full", "self"]
LOOP_LABEL = {"full": "自分とパーティの両方", "self": "自分の情報のみ"}


class InfoBoss(V.VariantBoss):
    """llm_memo_variants.VariantBoss と同じ並べ替え・同じ記録。メモは作らず、見せる範囲だけを変える。
    full は llm_memo_variants.py の none（＝これまでの nl-facts の閉ループ）とまったく同じプロンプトになる"""

    def __call__(self, bt: B.Battle):
        st = P.capture(bt)
        st = reorder(st, self.a.order, self.seed * 1000 + self.stats["calls"])
        info = "self" if self.variant == "self" else "full"
        p = P.build_prompt(st, self.fmt, self.abst, info, "generic")
        out, raw, sec, ti, _ = chat(self.a.url, p, 64, self.a.timeout)
        call = self.stats["calls"]
        self.stats["calls"] += 1
        self.stats["sec"] += sec
        self.stats["in_tok"] += ti
        if self.log_file:
            self.log_file.write(json.dumps({"seed": self.seed, "turn": st["turn"], "user": p["user"],
                                            "output": raw, "sec": round(sec, 3), "in_tok": ti},
                                           ensure_ascii=False) + "\n")
        action, target = P.parse_output(out, self.names)
        if not E.is_valid(st, action, target, info):
            self.stats["invalid"] += 1
            action, target = B.boss_random(bt)
        if self.dec:
            self.dec.writerow(M.decision_row(bt, self.seed, self.party, self.cond, self.variant, call,
                                             None, action, target))
        if self.a.verbose:
            print(f"  T{st['turn']} ボス→{action}" + (f"（{target}）" if target else ""))
        return action, target     # 挑発中の単体行動は battle_sim.boss_act が騎士に向け直す


def _install_loop():
    V.VARIANTS[:] = LOOP_VARIANTS
    V.VARIANT_LABEL.update(LOOP_LABEL)
    for v in LOOP_VARIANTS:
        V.FLAGS[v] = (False, False, False, True)
    V.DEFAULT_VARIANTS = "full,self"
    V.VariantBoss = InfoBoss
    made = []

    def files(label, prefix=""):
        rf = run_log.RunFiles(label, prefix="info-range-loop-" if prefix.startswith("memo-variants") else prefix)
        made.append(rf)
        orig = rf.write_meta

        def write_meta(args, url=None, extra=None, summary=None):
            extra = {k: x for k, x in dict(extra or {}).items() if k not in ("memo_every", "memo_tokens",
                                                                             "no_stale_rule", "priority_rule")}
            extra["self_fact_keys"] = sorted(self_fact_keys(P.Names("generic")))
            return orig(args, url, extra=extra, summary=summary)

        rf.write_meta = write_meta
        return rf

    V.run_log = types.SimpleNamespace(RunFiles=files)
    import builtins
    V.print = lambda *a, **k: builtins.print(
        *[str(x).replace("llm_memo_variants.py", "llm_info_range.py loop") for x in a], **k)
    return made


def run_loop(argv):
    made = _install_loop()
    sys.argv = ["llm_info_range.py"] + argv
    if not any(a.startswith("--variants") for a in sys.argv):
        sys.argv += ["--variants", "full,self"]
    V.main()
    if made:
        for p in glob.glob(os.path.join(made[0].folder, "memos_*.jsonl")):
            if os.path.getsize(p) == 0:
                os.remove(p)


# ================================================================ rule
def run_rule(args):
    out = run_log.RunFiles("rule", prefix="info-range-rule-")
    rows = []
    bosses = [("ルール型（自分の情報のみ）", B.boss_smart_self), ("ルール型（状況判断あり）", B.boss_smart)]
    for party in ["balanced", "buff", "debuff", "switch"]:
        res = {}
        for name, fn in bosses:
            wins = {}
            for seed in range(args.n):
                bt = B.Battle(seed=seed)
                r, _ = bt.run(M.party_policy(party, seed), fn)
                wins[seed] = r == "boss"
            res[name] = wins
        a, b_ = res[bosses[0][0]], res[bosses[1][0]]
        only_full = sum(b_[s] and not a[s] for s in a)
        only_self = sum(a[s] and not b_[s] for s in a)
        rows.append([party, args.n, round(sum(a.values()) / args.n, 4), round(sum(b_.values()) / args.n, 4),
                     round((sum(b_.values()) - sum(a.values())) / args.n * 100, 2), only_full, only_self,
                     round(sign_p(only_full, only_self), 4)])
        print(f"{party:<9} 自分のみ {rows[-1][2]:.1%}  状況判断あり {rows[-1][3]:.1%}  差 {rows[-1][4]:+.1f}")
    with open(out.path("rule_winrate.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["party", "n", "self_win_rate", "full_win_rate", "diff_points", "only_full", "only_self", "p_sign"])
        w.writerows(rows)
    print(f"記録: {out.folder}")


# ================================================================ compare
def _load_open(folder):
    out = {}
    for p in glob.glob(os.path.join(folder, "open_*.csv")):
        c = os.path.basename(p)[5:-4]
        if c not in CONDS:
            continue
        out[c] = {int(r["i"]) - 1: r for r in csv.DictReader(open(p, encoding="utf-8-sig"))}
    return out


def _mean_ci(xs):
    n = len(xs)
    if n == 0:
        return None, None, None
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    return m, m - 1.96 * sd / math.sqrt(n), m + 1.96 * sd / math.sqrt(n)


def compare(args):
    out = run_log.RunFiles("compare", prefix="info-range-compare-")
    states = J.collect(3000)
    models = []
    for spec in args.open or []:
        name, _, fo = spec.partition("=")
        models.append((name, _load_open(fo)))
    choices = {}                                   # (model, cond) → {i: normalized choice}
    for name, data in models:
        for c, rows in data.items():
            _, _, info = split_cond(c)
            d = {}
            for i, r in rows.items():
                st = reorder(states[i]["state"], "shuffle", i)
                a = r["action"] if r["action"] != "（無効）" else ""
                t = r["target"] if r["target"] not in ("", P.NO_TARGET) else None
                d[i] = (J.normalize(st, a, t), r)
            choices[(name, c)] = d

    # 1) 条件ごとの成績
    with open(out.path("info_open.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "cond", "cond_label", "n", "agree", "verified7_n", "verified7_correct", "self_cat_correct",
                    "party_cat_correct", "invalid_rate", "prompt_tokens"])
        print("\n===== 開ループの成績 =====")
        for name, data in models:
            common = set.intersection(*[set(choices[(name, c)]) for c in data]) if data else set()
            for c in CONDS:
                if (name, c) not in choices:
                    continue
                d = choices[(name, c)]
                ii = sorted(common)
                rules = {}
                for i in ii:
                    st = reorder(states[i]["state"], "shuffle", i)
                    rc = st["rule_choice"]
                    rules[i] = J.normalize(st, rc["action"], rc["target"])
                ag = sum(d[i][0] == rules[i] for i in ii) / len(ii)
                items = [(i, it) for i in ii for it in states[i]["items"] if it["clean"]]
                v7 = [correct(it, d[i][0]) for i, it in items if it["sub"] in VERIFIED]
                sc = [correct(it, d[i][0]) for i, it in items if GROUP[it["sub"]] == "self"]
                pc = [correct(it, d[i][0]) for i, it in items if GROUP[it["sub"]] == "party"]
                inv = sum(d[i][1]["valid"] not in ("True", "true", "1") for i in ii) / len(ii)
                tok = sum(int(d[i][1]["prompt_tokens"] or 0) for i in ii) / len(ii)
                row = [name, c, COND_LABEL[c], len(ii), round(ag, 4), len(v7), round(sum(v7) / len(v7), 4),
                       round(sum(sc) / len(sc), 4), round(sum(pc) / len(pc), 4), round(inv, 4), round(tok, 1)]
                w.writerow(row)
                print(f"{name:<4}{COND_LABEL[c]:<22} 一致率{row[4]:6.1%} 確かめた7{row[6]:6.1%} "
                      f"self{row[7]:6.1%} party{row[8]:6.1%} 無効{row[9]:5.1%} 入力{row[10]:7.0f}")

    # 2) 群ごとの伸び（自分のみ → 両方）と情報の利用度、3) カテゴリごとの伸び、4) モデル間の差
    gains = {}                                     # (model, abst, group) → {(i, sub): gain}
    grows, jrows = [], []
    for name, data in models:
        for abst in ("facts", "calc"):
            cf, cs = f"nl-{abst}-full", f"nl-{abst}-self"
            if (name, cf) not in choices or (name, cs) not in choices:
                continue
            ii = sorted(set(choices[(name, cf)]) & set(choices[(name, cs)]))
            per_sub = defaultdict(list)
            for i in ii:
                for it in states[i]["items"]:
                    if not it["clean"]:
                        continue
                    g = int(correct(it, choices[(name, cf)][i][0])) - int(correct(it, choices[(name, cs)][i][0]))
                    per_sub[it["sub"]].append((i, g, correct(it, choices[(name, cs)][i][0]),
                                               correct(it, choices[(name, cf)][i][0])))
            for grp in ("self", "party", "verified7"):
                subs = [s for s in J.SUB_ORDER if (GROUP[s] == grp if grp != "verified7" else s in VERIFIED)]
                xs = [(i, s, g, a, b) for s in subs for (i, g, a, b) in per_sub.get(s, [])]
                gains[(name, abst, grp)] = {(i, s): g for i, s, g, _, _ in xs}
                if not xs:
                    continue
                m, lo, hi = _mean_ci([g for *_, g, _, _ in [(i, s, g, a, b) for i, s, g, a, b in xs]])
                up, down = sum(g > 0 for _, _, g, _, _ in xs), sum(g < 0 for _, _, g, _, _ in xs)
                grows.append([name, abst, grp, len(xs), round(sum(a for *_, a, _ in xs) / len(xs), 4),
                              round(sum(b for *_, b in xs) / len(xs), 4), round(m * 100, 2), round(lo * 100, 2),
                              round(hi * 100, 2), up, down, round(sign_p(up, down), 4)])
            for s in J.SUB_ORDER:
                xs = per_sub.get(s, [])
                if not xs:
                    continue
                up, down = sum(g > 0 for _, g, _, _ in xs), sum(g < 0 for _, g, _, _ in xs)
                jrows.append([name, abst, s, *J.SUB[s][:4], s in VERIFIED, len(xs),
                              round(sum(a for _, _, a, _ in xs) / len(xs), 4),
                              round(sum(b for _, _, _, b in xs) / len(xs), 4),
                              round((sum(b for _, _, _, b in xs) - sum(a for _, _, a, _ in xs)) / len(xs) * 100, 2),
                              up, down, round(sign_p(up, down), 4)])
            ps, ss = gains.get((name, abst, "party")), gains.get((name, abst, "self"))
            if ps and ss:
                mp, ms = sum(ps.values()) / len(ps), sum(ss.values()) / len(ss)
                vp = sum((x - mp) ** 2 for x in ps.values()) / (len(ps) - 1) / len(ps)
                vs = sum((x - ms) ** 2 for x in ss.values()) / (len(ss) - 1) / len(ss)
                d, se = mp - ms, math.sqrt(vp + vs)
                grows.append([name, abst, "利用度（party − self）", "", "", "", round(d * 100, 2),
                              round((d - 1.96 * se) * 100, 2), round((d + 1.96 * se) * 100, 2), "", "", ""])
    with open(out.path("info_groups.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "abst", "group", "n_items", "self_correct", "full_correct", "gain_points", "ci_lo",
                    "ci_hi", "only_full", "only_self", "p_sign"])
        w.writerows(grows)
    print("\n===== 自分のみ → 両方の正答率の伸び（ポイント） =====")
    for r in grows:
        print(f"{r[0]:<4}{r[1]:<6}{str(r[2]):<22} {r[6]:+6.1f}（95%区間 {r[7]:+.1f}〜{r[8]:+.1f}）"
              + (f"  {r[4]:.1%}→{r[5]:.1%}" if r[4] != "" else ""))
    with open(out.path("info_judge.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "abst", "sub", "category", "situation", "kind", "group", "verified", "n", "self_correct",
                    "full_correct", "gain_points", "only_full", "only_self", "p_sign"])
        w.writerows(jrows)
    mrows = []
    names_ = [n for n, _ in models]
    for abst in ("facts", "calc"):
        for grp in ("party", "self", "verified7"):
            for a_i in range(len(names_)):
                for b_i in range(a_i + 1, len(names_)):
                    ga, gb = gains.get((names_[a_i], abst, grp)), gains.get((names_[b_i], abst, grp))
                    if not ga or not gb:
                        continue
                    keys = sorted(set(ga) & set(gb))
                    m, lo, hi = _mean_ci([ga[k] - gb[k] for k in keys])
                    mrows.append([abst, grp, f"{names_[a_i]} − {names_[b_i]}", len(keys), round(m * 100, 2),
                                  round(lo * 100, 2), round(hi * 100, 2)])
    with open(out.path("info_models.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["abst", "group", "comparison", "n_items", "gain_diff_points", "ci_lo", "ci_hi"])
        w.writerows(mrows)
    if mrows:
        print("\n===== 伸びのモデル間の差（同じ局面の対） =====")
        for r in mrows:
            print(f"{r[0]:<6}{r[1]:<10}{r[2]:<10} {r[4]:+6.1f}（95%区間 {r[5]:+.1f}〜{r[6]:+.1f}、{r[3]}件）")

    # 5) 閉ループ
    if args.loop:
        wins, decs = defaultdict(dict), defaultdict(list)
        for fo in args.loop:
            for p in glob.glob(os.path.join(fo, "loop_*.csv")):
                if os.path.basename(p) == "loop_summary.csv":
                    continue
                rs = list(csv.DictReader(open(p, encoding="utf-8-sig")))
                if not rs or "seed" not in rs[0]:
                    continue
                _, v = V.parse_cond(rs[0]["cond"])
                party = rs[0]["party"]
                for r in rs:
                    wins[(v, party)][int(r["seed"])] = r["boss_win"] in ("True", "true", "1")
                d = os.path.join(os.path.dirname(p), "decisions_" + os.path.basename(p)[5:])
                if os.path.exists(d):
                    decs[v] += list(csv.DictReader(open(d, encoding="utf-8-sig")))
        parties = [p for p in M.PARTIES if ("full", p) in wins and ("self", p) in wins]
        rows = []
        for party in parties + ["ALL"]:
            ps = parties if party == "ALL" else [party]
            pairs = [(wins[("full", p)][s], wins[("self", p)][s]) for p in ps
                     for s in sorted(set(wins[("full", p)]) & set(wins[("self", p)]))]
            n = len(pairs)
            f_, s_ = sum(a for a, _ in pairs), sum(b for _, b in pairs)
            of, os_ = sum(a and not b for a, b in pairs), sum(b and not a for a, b in pairs)
            rows.append(["勝率", party, n, round(s_ / n, 4), round(f_ / n, 4), round((f_ - s_) / n * 100, 2), of, os_,
                         round(sign_p(of, os_), 4)])
        sits = ["kill", "taunt", "sleep_waste", "heal_go", "cleanse_go", "dispel_go", "nuke"]
        for s in sits:
            vals = []
            for v in ("self", "full"):
                rs = [r for r in decs[v] if int(r["turn"]) >= 1 and s in r["subs"].split(",")]
                col = "allowed" if J.SUB[s][2] == "do" else "mistake"
                vals.append((round(sum(s in r[col].split(",") for r in rs) / len(rs), 4) if rs else "", len(rs)))
            rows.append([f"場面：{J.SUB[s][0]}（{J.SUB[s][1]}）{'・誤答率' if J.SUB[s][2] == 'avoid' else ''}", "ALL",
                         f"{vals[0][1]}/{vals[1][1]}", vals[0][0], vals[1][0], "", "", "", ""])
        with open(out.path("info_loop.csv"), "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["item", "party", "n", "self", "full", "diff_points", "only_full", "only_self", "p_sign"])
            w.writerows(rows)
        print("\n===== 閉ループ（4B・nl-facts） =====")
        for r in rows:
            if r[0] == "勝率":
                print(f"{r[1]:<9} 自分のみ {r[3]:.1%}  両方 {r[4]:.1%}  差 {r[5]:+.1f}（p={r[8]:.3f}）")
    print(f"\n保存先: {out.folder}")


# ================================================================ main
def main():
    if len(sys.argv) > 1 and sys.argv[1] == "loop":
        return run_loop(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    o = sub.add_parser("open")
    o.add_argument("--url", default="http://127.0.0.1:8080")
    o.add_argument("--label", default="model")
    o.add_argument("--conds", default=",".join(CONDS))
    o.add_argument("--limit", type=int, default=0)
    o.add_argument("--timeout", type=float, default=120)
    o.add_argument("--resume", default=None)
    r = sub.add_parser("rule")
    r.add_argument("--n", type=int, default=1000)
    c = sub.add_parser("compare")
    c.add_argument("--open", nargs="*", default=[], help="モデル名=open のフォルダ（小さい順）")
    c.add_argument("--loop", nargs="*", default=[], help="loop のフォルダ")
    sub.add_parser("loop", help="閉ループ（llm_memo_variants.py と同じ引数。--parties・--n など）")
    args = ap.parse_args()
    if args.mode == "open":
        run_open(args)
    elif args.mode == "rule":
        run_rule(args)
    elif args.mode == "compare":
        compare(args)


if __name__ == "__main__":
    main()
