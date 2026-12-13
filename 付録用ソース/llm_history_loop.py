"""直近の履歴を毎回の行動選択に付けて、ボスが相手の方針の変化に合わせられるかを調べる

■ 目的
  RQ3：パーティの戦術変更に対し、ボスは行動を適切に変えられるか。それは履歴の与え方でどう変わるか。
  仮説：直近数ターンの履歴を要約して渡すと、生ログより少ないトークンで同等以上に適応できる。

■ やり方
  llm_memo_variants.py の部品を使い、行動選択のプロンプトだけを変える。履歴の文は prompt_formats.history_text。
  【やり方（--variants）】
    none    : 履歴なし（基準）
    raw     : 直近3ターンの生ログ（例：ターン4: アサシン→鼓舞（BP1）、魔法使い→攻撃魔法、ボス→冷気のブレス、…）
    summary : 直近3ターンの要約。プログラムが数える（例：パーティの行動: 攻撃魔法×2、強撃×2、…）
  既定は none,raw,summary。1戦ごとにやり方を入れ替えて回す。
  【適応の測り方】切り替え型（ターン5でバフ重視→デバフ重視）での行動の割合が、同じやり方のボスが
    バフ重視・デバフ重視と戦ったときのどちらに近いか（適応度 0＝バフ重視と同じ、1＝デバフ重視と同じ）

■ 回し方
  python llm_history_loop.py --label 4B-Q4 --parties switch --n 1 --verbose   # 中身を見る
  python llm_history_loop.py --label 4B-Q4 --parties balanced,buff            # 4パーティを2回に分けて
  python llm_history_loop.py --label 4B-Q4 --parties debuff,switch
  python llm_history_loop.py --compare results/4B-Q4/history-loop-<日付-時刻> results/4B-Q4/history-loop-<日付-時刻>

■ 保存先
  results/<label>/history-loop-<日付-時刻>/  loop_*.csv・calls.jsonl・decisions_*.csv・loop_summary.csv・meta.json
  --compare のときは results/compare/compare-<日付-時刻>/ に、compare_*.csv に加えて次を作る
    compare_history_pairs.csv   同じシードの勝敗の差（raw−none・summary−none・summary−raw）と95%区間・p値
    compare_history_cost.csv    1回の行動選択あたりの入力トークン数・時間
    compare_adapt.csv           切り替え型での適応度と、適応度が0.5を超えて下回らなくなった最初のターン
    compare_adapt_actions.csv   切り替え型での、ターンごとの行動の割合
    compare_diversity.csv       行動の多様性（エントロピー）と同じ行動の連続
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import sys
import types
from collections import Counter, defaultdict

import battle_sim as B
import prompt_formats as P
import run_log
import llm_closed_loop_memo as M
import llm_memo_variants as V
from llm_battle import chat
from llm_experiment import reorder

HIST = ["raw", "summary"]
V.VARIANTS[:] = ["none", "raw", "summary"]
DEFAULT = "none,raw,summary"
V.DEFAULT_VARIANTS = DEFAULT
V.VARIANT_LABEL.update({"none": "履歴なし", "raw": "直近3ターンの生ログ", "summary": "直近3ターンの要約（プログラム）"})
for v in HIST:
    V.FLAGS[v] = (False, False, False, True)     # 使わない（メモは作らない）が、一覧をそろえておく
ADAPT_TURNS = range(1, 16)
REF = ("buff", "debuff")


# ================================================================ LLM ボス
class HistoryBoss(V.VariantBoss):
    """llm_memo_variants.VariantBoss と同じ並べ替え・同じ記録。メモは作らず、履歴の文だけを足す。
    none は llm_memo_variants.py の none（＝これまでの閉ループ）とまったく同じプロンプトになる"""

    def __call__(self, bt: B.Battle):
        st = P.capture(bt)
        st = reorder(st, self.a.order, self.seed * 1000 + self.stats["calls"])
        p = P.build_prompt(st, self.fmt, self.abst, "full", "generic",
                           history=self.variant if self.variant in HIST else "none")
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
        ok = action in st["available"] and (target in st["targets"] if action in P.TARGETED else target is None)
        if not ok:
            self.stats["invalid"] += 1
            action, target = B.boss_random(bt)
        if self.dec:
            self.dec.writerow(M.decision_row(bt, self.seed, self.party, self.cond, self.variant, call,
                                             None, action, target))
        if self.a.verbose:
            if self.variant in HIST and st["turn"] > 1 and self.stats["calls"] <= 4:
                print(P.history_text(st, self.names, self.variant).strip())
            print(f"  T{st['turn']} ボス→{action}" + (f"（{target}）" if target else ""))
        return action, target


# ================================================================ 比較（--compare のときに足す）
def _load(folders):
    wins, decs, loops = defaultdict(dict), defaultdict(list), defaultdict(list)
    for fo in folders:
        for p in glob.glob(os.path.join(fo, "loop_*.csv")):
            if os.path.basename(p) == "loop_summary.csv":
                continue
            rs = list(csv.DictReader(open(p, encoding="utf-8-sig")))
            if not rs or rs[0].get("boss") != "llm" or "seed" not in rs[0]:
                continue
            base, v = V.parse_cond(rs[0]["cond"])
            key = (base, v, rs[0]["party"])
            loops[key] += rs
            for r in rs:
                wins[key][int(r["seed"])] = r["boss_win"] in ("True", "true", "1")
            d = os.path.join(os.path.dirname(p), "decisions_" + os.path.basename(p)[5:])
            if os.path.exists(d):
                decs[key] += list(csv.DictReader(open(d, encoding="utf-8-sig")))
    return wins, decs, loops


def _ci_p(diffs, reps=10000, seed=0):
    import random
    n = len(diffs)
    m = sum(diffs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in diffs) / (n - 1)) if n > 1 else 0.0
    se = sd / math.sqrt(n)
    rng = random.Random(seed)
    cnt = sum(abs(sum(x if rng.random() < 0.5 else -x for x in diffs) / n) >= abs(m) - 1e-12 for _ in range(reps))
    return m, m - 1.96 * se, m + 1.96 * se, (cnt + 1) / (reps + 1)


def _lab(v):
    return V.VARIANT_LABEL.get(v, v)


def history_pairs(wins, out):
    pairs = [("raw", "none"), ("summary", "none"), ("summary", "raw")]
    rows = []
    for b in sorted({k[0] for k in wins}):
        parties = [p for p in M.PARTIES if any(k[0] == b and k[2] == p for k in wins)]
        for a, c in pairs:
            for party in parties + ["ALL"]:
                ds = []
                for p in (parties if party == "ALL" else [party]):
                    if (b, a, p) in wins and (b, c, p) in wins:
                        s = set(wins[(b, a, p)]) & set(wins[(b, c, p)])
                        ds += [int(wins[(b, a, p)][x]) - int(wins[(b, c, p)][x]) for x in sorted(s)]
                if not ds:
                    continue
                m, lo, hi, pv = _ci_p(ds)
                rows.append([b, party, f"{a} − {c}", f"{_lab(a)} − {_lab(c)}", len(ds), round(m * 100, 2),
                             round(lo * 100, 2), round(hi * 100, 2), round(pv, 4)])
    with open(out.path("compare_history_pairs.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["cond", "party", "comparison", "comparison_label", "n_seeds", "diff_points", "ci_lo", "ci_hi",
                    "p_signflip"])
        w.writerows(rows)
    print("\n===== 履歴の効果（同じシードの勝率の差・ポイント） =====")
    for r in rows:
        if r[1] == "ALL":
            print(f"{r[0]} {r[3]:<36} {r[5]:+6.1f}（95%区間 {r[6]:+.1f}〜{r[7]:+.1f}、p={r[8]:.3f}、{r[4]}組）")
    print("  compare_history_pairs.csv")


def history_cost(loops, out):
    rows = []
    for (b, v, p), rs in sorted(loops.items()):
        calls = sum(int(r["calls"]) for r in rs)
        if not calls:
            continue
        rows.append([b, v, _lab(v), p, len(rs), calls, round(sum(int(r["in_tok"]) for r in rs) / calls, 1),
                     round(sum(float(r["sec_llm"]) for r in rs) / calls, 3),
                     round(sum(int(r["turns"]) for r in rs) / len(rs), 2)])
    with open(out.path("compare_history_cost.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["cond", "variant", "variant_label", "party", "battles", "calls", "mean_in_tok_per_call",
                    "mean_sec_per_call", "mean_turns"])
        w.writerows(rows)
    print("\n===== 1回の行動選択あたりの入力トークン =====")
    agg = defaultdict(lambda: [0, 0])
    for (b, v, p), rs in loops.items():
        agg[(b, v)][0] += sum(int(r["in_tok"]) for r in rs)
        agg[(b, v)][1] += sum(int(r["calls"]) for r in rs)
    for (b, v), (t, c) in sorted(agg.items()):
        if c:
            print(f"{b} {_lab(v):<24} {t / c:7.1f}")
    print("  compare_history_cost.csv")


def _dist(rs):
    c = Counter(r["action"] for r in rs)
    n = sum(c.values())
    return {k: x / n for k, x in c.items()} if n else {}


def _js(p, q):
    keys = set(p) | set(q)
    m = {k: (p.get(k, 0) + q.get(k, 0)) / 2 for k in keys}
    kl = lambda a: sum(a[k] * math.log2(a[k] / m[k]) for k in keys if a.get(k, 0) > 0)
    return (kl(p) + kl(q)) / 2


def adapt(decs, out):
    rows, acts, firsts = [], [], []
    for b in sorted({k[0] for k in decs}):
        for v in [x for x in V.VARIANTS if (b, x, "switch") in decs]:
            if not all((b, v, r) in decs for r in REF):
                print(f"  {b} {v}: バフ重視・デバフ重視の記録がないので、適応は測れない（行動の割合だけ出す）")
            series = []
            for t in ADAPT_TURNS:
                sw = [r for r in decs[(b, v, "switch")] if int(r["turn"]) == t]
                if len(sw) < 20:
                    continue
                ds = _dist(sw)
                for a, x in sorted(ds.items(), key=lambda kv: -kv[1]):
                    acts.append([b, v, _lab(v), t, len(sw), a, round(x, 4)])
                if all((b, v, r) in decs for r in REF):
                    refs = [_dist([r for r in decs[(b, v, q)] if int(r["turn"]) == t]) for q in REF]
                    if not all(refs):
                        continue
                    jb, jd = _js(ds, refs[0]), _js(ds, refs[1])
                    a_ = jb / (jb + jd) if jb + jd > 0 else 0.5
                    jbd = _js(refs[0], refs[1])
                    series.append((t, a_))
                    rows.append([b, v, _lab(v), t, len(sw), round(jb, 4), round(jd, 4), round(jbd, 4), round(a_, 4)])
            post = [(t, a_) for t, a_ in series if t >= 5]
            first = next((t for i, (t, a_) in enumerate(post) if all(x >= 0.5 for _, x in post[i:])), None)
            pre = [a_ for t, a_ in series if t < 5]
            firsts.append([b, v, _lab(v), first, round(sum(pre) / len(pre), 4) if pre else "",
                           round(sum(a_ for t, a_ in post if 5 <= t <= 10) / max(1, sum(1 for t, _ in post if t <= 10)), 4)
                           if post else ""])
    boot = adapt_boot(decs)
    with open(out.path("compare_adapt.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["cond", "variant", "variant_label", "turn", "n_switch", "js_to_buff", "js_to_debuff",
                    "js_buff_debuff", "adapt_index"])
        w.writerows(rows)
        w.writerow([])
        w.writerow(["cond", "variant", "variant_label", "adapt_turn", "mean_index_t1_4", "mean_index_t5_10"])
        w.writerows(firsts)
        w.writerow([])
        w.writerow(["cond", "comparison", "diff_mean_index_t5_10", "boot_ci_lo", "boot_ci_hi", "boot_n"])
        w.writerows(boot)
    with open(out.path("compare_adapt_actions.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["cond", "variant", "variant_label", "turn", "n_switch", "action", "share"])
        w.writerows(acts)
    print("\n===== 切り替え型への適応（適応度 0＝バフ重視と同じ行動、1＝デバフ重視と同じ行動） =====")
    for r in firsts:
        print(f"{r[0]} {r[2]:<24} 適応したターン: {r[3]}  ターン1〜4の平均 {r[4]}  ターン5〜10の平均 {r[5]}")
    for r in boot:
        print(f"{r[0]} 適応度（ターン5〜10の平均）の差 {r[1]}: {r[2]:+.3f}（ブートストラップ95%区間 {r[3]:+.3f}〜{r[4]:+.3f}）")
    print("  compare_adapt.csv・compare_adapt_actions.csv")


def adapt_boot(decs, reps=1000, seed=0):
    """切り替え型の戦闘をシードごとに選び直し（同じシードの組を保ったまま）、ターン5〜10の適応度の平均の差の区間を出す"""
    import random
    out = []
    for b in sorted({k[0] for k in decs}):
        vs = [v for v in V.VARIANTS if (b, v, "switch") in decs and all((b, v, r) in decs for r in REF)]
        if len(vs) < 2:
            continue
        refs = {(v, t): [_dist([r for r in decs[(b, v, q)] if int(r["turn"]) == t]) for q in REF]
                for v in vs for t in range(5, 11)}
        by = {v: defaultdict(lambda: defaultdict(list)) for v in vs}     # v → seed → turn → 判断
        for v in vs:
            for r in decs[(b, v, "switch")]:
                if 5 <= int(r["turn"]) <= 10:
                    by[v][r["seed"]][int(r["turn"])].append(r)
        seeds = sorted(set.intersection(*[set(by[v]) for v in vs]))
        if not seeds:
            continue

        def index(v, pick):
            xs = []
            for t in range(5, 11):
                rs = [r for s in pick for r in by[v][s].get(t, [])]
                rb, rd = refs[(v, t)]
                if len(rs) < 10 or not rb or not rd:
                    continue
                ds = _dist(rs)
                jb, jd = _js(ds, rb), _js(ds, rd)
                xs.append(jb / (jb + jd) if jb + jd > 0 else 0.5)
            return sum(xs) / len(xs) if xs else None

        rng = random.Random(seed)
        samples = [[rng.choice(seeds) for _ in seeds] for _ in range(reps)]
        base = {v: index(v, seeds) for v in vs}
        for a, c in [("raw", "none"), ("summary", "none"), ("summary", "raw")]:
            if a not in vs or c not in vs or base[a] is None or base[c] is None:
                continue
            ds = sorted(x for x in ((index(a, sm) or 0) - (index(c, sm) or 0) for sm in samples))
            out.append([b, f"{a} − {c}", round(base[a] - base[c], 4), round(ds[int(0.025 * reps)], 4),
                        round(ds[int(0.975 * reps) - 1], 4), reps])
    return out


def diversity(decs, out):
    rows = []
    for (b, v, p), rs in sorted(decs.items()):
        ds = _dist(rs)
        ent = -sum(x * math.log2(x) for x in ds.values() if x > 0)
        by = defaultdict(list)
        for r in rs:
            by[r["seed"]].append((int(r["call"]), r["action"]))
        runs, same, n = [], 0, 0
        for s, xs in by.items():
            seq = [a for _, a in sorted(xs)]
            best = cur = 1
            for i in range(1, len(seq)):
                n += 1
                if seq[i] == seq[i - 1]:
                    same += 1
                    cur += 1
                    best = max(best, cur)
                else:
                    cur = 1
            runs.append(best)
        rows.append([b, v, _lab(v), p, len(rs), round(ent, 4), len(ds), round(sum(runs) / len(runs), 3),
                     round(same / n, 4) if n else ""])
    with open(out.path("compare_diversity.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["cond", "variant", "variant_label", "party", "decisions", "entropy_bits", "kinds",
                    "mean_max_run", "same_as_prev_rate"])
        w.writerows(rows)
    print("  compare_diversity.csv（行動の多様性と、同じ行動の連続）")


# ================================================================ 差し替えと起動
def _install():
    V.VARIANTS[:] = ["none", "raw", "summary"]
    V.DEFAULT_VARIANTS = DEFAULT
    V.VariantBoss = HistoryBoss
    made = []

    def files(label, prefix=""):
        rf = run_log.RunFiles(label, prefix="history-loop-" if prefix.startswith("memo-variants") else prefix)
        made.append(rf)
        orig = rf.write_meta

        def write_meta(args, url=None, extra=None, summary=None):
            extra = dict(extra or {})
            if label != "compare":
                extra = {k: x for k, x in extra.items() if k not in ("memo_every", "memo_tokens", "no_stale_rule",
                                                                      "priority_rule")}
                extra.update({"history_turns": P.HISTORY_TURNS, "history_modes": HIST})
            return orig(args, url, extra=extra, summary=summary)

        rf.write_meta = write_meta
        return rf

    V.run_log = types.SimpleNamespace(RunFiles=files)
    V.__doc__ = __doc__
    import builtins
    V.print = lambda *a, **k: builtins.print(
        *[str(x).replace("llm_memo_variants.py", "llm_history_loop.py") for x in a], **k)
    return made


def main():
    made = _install()
    if not any(a.startswith("--variants") for a in sys.argv) and "--compare" not in sys.argv:
        sys.argv += ["--variants", DEFAULT]
    V.main()
    if "--compare" in sys.argv and made:
        folders = [f for f in sys.argv[sys.argv.index("--compare") + 1:] if not f.startswith("--")]
        wins, decs, loops = _load(folders)
        history_pairs(wins, made[-1])
        history_cost(loops, made[-1])
        adapt(decs, made[-1])
        diversity(decs, made[-1])
    elif made:
        for p in glob.glob(os.path.join(made[0].folder, "memos_*.jsonl")):   # メモは作らないので空のファイルを消す
            if os.path.getsize(p) == 0:
                os.remove(p)


if __name__ == "__main__":
    main()
