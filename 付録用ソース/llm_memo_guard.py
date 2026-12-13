"""自己管理を押しのけない対策メモの渡し方を探す

■ 目的
  ボスはメモに従う分だけ、勝率に効く行動（自己回復・自己浄化・とどめ・バフ解除）を後回しにした。
  メモの形と出し方を変えて、この押しのけを防げるかを調べる。

■ やり方
  2つの直し方を、2×2（メモの形 × 出し方）で比べる。
    メモの形 : 4つの欄から「とどめを狙う相手」を外した3つの欄にする
    出し方   : 勝率に効くと確かめた場面（GATE）に当たるターンだけ、メモを出さない（メモは作り続ける）
  【やり方（--variants）】none・trend・form3・trend_gate・form3_gate。既定は5つすべて
  【GATE】heal_go（HP30%未満）・cleanse_go（異常の損900以上）・kill（通常攻撃で倒せる相手を狙える）・
    dispel_go（パーティのバフ合計5個以上）・nuke（魔法使いのBPが3以上で起きている）。
    挑発への対応は当たる場面が4割を超え、メモを出す意味が薄れるので入れない

■ 回し方
  python llm_memo_guard.py --label 4B-Q4 --parties balanced --n 1 --verbose   # 中身を見る
  python llm_memo_guard.py --label 4B-Q4 --parties balanced,buff              # 4パーティを2回に分けて（約7～8時間）
  python llm_memo_guard.py --label 4B-Q4 --parties debuff,switch
  python llm_memo_guard.py --compare results/4B-Q4/memo-guard-<日付-時刻> results/4B-Q4/memo-guard-<日付-時刻>

■ 保存先
  results/<label>/memo-guard-<日付-時刻>/（llm_memo_variants.py と同じファイル。
    decisions_*.csv に gate_hit（GATE の場面か）と memo_shown（メモを出したか）の列が増える）
  --compare のときは results/compare/compare-<日付-時刻>/ に、compare_*.csv に加えて次を作る
    compare_guard.csv         GATE に当たった割合・メモを出した割合・GATE の5場面の正答率・通常攻撃の割合
    compare_guard_2x2.csv     2×2 の効果（形・出し方・交互作用）
    compare_form3_fields.csv  3つの欄のメモに何が書かれたか
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import random
import re
import sys
import types
from collections import defaultdict

import battle_sim as B
import judge_test as J
import prompt_formats as P
import run_log
import llm_closed_loop_memo as M
import llm_memo_variants as V
import llm_memo_form as F            # 読み込むだけ（F の差し替えは F.main の中だけなので、ここでは起きない）
from llm_battle import chat
from llm_experiment import reorder

FORM3 = {"form3", "form3_gate"}
GATED = {"trend_gate", "form3_gate"}
GATE = ["heal_go", "cleanse_go", "kill", "dispel_go", "nuke"]
FORM3_TOKENS = 400            # 3つの欄で最大220字
FIELDS3 = [("パーティの傾向", 80), ("自分の管理", 80), ("控える行動", 60)]

# llm_memo_variants.py のやり方の一覧に、このプログラムのやり方を足す（このプログラムの中だけ）
V.FLAGS["trend_gate"] = V.FLAGS["trend"]
V.FLAGS["form3"] = (False, False, False, True)          # 前回のメモを渡す（trend・form と同じ）
V.FLAGS["form3_gate"] = V.FLAGS["form3"]
V.VARIANT_LABEL.update({"trend": "傾向だけ（最後に置く）", "form3": "3つの欄（とどめの欄なし）",
                        "trend_gate": "傾向だけ・効く場面では出さない",
                        "form3_gate": "3つの欄・効く場面では出さない"})
V.VARIANTS[:] = ["none", "memo", "trend", "form", "form3", "trend_gate", "form3_gate"]
V.VARIANT_LABEL.setdefault("form", "4つの欄のメモ（最後に置く）")
V.DEFAULT_VARIANTS = "none,trend,form3,trend_gate,form3_gate"
M.DEC_FIELDS = M.DEC_FIELDS + ["gate_hit", "memo_shown"]   # 判断ごとの記録に2列足す（このプログラムの中だけ）


# ================================================================ 3つの欄のメモ
def form3_system(nm: P.Names) -> str:
    """llm_memo_form.form_system と同じ書き方で、「とどめを狙う相手」の欄を外したもの"""
    base = P.memo_system(nm)
    head, _, _ = base.partition("# 出力")
    head = head.replace("パーティの戦い方の傾向と、ボスとしての対策を考えてください。"
                        "対策は、これからの行動選択でそのまま使います。",
                        "決まった3つの欄を埋めて、ボスとしてのメモを作ってください。"
                        "メモは、これからの行動選択でそのまま使います。")
    s = nm.skill
    return (head + "# 出力\n"
            "JSONで " + "{" + ", ".join(f'"{k}": （{n}字以内）' for k, n in FIELDS3) + "} を返す。各欄に書くこと：\n"
            "- パーティの傾向：誰がどんな行動をよく使うか、どんな順番や組み合わせで動くか。\n"
            f"- 自分の管理（必ず書く）：自分のHPや異常状態がどうなったら{s('自己回復')}・{s('自己浄化')}を使うかを、"
            "「〜のときは〜を使う」の形で書く。\n"
            "- 控える行動：効果がない、または無駄になりやすい行動と、そのときの状態。")


def form3_schema() -> dict:
    props = {k: {"type": "string", "maxLength": n} for k, n in FIELDS3}
    props["自分の管理"]["minLength"] = 5
    return {"type": "object", "properties": props, "required": [k for k, _ in FIELDS3],
            "additionalProperties": False}


def form3_lines(memo) -> str:
    return "\n".join(f"{k}: {memo[k]}" for k, _ in FIELDS3)


def form3_prompt(st, fmt, abst, prev):
    p = P.memo_prompt(st, fmt, abst, "generic", None)
    user = p["user"]
    if prev:
        user += (f"\n\n# 前回のメモ（ターン{prev['turn']}に作成）\n" + form3_lines(prev)
                 + "\n前回から変わった点があれば書き直す。")
    return {"system": form3_system(P.Names("generic")), "user": user, "schema": form3_schema()}


def form3_text(memo) -> str:
    if not memo:
        return ""
    return (f"\n\n# 自分で書いたメモ（ターン{memo['turn']}に、パーティの行動履歴を読んで作成）\n"
            + form3_lines(memo))


def gate_hits(bt) -> list[str]:
    """いまの局面が当たる GATE のカテゴリ（判断テストと同じ判定。乱数は使わない）"""
    subs = {it["sub"] for it in J.label_battle(bt)}
    return [g for g in GATE if g in subs]


# ================================================================ LLM ボス
class GuardBoss(V.VariantBoss):
    """llm_memo_variants.VariantBoss と同じ並べ替え・同じ記録。
    none と trend は llm_memo_variants.py と、メモを出さないターンは none と、まったく同じプロンプトになる"""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.stats["gate_hit"] = 0
        self.stats["memo_hidden"] = 0

    def _update_memo(self, st):
        if self.variant not in FORM3:
            return super()._update_memo(st)
        p = form3_prompt(st, self.fmt, self.abst, self.memo)
        out, raw, sec, ti, to = chat(self.a.url, p, FORM3_TOKENS, self.a.timeout)
        self.stats["memo_calls"] += 1
        self.stats["memo_sec"] += sec
        ok = all(isinstance(out.get(k), str) for k, _ in FIELDS3)
        if ok:
            self.memo = {"turn": st["turn"], **{k: out[k] for k, _ in FIELDS3}}
        else:
            self.stats["memo_fail"] += 1
        if self.memo_file:
            rest = " / ".join(f"{k}: {out.get(k)}" for k, _ in FIELDS3[1:])
            self.memo_file.write(json.dumps({"seed": self.seed, "party": self.party, "variant": self.variant,
                                             "turn": st["turn"], **{k: out.get(k) for k, _ in FIELDS3},
                                             "傾向": out.get("パーティの傾向"), "対策": rest,
                                             "ok": ok, "sec": round(sec, 3), "in_tok": ti, "out_tok": to,
                                             "system_tail": p["system"][-300:], "user": p["user"]},
                                            ensure_ascii=False) + "\n")
        if self.a.verbose:
            print(f"  [{self.variant} メモ T{st['turn']}]\n" + "\n".join(f"      {k}: {out.get(k)}"
                                                                     for k, _ in FIELDS3))

    def _memo_part(self):
        if self.variant == "none":
            return ""
        if self.variant in FORM3:
            return form3_text(self.memo)
        return V.memo_text_variant(self.memo, self.variant)

    def __call__(self, bt: B.Battle):
        hits = gate_hits(bt)
        st = P.capture(bt)
        if self.variant != "none" and P.is_memo_turn(st["turn"]) and (self.memo is None
                                                                      or self.memo["turn"] != st["turn"]):
            self._update_memo(st)
        st = reorder(st, self.a.order, self.seed * 1000 + self.stats["calls"])
        p = P.build_prompt(st, self.fmt, self.abst, "full", "generic")
        txt = self._memo_part()
        hide = bool(txt) and bool(hits) and self.variant in GATED
        if hits:
            self.stats["gate_hit"] += 1
        if hide:
            self.stats["memo_hidden"] += 1
        else:
            p["user"] += txt
        out, raw, sec, ti, _ = chat(self.a.url, p, 64, self.a.timeout)
        call = self.stats["calls"]
        self.stats["calls"] += 1
        self.stats["sec"] += sec
        self.stats["in_tok"] += ti
        if self.log_file:
            self.log_file.write(json.dumps({"seed": self.seed, "turn": st["turn"], "user": p["user"],
                                            "output": raw, "sec": round(sec, 3), "gate": hits,
                                            "memo_shown": bool(txt) and not hide}, ensure_ascii=False) + "\n")
        action, target = P.parse_output(out, self.names)
        ok = action in st["available"] and (target in st["targets"] if action in P.TARGETED else target is None)
        if not ok:
            self.stats["invalid"] += 1
            action, target = B.boss_random(bt)
        if self.dec:
            row = M.decision_row(bt, self.seed, self.party, self.cond, self.variant, call,
                                 self.memo if self.variant != "none" else None, action, target)
            row["gate_hit"] = ",".join(hits)
            row["memo_shown"] = int(bool(txt) and not hide)
            self.dec.writerow(row)
        if self.a.verbose:
            print(f"  T{st['turn']} ボス→{action}" + (f"（{target}）" if target else "")
                  + (f"  ［メモを出さない: {'・'.join(hits)}］" if hide else ""))
        return action, target


# ================================================================ 比較（--compare のときに足す）
NORMAL = "通常攻撃"


def _load(folders):
    """(cond, variant, party) → {seed: 勝ち}、判断の記録、メモ"""
    wins, decs, memos = defaultdict(dict), defaultdict(list), defaultdict(list)
    for fo in folders:
        for p in glob.glob(os.path.join(fo, "loop_*.csv")):
            if os.path.basename(p) == "loop_summary.csv":
                continue
            rs = list(csv.DictReader(open(p, encoding="utf-8-sig")))
            if not rs or rs[0].get("boss") != "llm" or "seed" not in rs[0]:
                continue
            base, v = V.parse_cond(rs[0]["cond"])
            key = (base, v, rs[0]["party"])
            for r in rs:
                wins[key][int(r["seed"])] = r["boss_win"] in ("True", "true", "1")
            d = os.path.join(os.path.dirname(p), "decisions_" + os.path.basename(p)[5:])
            if os.path.exists(d):
                decs[key] += list(csv.DictReader(open(d, encoding="utf-8-sig")))
            mp = os.path.join(os.path.dirname(p), "memos_" + os.path.basename(p)[5:-4] + ".jsonl")
            if os.path.exists(mp):
                memos[key] += [json.loads(x) for x in open(mp, encoding="utf-8")]
    return wins, decs, memos


def guard_table(decs, out):
    with open(out.path("compare_guard.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["cond", "variant", "variant_label", "party", "decisions_t4", "gate_hit_rate", "memo_shown_rate",
                    "normal_attack_rate"] + [f"{g}_correct" for g in GATE] + [f"n_{g}" for g in GATE]
                   + ["taunt_mistake", "n_taunt"])
        keys = sorted({(b, v) for b, v, _ in decs}, key=lambda k: (k[0], V.VARIANTS.index(k[1])
                                                                   if k[1] in V.VARIANTS else 99))
        parties = [p for p in M.PARTIES if any(k[2] == p for k in decs)]
        print("\n===== 効く場面での正答率（ターン4以降） =====")
        print(f"{'やり方':<24}{'GATE':>7}{'メモ表示':>8}{'通常攻撃':>8}" + "".join(f"{g:>11}" for g in GATE))
        for b, v in keys:
            for party in parties + ["ALL"]:
                rs = [r for (bb, vv, pp), xs in decs.items() if bb == b and vv == v
                      and (party == "ALL" or pp == party) for r in xs if int(r["turn"]) >= 4]
                if not rs:
                    continue
                n = len(rs)
                gate = [r for r in rs if r.get("gate_hit")]
                shown = [r for r in rs if str(r.get("memo_shown", "")) == "1"]
                vals, ns = [], []
                for g in GATE:
                    hit = [r for r in rs if g in r["subs"].split(",")]
                    vals.append(round(sum(g in r["allowed"].split(",") for r in hit) / len(hit), 4) if hit else "")
                    ns.append(len(hit))
                th = [r for r in rs if "taunt" in r["subs"].split(",")]
                tm = round(sum("taunt" in r["mistake"].split(",") for r in th) / len(th), 4) if th else ""
                na = round(sum(r["action"] == NORMAL for r in rs) / n, 4)
                has_gate_col = "gate_hit" in rs[0]
                w.writerow([b, v, V.VARIANT_LABEL.get(v, v), party, n,
                            round(len(gate) / n, 4) if has_gate_col else "",
                            round(len(shown) / n, 4) if has_gate_col else "", na] + vals + ns + [tm, len(th)])
                if party == "ALL":
                    print(f"{V.VARIANT_LABEL.get(v, v):<24}"
                          + (f"{len(gate) / n:>7.1%}{len(shown) / n:>8.1%}" if has_gate_col else f"{'':>15}")
                          + f"{na:>8.1%}" + "".join(f"{x:>11.1%}" if x != "" else f"{'':>11}" for x in vals))
    print("  compare_guard.csv（効く場面での正答率・メモを出した割合・通常攻撃の割合）")


def _ci_p(diffs, reps=10000, seed=0):
    """同じシードの差の平均・95%区間（正規近似）・符号の入れ替えによる p 値"""
    n = len(diffs)
    if n == 0:
        return "", "", "", ""
    m = sum(diffs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in diffs) / (n - 1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n else 0.0
    rng = random.Random(seed)
    obs = abs(m)
    cnt = 0
    for _ in range(reps):
        s = sum(x if rng.random() < 0.5 else -x for x in diffs) / n
        if abs(s) >= obs - 1e-12:
            cnt += 1
    return m, m - 1.96 * se, m + 1.96 * se, (cnt + 1) / (reps + 1)


def guard_2x2(wins, out):
    """形の効果（form3 − trend）・出し方の効果（gate − なし）・交互作用。同じシードがそろったものだけ"""
    want = ["none", "trend", "form3", "trend_gate", "form3_gate"]
    cells = {(b, p) for b, v, p in wins}
    rows = []
    for b in sorted({c[0] for c in cells}):
        for party in [p for p in M.PARTIES if (b, p) in cells] + ["ALL"]:
            ps = [p for p in M.PARTIES if (b, p) in cells] if party == "ALL" else [party]
            per = defaultdict(list)          # 比べ方 → 差のリスト（1シード1つ）
            for p in ps:
                have = [v for v in want if (b, v, p) in wins]
                seeds = set.intersection(*[set(wins[(b, v, p)]) for v in have]) if have else set()
                g = lambda v, s: int(wins[(b, v, p)][s]) if (b, v, p) in wins else None
                for s in sorted(seeds):
                    x = {v: g(v, s) for v in have}
                    for v in have:
                        if v != "none" and "none" in x:
                            per[f"{v} − none"].append(x[v] - x["none"])
                    if {"trend", "form3"} <= x.keys():
                        per["形: form3 − trend"].append(x["form3"] - x["trend"])
                    if {"trend", "trend_gate"} <= x.keys():
                        per["出し方: trend_gate − trend"].append(x["trend_gate"] - x["trend"])
                    if {"form3", "form3_gate"} <= x.keys():
                        per["出し方: form3_gate − form3"].append(x["form3_gate"] - x["form3"])
                    if set(want[1:]) <= x.keys():
                        per["形の平均効果（gate あり・なしの平均）"].append(
                            ((x["form3"] + x["form3_gate"]) - (x["trend"] + x["trend_gate"])) / 2)
                        per["出し方の平均効果（形の平均）"].append(
                            ((x["trend_gate"] + x["form3_gate"]) - (x["trend"] + x["form3"])) / 2)
                        per["交互作用（form3 での出し方の効果 − trend での出し方の効果）"].append(
                            (x["form3_gate"] - x["form3"]) - (x["trend_gate"] - x["trend"]))
            for name, ds in per.items():
                m, lo, hi, pv = _ci_p(ds)
                rows.append([b, party, name, len(ds), round(m * 100, 2), round(lo * 100, 2), round(hi * 100, 2),
                             round(pv, 4)])
    with open(out.path("compare_guard_2x2.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["cond", "party", "comparison", "n_seeds", "diff_points", "ci_lo", "ci_hi", "p_signflip"])
        w.writerows(rows)
    print("\n===== 2×2 の効果（全パーティ、勝率の差・ポイント） =====")
    for r in rows:
        if r[1] == "ALL":
            print(f"{r[2]:<52} {r[4]:+6.1f}（95%区間 {r[5]:+.1f}〜{r[6]:+.1f}、p={r[7]:.3f}、{r[3]}組）")
    print("  compare_guard_2x2.csv（形の効果・出し方の効果・交互作用）")


def form3_fields(memos, out):
    rate = lambda L_, f: round(sum(bool(f(m)) for m in L_) / len(L_), 4) if L_ else ""
    g = lambda m, k: m.get(k) or ""
    rows = []
    for v in ["form3", "form3_gate"]:
        for party in M.PARTIES + ["ALL"]:
            L_ = [m for (b, vv, pp), xs in memos.items() if vv == v and (party == "ALL" or pp == party)
                  for m in xs if m.get("ok")]
            if not L_:
                continue
            rows.append([v, party, len(L_),
                         rate(L_, lambda m: re.search(F.HEAL_RE, g(m, "自分の管理"))),
                         rate(L_, lambda m: re.search(F.CLEANSE_RE, g(m, "自分の管理"))),
                         rate(L_, lambda m: re.search(NORMAL, g(m, "自分の管理") + g(m, "控える行動"))),
                         rate(L_, lambda m: re.match(F.NONE_RE, g(m, "控える行動"))),
                         round(sum(len(g(m, "自分の管理")) for m in L_) / len(L_), 1),
                         round(sum(len(g(m, "控える行動")) for m in L_) / len(L_), 1)])
    if not rows:
        return
    with open(out.path("compare_form3_fields.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "party", "memos", "manage_heal_rate", "manage_cleanse_rate",
                    "mentions_normal_attack_rate", "avoid_none_rate", "mean_len_manage", "mean_len_avoid"])
        w.writerows(rows)
    print("  compare_form3_fields.csv（3つの欄のメモに何が書かれたか）")


# ================================================================ 差し替えと起動
def _install():
    V.VariantBoss = GuardBoss
    made = []

    def files(label, prefix=""):
        rf = run_log.RunFiles(label, prefix="memo-guard-" if prefix.startswith("memo-variants") else prefix)
        made.append(rf)
        orig = rf.write_meta

        def write_meta(args, url=None, extra=None, summary=None):
            extra = dict(extra or {})
            if label != "compare":
                extra.update({"form3_fields": FIELDS3, "form3_tokens": FORM3_TOKENS, "gate": GATE,
                              "form3_system": form3_system(P.Names("generic"))})
            return orig(args, url, extra=extra, summary=summary)

        rf.write_meta = write_meta
        return rf

    V.run_log = types.SimpleNamespace(RunFiles=files)
    V.__doc__ = __doc__
    import builtins
    V.print = lambda *a, **k: builtins.print(
        *[str(x).replace("llm_memo_variants.py", "llm_memo_guard.py") for x in a], **k)

    return made


def main():
    made = _install()
    if not any(a.startswith("--variants") for a in sys.argv) and "--compare" not in sys.argv:
        sys.argv += ["--variants", V.DEFAULT_VARIANTS]
    V.main()
    if "--compare" in sys.argv and made:
        folders = [f for f in sys.argv[sys.argv.index("--compare") + 1:] if not f.startswith("--")]
        wins, decs, memos = _load(folders)
        guard_table(decs, made[-1])
        guard_2x2(wins, made[-1])
        form3_fields(memos, made[-1])


if __name__ == "__main__":
    main()
