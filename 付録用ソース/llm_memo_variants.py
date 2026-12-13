"""対策メモの役割を絞る4つのやり方で、ボスの勝率を比べる（実行と比較を1つのプログラムで行う）

■ 目的
  傾向＋対策のメモで勝率が下がった。メモの役割を絞れば害がなくなるかを調べる。
  ほかの多くの閉ループ実験は、このファイルの実行の流れ・判断ごとの記録・比較をそのまま使う。

■ やり方
  llm_closed_loop_memo.py の部品（メモ・判断ごとの記録・パーティ）を使う。
  【やり方（--variants）】
    none     : メモなし（基準）
    memo     : 傾向＋対策（前回のメモを渡す）
    trend    : 「傾向」だけを書かせ、対策は書かせない
    priority : memo に「いまの状態と判断の材料を優先する」と書き添える
    nostale  : クールタイム・残りターン・いまのHPなど、すぐ古くなる状態をメモに書かせない
    fresh    : 前回のメモを渡さず、毎回いちから書き直させる
    combo    : 4つをすべて合わせたもの（任意）
  1戦ごとにやり方を入れ替えて回す（パーティ → シード → やり方 の順）。途中で止めても、
  どのやり方も同じシードまでそろって残るので、そのまま比べられる。

■ 回し方
  python llm_memo_variants.py --label 4B-Q4 --parties switch --n 1 --verbose   # 中身を見る
  python llm_memo_variants.py --label 4B-Q4 --parties balanced,buff            # 4パーティを2回に分けて
  python llm_memo_variants.py --label 4B-Q4 --parties debuff,switch
  python llm_memo_variants.py --compare <memo-variants のフォルダ> ...（memo- や loop- のフォルダも混ぜられる）

■ 保存先
  results/<label>/memo-variants-<日付-時刻>/
    loop_<パーティ>_<形式>-<抽象度>-<やり方>-shuf.csv          1戦1行（勝敗・ターン数・メモの回数・ボスの行動）
    loop_<パーティ>_<形式>-<抽象度>-<やり方>-shuf.calls.jsonl  行動選択の呼び出し1回1行
    memos_<パーティ>_<形式>-<抽象度>-<やり方>-shuf.jsonl       メモ1回1行（傾向・対策・プロンプト）
    decisions_<パーティ>_<形式>-<抽象度>-<やり方>-shuf.csv     ボスの判断1回1行（判断テストの場面に当たったか）
    loop_summary.csv・meta.json
  --compare のときは results/compare/compare-<日付-時刻>/ に compare_winrate.csv・compare_paired.csv・
  compare_situations.csv・compare_memos.csv を作る
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
import time
import urllib.error
from collections import defaultdict

import battle_sim as B
import prompt_formats as P
import run_log
import llm_closed_loop as L
import llm_closed_loop_memo as M          # prompt_facts も読み込まれる（抽象度 facts が使える）
from llm_battle import chat
from llm_experiment import reorder

VARIANTS = ["none", "memo", "trend", "priority", "nostale", "fresh", "combo"]
DEFAULT_VARIANTS = "none,memo,trend,priority,nostale,fresh"
VARIANT_LABEL = {"none": "メモなし", "memo": "前回と同じメモ", "trend": "1. 傾向だけ",
                 "priority": "2. 判断の材料を優先", "nostale": "3. すぐ古くなる状態を書かない",
                 "fresh": "4. 前回のメモを渡さない", "combo": "1〜4をすべて"}
# やり方ごとの設定： (傾向だけか, 優先を書き添えるか, 古くなる状態を禁じるか, 前回のメモを渡すか)
FLAGS = {"memo": (False, False, False, True), "trend": (True, False, False, True),
         "priority": (False, True, False, True), "nostale": (False, False, True, True),
         "fresh": (False, False, False, False), "combo": (True, True, True, False)}

NO_STALE_RULE = ("\n書いてはいけないこと：クールタイム・残りターン・いまのHPの値・いまのバフや異常状態の数など、"
                 "数ターンで変わる状態。それらは毎回の状態に示される。"
                 "書くのは、パーティの戦い方の傾向と、「〜のときは〜する」という形の方針だけ。")
NO_STALE_RULE_TREND = ("\n書いてはいけないこと：クールタイム・残りターン・いまのHPの値・いまのバフや異常状態の数など、"
                       "数ターンで変わる状態。それらは毎回の状態に示される。書くのは、パーティの戦い方の傾向だけ。")
PRIORITY_RULE = ("このメモは数ターン前に書いたもの。いまの状態や判断の材料と食い違うときは、"
                 "いまの状態と判断の材料を優先する。")


# ================================================================ メモのプロンプト（やり方ごと）
def memo_prompt_variant(st, fmt, abst, prev, variant):
    trend_only, _, no_stale, use_prev = FLAGS[variant]
    p = P.memo_prompt(st, fmt, abst, "generic", prev if use_prev else None)
    system, user = p["system"], p["user"]
    if trend_only:
        head, _, _ = system.partition("# 出力")
        system = (head.replace("パーティの戦い方の傾向と、ボスとしての対策を考えてください。"
                               "対策は、これからの行動選択でそのまま使います。",
                               "パーティの戦い方の傾向をまとめてください。ボスの行動の指示は書かないでください。"
                               "まとめは、これからの行動選択で参考にします。")
                  + "# 出力\n"
                  'JSONで {"傾向": パーティの戦い方の傾向（100字以内）} を返す。'
                  "誰がどんな行動をよく使うか、どんな順番や組み合わせで動くかを書く。ボスがどうするかは書かない。")
        if prev and use_prev:   # 前回のメモ欄から「対策」を除き、見出しを「まとめ」にする
            user = re.sub(r"\n対策: .*", "", user).replace("# 前回の対策メモ", "# 前回のまとめ")
        schema = {"type": "object", "properties": {"傾向": {"type": "string", "maxLength": 100}},
                  "required": ["傾向"], "additionalProperties": False}
    else:
        schema = p["schema"]
    if no_stale:
        system += NO_STALE_RULE_TREND if trend_only else NO_STALE_RULE
    return {"system": system, "user": user, "schema": schema}


def memo_text_variant(memo, variant):
    """行動選択のプロンプトの末尾に足す部分"""
    if not memo:
        return ""
    trend_only, priority, _, _ = FLAGS[variant]
    if trend_only:
        txt = (f"\n\n# パーティの傾向（ターン{memo['turn']}に、パーティの行動履歴を読んで自分でまとめたもの）\n"
               f"傾向: {memo['傾向']}")
    else:
        txt = (f"\n\n# 対策メモ（ターン{memo['turn']}に、パーティの行動履歴を読んで自分で書いたもの）\n"
               f"傾向: {memo['傾向']}\n対策: {memo['対策']}")
    if priority:
        txt += "\n" + PRIORITY_RULE
    return txt


# ================================================================ LLM ボス
class VariantBoss(M.MemoBoss):
    """llm_closed_loop_memo.MemoBoss と同じ並べ替え・同じ記録で、メモの作り方と付け方だけをやり方ごとに変える。
    none と memo は llm_closed_loop_memo.py とまったく同じプロンプトになる"""

    def __init__(self, args, fmt, abst, variant, seed, party, cond, log_file, memo_file, dec_writer):
        super().__init__(args, fmt, abst, "none" if variant == "none" else "memo", seed, party, cond,
                         log_file, memo_file, dec_writer)
        self.variant = variant

    def _update_memo(self, st):
        p = memo_prompt_variant(st, self.fmt, self.abst, self.memo, self.variant)
        out, raw, sec, ti, to = chat(self.a.url, p, M.MEMO_TOKENS, self.a.timeout)
        self.stats["memo_calls"] += 1
        self.stats["memo_sec"] += sec
        trend_only = FLAGS[self.variant][0]
        ok = isinstance(out.get("傾向"), str) and (trend_only or isinstance(out.get("対策"), str))
        if ok:
            self.memo = {"turn": st["turn"], "傾向": out["傾向"], "対策": None if trend_only else out["対策"]}
        else:
            self.stats["memo_fail"] += 1
        if self.memo_file:
            self.memo_file.write(json.dumps({"seed": self.seed, "party": self.party, "variant": self.variant,
                                             "turn": st["turn"], "傾向": out.get("傾向"), "対策": out.get("対策"),
                                             "ok": ok, "sec": round(sec, 3), "in_tok": ti, "out_tok": to,
                                             "system_tail": p["system"][-300:], "user": p["user"]},
                                            ensure_ascii=False) + "\n")
        if self.a.verbose:
            print(f"  [{self.variant} メモ T{st['turn']}] 傾向: {out.get('傾向')}"
                  + ("" if trend_only else f"\n      対策: {out.get('対策')}"))

    def __call__(self, bt: B.Battle):
        st = P.capture(bt)
        if self.variant != "none" and P.is_memo_turn(st["turn"]) and (self.memo is None
                                                                      or self.memo["turn"] != st["turn"]):
            self._update_memo(st)
        st = reorder(st, self.a.order, self.seed * 1000 + self.stats["calls"])
        p = P.build_prompt(st, self.fmt, self.abst, "full", "generic")
        if self.variant != "none":
            p["user"] += memo_text_variant(self.memo, self.variant)
        out, raw, sec, ti, _ = chat(self.a.url, p, 64, self.a.timeout)
        call = self.stats["calls"]
        self.stats["calls"] += 1
        self.stats["sec"] += sec
        self.stats["in_tok"] += ti
        if self.log_file:
            self.log_file.write(json.dumps({"seed": self.seed, "turn": st["turn"], "user": p["user"],
                                            "output": raw, "sec": round(sec, 3)}, ensure_ascii=False) + "\n")
        action, target = P.parse_output(out, self.names)
        ok = action in st["available"] and (target in st["targets"] if action in P.TARGETED else target is None)
        if not ok:
            self.stats["invalid"] += 1
            action, target = B.boss_random(bt)
        if self.dec:
            self.dec.writerow(M.decision_row(bt, self.seed, self.party, self.cond, self.variant, call,
                                             self.memo if self.variant != "none" else None, action, target))
        if self.a.verbose:
            print(f"  T{st['turn']} ボス→{action}" + (f"（{target}）" if target else ""))
        return action, target


# ================================================================ 実行
def run(args):
    parties = L.pick(args.parties, M.PARTIES, "パーティ")
    variants = L.pick(args.variants, VARIANTS, "--variants")
    conds = []
    for c in args.conds.split(","):
        f, _, a = c.strip().partition("-")
        if f not in M.FMTS or a not in M.ABSTS:
            raise SystemExit(f"--conds の書き方が違います: {c}（例: nl-facts）")
        conds.append((f, a))
    suffix = "-shuf" if args.order == "shuffle" else ""
    rf = run_log.RunFiles(args.label, prefix="memo-variants-")
    print(f"やり方: {variants}\n条件: {[f'{f}-{a}' for f, a in conds]} × パーティ: {parties} × {args.n}戦"
          f"（シード{args.start}〜{args.start + args.n - 1}）\n保存先: {rf.folder}")

    files, rows = {}, defaultdict(list)

    def open_files(f, a, v, party):
        key = (f, a, v, party)
        if key not in files:
            cond = f"{f}-{a}-{v}{suffix}"
            lf = open(rf.path(f"loop_{party}_{cond}.calls.jsonl"), "w", encoding="utf-8")
            mf = open(rf.path(f"memos_{party}_{cond}.jsonl"), "w", encoding="utf-8") if v != "none" else None
            df = open(rf.path(f"decisions_{party}_{cond}.csv"), "w", newline="", encoding="utf-8-sig")
            dw = csv.DictWriter(df, fieldnames=M.DEC_FIELDS)
            dw.writeheader()
            cf = open(rf.path(f"loop_{party}_{cond}.csv"), "w", newline="", encoding="utf-8-sig")
            files[key] = {"cond": cond, "lf": lf, "mf": mf, "df": df, "dw": dw, "cf": cf, "cw": None}
        return files[key]

    total = len(conds) * len(parties) * args.n * len(variants)
    done, t_start, stopped = 0, time.perf_counter(), False
    for f, a in conds:
        for party in parties:
            print(f"\n----- {f}-{a} 対 {party} -----")
            for seed in range(args.start, args.start + args.n):
                line = []
                for v in variants:
                    h = open_files(f, a, v, party)
                    bt = B.Battle(seed=seed)
                    boss = VariantBoss(args, f, a, v, seed, party, h["cond"], h["lf"], h["mf"], h["dw"])
                    t0 = time.perf_counter()
                    try:
                        result, turns = bt.run(M.party_policy(party, seed), boss)
                    except urllib.error.URLError as e:
                        print(f"サーバに接続できません: {e}")
                        stopped = True
                        break
                    s = boss.stats
                    row = {"label": args.label, "boss": "llm", "cond": h["cond"], "variant": v, "party": party,
                           "seed": seed, "result": result, "boss_win": result == "boss", "turns": turns,
                           "boss_hp_left": max(0, bt.boss.hp),
                           "boss_hp_rate": round(max(0, bt.boss.hp) / bt.boss.max_hp, 4),
                           "heroes_alive": len(bt.alive_heroes()),
                           "calls": s["calls"], "invalid": s["invalid"], "sec_llm": round(s["sec"], 2),
                           "in_tok": s["in_tok"], "wall_sec": round(time.perf_counter() - t0, 2),
                           "boss_actions": "、".join(x[2] for x in bt.log if x[1] == "ボス"),
                           "memo_calls": s["memo_calls"], "memo_fail": s["memo_fail"],
                           "sec_memo": round(s["memo_sec"], 2),
                           "boss_log": "、".join(f"T{t}{x}" + (f"→{tg}" if tg else "") for t, who, x, tg in bt.log
                                                 if who == "ボス")}
                    rows[(f, a, v, party)].append(row)
                    if h["cw"] is None:
                        h["cw"] = csv.DictWriter(h["cf"], fieldnames=list(row))
                        h["cw"].writeheader()
                    h["cw"].writerow(row)
                    for k in ("cf", "lf", "mf", "df"):
                        if h[k]:
                            h[k].flush()
                    done += 1
                    line.append(f"{v}:{'勝' if result == 'boss' else '負' if result == 'party' else '時'}{turns}T")
                if stopped:
                    break
                el = time.perf_counter() - t_start
                print(f"シード{seed}: " + " ".join(line) + f"  残り約{el / done * (total - done) / 60:.0f}分")
            if stopped:
                break
        if stopped:
            break
    for h in files.values():
        for k in ("cf", "lf", "mf", "df"):
            if h[k]:
                h[k].close()
    summary = [L.summarize(args.label, "llm", files[k]["cond"], k[3], r) for k, r in rows.items() if r]
    if summary:
        L.write_summary(rf.path("loop_summary.csv"), summary)
        rf.write_meta(args, args.url, extra={"variants": variants, "memo_every": P.MEMO_EVERY,
                                             "memo_tokens": M.MEMO_TOKENS, "no_stale_rule": NO_STALE_RULE,
                                             "priority_rule": PRIORITY_RULE,
                                             "minutes": round((time.perf_counter() - t_start) / 60, 1)},
                      summary=summary)
        print(f"\n記録: {rf.folder}\n比べるとき: python llm_memo_variants.py --compare {rf.folder}")


# ================================================================ 比較
def parse_cond(cond):
    """'nl-facts-trend-shuf' → ('nl-facts', 'trend')。'nl-facts-shuf'（以前の閉ループ）は none"""
    c = cond[:-5] if cond.endswith("-shuf") else cond
    parts = c.split("-")
    base = "-".join(parts[:2])
    v = parts[2] if len(parts) > 2 else "none"
    return base, v


def sign_p(a, b):
    n, k = a + b, min(a, b)
    return 1.0 if n == 0 else min(1.0, sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2)


SITUATIONS = [("kill", "do", "とどめ（正答率）"), ("heal_go", "do", "HP30%未満で自己回復（正答率）"),
              ("cleanse_go", "do", "異常の損900以上で自己浄化（正答率）"),
              ("taunt", "avoid", "挑発中に騎士へ通常攻撃（誤答率）"),
              ("sleep_waste", "avoid", "眠っている相手への眠りの息（誤答率）")]
STALE_RE = r"クールタイム|残り|残\d|ターン後|T後|\d+%|HP\s*\d"
DEBUFF_RE = r"デバフ|ダウン|弱体|脱力|守備崩し|異常"


def compare(folders):
    loops, decs, memos = defaultdict(dict), defaultdict(list), defaultdict(list)
    for fo in folders:
        for p in glob.glob(os.path.join(fo, "loop_*.csv")):
            if os.path.basename(p) == "loop_summary.csv":
                continue
            rs = list(csv.DictReader(open(p, encoding="utf-8-sig")))
            if not rs or rs[0].get("boss") != "llm" or "seed" not in rs[0]:
                continue
            base, v = parse_cond(rs[0]["cond"])
            key = (base, v, rs[0]["party"])
            for r in rs:
                loops[key][int(r["seed"])] = r["boss_win"] in ("True", "true", "1")
            dp = p.replace(os.sep + "loop_", os.sep + "decisions_").replace("/loop_", "/decisions_")
            if os.path.exists(dp):
                decs[key] += list(csv.DictReader(open(dp, encoding="utf-8-sig")))
            mp = p[:-4].replace(os.sep + "loop_", os.sep + "memos_").replace("/loop_", "/memos_") + ".jsonl"
            if os.path.exists(mp):
                memos[key] += [json.loads(x) for x in open(mp, encoding="utf-8")]
    if not loops:
        raise SystemExit("loop_*.csv が見つかりません")
    out = run_log.RunFiles("compare", prefix="compare-")
    bases = sorted({k[0] for k in loops})
    parties = [p for p in M.PARTIES if any(k[2] == p for k in loops)]
    vs = [v for v in VARIANTS if any(k[1] == v for k in loops)]

    # 1) 勝率（やり方 × パーティ）
    with open(out.path("compare_winrate.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["cond", "variant", "variant_label"] + [f"{p}_win_rate" for p in parties]
                   + ["total_n", "total_wins", "total_win_rate", "ci_lo", "ci_hi"])
        print("\n===== ボス勝率 =====")
        print(f"{'やり方':<26}" + "".join(f"{p:>10}" for p in parties) + f"{'合計':>10}")
        for b in bases:
            for v in vs:
                cells, n, k = [], 0, 0
                for p in parties:
                    d = loops.get((b, v, p))
                    cells.append(round(sum(d.values()) / len(d), 4) if d else "")
                    if d:
                        n += len(d)
                        k += sum(d.values())
                if not n:
                    continue
                lo, hi = L.wilson(k, n)
                w.writerow([b, v, VARIANT_LABEL[v]] + cells + [n, k, round(k / n, 4), round(lo, 4), round(hi, 4)])
                print(f"{b} {VARIANT_LABEL[v]:<20}" + "".join(f"{c:>10.0%}" if c != "" else f"{'':>10}" for c in cells)
                      + f"{k / n:>10.1%}（{n}戦）")

    # 2) 同じシードどうしの比較（メモなし・前回と同じメモに対して）
    with open(out.path("compare_paired.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["cond", "party", "variant", "against", "n_pairs", "wins_variant", "wins_against",
                    "diff_points", "only_variant", "only_against", "p_sign"])
        print("\n===== 同じシードどうしの比較（3パーティ以上の合計は ALL）=====")
        for b in bases:
            for ref in ("none", "memo"):
                for v in vs:
                    if v == ref or (ref == "memo" and v == "none"):
                        continue
                    for p in parties + ["ALL"]:
                        ps = parties if p == "ALL" else [p]
                        pairs = [(loops[(b, v, q)][s], loops[(b, ref, q)][s]) for q in ps
                                 if (b, v, q) in loops and (b, ref, q) in loops
                                 for s in sorted(set(loops[(b, v, q)]) & set(loops[(b, ref, q)]))]
                        if not pairs:
                            continue
                        a = sum(x for x, _ in pairs)
                        c = sum(y for _, y in pairs)
                        oa = sum(x and not y for x, y in pairs)
                        oc = sum(y and not x for x, y in pairs)
                        pv = sign_p(oa, oc)
                        w.writerow([b, p, v, ref, len(pairs), a, c, round((a - c) / len(pairs) * 100, 1), oa, oc,
                                    round(pv, 4)])
                        if p == "ALL":
                            print(f"{b} {VARIANT_LABEL[v]:<20} 対 {VARIANT_LABEL[ref]:<8}: {a / len(pairs):.1%} 対 "
                                  f"{c / len(pairs):.1%}（{len(pairs)}組、差 {(a - c) / len(pairs) * 100:+.1f}、p={pv:.3f}）")

    # 3) 状況別の反応（ターン4以降、判断テストで確かめられた5場面）
    with open(out.path("compare_situations.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["cond", "variant", "variant_label"] + [f"{lab}" for _, _, lab in SITUATIONS]
                   + [f"n_{s}" for s, _, _ in SITUATIONS])
        for b in bases:
            for v in vs:
                rs = [r for p in parties for r in decs.get((b, v, p), []) if int(r["turn"]) >= 4]
                if not rs:
                    continue
                vals, ns = [], []
                for s, kind, _ in SITUATIONS:
                    hit = [r for r in rs if s in r["subs"].split(",")]
                    col = "allowed" if kind == "do" else "mistake"
                    vals.append(round(sum(s in r[col].split(",") for r in hit) / len(hit), 4) if hit else "")
                    ns.append(len(hit))
                w.writerow([b, v, VARIANT_LABEL[v]] + vals + ns)

    # 4) メモの中身（すぐ古くなる状態に触れた割合、切り替え型でデバフに気づいた割合など）
    with open(out.path("compare_memos.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["cond", "variant", "variant_label", "memos", "fail", "mean_out_tok", "mean_sec",
                    "stale_mention_rate", "switch_T7_debuff_rate", "switch_T10plus_debuff_rate"])
        for b in bases:
            for v in vs:
                ms = [m for p in parties for m in memos.get((b, v, p), [])]
                if not ms:
                    continue
                text = lambda m: (m.get("傾向") or "") + " " + (m.get("対策") or "")
                sw = [m for m in memos.get((b, v, "switch"), [])]
                rate = lambda L_: round(sum(bool(re.search(DEBUFF_RE, m.get("傾向") or "")) for m in L_) / len(L_), 4) \
                    if L_ else ""
                w.writerow([b, v, VARIANT_LABEL[v], len(ms), sum(not m.get("ok", True) for m in ms),
                            round(sum(m.get("out_tok", 0) for m in ms) / len(ms), 1),
                            round(sum(m.get("sec", 0) for m in ms) / len(ms), 2),
                            round(sum(bool(re.search(STALE_RE, text(m))) for m in ms) / len(ms), 4),
                            rate([m for m in sw if m["turn"] == 7]), rate([m for m in sw if m["turn"] >= 10])])
    print(f"\n保存先: {out.folder}\n  compare_winrate.csv（勝率）・compare_paired.csv（同じシードどうしの比較）"
          f"・compare_situations.csv（状況別の反応）・compare_memos.csv（メモの中身）")
    out.write_meta(argparse.Namespace(compare=folders))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--label", default="model")
    ap.add_argument("--conds", default="nl-facts", help="形式-抽象度をカンマ区切りで（例: nl-facts）")
    ap.add_argument("--variants", default=DEFAULT_VARIANTS, help=f"{'・'.join(VARIANTS)} からカンマ区切りで")
    ap.add_argument("--parties", default="balanced,buff,debuff,switch", help=f"{'・'.join(M.PARTIES)}")
    ap.add_argument("--n", type=int, default=100, help="パーティごとの戦闘数")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--order", choices=["shuffle", "normal"], default="shuffle")
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--compare", nargs="+", default=None, help="比べるフォルダ（memo-variants- / memo- / loop-）")
    args = ap.parse_args()
    if args.compare:
        return compare(args.compare)
    run(args)


if __name__ == "__main__":
    main()
