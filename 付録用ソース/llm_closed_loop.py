"""閉ループ実験：LLMボスに戦闘を最後まで戦わせて、勝率を測る

■ 目的
  開ループ（局面を1つ見せて答えを記録するだけ）では強さは分からない。LLMの答えを実際に実行し、
  その結果の局面でまた選ばせて、勝率を測る。

■ やり方
  比較用のボス（ルール型・重み付き・ランダム）とLLMボスを、同じシード（同じ乱数・同じパーティの動き）で戦わせる。
  選択肢の順番は、本番実験と同じく毎回決まった乱数で並べ替える（shuffle）。
  既定は --parties balanced,buff,debuff --n 100（シード0～99）。

■ 回し方
  python llm_closed_loop.py --boss all --label baseline                 # 比較用のボス（サーバ不要）
  python llm_closed_loop.py --label 4B-Q4 --conds nl-calc,lines-raw     # LLMボス（サーバを起動してから）
  python llm_closed_loop.py --label 9B-Q4 --conds lines-calc --parties balanced --n 3 --verbose   # 中身を見る

■ 保存先
  results/<label>/loop-<日付-時刻>/
    loop_<パーティ>_<形式>-<抽象度>-shuf.csv          1戦1行（勝敗・ターン数・残りHP・呼び出し回数・ボスの行動）
    loop_<パーティ>_<形式>-<抽象度>-shuf.calls.jsonl  LLM呼び出し1回1行
    loop_summary.csv                                   条件×パーティごとの勝率
    meta.json                                          引数・モデル情報・結果のまとめ
  1戦ごとに書き足すので、途中で止めてもそこまでの結果は残る
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
import time
import urllib.error
from collections import Counter

import battle_sim as B
import prompt_formats as P
import run_log
from llm_battle import chat, wilson
from llm_experiment import reorder

PARTIES = ["balanced", "aggressive", "buff", "debuff", "defensive"]
FMTS, ABSTS = ["lines", "json", "nl"], ["raw", "disc", "calc"]
SCRIPTED = {"rule": B.boss_smart, "weighted": B.boss_weighted, "random": B.boss_random}
BOSS_LABEL = {"rule": "ルール型（状況判断あり）", "weighted": "オクトパストラベラー風（重み付き）", "random": "ランダム"}


class LLMBoss:
    """battle_sim の boss_policy として渡せる LLM ボス（選択肢の並び順を毎回並べ替える）"""

    def __init__(self, args, fmt, abst, log_file, seed):
        self.a, self.fmt, self.abst, self.log_file, self.seed = args, fmt, abst, log_file, seed
        self.names = P.Names("generic")
        self.stats = {"calls": 0, "invalid": 0, "sec": 0.0, "in_tok": 0}

    def __call__(self, bt: B.Battle):
        st = P.capture(bt)
        # 並び順の乱数は（シード, 何回目の呼び出しか）で決まる。どの条件・どのモデルでも同じ並びになる
        st = reorder(st, self.a.order, self.seed * 1000 + self.stats["calls"])
        p = P.build_prompt(st, self.fmt, self.abst, "full", "generic")
        out, raw, sec, ti, _ = chat(self.a.url, p, 64, self.a.timeout)
        self.stats["calls"] += 1
        self.stats["sec"] += sec
        self.stats["in_tok"] += ti
        if self.log_file:
            self.log_file.write(json.dumps({"seed": self.seed, "turn": st["turn"], "user": p["user"],
                                            "output": raw, "sec": round(sec, 3)}, ensure_ascii=False) + "\n")
        action, target = P.parse_output(out, self.names)
        ok = action in st["available"] and (target in st["targets"] if action in P.TARGETED else target is None)
        if not ok:  # 文法制約があるので普通は起きない。起きたら数えてランダムな行動で代える
            self.stats["invalid"] += 1
            return B.boss_random(bt)
        if self.a.verbose:
            print(f"  T{st['turn']} ボス→{action}" + (f"（{target}）" if target else ""))
        return action, target


def pick(value, allowed, what):
    vals = allowed if value == "all" else [v.strip() for v in value.split(",") if v.strip()]
    bad = [v for v in vals if v not in allowed]
    if bad:
        raise SystemExit(f"{what}に使えない値: {bad}（{'・'.join(allowed)} または all）")
    return vals


def main():
    ap = argparse.ArgumentParser(description="閉ループ実験：LLMボスの勝率")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--label", default="model", help="モデル名（例: 9B-Q4）。ベースラインなら baseline")
    ap.add_argument("--boss", default="llm",
                    help="llm（LLMボス）/ rule / weighted / random / all（ルール型・重み付き・ランダムの3つ）")
    ap.add_argument("--conds", default="lines-raw",
                    help="LLMボスの状態表現。形式-抽象度をカンマ区切りで（例: nl-calc,lines-raw）")
    ap.add_argument("--parties", default="balanced,buff,debuff", help=f"相手のパーティ（{'・'.join(PARTIES)}）")
    ap.add_argument("--n", type=int, default=100, help="パーティごとの戦闘数（シード start〜start+n-1）")
    ap.add_argument("--start", type=int, default=0, help="最初のシード（分割して回すとき）")
    ap.add_argument("--order", choices=["shuffle", "normal"], default="shuffle", help="選択肢の並び順")
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    parties = pick(args.parties, PARTIES, "パーティ")
    if args.boss == "llm":
        runs = []
        for c in args.conds.split(","):
            f, _, a = c.strip().partition("-")
            if f not in FMTS or a not in ABSTS:
                raise SystemExit(f"--conds の書き方が違います: {c}（例: lines-raw, nl-calc, json-calc）")
            runs.append(("llm", f, a))
    else:
        bosses = list(SCRIPTED) if args.boss == "all" else pick(args.boss, list(SCRIPTED), "ボス")
        runs = [(b, None, None) for b in bosses]
    suffix = "-shuf" if args.order == "shuffle" else ""
    cname = lambda b, f, a: f"{f}-{a}{suffix}" if b == "llm" else b

    run = run_log.RunFiles(args.label, prefix="loop-")
    print(f"条件: {[cname(*r) for r in runs]} × パーティ: {parties} × {args.n}戦（シード{args.start}〜{args.start + args.n - 1}）")
    summary, stopped, t_start = [], False, time.perf_counter()
    total = len(runs) * len(parties) * args.n
    done = 0
    for b, f, a in runs:
        for party in parties:
            cond = cname(b, f, a)
            out = run.path(f"loop_{party}_{cond}.csv")
            lf = open(run.path(f"loop_{party}_{cond}.calls.jsonl"), "w", encoding="utf-8") if b == "llm" else None
            rows = []
            print(f"\n----- {cond} 対 {party} -----")
            with open(out, "w", newline="", encoding="utf-8-sig") as cf:
                w = None
                for seed in range(args.start, args.start + args.n):
                    bt = B.Battle(seed=seed)
                    boss = LLMBoss(args, f, a, lf, seed) if b == "llm" else SCRIPTED[b]
                    t0 = time.perf_counter()
                    try:
                        result, turns = bt.run(B.make_party_policy(party, 0.0, 0.0, 10_000 + seed), boss)
                    except urllib.error.URLError as e:
                        print(f"サーバに接続できません: {e}")
                        stopped = True
                        break
                    s = boss.stats if b == "llm" else {"calls": 0, "invalid": 0, "sec": 0.0, "in_tok": 0}
                    acts = [x[2] for x in bt.log if x[1] == "ボス"]
                    row = {"label": args.label, "boss": b, "cond": cond, "party": party, "seed": seed,
                           "result": result, "boss_win": result == "boss", "turns": turns,
                           "boss_hp_left": max(0, bt.boss.hp), "boss_hp_rate": round(max(0, bt.boss.hp) / bt.boss.max_hp, 4),
                           "heroes_alive": len(bt.alive_heroes()),
                           "calls": s["calls"], "invalid": s["invalid"], "sec_llm": round(s["sec"], 2),
                           "in_tok": s["in_tok"], "wall_sec": round(time.perf_counter() - t0, 2),
                           "boss_actions": "、".join(acts)}
                    rows.append(row)
                    if w is None:
                        w = csv.DictWriter(cf, fieldnames=list(row))
                        w.writeheader()
                    w.writerow(row)
                    cf.flush()
                    if lf:
                        lf.flush()
                    done += 1
                    if b == "llm" or seed == args.start + args.n - 1:
                        el = time.perf_counter() - t_start
                        left = el / done * (total - done) if b == "llm" else 0
                        print(f"シード{seed}: {'ボス勝ち' if result == 'boss' else 'パーティ勝ち' if result == 'party' else '時間切れ'}"
                              f"（{turns}ターン、呼び出し{s['calls']}回、{row['wall_sec']}秒）"
                              + (f"  残り約{left / 60:.0f}分" if b == "llm" else ""))
            if lf:
                lf.close()
            if rows:
                summary.append(summarize(args.label, b, cond, party, rows))
            if stopped:
                break
        if stopped:
            break
    if not summary:
        return
    write_summary(run.path("loop_summary.csv"), summary)
    run.write_meta(args, args.url if args.boss == "llm" else None,
                   extra={"runs": [cname(*r) for r in runs], "parties": parties,
                          "minutes": round((time.perf_counter() - t_start) / 60, 1)},
                   summary=summary)
    print(f"\n記録: {run.folder}")
    print("  loop_<パーティ>_<条件>.csv（1戦1行）、loop_summary.csv（勝率の一覧）、meta.json（設定）")


def summarize(label, boss, cond, party, rows) -> dict:
    n = len(rows)
    k = sum(r["boss_win"] for r in rows)
    lo, hi = wilson(k, n)
    acts = Counter(a for r in rows for a in r["boss_actions"].split("、") if a)
    tot = sum(acts.values()) or 1
    return {"label": label, "boss": boss, "cond": cond, "party": party, "n": n, "boss_win": k,
            "win_rate": round(k / n, 4), "win_lo": round(lo, 4), "win_hi": round(hi, 4),
            "turns_mean": round(statistics.mean(r["turns"] for r in rows), 2),
            "boss_hp_left_mean": round(statistics.mean(r["boss_hp_rate"] for r in rows), 4),
            "heroes_alive_mean": round(statistics.mean(r["heroes_alive"] for r in rows), 2),
            "invalid": sum(r["invalid"] for r in rows),
            "sec_per_battle": round(statistics.mean(r["wall_sec"] for r in rows), 2),
            "top_actions": "、".join(f"{a}{c / tot:.0%}" for a, c in acts.most_common(4))}


def write_summary(path, summary):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print("\n===== 勝率の一覧 =====")
    print(f"{'条件':<22}{'パーティ':<10}{'戦闘数':>6}{'ボス勝率':>10}{'95%信頼区間':>16}{'平均ターン':>10}  ボスの行動（多い順）")
    for s in summary:
        name = BOSS_LABEL.get(s["boss"], s["cond"]) if s["boss"] != "llm" else s["cond"]
        print(f"{name:<22}{s['party']:<10}{s['n']:>6}{s['win_rate']:>10.0%}"
              f"{s['win_lo']:>9.0%}〜{s['win_hi']:<5.0%}{s['turns_mean']:>10.1f}  {s['top_actions']}")


if __name__ == "__main__":
    main()
