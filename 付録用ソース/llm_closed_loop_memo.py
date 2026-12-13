"""対策メモの閉ループ実験：パーティの行動履歴から書かせたメモで、ボスの戦い方が変わるかを調べる

■ 目的
  RQ5：パーティの行動履歴から対策メモを書かせると、ボスは強くなるか。

■ やり方
  【条件】
    none : メモなし（llm_closed_loop.py と同じ。同じシードなら同じ戦闘になる）
    memo : ターン4・7・10…の頭で、戦闘開始からのパーティの行動履歴（キャラごと）・いまの状態・前回のメモを読ませ、
           「傾向」「対策」を書かせる（prompt_formats.memo_prompt）。以後の行動選択では状態の後ろに付ける
  抽象度は raw・disc・calc・facts が使える。
  ボスの判断を1回ずつ、判断テストのカテゴリに当たったかと一緒に記録する。

■ 回し方（llama.cpp のサーバを先に起動しておく）
  python llm_closed_loop_memo.py --label 4B-Q4 --conds nl-facts --memo memo --parties balanced --n 3 --verbose
  python llm_closed_loop_memo.py --label 4B-Q4 --conds nl-facts --memo memo
  python llm_closed_loop_memo.py --label 4B-Q4 --conds nl-facts --memo none,memo --parties switch
  python llm_closed_loop_memo.py --replay results/4B-Q4/loop-20261119-193328   # 判断ごとの記録を作り直す（サーバ不要）

■ 保存先
  results/<label>/memo-<日付-時刻>/
    loop_<パーティ>_<形式>-<抽象度>-<none|memo>-shuf.csv          1戦1行（メモの回数・時間を含む）
    loop_<パーティ>_<形式>-<抽象度>-<none|memo>-shuf.calls.jsonl  行動選択の呼び出し1回1行
    memos_<パーティ>_<形式>-<抽象度>-memo-shuf.jsonl              対策メモ1回1行（ターン・傾向・対策・時間）
    decisions_<パーティ>_<形式>-<抽象度>-<none|memo>-shuf.csv     ボスの判断1回1行（カテゴリに当たったか）
    loop_summary.csv・meta.json
  --replay のときは results/replay/replay-<日付-時刻>/ に decisions_*.csv を作る
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import sys
import time
import urllib.error

import battle_sim as B
import prompt_facts  # noqa: F401  抽象度 "facts" を足す
import prompt_formats as P
import run_log
import judge_test as J
import llm_closed_loop as L
from llm_battle import chat, make_switch_policy
from llm_experiment import reorder

FMTS, ABSTS = ["lines", "json", "nl"], ["raw", "disc", "calc", "facts"]
PARTIES = ["balanced", "buff", "debuff", "defensive", "aggressive", "switch"]
MEMO_TOKENS = 400


def party_policy(party, seed):
    if party == "switch":   # ターン5でバフ重視→デバフ重視（llm_battle.py と同じ）
        return make_switch_policy("buff", "debuff", 5, 0.0, 0.0, 10_000 + seed)
    return B.make_party_policy(party, 0.0, 0.0, 10_000 + seed)


# ================================================================ 判断ごとの記録
DEC_FIELDS = ["seed", "party", "cond", "memo", "call", "turn", "phase", "boss_hp_rate", "memo_turn",
              "action", "target", "subs", "allowed", "mistake"]


def decision_row(bt, seed, party, cond, mode, call, memo, action, target):
    """判断テストのカテゴリ（純粋かどうかは問わない）に当たったか。allowed / mistake は sub をカンマ区切りで"""
    items = J.label_battle(bt)
    J.mark_clean(items)
    opt = (action, target if action in J.TARGETED else None)
    b = bt.boss
    return {"seed": seed, "party": party, "cond": cond, "memo": mode, "call": call, "turn": bt.turn,
            "phase": 2 if b.hp <= b.max_hp * 0.5 else 1, "boss_hp_rate": round(b.hp / b.max_hp, 4),
            "memo_turn": memo["turn"] if memo else "", "action": action, "target": target or P.NO_TARGET,
            "subs": ",".join(it["sub"] for it in items),
            "allowed": ",".join(it["sub"] for it in items if opt in it["A"] and J.SUB[it["sub"]][2] == "do"),
            "mistake": ",".join(it["sub"] for it in items if opt in it["M"])}


# ================================================================ LLM ボス
class MemoBoss:
    """llm_closed_loop.LLMBoss と同じ並べ替え・同じプロンプトに、対策メモを足したもの。
    --memo none なら llm_closed_loop.LLMBoss とまったく同じ呼び出しになる"""

    def __init__(self, args, fmt, abst, mode, seed, party, cond, log_file, memo_file, dec_writer):
        self.a, self.fmt, self.abst, self.mode, self.seed = args, fmt, abst, mode, seed
        self.party, self.cond = party, cond
        self.log_file, self.memo_file, self.dec = log_file, memo_file, dec_writer
        self.names = P.Names("generic")
        self.memo = None
        self.stats = {"calls": 0, "invalid": 0, "sec": 0.0, "in_tok": 0,
                      "memo_calls": 0, "memo_sec": 0.0, "memo_fail": 0}

    def _update_memo(self, st):
        p = P.memo_prompt(st, self.fmt, self.abst, "generic", self.memo)
        out, raw, sec, ti, to = chat(self.a.url, p, MEMO_TOKENS, self.a.timeout)
        self.stats["memo_calls"] += 1
        self.stats["memo_sec"] += sec
        ok = isinstance(out.get("傾向"), str) and isinstance(out.get("対策"), str)
        if ok:
            self.memo = {"turn": st["turn"], "傾向": out["傾向"], "対策": out["対策"]}
        else:
            self.stats["memo_fail"] += 1
        if self.memo_file:
            self.memo_file.write(json.dumps({"seed": self.seed, "party": self.party, "turn": st["turn"],
                                             "傾向": out.get("傾向"), "対策": out.get("対策"), "ok": ok,
                                             "sec": round(sec, 3), "in_tok": ti, "out_tok": to,
                                             "user": p["user"]}, ensure_ascii=False) + "\n")
        if self.a.verbose:
            print(f"  [メモ T{st['turn']}] 傾向: {out.get('傾向')}\n               対策: {out.get('対策')}")

    def __call__(self, bt: B.Battle):
        st = P.capture(bt)
        if self.mode == "memo" and P.is_memo_turn(st["turn"]) and (self.memo is None
                                                                   or self.memo["turn"] != st["turn"]):
            self._update_memo(st)
        # 並び順の乱数は（シード, 何回目の行動選択か）。メモの呼び出しは数えないので、メモなしと同じ並びになる
        st = reorder(st, self.a.order, self.seed * 1000 + self.stats["calls"])
        p = P.build_prompt(st, self.fmt, self.abst, "full", "generic",
                           memo=self.memo if self.mode == "memo" else None)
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
        if not ok:  # 文法制約があるので普通は起きない
            self.stats["invalid"] += 1
            action, target = B.boss_random(bt)
        if self.dec:
            self.dec.writerow(decision_row(bt, self.seed, self.party, self.cond, self.mode, call,
                                           self.memo if self.mode == "memo" else None, action, target))
        if self.a.verbose:
            print(f"  T{st['turn']} ボス→{action}" + (f"（{target}）" if target else ""))
        return action, target


# ================================================================ 以前の結果から判断ごとの記録を作り直す
class ReplayBoss:
    """calls.jsonl に記録された出力を、順番どおりに返す"""

    def __init__(self, outputs, seed, party, cond, dec_writer):
        self.outs, self.i = outputs, 0
        self.seed, self.party, self.cond, self.dec = seed, party, cond, dec_writer
        self.names = P.Names("generic")

    def __call__(self, bt):
        st = P.capture(bt)
        try:
            out = json.loads(self.outs[self.i])
        except (IndexError, json.JSONDecodeError):
            out = {}
        action, target = P.parse_output(out, self.names)
        ok = action in st["available"] and (target in st["targets"] if action in P.TARGETED else target is None)
        if not ok:
            action, target = B.boss_random(bt)
        self.dec.writerow(decision_row(bt, self.seed, self.party, self.cond, "none", self.i, None, action, target))
        self.i += 1
        return action, target


def replay(folder):
    run = run_log.RunFiles("replay", prefix="replay-")
    n_ok = n_bad = 0
    for csv_path in sorted(glob.glob(os.path.join(folder, "loop_*.csv"))):
        jl = csv_path[:-4] + ".calls.jsonl"
        if not os.path.exists(jl):
            continue
        rows = list(csv.DictReader(open(csv_path, encoding="utf-8-sig")))
        if not rows or rows[0].get("boss") != "llm":
            continue
        outs = {}
        for line in open(jl, encoding="utf-8"):
            r = json.loads(line)
            outs.setdefault(int(r["seed"]), []).append(r["output"])
        party, cond = rows[0]["party"], rows[0]["cond"]
        name = os.path.basename(csv_path)[len("loop_"):-4]
        with open(run.path(f"decisions_{name}.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=DEC_FIELDS)
            w.writeheader()
            for r in rows:
                seed = int(r["seed"])
                bt = B.Battle(seed=seed)
                res, turns = bt.run(party_policy(party, seed), ReplayBoss(outs.get(seed, []), seed, party, cond, w))
                same = res == r["result"] and turns == int(r["turns"])
                n_ok += same
                n_bad += not same
        print(f"  {name}: {len(rows)}戦")
    print(f"再現の確認: 一致 {n_ok}戦 / 不一致 {n_bad}戦（不一致があれば、その結果は使わない）")
    run.write_meta(argparse.Namespace(replay=folder), extra={"match": n_ok, "mismatch": n_bad})
    print(f"保存先: {run.folder}")


# ================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--label", default="model")
    ap.add_argument("--conds", default="nl-facts", help="形式-抽象度をカンマ区切りで（例: nl-facts,lines-facts）")
    ap.add_argument("--memo", default="memo", help="none / memo / none,memo")
    ap.add_argument("--parties", default="balanced,buff,debuff", help=f"相手のパーティ（{'・'.join(PARTIES)}）")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--order", choices=["shuffle", "normal"], default="shuffle")
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--replay", default=None, help="以前の loop- フォルダから decisions_*.csv を作り直す")
    args = ap.parse_args()
    if args.replay:
        return replay(args.replay)

    parties = L.pick(args.parties, PARTIES, "パーティ")
    modes = L.pick(args.memo, ["none", "memo"], "--memo")
    conds = []
    for c in args.conds.split(","):
        f, _, a = c.strip().partition("-")
        if f not in FMTS or a not in ABSTS:
            raise SystemExit(f"--conds の書き方が違います: {c}（例: nl-facts, lines-calc）")
        conds.append((f, a))
    suffix = "-shuf" if args.order == "shuffle" else ""
    run = run_log.RunFiles(args.label, prefix="memo-")
    jobs = [(f, a, m, party) for f, a in conds for m in modes for party in parties]
    print(f"条件: {[f'{f}-{a}-{m}' for f, a in conds for m in modes]} × パーティ: {parties} × {args.n}戦"
          f"（シード{args.start}〜{args.start + args.n - 1}）")
    summary, t_start, done, total = [], time.perf_counter(), 0, len(jobs) * args.n
    for f, a, m, party in jobs:
        cond = f"{f}-{a}-{m}{suffix}"
        lf = open(run.path(f"loop_{party}_{cond}.calls.jsonl"), "w", encoding="utf-8")
        mf = open(run.path(f"memos_{party}_{cond}.jsonl"), "w", encoding="utf-8") if m == "memo" else None
        df = open(run.path(f"decisions_{party}_{cond}.csv"), "w", newline="", encoding="utf-8-sig")
        dw = csv.DictWriter(df, fieldnames=DEC_FIELDS)
        dw.writeheader()
        rows, stopped = [], False
        print(f"\n----- {cond} 対 {party} -----")
        with open(run.path(f"loop_{party}_{cond}.csv"), "w", newline="", encoding="utf-8-sig") as cf:
            w = None
            for seed in range(args.start, args.start + args.n):
                bt = B.Battle(seed=seed)
                boss = MemoBoss(args, f, a, m, seed, party, cond, lf, mf, dw)
                t0 = time.perf_counter()
                try:
                    result, turns = bt.run(party_policy(party, seed), boss)
                except urllib.error.URLError as e:
                    print(f"サーバに接続できません: {e}")
                    stopped = True
                    break
                s = boss.stats
                acts = [x[2] for x in bt.log if x[1] == "ボス"]
                row = {"label": args.label, "boss": "llm", "cond": cond, "party": party, "seed": seed,
                       "result": result, "boss_win": result == "boss", "turns": turns,
                       "boss_hp_left": max(0, bt.boss.hp),
                       "boss_hp_rate": round(max(0, bt.boss.hp) / bt.boss.max_hp, 4),
                       "heroes_alive": len(bt.alive_heroes()),
                       "calls": s["calls"], "invalid": s["invalid"], "sec_llm": round(s["sec"], 2),
                       "in_tok": s["in_tok"], "wall_sec": round(time.perf_counter() - t0, 2),
                       "boss_actions": "、".join(acts),
                       "memo_calls": s["memo_calls"], "memo_fail": s["memo_fail"], "sec_memo": round(s["memo_sec"], 2),
                       "boss_log": "、".join(f"T{t}{x}" + (f"→{tg}" if tg else "") for t, who, x, tg in bt.log
                                             if who == "ボス")}
                rows.append(row)
                if w is None:
                    w = csv.DictWriter(cf, fieldnames=list(row))
                    w.writeheader()
                w.writerow(row)
                for fh in (cf, lf, mf, df):
                    if fh:
                        fh.flush()
                done += 1
                el = time.perf_counter() - t_start
                print(f"シード{seed}: {'ボス勝ち' if result == 'boss' else 'パーティ勝ち' if result == 'party' else '時間切れ'}"
                      f"（{turns}ターン、行動{s['calls']}回＋メモ{s['memo_calls']}回、{row['wall_sec']}秒）"
                      f"  残り約{el / done * (total - done) / 60:.0f}分")
        for fh in (lf, mf, df):
            if fh:
                fh.close()
        if rows:
            summary.append(L.summarize(args.label, "llm", cond, party, rows))
        if stopped:
            break
    if summary:
        L.write_summary(run.path("loop_summary.csv"), summary)
        run.write_meta(args, args.url, extra={"memo_every": P.MEMO_EVERY, "memo_tokens": MEMO_TOKENS,
                                              "minutes": round((time.perf_counter() - t_start) / 60, 1)},
                       summary=summary)
        print(f"\n記録: {run.folder}")


if __name__ == "__main__":
    main()
