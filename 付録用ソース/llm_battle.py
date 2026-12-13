"""LLMボスを戦わせて、対策メモの有無で勝率を比べる（最初の版）

■ 目的
  パーティの行動履歴から書かせた対策メモで、ボスの勝率が変わるかを調べる。

■ やり方
  【条件】
    none : 行動選択のたびに、いまの状態だけを読む
    memo : ターン4・7・10…の頭で、パーティの行動履歴を読んで対策メモを書かせ、
           以後の行動選択でいまの状態の後ろに付ける
  パーティはスクリプトで動き、両条件で同じシードを使う。--noisy でばらつきのあるパーティ
  （10%の確率で無作為な行動、回復の閾値を戦闘ごとに±0.1）にする。

■ 回し方（llama-server を立ててから）
  python llm_battle.py --party buff --cond none --n 200 --label 9B-Q4
  python llm_battle.py --party buff --cond memo --n 200 --label 9B-Q4
  python llm_battle.py --party buff --cond memo --n 200 --label 9B-Q4 --noisy
  python llm_battle.py --party switch --cond memo --n 5 --label 9B-Q4 --verbose   # 中身を見る

■ 保存先
  results/<label>/<日付-時刻>/
    battle_<パーティ>_<regular|noisy>_<条件>_<形式>-<抽象度>.csv          1戦1行（勝敗・ターン数・呼び出し回数・時間）
    battle_<パーティ>_<regular|noisy>_<条件>_<形式>-<抽象度>.calls.jsonl  LLM呼び出し1回1行
    meta.json                                                            引数・モデル情報・結果のまとめ
  1戦ごとに書き足すので、途中で止めてもそこまでの結果は残る
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import time
import urllib.error
import urllib.request

import battle_sim as B
import run_log
import prompt_formats as P


# ---------------------------------------------------------------- パーティ
def make_switch_policy(first="buff", second="debuff", switch_turn=5, eps=0.0, jitter=0.0, seed=None):
    p1 = B.make_party_policy(first, eps, jitter, seed)
    p2 = B.make_party_policy(second, eps, jitter, None if seed is None else seed + 1)
    return lambda bt, h: (p1 if bt.turn < switch_turn else p2)(bt, h)


# 各関数は (eps, jitter, seed) を受け取る。eps=jitter=0 なら規則的なパーティ
PARTIES = {
    "balanced": lambda e, j, s: B.make_party_policy("balanced", e, j, s),
    "buff": lambda e, j, s: B.make_party_policy("buff", e, j, s),
    "debuff": lambda e, j, s: B.make_party_policy("debuff", e, j, s),
    "defensive": lambda e, j, s: B.make_party_policy("defensive", e, j, s),
    "switch": lambda e, j, s: make_switch_policy("buff", "debuff", 5, e, j, s),  # ターン5でバフ重視→デバフ重視
}



# ---------------------------------------------------------------- LLM
def chat(url, prompt, max_tokens, timeout):
    body = {
        "messages": [{"role": "system", "content": prompt["system"]},
                     {"role": "user", "content": prompt["user"]}],
        "temperature": 0, "max_tokens": max_tokens,
        "response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": prompt["schema"]}},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resp = json.loads(r.read().decode("utf-8"))
    sec = time.perf_counter() - t0
    content = (resp["choices"][0]["message"].get("content") or "").split("</think>")[-1].strip()
    try:
        out = json.loads(content)
    except json.JSONDecodeError:
        out = {}
    u = resp.get("usage", {})
    return out, content, sec, u.get("prompt_tokens") or 0, u.get("completion_tokens") or 0


class LLMBoss:
    """battle_sim の boss_policy として渡せる LLM ボス"""

    def __init__(self, args, log_file, seed):
        self.a, self.log_file, self.seed = args, log_file, seed
        self.memo = None
        self.rng = random.Random(seed)
        self.stats = {"calls": 0, "memo_calls": 0, "invalid": 0, "sec": 0.0, "memo_sec": 0.0,
                      "in_tok": 0, "out_tok": 0}

    def _record(self, kind, st, prompt, raw, sec):
        if self.log_file:
            self.log_file.write(json.dumps({"seed": self.seed, "turn": st["turn"], "kind": kind,
                                            "user": prompt["user"], "output": raw, "sec": round(sec, 3)},
                                           ensure_ascii=False) + "\n")

    def _update_memo(self, st):
        p = P.memo_prompt(st, self.a.fmt, self.a.abst, "generic", self.memo)
        out, raw, sec, ti, to = chat(self.a.url, p, 400, self.a.timeout)
        self.stats["memo_calls"] += 1
        self.stats["memo_sec"] += sec
        self.stats["in_tok"] += ti
        self.stats["out_tok"] += to
        self._record("memo", st, p, raw, sec)
        if out.get("傾向") is not None and out.get("対策") is not None:
            self.memo = {"turn": st["turn"], "傾向": out["傾向"], "対策": out["対策"]}
        if self.a.verbose:
            print(f"  [メモ T{st['turn']}] {raw}")

    def __call__(self, bt: B.Battle):
        st = P.capture(bt)
        if self.a.cond == "memo" and P.is_memo_turn(st["turn"]) and (self.memo is None
                                                                    or self.memo["turn"] != st["turn"]):
            self._update_memo(st)
        p = P.build_prompt(st, self.a.fmt, self.a.abst, "full", "generic", self.a.reason, "none",
                           self.memo if self.a.cond == "memo" else None)
        out, raw, sec, ti, to = chat(self.a.url, p, 256 if self.a.reason else 64, self.a.timeout)
        self.stats["calls"] += 1
        self.stats["sec"] += sec
        self.stats["in_tok"] += ti
        self.stats["out_tok"] += to
        self._record("action", st, p, raw, sec)
        action, target = P.parse_output(out, P.Names("generic"))
        ok = action in st["available"] and (
            target in st["targets"] if action in P.TARGETED else target is None)
        if not ok:  # 文法制約があるので普通は起きない。起きたら数えてランダムな行動で代える
            self.stats["invalid"] += 1
            return B.boss_random(bt)
        if self.a.verbose:
            print(f"  T{st['turn']} ボス→{action}" + (f"（{target}）" if target else ""))
        return action, target


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--party", choices=list(PARTIES), default="buff")
    ap.add_argument("--cond", choices=["none", "memo"], default="none")
    ap.add_argument("--noisy", action="store_true",
                    help=f"ばらつきのあるパーティ（ε={B.NOISY['eps']}、回復の閾値±{B.NOISY['jitter']}）")
    ap.add_argument("--n", type=int, default=10, help="戦闘数（シード0〜n-1）")
    ap.add_argument("--start", type=int, default=0, help="最初のシード（分割して回すとき）")
    ap.add_argument("--fmt", choices=["lines", "json", "nl"], default="lines")
    ap.add_argument("--abst", choices=["raw", "disc", "calc"], default="raw")
    ap.add_argument("--reason", action="store_true")
    ap.add_argument("--label", default="model")
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    eps, jit = (B.NOISY["eps"], B.NOISY["jitter"]) if args.noisy else (0.0, 0.0)
    reg = "noisy" if args.noisy else "regular"
    cond = f"{args.party}_{reg}_{args.cond}_{args.fmt}-{args.abst}" + ("-reason" if args.reason else "")
    run = run_log.RunFiles(args.label)
    out, calls = run.path(f"battle_{cond}.csv"), run.path(f"battle_{cond}.calls.jsonl")
    rows = []
    with open(calls, "w", encoding="utf-8") as lf, open(out, "w", newline="", encoding="utf-8-sig") as cf:
        w = None
        for seed in range(args.start, args.start + args.n):
            bt = B.Battle(seed=seed)
            boss = LLMBoss(args, lf, seed)
            t0 = time.perf_counter()
            try:
                result, turns = bt.run(PARTIES[args.party](eps, jit, 10_000 + seed), boss)
            except urllib.error.URLError as e:
                print(f"サーバに接続できません: {e}")
                break
            s = boss.stats
            row = {"label": args.label, "party": args.party, "regularity": reg, "boss_hp": B.BOSS_DEF["hp"],
                   "cond": args.cond, "seed": seed,
                   "fmt": args.fmt, "abst": args.abst, "result": result, "turns": turns,
                   "boss_hp_left": max(0, bt.boss.hp), "heroes_alive": len(bt.alive_heroes()),
                   "calls": s["calls"], "memo_calls": s["memo_calls"], "invalid": s["invalid"],
                   "sec_action": round(s["sec"], 2), "sec_memo": round(s["memo_sec"], 2),
                   "in_tok": s["in_tok"], "out_tok": s["out_tok"],
                   "wall_sec": round(time.perf_counter() - t0, 2),
                   "boss_actions": "、".join(a for (_, who, a, _) in bt.log if who == "ボス")}
            rows.append(row)
            if w is None:
                w = csv.DictWriter(cf, fieldnames=list(row))
                w.writeheader()
            w.writerow(row)
            cf.flush(); lf.flush()
            print(f"シード{seed}: {'ボス勝ち' if result == 'boss' else 'パーティ勝ち' if result == 'party' else '時間切れ'}"
                  f"（{turns}ターン、呼び出し{s['calls']}+メモ{s['memo_calls']}回、{row['wall_sec']}秒）")
    if not rows:
        return
    k = sum(r["result"] == "boss" for r in rows)
    lo, hi = wilson(k, len(rows))
    print(f"\n条件: {args.label} {cond} / {len(rows)}戦")
    print(f"ボス勝率: {k / len(rows):.0%}（95%信頼区間 {lo:.0%}〜{hi:.0%}）")
    print(f"平均ターン数: {statistics.mean(r['turns'] for r in rows):.1f}")
    print(f"1戦あたりの時間: {statistics.mean(r['wall_sec'] for r in rows):.1f}秒"
          f"（うち対策メモ {statistics.mean(r['sec_memo'] for r in rows):.1f}秒）")
    print(f"無効な出力: {sum(r['invalid'] for r in rows)}回")
    from collections import Counter
    acts = Counter(a for r in rows for a in r["boss_actions"].split("、") if a)
    total = sum(acts.values())
    print("ボスの行動の内訳: " + "、".join(f"{a} {c / total:.0%}" for a, c in acts.most_common()))
    run.write_meta(args, args.url, summary={"battles": len(rows), "boss_win": k,
                                            "turns_mean": round(statistics.mean(r['turns'] for r in rows), 2),
                                            "wall_sec_mean": round(statistics.mean(r['wall_sec'] for r in rows), 2),
                                            "invalid": sum(r['invalid'] for r in rows),
                                            "boss_actions": dict(acts)})
    print(f"記録: {out}（LLM呼び出しは {calls}、設定は {run.path('meta.json')}）")


if __name__ == "__main__":
    main()
