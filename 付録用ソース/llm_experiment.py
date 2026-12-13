"""本番実験：状態表現（形式3×抽象度3）ごとに、同じ局面でLLMボスの判断を記録する

■ 目的
  RQ1：状態表現の形式（行形式・JSON・自然言語）と抽象度（生の値・離散化・計算済み）で、
  LLMボスの判断がどう変わるかを、同じ局面どうしで比べる。

■ やり方
  【局面】ルール型ボスの戦闘から集める（--states v2：1戦の判断局面をすべて記録し、そこから2局面を一様に選ぶ）
  【並び順】選択肢の順番を、局面ごとに決まった乱数で並べ替える（--order shuffle。位置の偏りを消す）
  【既定】--n 3000 --fmt all --abst all
  ルール型との一致率、行動ごとの選ばれ方、一覧の先頭を選んだ割合（位置の偏り）を数える。

■ 回し方（llama.cpp のサーバを先に起動しておく）
  python llm_experiment.py --label 9B-Q4                      # 3000局面 × 9条件
  python llm_experiment.py --label 9B-Q4 --fmt json --abst calc   # 1条件だけ
  python llm_experiment.py --dry-run --fmt nl --abst disc     # サーバなしでプロンプトだけ表示

■ 保存先
  results/<label>/exp-<日付-時刻>/
    exp_v2_<形式>-<抽象度>-full-generic-shuf.csv   条件ごとに1つ（局面ごとの出力）
    exp_summary.csv                                  条件ごとの一致率・信頼区間など
    meta.json                                        引数・モデル情報・結果のまとめ
"""
from __future__ import annotations

import argparse
import os
import csv
import json
import random
import statistics
import subprocess
import time
import urllib.error
import urllib.request

import battle_sim as B
import prompt_formats as P
import run_log



# ================================================================ 局面を集める
def collect_states(n: int, seed: int = 0, version: str = "v2") -> list[dict]:
    """バランス型パーティ×ルール型ボスの戦闘から、ボスの判断局面を n 個集める。
    ルール型ボスの選択も記録する（LLMとの一致率を見る目安。正解ではない）。
    v2（標準）: 1戦のボスの判断局面をすべて記録し、その中から2局面を一様に選ぶ。序盤から終盤まで均等に入る
    v1（以前の取り方）: 判断のたびに15%で記録し、最初の2局面を使う。序盤に偏る（中央値7〜8ターン目）。
        以前の結果を再現したいときだけ使う"""
    rng = random.Random(seed)
    states, s = [], 0
    while len(states) < n:
        bt = B.Battle(seed=10_000 + s)
        s += 1
        picked = []

        def recording_policy(battle):
            choice = B.boss_smart(battle)
            if version == "v2" or rng.random() < 0.15:
                st = P.capture(battle)
                st["rule_choice"] = {"action": choice[0], "target": choice[1] or P.NO_TARGET}
                picked.append(st)
            return choice

        bt.run(B.make_party_policy("balanced"), recording_policy)
        if version == "v2":
            # 1戦から2局面（局面の偏りを抑える）。並びは戦闘内の順番のまま
            idx = sorted(rng.sample(range(len(picked)), min(2, len(picked))))
            states.extend(picked[k] for k in idx)
        else:
            states.extend(picked[:2])
    return states[:n]


ORDERS = ["normal", "reverse", "shuffle"]
ORDER_SUFFIX = {"normal": "", "reverse": "-rev", "shuffle": "-shuf"}
ORDER_LABEL = {"normal": "いつもの順", "reverse": "逆順", "shuffle": "局面ごとに並べ替え"}


def reorder(st: dict, mode: str, i: int) -> dict:
    """選択肢（使える行動・狙える相手）の並び順だけを変えた局面を返す。状態の行（キャラの順番）は変えない。
    normal=そのまま / reverse=逆順 / shuffle=局面ごとに決まった乱数で並べ替え（どのモデルでも同じ順番になる）"""
    if mode in ("normal", "fixed"):
        return st
    st = dict(st)
    av, tg = list(st["available"]), list(st["targets"])
    if mode == "reverse":
        av.reverse()
        tg.reverse()
    else:
        r = random.Random(7_000 + i)
        r.shuffle(av)
        r.shuffle(tg)
    st["available"], st["targets"] = av, tg
    return st


def wilson(k: int, n: int, z: float = 1.96):
    """割合の95%信頼区間（Wilson法）"""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return max(0.0, c - h), min(1.0, c + h)


def is_valid(st: dict, action: str, target, info: str = "full") -> bool:
    """汎用名に戻した行動と対象が、その局面で成り立つか"""
    if action not in st["available"]:
        return False
    tgts = st["alive"] if info == "self" else st["targets"]
    return (target in tgts) if action in P.TARGETED else (target is None)


# ================================================================ 推論
def query(url: str, prompt: dict, timeout: float, max_tokens: int) -> dict:
    body = {
        "messages": [
            {"role": "system", "content": prompt["system"]},
            {"role": "user", "content": prompt["user"]},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "boss_action", "schema": prompt["schema"]}},
        # Qwen3.5 の思考モードは切る（理由はJSONの「理由」欄で書かせる）
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        resp = json.loads(r.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    msg = resp["choices"][0]["message"]
    content = msg.get("content") or ""
    if "</think>" in content:  # 念のため思考部分を落とす
        content = content.split("</think>", 1)[1]
    try:
        out = json.loads(content.strip())
    except json.JSONDecodeError:
        out = {}
    usage = resp.get("usage", {})
    return {"out": out, "raw": content.strip(), "sec": elapsed,
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "thinking": bool(msg.get("reasoning_content"))}


def vram_mib() -> str:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        used, total = r.stdout.strip().splitlines()[0].split(",")
        return f"{int(used)}/{int(total)} MiB"
    except Exception:
        return "取得できず"


# ================================================================ main
FMTS = ["lines", "json", "nl"]
ABSTS = ["raw", "disc", "calc"]


def pick(value: str, allowed: list) -> list:
    """"all" か、カンマ区切り（例: lines,json）を受け取ってリストにする"""
    vals = allowed if value == "all" else [v.strip() for v in value.split(",")]
    bad = [v for v in vals if v not in allowed]
    if bad:
        raise SystemExit(f"使えない値: {bad}（{'・'.join(allowed)} または all）")
    return vals


def main():
    ap = argparse.ArgumentParser(description="本番実験：状態表現ごとのLLMボスの判断")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--n", type=int, default=3000, help="局面の数")
    ap.add_argument("--label", default="model", help="記録用のモデル名（例: 9B-Q4）")
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--fmt", default="all",
                    help="状態表現の形式: lines / json / nl。カンマ区切りで複数、all で3つすべて")
    ap.add_argument("--abst", default="all",
                    help="抽象度: raw / disc / calc。カンマ区切りで複数、all で3つすべて")
    ap.add_argument("--info", choices=["full", "self"], default="full",
                    help="ボスに見せる情報: full=自分とパーティ, self=自分のみ")
    ap.add_argument("--names", choices=["generic", "octo", "anon"], default="generic", help="名前の条件")
    ap.add_argument("--reason", action="store_true", help="JSONに理由を書かせる")
    ap.add_argument("--order", choices=ORDERS + ["all"], default="shuffle",
                    help="選択肢の並び順: shuffle=局面ごとに並べ替え（標準）/ normal=いつもの順 / reverse=逆順 / all=3つすべて")
    ap.add_argument("--states", choices=["v2", "v1"], default="v2",
                    help="局面の取り方: v2=1戦の中から一様に2局面（標準）/ v1=以前の取り方（序盤に偏る）")
    ap.add_argument("--dry-run", action="store_true", help="サーバに送らず、プロンプト例だけ表示")
    args = ap.parse_args()

    fmts, absts = pick(args.fmt, FMTS), pick(args.abst, ABSTS)
    orders = ORDERS if args.order == "all" else [args.order]
    conds = [(f, a, o) for f in fmts for a in absts for o in orders]
    base_states = collect_states(args.n, version=args.states)
    names = P.Names(args.names)
    max_tokens = 256 if args.reason else 64
    tail = f"-{args.info}-{args.names}" + ("-reason" if args.reason else "")
    cname = lambda f, a, o: f"{f}-{a}{tail}{ORDER_SUFFIX[o]}"
    turns = [st["turn"] for st in base_states]
    print(f"局面: {len(base_states)}個（取り方 {args.states}、{min(turns)}〜{max(turns)}ターン目、"
          f"中央値{statistics.median(turns):g}ターン目）／ 条件: {len(conds)}個")
    if args.dry_run:
        f, a, o = conds[0]
        p = P.build_prompt(reorder(base_states[0], o, 0), f, a, args.info, args.names, args.reason)
        print("=== system ===\n" + p["system"])
        print("\n=== user ===\n" + p["user"])
        print("\n=== schema ===\n" + json.dumps(p["schema"], ensure_ascii=False, indent=1))
        print("\n=== ルール型ボスの選択（参考）===\n", base_states[0]["rule_choice"])
        return

    run = run_log.RunFiles(args.label, prefix="exp-")
    vram0 = vram_mib()
    print(f"VRAM（開始時）: {vram0}")
    fields = ["label", "condition", "fmt", "abst", "order", "i", "turn", "sec", "prompt_tokens", "completion_tokens",
              "valid", "agree_rule", "thinking", "action", "target", "rule_action", "available", "targets",
              "first_action", "first_target", "output", "rule_choice"]
    summaries, outs, stopped = {}, {}, False
    t_start = time.perf_counter()
    for c_idx, (f, a, o) in enumerate(conds, 1):
        cond = cname(f, a, o)
        outs[cond] = run.path(f"exp_{args.states}_{cond}.csv")
        states = [reorder(st, o, i) for i, st in enumerate(base_states)]
        rows = []
        print(f"\n----- 条件 {c_idx}/{len(conds)}: {cond}（並び順: {ORDER_LABEL[o]}）-----")
        with open(outs[cond], "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            for i, st in enumerate(states, 1):
                try:
                    r = query(args.url, P.build_prompt(st, f, a, args.info, args.names, args.reason),
                              args.timeout, max_tokens)
                except (urllib.error.URLError, TimeoutError) as e:
                    print(f"[{i}] サーバに接続できません: {e}")
                    stopped = True
                    break
                action, target = P.parse_output(r["out"], names)
                valid = is_valid(st, action, target, args.info)
                rc = st["rule_choice"]
                agree = valid and action == rc["action"] and (target or P.NO_TARGET) == rc["target"]
                row = {"label": args.label, "condition": cond, "fmt": f, "abst": a, "order": o,
                       "i": i, "turn": st["turn"], "sec": round(r["sec"], 3),
                       "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
                       "valid": valid, "agree_rule": agree, "thinking": r["thinking"],
                       "action": action if valid else "（無効）", "rule_action": rc["action"],
                       "target": (target or P.NO_TARGET) if valid else "",
                       "available": "、".join(st["available"]), "targets": "、".join(st["targets"]),
                       "first_action": valid and action == st["available"][0],
                       "first_target": valid and target is not None and target == st["targets"][0],
                       "output": r["raw"], "rule_choice": json.dumps(rc, ensure_ascii=False)}
                rows.append(row)
                w.writerow(row)
                fh.flush()   # 途中で止めても、そこまでの結果は残る
                if len(conds) == 1 or i % 100 == 0 or i == len(states):
                    el = time.perf_counter() - t_start
                    done = (c_idx - 1) * len(states) + i
                    left = el / done * (len(conds) * len(states) - done)
                    print(f"[{i:>4}/{len(states)}] {r['sec']:.2f}s 入力{r['prompt_tokens']}tok "
                          f"{'OK ' if valid else 'NG '}{r['raw']}  （残り約{left / 60:.0f}分）")
        if rows:
            summaries[cond] = summarize(args, cond, o, rows, states)
            summaries[cond].update(fmt=f, abst=a, order=o)
        if stopped:
            break
    if not summaries:
        return
    vram1 = vram_mib()
    print(f"VRAM（終了時）: {vram1}")
    if len(orders) > 1 and len(conds) == len(orders):
        compare_orders_from(summaries)
    if len(conds) > 1:
        write_summary_table(run.path("exp_summary.csv"), args.label, summaries)
    run.write_meta(args, args.url, extra={"conditions": list(summaries), "n_states": len(base_states),
                                          "states_version": args.states, "vram_start": vram0, "vram_end": vram1,
                                          "minutes": round((time.perf_counter() - t_start) / 60, 1)},
                   summary=summaries if len(conds) > 1 else next(iter(summaries.values())))
    print(f"\n記録: {run.folder}")
    for cond in summaries:
        print(f"  {os.path.basename(outs[cond])}")
    if len(conds) > 1:
        print("  exp_summary.csv（条件ごとの結果を1行ずつ）")
    print("  meta.json（設定）")


def write_summary_table(path, label, summaries):
    """条件ごとの結果を1行ずつ並べた表（分析シートに貼りやすい形）"""
    cols = ["label", "condition", "fmt", "abst", "order", "n", "valid", "agree_rule", "agree_rate", "agree_lo",
            "agree_hi", "first_action", "first_rate", "sec_mean", "prompt_tokens_mean", "top_actions"]
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for cond, s in summaries.items():
            lo, hi = wilson(s["agree_rule"], s["n"])
            top = sorted(s["llm_actions"].items(), key=lambda x: -x[1])[:3]
            w.writerow({"label": label, "condition": cond, "fmt": s["fmt"], "abst": s["abst"], "order": s["order"],
                        "n": s["n"], "valid": s["valid"], "agree_rule": s["agree_rule"],
                        "agree_rate": round(s["agree_rule"] / s["n"], 4), "agree_lo": round(lo, 4),
                        "agree_hi": round(hi, 4), "first_action": s["first_action"],
                        "first_rate": round(s["first_action"] / s["n"], 4), "sec_mean": s["sec_mean"],
                        "prompt_tokens_mean": s["prompt_tokens_mean"],
                        "top_actions": "、".join(f"{a}{c}" for a, c in top)})
    print("\n===== 条件ごとの結果 =====")
    print(f"{'条件':<34}{'有効':>6}{'ルール型一致':>10}{'先頭の行動':>10}{'平均秒':>8}{'入力tok':>8}  最も多い行動")
    for cond, s in summaries.items():
        top = sorted(s["llm_actions"].items(), key=lambda x: -x[1])[:2]
        print(f"{cond:<34}{s['valid']:>6}{s['agree_rule'] / s['n']:>10.1%}{s['first_action'] / s['n']:>10.1%}"
              f"{s['sec_mean']:>8.2f}{(s['prompt_tokens_mean'] or 0):>8}  " + "、".join(f"{a}{c}" for a, c in top))


def compare_orders_from(summaries):
    """並び順だけを変えた実行のとき、3つを並べて比べる"""
    print("\n===== 並び順の比較 =====")
    print(f"{'並び順':<10}{'有効':>6}{'ルール型一致':>10}{'先頭の行動':>10}{'先頭の相手':>12}  最も多い行動")
    for cond, s in summaries.items():
        top = "、".join(f"{a}{c}" for a, c in sorted(s["llm_actions"].items(), key=lambda x: -x[1])[:3])
        print(f"{s['order']:<10}{s['valid']:>6}{s['agree_rule']:>10}{s['first_action']:>10}"
              f"{s['first_target']:>6}/{s['targeted_multi']:<5}  {top}")
    print("先頭の行動・先頭の相手が並び順に合わせて動くなら、位置の偏りがある。"
          "最も多い行動が並び順で変わらなければ、その行動はモデル自身の好み")


def summarize(args, cond, order, rows, states) -> dict:
    """並び順1つ分のまとめを表示し、meta.json に書く値を返す"""
    from collections import Counter
    secs = [r["sec"] for r in rows]
    toks = [r["prompt_tokens"] for r in rows if r["prompt_tokens"]]
    n = len(rows)
    n_valid = sum(r["valid"] for r in rows)
    print(f"\n===== まとめ（並び順: {order}＝{ORDER_LABEL[order]}）=====")
    print(f"モデル: {args.label} / 条件: {cond} / 局面数: {n}")
    print(f"有効な出力: {n_valid}/{n}（使えない行動・クールタイム中の行動・狙えない対象を選んだら無効）")
    print(f"思考が出力された回数: {sum(r['thinking'] for r in rows)}（0が正常）")
    print(f"1回の判断: 平均 {statistics.mean(secs):.2f}秒 / 最大 {max(secs):.2f}秒")
    if toks:
        print(f"入力トークン: 平均 {statistics.mean(toks):.0f}")
    k = sum(r["agree_rule"] for r in rows)
    lo, hi = wilson(k, n)
    print(f"ルール型ボスと同じ行動: {k}/{n}（{k / n:.0%}、95%信頼区間 {lo:.0%}〜{hi:.0%}。参考値で、正解率ではない）")
    # 行動ごとに「使えた局面のうち何回選んだか」。1つのスキルばかり選ぶ偏りを見る
    llm_c = Counter(r["action"] for r in rows)
    rule_c = Counter(r["rule_action"] for r in rows)
    avail_c = Counter(a for st in states[:n] for a in st["available"])
    print("行動ごとの選び方（LLMが選んだ回数 / その行動が使えた局面数 ／ ルール型が選んだ回数）:")
    for a in sorted(set(avail_c) | set(llm_c), key=lambda a: -llm_c[a]):
        rate = f"{llm_c[a] / avail_c[a]:.0%}" if avail_c[a] else "-"
        print(f"  {a:<8} {llm_c[a]:>4} / {avail_c[a]:>4}（{rate:>4}） ／ {rule_c[a]:>4}")
    # 位置の偏り：一覧の先頭の行動・先頭の相手をどれだけ選んだか
    n_first = sum(r["first_action"] for r in rows)
    tgt_rows = [r for r in rows if r["valid"] and r["target"] not in ("", P.NO_TARGET)]
    # 挑発中は騎士しか狙えないので、位置の偏りは「2人以上狙える局面」だけで数える
    multi = [r for r in tgt_rows if "、" in r["targets"]]
    n_first_t = sum(r["first_target"] for r in multi)
    exp_first = sum(1 / len(st["available"]) for st in states[:n])
    print(f"一覧の先頭の行動を選んだ: {n_first}/{n}（{n_first / n:.0%}。でたらめに選んだ場合の期待値 {exp_first / n:.0%}）")
    if tgt_rows:
        print(f"相手を選ぶ行動のうち、一覧の先頭の相手を選んだ: {n_first_t}/{len(multi)}"
              f"（2人以上狙える局面だけ。挑発中で騎士しか狙えない{len(tgt_rows) - len(multi)}局面は除く）")
    print("選んだ相手: " + ("、".join(f"{t} {c}" for t, c in Counter(r["target"] for r in tgt_rows).most_common())
                           or "なし"))
    return {"valid": n_valid, "n": n, "agree_rule": k,
            "sec_mean": round(statistics.mean(secs), 3),
            "prompt_tokens_mean": round(statistics.mean(toks)) if toks else None,
            "llm_actions": dict(llm_c), "first_action": n_first,
            "first_target": n_first_t, "targeted_multi": len(multi)}


if __name__ == "__main__":
    main()
