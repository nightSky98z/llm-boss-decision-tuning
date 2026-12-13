"""LLMボスの動作確認

■ 目的
  本番の実験の前に、次の3つを確かめる。
    (1) モデルがVRAMに収まるか（nvidia-smi で使用量を記録する）
    (2) 文法制約付きで「行動＋対象」のJSONを必ず出せるか
    (3) 1回の判断にかかる時間とトークン数

■ やり方
  局面は乱数を固定してルール型ボスの戦闘から集めるので、同じ --n ならどのモデルでも同じ局面になる。
  LLMの選択はその後の戦闘に反映しない（クールタイムは進まない）。並び順は normal・reverse・shuffle の3つ。
  llama-server が http://127.0.0.1:8080 で動いている必要がある。
    例) llama serve -hf unsloth/Qwen3.5-9B-GGUF:Q4_K_M --port 8080 -ngl 99 -c 8192 --no-mmproj

■ 回し方
  python llm_smoke_test.py --dry-run                     # サーバなしでプロンプトだけ表示
  python llm_smoke_test.py --n 300 --label 9B-Q4         # 300局面 × 並び順3つ（9Bで約4分）
  python llm_smoke_test.py --n 300 --label 9B-Q4 --order normal
  python llm_smoke_test.py --n 30 --label 9B-Q4 --fmt json --abst calc --reason   # 条件を変える

■ 保存先
  results/<label>/<日付-時刻>/smoke_<条件>.csv（並び順ごとに1つ）・meta.json（設定）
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
def collect_states(n: int, seed: int = 0) -> list[dict]:
    """バランス型パーティ×ルール型ボスの戦闘から、ボスの判断局面を n 個集める。
    ルール型ボスの選択も記録する（LLMとの一致率を見る目安。正解ではない）"""
    rng = random.Random(seed)
    states, s = [], 0
    while len(states) < n:
        bt = B.Battle(seed=10_000 + s)
        s += 1
        picked = []

        def recording_policy(battle):
            choice = B.boss_smart(battle)
            if rng.random() < 0.15:
                st = P.capture(battle)
                st["rule_choice"] = {"action": choice[0], "target": choice[1] or P.NO_TARGET}
                picked.append(st)
            return choice

        bt.run(B.make_party_policy("balanced"), recording_policy)
        states.extend(picked[:2])  # 1戦から最大2局面（局面の偏りを抑える）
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
def main():
    ap = argparse.ArgumentParser(description="LLMボスの動作確認")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--n", type=int, default=30, help="試す局面の数")
    ap.add_argument("--label", default="model", help="記録用のモデル名（例: 9B-Q4）")
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--fmt", choices=["lines", "json", "nl"], default="lines", help="状態表現の形式")
    ap.add_argument("--abst", choices=["raw", "disc", "calc"], default="raw", help="抽象度")
    ap.add_argument("--info", choices=["full", "self"], default="full",
                    help="ボスに見せる情報: full=自分とパーティ, self=自分のみ")
    ap.add_argument("--names", choices=["generic", "octo", "anon"], default="generic", help="名前の条件")
    ap.add_argument("--reason", action="store_true", help="JSONに理由を書かせる")
    ap.add_argument("--order", choices=ORDERS,
                    help="選択肢の並び順: normal=いつもの順 / reverse=逆順 / shuffle=局面ごとに並べ替え。"
                         "指定しないと3つすべてを続けて実行し、同じ日付のフォルダに並び順ごとのCSVを作る")
    ap.add_argument("--dry-run", action="store_true", help="サーバに送らず、プロンプト例だけ表示")
    args = ap.parse_args()

    orders = [args.order] if args.order else ORDERS
    base_states = collect_states(args.n)
    names = P.Names(args.names)
    make = lambda st: P.build_prompt(st, args.fmt, args.abst, args.info, args.names, args.reason)
    max_tokens = 256 if args.reason else 64
    cond_base = f"{args.fmt}-{args.abst}-{args.info}-{args.names}" + ("-reason" if args.reason else "")
    if args.dry_run:
        for order in orders:
            p = make(reorder(base_states[0], order, 0))
            if order == orders[0]:
                print("=== system ===\n" + p["system"])
                print("\n=== user ===\n" + p["user"])
            print(f"\n=== schema（{order}）===\n" + json.dumps(p["schema"], ensure_ascii=False, indent=1))
        print("\n=== ルール型ボスの選択（参考）===\n", base_states[0]["rule_choice"])
        return

    run = run_log.RunFiles(args.label)
    outs = {o: run.path(f"smoke_{cond_base}{ORDER_SUFFIX[o]}.csv") for o in orders}
    vram0 = vram_mib()
    print(f"VRAM（開始時）: {vram0}")
    rows, states_by = [], {}
    fields = ["label", "condition", "order", "i", "sec", "prompt_tokens", "completion_tokens", "valid", "agree_rule",
              "thinking", "action", "target", "rule_action", "available", "targets", "first_action",
              "first_target", "output", "rule_choice"]
    stopped = False
    for order in orders:
        with open(outs[order], "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            states = states_by[order] = [reorder(st, order, i) for i, st in enumerate(base_states)]
            if len(orders) > 1:
                print(f"\n----- 並び順: {order}（{ORDER_LABEL[order]}）-----")
            for i, st in enumerate(states, 1):
                try:
                    r = query(args.url, make(st), args.timeout, max_tokens)
                except (urllib.error.URLError, TimeoutError) as e:
                    print(f"[{i}] サーバに接続できません: {e}")
                    stopped = True
                    break
                action, target = P.parse_output(r["out"], names)
                valid = is_valid(st, action, target, args.info)
                rc = st["rule_choice"]
                agree = valid and action == rc["action"] and (target or P.NO_TARGET) == rc["target"]
                row = {"label": args.label, "condition": cond_base + ORDER_SUFFIX[order], "order": order,
                       "i": i, "sec": round(r["sec"], 3),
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
                f.flush()   # 途中で止めても、そこまでの結果は残る
                print(f"[{order[:3]} {i:>3}] {r['sec']:.2f}s 入力{r['prompt_tokens']}tok "
                      f"{'OK ' if valid else 'NG '}{r['raw']}  （ルール型: {rc['action']}）")
        if stopped:
            break
    if not rows:
        return
    vram1 = vram_mib()
    print(f"VRAM（終了時）: {vram1}")

    summaries = {}
    for order in orders:
        rs = [r for r in rows if r["order"] == order]
        if rs:
            summaries[order] = summarize(args, cond_base + ORDER_SUFFIX[order], order, rs, states_by[order])
    if len(summaries) > 1:
        compare_orders(rows, summaries)
    run.write_meta(args, args.url, extra={"orders": list(summaries), "n_states": len(base_states),
                                          "vram_start": vram0, "vram_end": vram1},
                   summary=summaries if len(orders) > 1 else next(iter(summaries.values())))
    print(f"\n記録: {run.folder}")
    for o in summaries:
        print(f"  {o:<8} {os.path.basename(outs[o])}")
    print("  設定    meta.json")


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


def compare_orders(rows, summaries):
    """3つの並び順を並べて比べる（位置の偏りがあるかを1つの表で見る）"""
    from collections import Counter
    base = {r["i"]: r["action"] for r in rows if r["order"] == "normal"}
    print("\n===== 並び順の比較 =====")
    print(f"{'並び順':<10}{'有効':>6}{'ルール型一致':>10}{'先頭の行動':>10}{'先頭の相手':>12}{'いつもの順と同じ行動':>14}  最も多い行動")
    for order, s in summaries.items():
        rs = [r for r in rows if r["order"] == order]
        same = f"{sum(base.get(r['i']) == r['action'] for r in rs)}/{len(rs)}" if base and order != "normal" else "-"
        top = "、".join(f"{a}{c}" for a, c in Counter(r["action"] for r in rs).most_common(3))
        ft = f"{s['first_target']}/{s['targeted_multi']}"
        print(f"{order:<10}{s['valid']:>6}{s['agree_rule']:>10}{s['first_action']:>10}{ft:>12}{same:>14}  {top}")
    print("先頭の行動・先頭の相手が並び順に合わせて動くなら、位置の偏りがある。"
          "最も多い行動が並び順で変わらなければ、その行動はモデル自身の好み")


if __name__ == "__main__":
    main()
