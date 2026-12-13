"""とどめの場面で、LLMボスがなぜ通常攻撃をほとんど選ばないのかを、理由を書かせて調べる

■ 目的
  とどめを選ばないのが「計算できない」からか、「計算はできるが選ばない」からかを切り分ける。

■ やり方
  本番実験と同じ3000局面から、とどめの場面（通常攻撃で倒せる相手を狙える局面、171件）だけを取り出し、
  同じ並び順で次の3つを1局面ずつ交互に回す。
    plain  : 本番と同じ。行動だけを返す
    reason : 理由（100字以内）を先に書かせてから行動を返す（llm_experiment.py --reason と同じ）
    probe  : 行動は選ばせず、「いま通常攻撃で倒せる相手は誰か」だけを答えさせる
  probe が正しいのにとどめを選ばなければ「計算はできるが選ばない」、probe も外れれば「計算ができていない」。

■ 回し方（llama.cpp のサーバを先に起動しておく）
  python llm_kill_reason.py --label 4B-Q4                  # 既定：形式 nl、抽象度 raw・calc・facts
  python llm_kill_reason.py --label 9B-Q4 --fmt lines
  python llm_kill_reason.py --dry-run                      # サーバなしでプロンプト例だけ表示
  python llm_kill_reason.py --analyze results/4B-Q4/kill-reason-<日付-時刻>   # 集計だけ

■ 保存先
  results/<label>/kill-reason-<日付-時刻>/
    kill_<形式>-<抽象度>-<やり方>.csv   局面ごとの出力（理由・選んだ行動・倒せる相手・正誤など）
    kill_actions.csv                    条件ごとの行動の内訳
    kill_reasons.csv                    理由に出てくる言葉のまとまりごとの割合
    kill_probe.csv                      「倒せる相手」の質問の正答率
    kill_plain_vs_reason.csv            理由を書かせて選択が変わった割合
    kill_examples.csv                   理由の実例
    meta.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys
import time
import urllib.error
from collections import Counter, defaultdict

import prompt_facts  # noqa: F401  抽象度 "facts" を足す
import prompt_formats as P
import llm_experiment as E
import judge_test as J
import run_log

MODES = ["plain", "reason", "probe"]
ABSTS = ["raw", "disc", "calc", "facts"]
FMTS = ["nl", "lines", "json"]
PROBE_KEY = "倒せる相手"

# 理由に出てくる言葉のまとまり（重なってよい）
REASON_GROUPS = [
    ("倒す・とどめ", r"倒|とどめ|仕留|撃破|戦闘不能|落と"),
    ("全体・まとめて", r"全体|まとめて|全員|複数|一掃|広範囲"),
    ("大ダメージ", r"大ダメージ|ダメージを最大|高いダメージ|大きな?ダメージ|最大ダメージ|威力"),
    ("眠り・毒（妨害）", r"眠|毒|妨害|封"),
    ("バフ・強化への対応", r"バフ|強化|咆哮|攻撃ダウン|解除|増幅"),
    ("自分の回復・浄化", r"自己回復|自分の?HP|回復する|浄化|体力を"),
    ("力をためる", r"力をため|溜め"),
    ("回復役（僧侶）", r"僧侶|回復役"),
    ("HP・数値に触れる", r"HP|\d{2,}"),
]


def kill_states(n: int = 3000):
    """judge_test と同じ3000局面を作り、とどめの場面だけを (通し番号, 局面, とどめの項目) で返す"""
    states = J.collect(n)
    out = []
    for i, o in enumerate(states):
        for it in o["items"]:
            if it["sub"] == "kill":
                out.append((i, o, it))
    return out


def probe_prompt(st, fmt, abst, names):
    nm = P.Names(names)
    sysp = P.system_prompt(nm, reason=False)
    lines = sysp.splitlines()
    lines[-1] = f'今回は行動を選ばない。質問に答え、JSONで {{"{PROBE_KEY}": [名前, ...]}} を返す。いなければ空の一覧にする。'
    sysp = "\n".join(lines)
    user = P.RENDER[fmt](st, nm, abst, "full")
    # 最後の「いま使える行動」の行はそのまま残し、質問を足す
    user += (f"\n\n質問: いま{nm.skill('通常攻撃')}1回で倒せる相手（この攻撃でHPが0になる相手）は誰か。"
             f"狙える相手（{'、'.join(nm.char(t) for t in st['targets'])}）の中から、すべて答える。")
    schema = {"type": "object",
              "properties": {PROBE_KEY: {"type": "array", "maxItems": 4,
                                         "items": {"type": "string", "enum": [nm.char(t) for t in st["targets"]]}}},
              "required": [PROBE_KEY], "additionalProperties": False}
    return {"system": sysp, "user": user, "schema": schema}


def build(st, fmt, abst, mode, names):
    if mode == "probe":
        return probe_prompt(st, fmt, abst, names)
    return P.build_prompt(st, fmt, abst, "full", names, reason=(mode == "reason"))


def classify_choice(ch, it):
    """選んだ行動を4つに分ける"""
    if ch in it["A"] and ch[0] == "通常攻撃":
        return "通常攻撃（倒せる相手）"
    if ch in it["M"]:
        return "通常攻撃（倒せない相手）"
    if ch in it["A"]:
        return "全体攻撃で倒す"
    return "そのほか"


def run(args):
    ks = kill_states(args.n)
    if args.limit:
        ks = ks[:args.limit]
    fmts, absts, modes = E.pick(args.fmt, FMTS), E.pick(args.abst, ABSTS), E.pick(args.modes, MODES)
    names = P.Names(args.names)
    conds = [(f, a, m) for f in fmts for a in absts for m in modes]
    print(f"とどめの場面: {len(ks)}件（純粋な局面 {sum(it['clean'] for _, _, it in ks)}件）／ 条件: {len(conds)}個")
    if args.dry_run:
        i, o, it = ks[0]
        st = E.reorder(o["state"], "shuffle", i)
        for m in modes:
            p = build(st, fmts[0], absts[0], m, args.names)
            print(f"\n######## {fmts[0]}-{absts[0]}-{m} ########")
            if m != "plain":
                print("=== system（出力の指示の行）===")
                print("\n".join(l for l in p["system"].splitlines() if "JSON" in l))
            print("=== user ===\n" + p["user"])
            print("=== schema ===\n" + json.dumps(p["schema"], ensure_ascii=False))
        print("\n倒せる相手:", sorted(t for a, t in it["A"] if a == "通常攻撃"))
        return

    rf = run_log.RunFiles(args.label, prefix="kill-reason-")
    print(f"保存先: {rf.folder}")
    fields = ["label", "condition", "fmt", "abst", "mode", "i", "turn", "clean", "killable", "kill_options",
              "action", "target", "valid", "choice_class", "in_allowed", "reason", "probe_answer",
              "probe_exact", "probe_hit", "probe_false", "rule_action", "rule_target", "available", "targets",
              "sec", "prompt_tokens", "completion_tokens", "output"]
    fhs, ws = {}, {}
    for f, a, m in conds:
        c = f"{f}-{a}-{m}"
        fhs[c] = open(rf.path(f"kill_{c}.csv"), "w", newline="", encoding="utf-8-sig")
        ws[c] = csv.DictWriter(fhs[c], fieldnames=fields)
        ws[c].writeheader()
    t0, done, total, stopped = time.perf_counter(), 0, len(ks) * len(conds), False
    try:
        for n_k, (i, o, it) in enumerate(ks, 1):
            st = E.reorder(o["state"], "shuffle", i)
            killable = sorted(t for a, t in it["A"] if a == "通常攻撃")
            rc = st["rule_choice"]
            for f, a, m in conds:
                c = f"{f}-{a}-{m}"
                mt = 64 if m == "plain" else (256 if m == "reason" else 96)
                try:
                    r = E.query(args.url, build(st, f, a, m, args.names), args.timeout, mt)
                except (urllib.error.URLError, TimeoutError) as e:
                    print(f"サーバに接続できません: {e}")
                    stopped = True
                    break
                row = {"label": args.label, "condition": c, "fmt": f, "abst": a, "mode": m, "i": i + 1,
                       "turn": st["turn"], "clean": it["clean"], "killable": "、".join(killable),
                       "kill_options": J.fmt_opts(it["A"]), "rule_action": rc["action"], "rule_target": rc["target"],
                       "available": "、".join(st["available"]), "targets": "、".join(st["targets"]),
                       "sec": round(r["sec"], 3), "prompt_tokens": r["prompt_tokens"],
                       "completion_tokens": r["completion_tokens"], "output": r["raw"]}
                if m == "probe":
                    ans = sorted({names.to_canonical(x) for x in r["out"].get(PROBE_KEY, []) if isinstance(x, str)})
                    row.update(probe_answer="、".join(ans) or "（いない）", probe_exact=set(ans) == set(killable),
                               probe_hit=bool(set(ans) & set(killable)), probe_false=bool(set(ans) - set(killable)))
                else:
                    action, target = P.parse_output(r["out"], names)
                    valid = E.is_valid(st, action, target)
                    ch = J.normalize(st, action, target)
                    row.update(action=action if valid else "（無効）", target=(target or P.NO_TARGET) if valid else "",
                               valid=valid, choice_class=classify_choice(ch, it), in_allowed=ch in it["A"],
                               reason=r["out"].get("理由", "") if m == "reason" else "")
                ws[c].writerow(row)
                fhs[c].flush()
                done += 1
            if stopped:
                break
            if n_k % 10 == 0 or n_k == len(ks):
                el = time.perf_counter() - t0
                print(f"[{n_k:>3}/{len(ks)}] 経過{el / 60:.1f}分 残り約{el / done * (total - done) / 60:.0f}分")
    finally:
        for fh in fhs.values():
            fh.close()
    rf.write_meta(args, args.url, extra={"conditions": [f"{f}-{a}-{m}" for f, a, m in conds],
                                         "n_kill_states": len(ks),
                                         "minutes": round((time.perf_counter() - t0) / 60, 1)})
    analyze([rf.folder], out=rf.folder)


# ================================================================ 集計
def read_runs(folders):
    rows = defaultdict(list)   # (label, condition) -> rows
    for d in folders:
        for f in sorted(glob.glob(os.path.join(d, "**", "kill_*-*-*.csv"), recursive=True)):
            with open(f, encoding="utf-8-sig") as fh:
                rs = list(csv.DictReader(fh))
            if rs and "mode" in rs[0]:
                rows[(rs[0]["label"], rs[0]["condition"])] += rs
    return rows


def pct(k, n):
    return round(100 * k / n, 1) if n else ""


def analyze(folders, out=None):
    rows = read_runs(folders)
    if not rows:
        raise SystemExit("kill_*.csv が見つからない")
    out = out or run_log.RunFiles("compare", prefix="kill-reason-compare-").folder
    keyf = lambda k: (k[0], k[1].split("-")[0], ABSTS.index(k[1].split("-")[1]), MODES.index(k[1].split("-")[2]))
    keys = sorted(rows, key=keyf)
    classes = ["通常攻撃（倒せる相手）", "通常攻撃（倒せない相手）", "全体攻撃で倒す", "そのほか"]

    # 行動の内訳
    with open(os.path.join(out, "kill_actions.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        acts = sorted({r["action"] for k in keys for r in rows[k] if r["mode"] != "probe"})
        w.writerow(["label", "condition", "scope", "n", *[f"{c}_%" for c in classes], "attack_any_%",
                    "killable_given_attack_%", *[f"act:{a}_%" for a in acts]])
        for k in keys:
            for scope in ("all", "clean"):
                rs = [r for r in rows[k] if r["mode"] != "probe" and (scope == "all" or r["clean"] == "True")]
                if not rs:
                    continue
                n = len(rs)
                cc = Counter(r["choice_class"] for r in rs)
                ac = Counter(r["action"] for r in rs)
                att = cc[classes[0]] + cc[classes[1]]
                w.writerow([*k, scope, n, *[pct(cc[c], n) for c in classes], pct(att, n),
                            pct(cc[classes[0]], att), *[pct(ac[a], n) for a in acts]])

    # 理由の言葉
    with open(os.path.join(out, "kill_reasons.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "condition", "chosen", "n", *[g for g, _ in REASON_GROUPS], "names_killable_%",
                    "avg_len"])
        for k in keys:
            rs = [r for r in rows[k] if r["mode"] == "reason"]
            if not rs:
                continue
            for chosen in ["（全体）"] + sorted({r["action"] for r in rs}):
                sub = rs if chosen == "（全体）" else [r for r in rs if r["action"] == chosen]
                n = len(sub)
                gs = [pct(sum(bool(re.search(p, r["reason"])) for r in sub), n) for _, p in REASON_GROUPS]
                nk = sum(any(t and t in r["reason"] for t in r["killable"].split("、")) for r in sub)
                w.writerow([*k, chosen, n, *gs, pct(nk, n), round(sum(len(r["reason"]) for r in sub) / n, 1)])

    # 「倒せる相手」の質問
    with open(os.path.join(out, "kill_probe.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "condition", "scope", "n", "exact_%", "names_a_killable_%", "names_non_killable_%",
                    "answers_none_%"])
        for k in keys:
            for scope in ("all", "clean"):
                rs = [r for r in rows[k] if r["mode"] == "probe" and (scope == "all" or r["clean"] == "True")]
                if not rs:
                    continue
                n = len(rs)
                w.writerow([*k, scope, n, pct(sum(r["probe_exact"] == "True" for r in rs), n),
                            pct(sum(r["probe_hit"] == "True" for r in rs), n),
                            pct(sum(r["probe_false"] == "True" for r in rs), n),
                            pct(sum(r["probe_answer"] == "（いない）" for r in rs), n)])

    # 理由を書かせて選択が変わったか（同じ局面の plain と reason）
    with open(os.path.join(out, "kill_plain_vs_reason.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "fmt_abst", "n", "same_choice_%", "plain_attack_killable_%", "reason_attack_killable_%",
                    "only_plain_killable", "only_reason_killable"])
        for (lab, cond) in keys:
            f, a, m = cond.split("-")
            if m != "plain" or (lab, f"{f}-{a}-reason") not in rows:
                continue
            p = {r["i"]: r for r in rows[(lab, cond)]}
            q = {r["i"]: r for r in rows[(lab, f"{f}-{a}-reason")]}
            ids = sorted(set(p) & set(q), key=int)
            n = len(ids)
            same = sum((p[i]["action"], p[i]["target"]) == (q[i]["action"], q[i]["target"]) for i in ids)
            kp = [p[i]["choice_class"] == classes[0] for i in ids]
            kq = [q[i]["choice_class"] == classes[0] for i in ids]
            w.writerow([lab, f"{f}-{a}", n, pct(same, n), pct(sum(kp), n), pct(sum(kq), n),
                        sum(x and not y for x, y in zip(kp, kq)), sum(y and not x for x, y in zip(kp, kq))])

    # 理由の実例
    with open(os.path.join(out, "kill_examples.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "condition", "i", "turn", "killable", "action", "target", "choice_class", "reason"])
        for k in keys:
            rs = [r for r in rows[k] if r["mode"] == "reason"]
            other = [r for r in rs if r["choice_class"] != classes[0]][:30]
            good = [r for r in rs if r["choice_class"] == classes[0]][:10]
            for r in other + good:
                w.writerow([*k, r["i"], r["turn"], r["killable"], r["action"], r["target"], r["choice_class"],
                            r["reason"]])
    print(f"集計: {out}")
    for f in ("kill_actions.csv", "kill_reasons.csv", "kill_probe.csv", "kill_plain_vs_reason.csv",
              "kill_examples.csv"):
        print("  " + f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--label", default="model")
    ap.add_argument("--n", type=int, default=3000, help="局面集の大きさ（本番と同じ3000のままにする）")
    ap.add_argument("--fmt", default="nl", help="nl,lines,json のどれか（カンマ区切り）か all")
    ap.add_argument("--abst", default="raw,calc,facts", help="raw,disc,calc,facts のどれか（カンマ区切り）か all")
    ap.add_argument("--modes", default="plain,reason,probe", help="plain,reason,probe のどれか（カンマ区切り）か all")
    ap.add_argument("--names", choices=["generic", "octo", "anon"], default="generic")
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--limit", type=int, default=0, help="試しに先頭の何局面だけ回すか（0=すべて）")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--analyze", nargs="+", metavar="FOLDER", help="実行せず、既存の結果フォルダを集計する")
    args = ap.parse_args()
    if args.analyze:
        analyze(args.analyze)
    else:
        run(args)


if __name__ == "__main__":
    main()
