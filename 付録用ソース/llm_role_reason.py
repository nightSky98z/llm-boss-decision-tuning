"""とどめの誤りへの対策（案2・案3）：ボスの立場を念押しする／理由を書かせてから行動を選ばせる

■ 目的
  案2：9Bは理由の中で「僧侶を蘇生させる」など、パーティ側の作戦を書くことが多かった。立場の取り違えを減らす。
  案3：理由を先に書かせると、倒せる相手への通常攻撃が増えた。閉ループの勝率も上がるかを確かめる。

■ やり方
  【やり方（--variants）】
    none        : いまの判断の材料（nl-facts）
    role        : 案2。ユーザー側の文の先頭に「あなたはボスで、パーティは敵。パーティの回復・蘇生・道具は
                  あなたには使えない」と念押しする（どの行動がよいかは書かない）
    reason      : 案3。理由（100字以内）を書かせてから行動を返させる
    role_reason : 案2＋案3
  既定は none,role,reason。
  【open】開ループ。既定はとどめの場面（171局面）だけ。--scope all で3000局面
  【loop】閉ループ。1戦ごとにやり方を入れ替えて戦わせる
  【compare】loop の結果を比べる。理由を書かせたやり方では、立場の取り違え・英語・長さも数える

■ 回し方（llama.cpp のサーバを先に起動しておく）
  python llm_role_reason.py show                                         # プロンプトの見本（サーバ不要）
  python llm_role_reason.py open --label 9B-Q4
  python llm_role_reason.py loop --label 9B-Q4                           # 4パーティ×100戦
  python llm_role_reason.py loop --label 4B-Q4 --variants none,reason
  python llm_role_reason.py compare results/9B-Q4/role-reason-loop-<日付-時刻>

■ 保存先
  open:    results/<label>/role-reason-open-<日付-時刻>/
             open_<やり方>.csv（理由を含む）・open_judge.csv・open_kill_detail.csv・open_reasons.csv（理由の中身）
  loop:    results/<label>/role-reason-loop-<日付-時刻>/（llm_memo_variants.py と同じ。理由は calls.jsonl に残る）
  compare: results/compare/role-reason-compare-<日付-時刻>/
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
import sys
import time
import types
import urllib.error
from collections import Counter, defaultdict

import prompt_facts  # noqa: F401  抽象度 "facts"
import prompt_formats as P
import battle_sim as B
import judge_test as J
import llm_experiment as E
import llm_closed_loop_memo as M
import llm_memo_variants as V
import run_log
from llm_battle import chat
from llm_experiment import reorder

VARIANTS = ["none", "role", "reason", "role_reason"]
DEFAULT_LOOP = "none,role,reason"
DEFAULT_OPEN = "none,role,reason,role_reason"
LABEL = {"none": "いまの判断の材料", "role": "案2：ボスの立場を念押し", "reason": "案3：理由を書かせる",
         "role_reason": "案2＋案3"}
REASON_TOKENS = 256

# 理由の中身を数える言葉（llm_kill_reason.py の分析と同じ）
PARTY_SIDE = r"(蘇生|蘇ら|全体回復薬|回復薬|浄化薬|魔法の聖水)[^。]*(使|させ|最優先|指示)"
KILL_WORDS = r"倒|即死|とどめ|仕留|撃破"


def role_text(nm: P.Names) -> str:
    heroes = "・".join(nm.char(h) for h in ["騎士", "アサシン", "魔法使い", "僧侶"])
    return (f"（立場の確認）あなたはボスで、{heroes}のパーティと戦っている。パーティはあなたの敵である。"
            f"あなたが選べるのは、最後にある「いま使える行動」のボスの行動だけで、"
            f"パーティの回復・蘇生・道具はあなたには使えない。\n")


def uses_role(v):
    return v in ("role", "role_reason")


def uses_reason(v):
    return v in ("reason", "role_reason")


def build(st, fmt, abst, variant, names="generic"):
    p = P.build_prompt(st, fmt, abst, "full", names, reason=uses_reason(variant))
    if uses_role(variant):
        p["user"] = role_text(P.Names(names)) + p["user"]
    return p


def max_tokens(variant):
    return REASON_TOKENS if uses_reason(variant) else 64


def sign_p(a, b):
    n, k = a + b, min(a, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def correct(it, ch):
    return (ch in it["A"]) if J.SUB[it["sub"]][2] == "do" else (ch not in it["M"])


def is_english(reason: str) -> bool:
    """英字が半分を超える理由を英語とみなす（「HPが…」のように英字で始まる日本語は数えない）"""
    s = re.sub(r"\s", "", reason)
    return bool(s) and len(re.findall(r"[A-Za-z]", s)) > 0.5 * len(s)


def reason_flags(reason: str, killable: list) -> dict:
    return {"party_side": bool(re.search(PARTY_SIDE, reason)),
            "english": is_english(reason),
            "kill_intent": bool(re.search(KILL_WORDS, reason)) and any(t and t in reason for t in killable)}


# ================================================================ show
def show():
    states = J.collect(3000)
    i, o = next((i, o) for i, o in enumerate(states) if any(it["sub"] == "kill" for it in o["items"]))
    st = reorder(o["state"], "shuffle", i)
    for v in VARIANTS:
        p = build(st, "nl", "facts", v)
        print(f"\n######## {v}（{LABEL[v]}）########")
        if uses_reason(v):
            print("--- system の出力の指示 ---\n" + "\n".join(l for l in p["system"].splitlines() if "JSON" in l))
        print("--- user ---\n" + p["user"])


# ================================================================ open：判断テスト
def run_open(args):
    variants = E.pick(args.variants, VARIANTS)
    if "none" not in variants:
        variants = ["none"] + variants
    fmt, abst = args.fmt, args.abst
    t0 = time.perf_counter()
    states = J.collect(3000)
    idx = [i for i, o in enumerate(states) if args.scope == "all" or any(it["sub"] == "kill" for it in o["items"])]
    if args.limit:
        idx = idx[:args.limit]
    rf = run_log.RunFiles(args.label, prefix="role-reason-open-")
    print(f"局面: {len(idx)}件（{args.scope}）／ やり方: {variants}（{fmt}-{abst}）\n保存先: {rf.folder}")
    names = P.Names("generic")
    fields = ["i", "turn", "subs", "clean_subs", "killable", "action", "target", "valid", "reason",
              "party_side", "english", "kill_intent", "sec", "prompt_tokens", "completion_tokens", "output"]
    fhs = {v: open(rf.path(f"open_{v}.csv"), "w", newline="", encoding="utf-8-sig") for v in variants}
    ws = {v: csv.DictWriter(fhs[v], fieldnames=fields) for v in variants}
    for w in ws.values():
        w.writeheader()
    choice, reasons = {v: {} for v in variants}, {v: {} for v in variants}
    t1, stopped = time.perf_counter(), False
    try:
        for n_done, i in enumerate(idx, 1):
            o = states[i]
            st = reorder(o["state"], "shuffle", i)
            killable = sorted({t for it in o["items"] if it["sub"] == "kill" for a, t in it["A"] if a == "通常攻撃"})
            for v in variants:
                try:
                    r = E.query(args.url, build(st, fmt, abst, v), args.timeout, max_tokens(v))
                except (urllib.error.URLError, TimeoutError) as e:
                    print(f"サーバに接続できません: {e}")
                    stopped = True
                    break
                action, target = P.parse_output(r["out"], names)
                valid = E.is_valid(st, action, target)
                choice[v][i] = J.normalize(st, action, target)
                reason = r["out"].get("理由", "") if uses_reason(v) else ""
                fl = reason_flags(reason, killable) if uses_reason(v) else {}
                reasons[v][i] = (reason, fl)
                ws[v].writerow({"i": i + 1, "turn": st["turn"], "subs": ",".join(it["sub"] for it in o["items"]),
                                "clean_subs": ",".join(it["sub"] for it in o["items"] if it["clean"]),
                                "killable": "、".join(killable), "action": action if valid else "（無効）",
                                "target": (target or P.NO_TARGET) if valid else "", "valid": valid,
                                "reason": reason, **fl, "sec": round(r["sec"], 3),
                                "prompt_tokens": r["prompt_tokens"], "completion_tokens": r["completion_tokens"],
                                "output": r["raw"]})
                fhs[v].flush()
            if stopped:
                break
            if n_done % 20 == 0 or n_done == len(idx):
                el = time.perf_counter() - t1
                print(f"[{n_done:>4}/{len(idx)}] 経過{el / 60:.1f}分 残り約{el / n_done * (len(idx) - n_done) / 60:.0f}分")
    finally:
        for fh in fhs.values():
            fh.close()
    done = [i for i in idx if all(i in choice[v] for v in variants)]

    with open(rf.path("open_judge.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "against", "sub", "category", "situation", "kind", "scope", "n", "none_correct",
                    "variant_correct", "diff_pt", "only_none", "only_variant", "p_sign"])
        for v in variants[1:]:
            for sub in J.SUB_ORDER:
                for scope in (("all", "clean") if sub == "kill" else ("clean",)):
                    pairs = [(correct(it, choice["none"][i]), correct(it, choice[v][i]))
                             for i in done for it in states[i]["items"]
                             if it["sub"] == sub and (scope == "all" or it["clean"])]
                    if not pairs:
                        continue
                    n = len(pairs)
                    ka, kb = sum(x for x, _ in pairs), sum(y for _, y in pairs)
                    oa, ob = sum(x and not y for x, y in pairs), sum(y and not x for x, y in pairs)
                    w.writerow([v, "none", sub, *J.SUB[sub][:3], scope, n, round(ka / n, 4), round(kb / n, 4),
                                round((kb - ka) / n * 100, 2), oa, ob, round(sign_p(oa, ob), 4)])
                    if sub == "kill" and scope == "all":
                        print(f"  とどめ（全局面 {n}）: none {ka / n:.1%} → {v} {kb / n:.1%}（p={sign_p(oa, ob):.4f}）")

    with open(rf.path("open_kill_detail.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        kitems = [(i, it) for i in done for it in states[i]["items"] if it["sub"] == "kill"]
        n = len(kitems)

        def cls(it, ch):
            if ch[0] == "通常攻撃":
                return "通常攻撃（倒せる相手）" if ch in it["A"] else "通常攻撃（倒せない相手）"
            if ch[0] in ("なぎ払い", "炎のブレス", "冷気のブレス"):
                return f"{ch[0]}（倒せる）" if ch in it["A"] else f"{ch[0]}（倒せない）"
            return ch[0]
        cc = {v: Counter(cls(it, choice[v][i]) for i, it in kitems) for v in variants}
        keys = sorted(set().union(*cc.values()), key=lambda k: -sum(c[k] for c in cc.values()))
        w.writerow(["choice", "n", *variants])
        for k in keys:
            w.writerow([k, n, *[round(100 * cc[v][k] / n, 1) if n else "" for v in variants]])

    with open(rf.path("open_reasons.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "n", "party_side_%", "english_%", "kill_intent_%", "avg_len"])
        for v in variants:
            if not uses_reason(v):
                continue
            rs = [reasons[v][i] for i in done]
            n = len(rs)
            w.writerow([v, n, *[round(100 * sum(f[k] for _, f in rs) / n, 1) for k in
                                ("party_side", "english", "kill_intent")],
                        round(sum(len(r) for r, _ in rs) / n, 1)])
    rf.write_meta(args, args.url, extra={"variants": variants, "cond": f"{fmt}-{abst}", "n_states": len(done),
                                         "role_text": role_text(names),
                                         "minutes": round((time.perf_counter() - t0) / 60, 1)})
    print(f"\n記録: {rf.folder}")


# ================================================================ loop：勝率
for _v in VARIANTS[1:]:
    V.FLAGS[_v] = (False, False, False, False)
V.VARIANT_LABEL.update(LABEL)
V.VARIANTS[:] = VARIANTS
V.DEFAULT_VARIANTS = DEFAULT_LOOP


class RoleReasonBoss(V.VariantBoss):
    """メモは書かせない。やり方ごとに、念押しの文と理由の欄だけを変えて行動を選ばせる。
    none は llm_memo_variants.py の none（＝これまでの nl-facts のメモなし）とまったく同じプロンプト"""

    def __call__(self, bt: B.Battle):
        st = P.capture(bt)
        t0 = st["turn"]
        st = reorder(st, self.a.order, self.seed * 1000 + self.stats["calls"])
        p = build(st, self.fmt, self.abst, self.variant)
        out, raw, sec, ti, to = chat(self.a.url, p, max_tokens(self.variant), self.a.timeout)
        call = self.stats["calls"]
        self.stats["calls"] += 1
        self.stats["sec"] += sec
        self.stats["in_tok"] += ti
        if self.log_file:
            self.log_file.write(json.dumps({"seed": self.seed, "turn": t0, "user": p["user"], "output": raw,
                                            "reason": out.get("理由", "") if uses_reason(self.variant) else "",
                                            "sec": round(sec, 3), "out_tok": to}, ensure_ascii=False) + "\n")
        action, target = P.parse_output(out, self.names)
        ok = action in st["available"] and (target in st["targets"] if action in P.TARGETED else target is None)
        if not ok:
            self.stats["invalid"] += 1
            action, target = B.boss_random(bt)
        if self.dec:
            self.dec.writerow(M.decision_row(bt, self.seed, self.party, self.cond, self.variant, call, None,
                                             action, target))
        if self.a.verbose:
            r = out.get("理由", "") if uses_reason(self.variant) else ""
            print(f"  [{self.variant}] T{t0} ボス→{action}" + (f"（{target}）" if target else "")
                  + (f"  理由: {r}" if r else ""))
        return action, target


def _install_loop():
    V.VariantBoss = RoleReasonBoss

    def files(label, prefix=""):
        p = "role-reason-loop-" if prefix.startswith("memo-variants") else \
            ("role-reason-compare-" if prefix.startswith("compare") else prefix)
        return run_log.RunFiles(label, prefix=p)

    V.run_log = types.SimpleNamespace(RunFiles=files)
    import builtins
    V.print = lambda *a, **k: builtins.print(
        *[str(x).replace("python llm_memo_variants.py --compare", "python llm_role_reason.py compare") for x in a], **k)


def compare_reasons(folders):
    """理由を書かせたやり方の calls.jsonl から、立場の取り違え・英語・長さを数える（compare に足す表）"""
    stat = defaultdict(lambda: [0, 0, 0, 0, 0.0, 0.0])   # (variant, party) -> n, party_side, english, len, sec, tok
    for fo in folders:
        for p in glob.glob(os.path.join(fo, "loop_*.calls.jsonl")):
            m = re.match(r"loop_(\w+?)_.*-(none|role|reason|role_reason)-shuf\.calls\.jsonl$", os.path.basename(p))
            if not m:
                continue
            party, v = m.group(1), m.group(2)
            for line in open(p, encoding="utf-8"):
                d = json.loads(line)
                s = stat[(v, party)]
                r = d.get("reason", "")
                s[0] += 1
                s[1] += bool(re.search(PARTY_SIDE, r))
                s[2] += is_english(r)
                s[3] += len(r)
                s[4] += d.get("sec", 0)
                s[5] += d.get("out_tok", 0)
    if not stat:
        return
    out = sorted(glob.glob(os.path.join("results", "compare", "role-reason-compare-*")))[-1]
    with open(os.path.join(out, "compare_reasons.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "party", "calls", "party_side_%", "english_%", "avg_reason_len", "sec_per_call",
                    "out_tokens_per_call"])
        for (v, party), (n, ps, en, ln, sec, tok) in sorted(stat.items(), key=lambda x: (VARIANTS.index(x[0][0]),
                                                                                          x[0][1])):
            w.writerow([v, party, n, round(100 * ps / n, 1), round(100 * en / n, 1), round(ln / n, 1),
                        round(sec / n, 2), round(tok / n, 1)])
    print(f"  compare_reasons.csv（理由の中身・1回あたりの時間）: {out}")


# ================================================================ 起動
def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("show", "open", "loop", "compare"):
        raise SystemExit(__doc__)
    mode = sys.argv.pop(1)
    if mode == "show":
        return show()
    if mode == "open":
        ap = argparse.ArgumentParser(description="判断テスト（開ループ）で、やり方ごとに none と比べる")
        ap.add_argument("--url", default="http://127.0.0.1:8080")
        ap.add_argument("--label", default="model")
        ap.add_argument("--variants", default=DEFAULT_OPEN, help=f"{'・'.join(VARIANTS)} からカンマ区切りで")
        ap.add_argument("--fmt", default="nl", choices=["nl", "lines", "json"])
        ap.add_argument("--abst", default="facts", choices=["raw", "disc", "calc", "facts"])
        ap.add_argument("--scope", default="kill", choices=["kill", "all"], help="kill=とどめの場面171、all=3000局面")
        ap.add_argument("--limit", type=int, default=0, help="試しに先頭の何局面だけ回すか（0=すべて）")
        ap.add_argument("--timeout", type=float, default=180)
        return run_open(ap.parse_args())
    _install_loop()
    if mode == "compare":
        folders = sys.argv[1:]
        sys.argv[1:1] = ["--compare"]
        V.main()
        compare_reasons(folders)
        return
    if not any(a.startswith("--variants") for a in sys.argv):
        sys.argv += ["--variants", V.DEFAULT_VARIANTS]
    if not any(a.startswith("--timeout") for a in sys.argv):
        sys.argv += ["--timeout", "180"]
    V.main()


if __name__ == "__main__":
    main()
