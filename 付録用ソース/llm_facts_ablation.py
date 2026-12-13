"""項目の除去実験：判断の材料を1項目ずつ外して、どの項目が効いているかを調べる

■ 目的
  判断の材料（prompt_facts.py の14項目）を足すと一致率と勝率が上がったが、どの項目が効いたのかは分からない。
  項目を1つずつ外したプロンプトで回し、判断の材料すべてと同じ局面・同じシードどうしで比べる。

■ やり方
  【やり方（variant）】
    none         : 判断の材料すべて（これまでの「判断の材料あり」と同じプロンプト）
    minus_<項目> : その項目だけを外す（項目は prompt_facts_ablate.py の13個。異常状態と自己浄化は1つにまとめた）
    nofacts      : 判断の材料をすべて外す（＝計算済み）
  【open】開ループ。3000局面を、やり方ごとに1局面ずつ交互に回す。一致率とカテゴリごとの正答率を none と対で比べる
  【loop】閉ループ。1戦ごとにやり方を入れ替えて戦わせる（4パーティ×100戦）。open で効いていそうな項目に絞る
  【compare】loop の結果を比べる

■ 回し方（llama.cpp のサーバを先に起動しておく）
  python prompt_facts_ablate.py kill                               # プロンプトの見本（サーバ不要）
  python llm_facts_ablation.py open --label 4B-Q4                  # 3000局面 × 15のやり方（4Bで4時間前後）
  python llm_facts_ablation.py open --label 4B-Q4 --resume results/4B-Q4/facts-ablation-open-<日付-時刻>
  python llm_facts_ablation.py loop --label 4B-Q4 --variants none,nofacts,minus_kill,minus_ail
  python llm_facts_ablation.py compare results/4B-Q4/facts-ablation-loop-<日付-時刻>

■ 保存先
  open: results/<label>/facts-ablation-open-<日付-時刻>/
          open_<やり方>.csv（局面ごと）・open_summary.csv（やり方ごとの一致率・7カテゴリの正答率・プロンプトの長さ）・
          open_judge.csv（カテゴリごとの none との対の比較）
  loop: results/<label>/facts-ablation-loop-<日付-時刻>/（中身は llm_memo_variants.py と同じ）
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import types
import urllib.error

import prompt_facts  # noqa: F401  抽象度 "facts"
import prompt_facts_ablate as A   # 抽象度 "facts_minus_<項目>"
import prompt_formats as P
import battle_sim as B
import judge_test as J
import llm_experiment as E
import llm_closed_loop_memo as M
import llm_memo_variants as V
import run_log
from llm_battle import chat
from llm_experiment import reorder

VARIANTS = ["none"] + [f"minus_{i}" for i in A.ITEM_IDS] + ["nofacts"]
LABEL = {"none": "判断の材料すべて", "nofacts": "判断の材料なし（計算済み）",
         **{f"minus_{i}": f"−{A.ITEM_LABEL[i]}" for i in A.ITEM_IDS}}
# 判断テストの再検証（ルール型v2）で、勝率に効くと確かめた7カテゴリ
VERIFIED = ["kill", "taunt", "sleep_waste", "heal_go", "cleanse_go", "nuke", "dispel_go"]


def abst_for(variant: str, base_abst: str = "facts") -> str:
    if variant == "none":
        return base_abst
    if variant == "nofacts":
        return "calc"
    return A.abst_name(variant[len("minus_"):])


def sign_p(a, b):
    n, k = a + b, min(a, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def correct(it, ch):
    return (ch in it["A"]) if J.SUB[it["sub"]][2] == "do" else (ch not in it["M"])


# ================================================================ open：判断テスト
FIELDS = ["i", "turn", "action", "target", "valid", "agree", "sec", "prompt_tokens", "output"]


def run_open(args):
    variants = E.pick(args.variants, VARIANTS)
    if "none" not in variants:
        variants = ["none"] + variants
    t0 = time.perf_counter()
    states = J.collect(3000)
    idx = list(range(len(states)))
    if args.limit:
        idx = idx[:args.limit]
    names = P.Names("generic")

    if args.resume:
        folder = args.resume
        print(f"続きから: {folder}")
    else:
        folder = run_log.RunFiles(args.label, prefix="facts-ablation-open-").folder
        print(f"保存先: {folder}")
    choice = {v: {} for v in variants}
    toks = {v: {} for v in variants}
    fhs, ws = {}, {}
    for v in variants:
        p = os.path.join(folder, f"open_{v}.csv")
        if args.resume and os.path.exists(p):
            for r in csv.DictReader(open(p, encoding="utf-8-sig")):
                i = int(r["i"]) - 1
                st = reorder(states[i]["state"], "shuffle", i)
                a = r["action"] if r["action"] != "（無効）" else ""
                t = r["target"] if r["target"] not in ("", P.NO_TARGET) else None
                choice[v][i] = J.normalize(st, a, t)
                toks[v][i] = int(r["prompt_tokens"] or 0)
            fhs[v] = open(p, "a", newline="", encoding="utf-8-sig")
            ws[v] = csv.DictWriter(fhs[v], fieldnames=FIELDS)
        else:
            fhs[v] = open(p, "w", newline="", encoding="utf-8-sig")
            ws[v] = csv.DictWriter(fhs[v], fieldnames=FIELDS)
            ws[v].writeheader()
    todo = [i for i in idx if not all(i in choice[v] for v in variants)]
    print(f"局面: {len(idx)}件（残り {len(todo)}件）／ やり方: {len(variants)}個（nl-{{facts ほか}}）")

    t1, stopped = time.perf_counter(), False
    try:
        for n_done, i in enumerate(todo, 1):
            st = reorder(states[i]["state"], "shuffle", i)
            rc = st["rule_choice"]
            rule = J.normalize(st, rc["action"], rc["target"])
            for v in variants:
                if i in choice[v]:
                    continue
                try:
                    r = E.query(args.url, P.build_prompt(st, args.fmt, abst_for(v), "full", "generic"),
                                args.timeout, 64)
                except (urllib.error.URLError, TimeoutError) as e:
                    print(f"サーバに接続できません: {e}\n続きから回すとき: --resume {folder}")
                    stopped = True
                    break
                action, target = P.parse_output(r["out"], names)
                valid = E.is_valid(st, action, target)
                ch = J.normalize(st, action, target)
                choice[v][i] = ch
                toks[v][i] = r["prompt_tokens"]
                ws[v].writerow({"i": i + 1, "turn": st["turn"], "action": action if valid else "（無効）",
                                "target": (target or P.NO_TARGET) if valid else "", "valid": valid,
                                "agree": ch == rule, "sec": round(r["sec"], 3),
                                "prompt_tokens": r["prompt_tokens"], "output": r["raw"]})
            if stopped:
                break
            if n_done % 50 == 0 or n_done == len(todo):
                for fh in fhs.values():
                    fh.flush()
                el = time.perf_counter() - t1
                print(f"[{n_done:>4}/{len(todo)}] 経過{el / 60:.1f}分 残り約{el / n_done * (len(todo) - n_done) / 60:.0f}分")
    finally:
        for fh in fhs.values():
            fh.close()

    done = [i for i in idx if all(i in choice[v] for v in variants)]
    analyze(states, done, variants, choice, toks, folder)
    meta = {"command": "llm_facts_ablation.py open " + " ".join(sys.argv[1:]), "args": vars(args),
            "variants": variants, "n_states": len(done), "minutes_this_run": round((time.perf_counter() - t0) / 60, 1),
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "server": E.server_info(args.url)
            if hasattr(E, "server_info") else None}
    with open(os.path.join(folder, "meta.json" if not args.resume else "meta_resume.json"), "w",
              encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1, default=str)
    print(f"\n記録: {folder}")


def analyze(states, done, variants, choice, toks, folder):
    rules = {}
    for i in done:
        st = reorder(states[i]["state"], "shuffle", i)
        rc = st["rule_choice"]
        rules[i] = J.normalize(st, rc["action"], rc["target"])
    ver_items = [(i, it) for i in done for it in states[i]["items"] if it["clean"] and it["sub"] in VERIFIED]

    with open(os.path.join(folder, "open_summary.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "label", "n", "agree", "agree_diff_pt", "agree_only_none", "agree_only_variant",
                    "agree_p", "verified7_n", "verified7_correct", "verified7_diff_pt", "verified7_only_none",
                    "verified7_only_variant", "verified7_p", "prompt_tokens", "prompt_tokens_diff"])
        base_ag = [choice["none"][i] == rules[i] for i in done]
        base_vc = [correct(it, choice["none"][i]) for i, it in ver_items]
        base_tok = sum(toks["none"][i] for i in done) / max(1, len(done))
        print(f"\n{'やり方':<34}{'一致率':>8}{'差':>7}{'p':>8}   {'確かめた7カテゴリ':>10}{'差':>7}{'p':>8}")
        for v in variants:
            ag = [choice[v][i] == rules[i] for i in done]
            vc = [correct(it, choice[v][i]) for i, it in ver_items]
            n, m = len(done), len(ver_items)
            oa, ob = sum(x and not y for x, y in zip(base_ag, ag)), sum(y and not x for x, y in zip(base_ag, ag))
            ca, cb = sum(x and not y for x, y in zip(base_vc, vc)), sum(y and not x for x, y in zip(base_vc, vc))
            tok = sum(toks[v][i] for i in done) / max(1, n)
            row = [v, LABEL[v], n, round(sum(ag) / n, 4), round((sum(ag) - sum(base_ag)) / n * 100, 2), oa, ob,
                   round(sign_p(oa, ob), 4), m, round(sum(vc) / m, 4) if m else "",
                   round((sum(vc) - sum(base_vc)) / m * 100, 2) if m else "", ca, cb, round(sign_p(ca, cb), 4),
                   round(tok, 1), round(tok - base_tok, 1)]
            w.writerow(row)
            print(f"{LABEL[v]:<30}{row[3]:>8.1%}{row[4]:>+7.1f}{row[7]:>8.4f}   {row[9]:>10.1%}{row[10]:>+7.1f}{row[13]:>8.4f}")

    with open(os.path.join(folder, "open_judge.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "label", "sub", "category", "situation", "kind", "verified", "n", "none_correct",
                    "variant_correct", "diff_pt", "only_none", "only_variant", "p_sign"])
        for v in variants[1:]:
            for sub in J.SUB_ORDER:
                pairs = [(correct(it, choice["none"][i]), correct(it, choice[v][i]))
                         for i in done for it in states[i]["items"] if it["sub"] == sub and it["clean"]]
                if not pairs:
                    continue
                n = len(pairs)
                ka, kb = sum(x for x, _ in pairs), sum(y for _, y in pairs)
                oa, ob = sum(x and not y for x, y in pairs), sum(y and not x for x, y in pairs)
                w.writerow([v, LABEL[v], sub, *J.SUB[sub][:3], sub in VERIFIED, n, round(ka / n, 4),
                            round(kb / n, 4), round((kb - ka) / n * 100, 2), oa, ob, round(sign_p(oa, ob), 4)])


# ================================================================ loop：勝率
for _v in VARIANTS[1:]:
    V.FLAGS[_v] = (False, False, False, False)
V.VARIANT_LABEL.update(LABEL)
V.VARIANTS[:] = VARIANTS
V.DEFAULT_VARIANTS = "none,nofacts"


class AblateBoss(V.VariantBoss):
    """メモは書かせない。やり方ごとに、判断の材料の項目だけを変えて行動を選ばせる。
    none は llm_memo_variants.py の none（＝これまでの nl-facts のメモなし）とまったく同じプロンプト"""

    def __call__(self, bt: B.Battle):
        st = P.capture(bt)
        t0 = st["turn"]
        st = reorder(st, self.a.order, self.seed * 1000 + self.stats["calls"])
        abst = abst_for(self.variant, self.abst) if self.abst == "facts" else self.abst
        p = P.build_prompt(st, self.fmt, abst, "full", "generic")
        out, raw, sec, ti, _ = chat(self.a.url, p, 64, self.a.timeout)
        call = self.stats["calls"]
        self.stats["calls"] += 1
        self.stats["sec"] += sec
        self.stats["in_tok"] += ti
        if self.log_file:
            self.log_file.write(json.dumps({"seed": self.seed, "turn": t0, "user": p["user"], "output": raw,
                                            "sec": round(sec, 3)}, ensure_ascii=False) + "\n")
        action, target = P.parse_output(out, self.names)
        ok = action in st["available"] and (target in st["targets"] if action in P.TARGETED else target is None)
        if not ok:
            self.stats["invalid"] += 1
            action, target = B.boss_random(bt)
        if self.dec:
            self.dec.writerow(M.decision_row(bt, self.seed, self.party, self.cond, self.variant, call, None,
                                             action, target))
        if self.a.verbose:
            print(f"  [{self.variant}] T{t0} ボス→{action}" + (f"（{target}）" if target else ""))
        return action, target


def _install_loop():
    V.VariantBoss = AblateBoss

    def files(label, prefix=""):
        p = "facts-ablation-loop-" if prefix.startswith("memo-variants") else \
            ("facts-ablation-compare-" if prefix.startswith("compare") else prefix)
        return run_log.RunFiles(label, prefix=p)

    V.run_log = types.SimpleNamespace(RunFiles=files)
    import builtins
    V.print = lambda *a, **k: builtins.print(
        *[str(x).replace("python llm_memo_variants.py --compare", "python llm_facts_ablation.py compare") for x in a],
        **k)


# ================================================================ 起動
def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("open", "loop", "compare"):
        raise SystemExit(__doc__)
    mode = sys.argv.pop(1)
    if mode == "open":
        ap = argparse.ArgumentParser(description="判断テスト（開ループ）で、項目を1つずつ外したやり方を none と比べる")
        ap.add_argument("--url", default="http://127.0.0.1:8080")
        ap.add_argument("--label", default="model")
        ap.add_argument("--variants", default="all", help="all、または none,minus_kill,... のようにカンマ区切り")
        ap.add_argument("--fmt", default="nl", choices=["nl", "lines", "json"])
        ap.add_argument("--limit", type=int, default=0, help="試しに先頭の何局面だけ回すか（0=3000すべて）")
        ap.add_argument("--resume", default="", help="止まった open のフォルダ。終わっていない局面だけ回す")
        ap.add_argument("--timeout", type=float, default=120)
        return run_open(ap.parse_args())
    _install_loop()
    if mode == "compare":
        sys.argv[1:1] = ["--compare"]
    elif not any(a.startswith("--variants") for a in sys.argv):
        sys.argv += ["--variants", V.DEFAULT_VARIANTS]
    V.main()


if __name__ == "__main__":
    main()
