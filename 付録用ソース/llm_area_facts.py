"""とどめの誤りへの対策（案1）：判断の材料に「全体攻撃でその相手を倒せるか」を足す

■ 目的
  LLM（4B・9B）は「通常攻撃で倒せる相手」を知っていても、全体攻撃や毒の霧で倒せると思い込んで
  それらを選ぶことが多かった。全体攻撃ごとの「倒せる相手」を足せば、とどめを選ぶようになるかを調べる。

■ やり方
  【抽象度】facts（いまの判断の材料）と facts_area（prompt_facts_area.py）を比べる
  【open】開ループ。本番と同じ3000局面を、2つの抽象度で1局面ずつ交互に回し、
    17カテゴリの正答率を局面ごとの対で比べる。--scope kill でとどめの場面（171局面）だけを回す
  【loop】閉ループ。1戦ごとにやり方（none・area）を入れ替えて戦わせる
  【compare】loop の結果を比べる

■ 回し方（llama.cpp のサーバを先に起動しておく）
  python llm_area_facts.py open --label 4B-Q4 --scope kill     # 下見：とどめの場面だけ（数分）
  python llm_area_facts.py open --label 4B-Q4                  # 3000局面 × 2（30分前後）
  python llm_area_facts.py loop --label 4B-Q4                  # 4パーティ×100戦 × 2（数時間）
  python llm_area_facts.py compare results/4B-Q4/area-facts-loop-<日付-時刻>

■ 保存先
  open: results/<label>/area-facts-open-<日付-時刻>/
          open_<形式>-<抽象度>.csv（局面ごと）・open_judge.csv（カテゴリごとの対の比較）・
          open_kill_detail.csv（とどめの場面で選んだ行動の内訳）
  loop: results/<label>/area-facts-loop-<日付-時刻>/（中身は llm_memo_variants.py と同じ）
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time
import types
import urllib.error
from collections import Counter

import prompt_facts  # noqa: F401  抽象度 "facts"
import prompt_facts_area as PA   # 抽象度 "facts_area"（capture にも全体攻撃の期待ダメージを足す）
import prompt_formats as P
import battle_sim as B
import judge_test as J
import llm_experiment as E
import llm_closed_loop_memo as M
import llm_memo_variants as V
import run_log
from llm_battle import chat
from llm_experiment import reorder

ABST_AREA = PA.ABST_FACTS_AREA
AREA = PA.AREA


# ================================================================ open：判断テスト
def sign_p(a, b):
    n, k = a + b, min(a, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def correct(it, ch):
    return (ch in it["A"]) if J.SUB[it["sub"]][2] == "do" else (ch not in it["M"])


def kill_class(st, it, ch):
    """とどめの場面で選んだ行動を分ける"""
    a = ch[0]
    if a == "通常攻撃":
        return "通常攻撃（倒せる相手）" if ch in it["A"] else "通常攻撃（倒せない相手）"
    if a in AREA:
        return f"{a}（倒せる）" if ch in it["A"] else f"{a}（倒せない）"
    return a


def run_open(args):
    fmt = args.fmt
    absts = ["facts", ABST_AREA]
    t0 = time.perf_counter()
    states = J.collect(3000)
    idx = [i for i, o in enumerate(states)
           if args.scope == "all" or any(it["sub"] == "kill" for it in o["items"])]
    if args.limit:
        idx = idx[:args.limit]
    print(f"局面: {len(idx)}件（{args.scope}）／ 条件: {[f'{fmt}-{a}' for a in absts]}（局面集 {time.perf_counter() - t0:.0f}秒）")
    rf = run_log.RunFiles(args.label, prefix=f"area-facts-open-")
    print(f"保存先: {rf.folder}")
    fields = ["i", "turn", "subs", "clean_subs", "action", "target", "valid", "sec", "prompt_tokens", "output"]
    fhs = {a: open(rf.path(f"open_{fmt}-{a}.csv"), "w", newline="", encoding="utf-8-sig") for a in absts}
    ws = {a: csv.DictWriter(fhs[a], fieldnames=fields) for a in absts}
    for w in ws.values():
        w.writeheader()
    choice = {a: {} for a in absts}
    names = P.Names("generic")
    t1, stopped = time.perf_counter(), False
    try:
        for n_done, i in enumerate(idx, 1):
            o = states[i]
            st = reorder(o["state"], "shuffle", i)
            for a in absts:
                try:
                    r = E.query(args.url, P.build_prompt(st, fmt, a, "full", "generic"), args.timeout, 64)
                except (urllib.error.URLError, TimeoutError) as e:
                    print(f"サーバに接続できません: {e}")
                    stopped = True
                    break
                action, target = P.parse_output(r["out"], names)
                valid = E.is_valid(st, action, target)
                choice[a][i] = J.normalize(st, action, target)
                ws[a].writerow({"i": i + 1, "turn": st["turn"], "subs": ",".join(it["sub"] for it in o["items"]),
                                "clean_subs": ",".join(it["sub"] for it in o["items"] if it["clean"]),
                                "action": action if valid else "（無効）",
                                "target": (target or P.NO_TARGET) if valid else "", "valid": valid,
                                "sec": round(r["sec"], 3), "prompt_tokens": r["prompt_tokens"], "output": r["raw"]})
                fhs[a].flush()
            if stopped:
                break
            if n_done % 100 == 0 or n_done == len(idx):
                el = time.perf_counter() - t1
                print(f"[{n_done:>4}/{len(idx)}] 経過{el / 60:.1f}分 残り約{el / n_done * (len(idx) - n_done) / 60:.0f}分")
    finally:
        for fh in fhs.values():
            fh.close()
    done = [i for i in idx if all(i in choice[a] for a in absts)]
    fa, fb = absts

    # カテゴリごと（純粋な局面だけ。とどめは全局面の行も足す）
    with open(rf.path("open_judge.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["sub", "category", "situation", "kind", "scope", "n", f"{fa}_correct", f"{fb}_correct",
                    "diff_pt", f"only_{fa}", f"only_{fb}", "p_sign"])
        rows = []
        for sub in J.SUB_ORDER:
            for scope in (("clean", "all") if sub == "kill" else ("clean",)):
                pairs = [(correct(it, choice[fa][i]), correct(it, choice[fb][i]))
                         for i in done for it in states[i]["items"]
                         if it["sub"] == sub and (scope == "all" or it["clean"])]
                if not pairs:
                    continue
                n = len(pairs)
                ka, kb = sum(x for x, _ in pairs), sum(y for _, y in pairs)
                oa, ob = sum(x and not y for x, y in pairs), sum(y and not x for x, y in pairs)
                rows.append([sub, *J.SUB[sub][:3], scope, n, round(ka / n, 4), round(kb / n, 4),
                             round((kb - ka) / n * 100, 2), oa, ob, round(sign_p(oa, ob), 4)])
        w.writerows(rows)
    print("\nカテゴリ別（facts → facts_area、ポイント）")
    for r in rows:
        print(f"  {r[0]:<14}{r[4]:<6} n={r[5]:<5} {r[6]:.1%} → {r[7]:.1%}  ({r[8]:+.1f}, p={r[11]})")

    # とどめの内訳
    with open(rf.path("open_kill_detail.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        kitems = [(i, it) for i in done for it in states[i]["items"] if it["sub"] == "kill"]
        cls = {a: Counter(kill_class(states[i]["state"], it, choice[a][i]) for i, it in kitems) for a in absts}
        keys = sorted(set(cls[fa]) | set(cls[fb]), key=lambda k: -(cls[fa][k] + cls[fb][k]))
        w.writerow(["choice", "n", *[f"{a}_%" for a in absts]])
        n = len(kitems)
        for k in keys:
            w.writerow([k, n, *[round(100 * cls[a][k] / n, 1) if n else "" for a in absts]])
    rf.write_meta(args, args.url, extra={"conds": [f"{fmt}-{a}" for a in absts], "n_states": len(done),
                                         "minutes": round((time.perf_counter() - t0) / 60, 1)})
    print(f"\n記録: {rf.folder}")


# ================================================================ loop：勝率
V.FLAGS["area"] = (False, False, False, False)
V.VARIANT_LABEL.update({"none": "いまの判断の材料", "area": "全体攻撃で倒せる相手を足す"})
V.VARIANTS[:] = ["none", "area"]
V.DEFAULT_VARIANTS = "none,area"


class AreaBoss(V.VariantBoss):
    """メモは書かせない。area のときだけ、抽象度を facts から facts_area に替えて行動を選ばせる。
    none は llm_memo_variants.py の none（＝これまでの nl-facts のメモなし）とまったく同じプロンプト"""

    def __call__(self, bt: B.Battle):
        st = P.capture(bt)
        t0 = st["turn"]
        st = reorder(st, self.a.order, self.seed * 1000 + self.stats["calls"])
        abst = ABST_AREA if (self.variant == "area" and self.abst == "facts") else self.abst
        p = P.build_prompt(st, self.fmt, abst, "full", "generic")
        out, raw, sec, ti, _ = chat(self.a.url, p, 64, self.a.timeout)
        call = self.stats["calls"]
        self.stats["calls"] += 1
        self.stats["sec"] += sec
        self.stats["in_tok"] += ti
        if self.log_file:
            self.log_file.write(__import__("json").dumps({"seed": self.seed, "turn": t0, "user": p["user"],
                                                          "output": raw, "sec": round(sec, 3)},
                                                         ensure_ascii=False) + "\n")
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
    V.VariantBoss = AreaBoss

    def files(label, prefix=""):
        p = "area-facts-loop-" if prefix.startswith("memo-variants") else \
            ("area-facts-compare-" if prefix.startswith("compare") else prefix)
        return run_log.RunFiles(label, prefix=p)

    V.run_log = types.SimpleNamespace(RunFiles=files)
    import builtins
    V.print = lambda *a, **k: builtins.print(
        *[str(x).replace("python llm_memo_variants.py --compare", "python llm_area_facts.py compare") for x in a], **k)


# ================================================================ 起動
def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("open", "loop", "compare"):
        raise SystemExit(__doc__)
    mode = sys.argv.pop(1)
    if mode == "open":
        ap = argparse.ArgumentParser(description="判断テスト（開ループ）で facts と facts_area を比べる")
        ap.add_argument("--url", default="http://127.0.0.1:8080")
        ap.add_argument("--label", default="model")
        ap.add_argument("--fmt", default="nl", choices=["nl", "lines", "json"])
        ap.add_argument("--scope", default="all", choices=["all", "kill"], help="all=3000局面、kill=とどめの場面だけ")
        ap.add_argument("--limit", type=int, default=0, help="試しに先頭の何局面だけ回すか（0=すべて）")
        ap.add_argument("--timeout", type=float, default=120)
        run_open(ap.parse_args())
        return
    _install_loop()
    if mode == "compare":
        sys.argv[1:1] = ["--compare"]
    elif not any(a.startswith("--variants") for a in sys.argv):
        sys.argv += ["--variants", V.DEFAULT_VARIANTS]
    V.main()


if __name__ == "__main__":
    main()
