"""自己管理を押しのけないメモの渡し方（2回目）：再現の確認と「控える行動」の欄の直し方

■ 目的
  1回目（シード0～99）で、3つの欄＋効く場面では出さない（form3_gate）がメモなしを上回った（+5.75、p=0.056）。
  これを別のシード（100～199）で確かめる。あわせて、通常攻撃が増えた原因と分かった「控える行動」の欄
  （眠りの息を「全員起きているので効かない」と読み違える）を直す。

■ やり方
  llm_memo_guard.py のボス（メモを出さない仕組み・判断ごとの記録）を使い、メモの欄だけを変える。
  【やり方】
    none          : メモなし（基準）
    form3_gate    : 1回目と同じ（再現）
    form2_gate    : 「控える行動」の欄を外した2つの欄
    form3fix_gate : 3つの欄のまま、書き方の説明に2つ足す（眠りの息が効かないのは眠っている相手と
                    眠り耐性中の相手だけ／クールタイムの残りのように次のターンで変わる状態は書かない）
  GATE は1回目と同じ5場面。既定は4つすべて。

■ 回し方
  python llm_memo_guard2.py --label 4B-Q4 --parties balanced --n 1 --verbose   # 中身を見る
  python llm_memo_guard2.py --label 4B-Q4 --parties balanced,buff              # 4パーティを2回に分けて（約6～7時間）
  python llm_memo_guard2.py --label 4B-Q4 --parties debuff,switch
  python llm_memo_guard2.py --compare <memo-guard2 のフォルダ> ... [<memo-guard のフォルダ> ...]
  （1回目のフォルダも渡すと、form3_gate と none をシード0～199の200組でも比べる）

■ 保存先
  results/<label>/memo-guard2-<日付-時刻>/（llm_memo_guard.py と同じファイル）
  --compare のときは results/compare/compare-<日付-時刻>/ に、compare_*.csv・compare_guard.csv に加えて次を作る
    compare_guard2_pairs.csv   同じシードの勝敗の差（シードの範囲ごと。95%区間とp値）
    compare_guard2_fields.csv  メモの欄に何が書かれたか（回復・浄化、眠りの息、読み違い、すぐ古くなる状態）
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
import types
from collections import defaultdict

import prompt_formats as P
import run_log
import llm_closed_loop_memo as M
import llm_memo_variants as V
import llm_memo_guard as G
from llm_battle import chat

FIELDS = {
    "form3": [("パーティの傾向", 80), ("自分の管理", 80), ("控える行動", 60)],
    "form2": [("パーティの傾向", 80), ("自分の管理", 80)],
    "form3fix": [("パーティの傾向", 80), ("自分の管理", 80), ("控える行動", 60)],
}
VARIANT_FORM = {"form3_gate": "form3", "form2_gate": "form2", "form3fix_gate": "form3fix"}
DEFAULT = "none,form3_gate,form2_gate,form3fix_gate"
DEFAULT_START = 100
MEMO_TOKENS = 400

LABELS = {"none": "メモなし", "form3_gate": "3つの欄＋効く場面では出さない（再現）",
          "form2_gate": "2つの欄（控える行動なし）＋出さない",
          "form3fix_gate": "3つの欄・控える行動の説明を直す＋出さない"}


# ================================================================ メモの欄
def form_system(nm: P.Names, form: str) -> str:
    """llm_memo_guard.form3_system と同じ書き方。form2 は控える行動の欄を外し、form3fix は説明を2つ足す"""
    base = P.memo_system(nm)
    head, _, _ = base.partition("# 出力")
    fields = FIELDS[form]
    head = head.replace("パーティの戦い方の傾向と、ボスとしての対策を考えてください。"
                        "対策は、これからの行動選択でそのまま使います。",
                        f"決まった{len(fields)}つの欄を埋めて、ボスとしてのメモを作ってください。"
                        "メモは、これからの行動選択でそのまま使います。")
    s = nm.skill
    lines = ["- パーティの傾向：誰がどんな行動をよく使うか、どんな順番や組み合わせで動くか。",
             f"- 自分の管理（必ず書く）：自分のHPや異常状態がどうなったら{s('自己回復')}・{s('自己浄化')}を使うかを、"
             "「〜のときは〜を使う」の形で書く。"]
    if form == "form3":
        lines.append("- 控える行動：効果がない、または無駄になりやすい行動と、そのときの状態。")
    elif form == "form3fix":
        lines.append("- 控える行動：効果がない、または無駄になりやすい行動と、そのときの状態。"
                     f"{s('眠りの息')}は起きている相手を眠らせる行動で、効かないのは眠っている相手と眠り耐性中の相手だけ。"
                     "クールタイムの残りのように、次のターンで変わる状態は書かない。")
    return (head + "# 出力\n"
            "JSONで " + "{" + ", ".join(f'"{k}": （{n}字以内）' for k, n in fields) + "} を返す。各欄に書くこと：\n"
            + "\n".join(lines))


def form_schema(form):
    props = {k: {"type": "string", "maxLength": n} for k, n in FIELDS[form]}
    props["自分の管理"]["minLength"] = 5
    return {"type": "object", "properties": props, "required": [k for k, _ in FIELDS[form]],
            "additionalProperties": False}


def form_lines(memo, form):
    return "\n".join(f"{k}: {memo[k]}" for k, _ in FIELDS[form])


def form_prompt(st, fmt, abst, prev, form):
    p = P.memo_prompt(st, fmt, abst, "generic", None)
    user = p["user"]
    if prev:
        user += (f"\n\n# 前回のメモ（ターン{prev['turn']}に作成）\n" + form_lines(prev, form)
                 + "\n前回から変わった点があれば書き直す。")
    return {"system": form_system(P.Names("generic"), form), "user": user, "schema": form_schema(form)}


def form_text(memo, form):
    if not memo:
        return ""
    return (f"\n\n# 自分で書いたメモ（ターン{memo['turn']}に、パーティの行動履歴を読んで作成）\n"
            + form_lines(memo, form))


# ================================================================ LLM ボス
class Guard2Boss(G.GuardBoss):
    """llm_memo_guard.GuardBoss と同じ（効く場面ではメモを出さない・同じ記録）。メモの欄だけを変える。
    form3_gate のプロンプトは llm_memo_guard.py の form3_gate とまったく同じになる"""

    def _form(self):
        return VARIANT_FORM.get(self.variant)

    def _update_memo(self, st):
        form = self._form()
        if form is None:
            return super()._update_memo(st)
        fields = FIELDS[form]
        p = form_prompt(st, self.fmt, self.abst, self.memo, form)
        out, raw, sec, ti, to = chat(self.a.url, p, MEMO_TOKENS, self.a.timeout)
        self.stats["memo_calls"] += 1
        self.stats["memo_sec"] += sec
        ok = all(isinstance(out.get(k), str) for k, _ in fields)
        if ok:
            self.memo = {"turn": st["turn"], **{k: out[k] for k, _ in fields}}
        else:
            self.stats["memo_fail"] += 1
        if self.memo_file:
            rest = " / ".join(f"{k}: {out.get(k)}" for k, _ in fields[1:])
            self.memo_file.write(json.dumps({"seed": self.seed, "party": self.party, "variant": self.variant,
                                             "turn": st["turn"], **{k: out.get(k) for k, _ in fields},
                                             "傾向": out.get("パーティの傾向"), "対策": rest,
                                             "ok": ok, "sec": round(sec, 3), "in_tok": ti, "out_tok": to,
                                             "system_tail": p["system"][-400:], "user": p["user"]},
                                            ensure_ascii=False) + "\n")
        if self.a.verbose:
            print(f"  [{self.variant} メモ T{st['turn']}]\n" + "\n".join(f"      {k}: {out.get(k)}"
                                                                     for k, _ in fields))

    def _memo_part(self):
        form = self._form()
        if form is None:
            return super()._memo_part()
        return form_text(self.memo, form)


# ================================================================ 比較（--compare のときに足す）
def _ci_p(ds):
    return G._ci_p(ds)


def pairs(wins, out):
    comps = [("form3_gate", "none"), ("form2_gate", "none"), ("form3fix_gate", "none"),
             ("form2_gate", "form3_gate"), ("form3fix_gate", "form3_gate")]
    ranges = [("0〜99", range(0, 100)), ("100〜199", range(100, 200)), ("すべて", range(0, 10 ** 6))]
    rows = []
    for b in sorted({k[0] for k in wins}):
        parties = [p for p in M.PARTIES if any(k[0] == b and k[2] == p for k in wins)]
        for a, c in comps:
            for rname, rr in ranges:
                for party in parties + ["ALL"]:
                    ds = []
                    for p in (parties if party == "ALL" else [party]):
                        if (b, a, p) in wins and (b, c, p) in wins:
                            s = sorted(x for x in set(wins[(b, a, p)]) & set(wins[(b, c, p)]) if x in rr)
                            ds += [int(wins[(b, a, p)][x]) - int(wins[(b, c, p)][x]) for x in s]
                    if not ds:
                        continue
                    m, lo, hi, pv = _ci_p(ds)
                    rows.append([b, rname, party, f"{a} − {c}", f"{LABELS.get(a, a)} − {LABELS.get(c, c)}", len(ds),
                                 round(m * 100, 2), round(lo * 100, 2), round(hi * 100, 2), round(pv, 4)])
    with open(out.path("compare_guard2_pairs.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["cond", "seeds", "party", "comparison", "comparison_label", "n_seeds", "diff_points", "ci_lo",
                    "ci_hi", "p_signflip"])
        w.writerows(rows)
    print("\n===== 同じシードの勝率の差（全パーティ、ポイント） =====")
    for r in rows:
        if r[2] == "ALL":
            print(f"{r[0]} シード{r[1]:<8} {r[4]:<44} {r[6]:+6.1f}（95%区間 {r[7]:+.1f}〜{r[8]:+.1f}、"
                  f"p={r[9]:.3f}、{r[5]}組）")
    print("  compare_guard2_pairs.csv")


SLEEP_MISREAD = r"眠りの息[^。]*?(覚醒|起きて|眠っていない|全員.*?(起き|覚醒))"
STALE = r"残り|クールタイム|冷却|ターン後|使えない"


def fields_table(memos, out):
    g = lambda m, k: m.get(k) or ""
    rate = lambda L_, f: round(sum(bool(f(m)) for m in L_) / len(L_), 4) if L_ else ""
    rows = []
    for v in ["form3_gate", "form2_gate", "form3fix_gate"]:
        for party in M.PARTIES + ["ALL"]:
            L_ = [m for (b, vv, pp), xs in memos.items() if vv == v and (party == "ALL" or pp == party)
                  for m in xs if m.get("ok")]
            if not L_:
                continue
            hp = [re.findall(r"HP(?:が|は)?\s*(\d+)\s*%", g(m, "自分の管理")) for m in L_]
            rows.append([v, LABELS[v], party, len(L_),
                         rate(L_, lambda m: re.search(G.F.HEAL_RE, g(m, "自分の管理"))),
                         rate(L_, lambda m: re.search(G.F.CLEANSE_RE, g(m, "自分の管理"))),
                         round(sum(1 for x in hp if x and int(x[0]) >= 80) / len(L_), 4),
                         round(sum(1 for x in hp if x and int(x[0]) <= 30) / len(L_), 4),
                         rate(L_, lambda m: "眠りの息" in g(m, "控える行動")),
                         rate(L_, lambda m: re.search(SLEEP_MISREAD, g(m, "控える行動"))),
                         rate(L_, lambda m: re.search(STALE, g(m, "控える行動"))),
                         rate(L_, lambda m: re.search(STALE, g(m, "自分の管理"))),
                         rate(L_, lambda m: re.search(V.DEBUFF_RE, g(m, "パーティの傾向")))])
    with open(out.path("compare_guard2_fields.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "variant_label", "party", "memos", "manage_heal_rate", "manage_cleanse_rate",
                    "heal_line_ge80_rate", "heal_line_le30_rate", "avoid_sleep_rate", "avoid_sleep_misread_rate",
                    "avoid_stale_rate", "manage_stale_rate", "trend_mentions_debuff_rate"])
        w.writerows(rows)
    print("  compare_guard2_fields.csv（メモの欄に何が書かれたか）")


# ================================================================ 差し替えと起動
def _install():
    V.VARIANTS[:] = ["none", "trend", "form3", "trend_gate", "form3_gate", "form2_gate", "form3fix_gate"]
    V.VARIANT_LABEL.update(LABELS)
    for v in ["form2_gate", "form3fix_gate"]:
        V.FLAGS[v] = V.FLAGS["form3_gate"]
        G.GATED.add(v)
    V.DEFAULT_VARIANTS = DEFAULT
    V.VariantBoss = Guard2Boss
    made = []

    def files(label, prefix=""):
        rf = run_log.RunFiles(label, prefix="memo-guard2-" if prefix.startswith("memo-variants") else prefix)
        made.append(rf)
        orig = rf.write_meta

        def write_meta(args, url=None, extra=None, summary=None):
            extra = dict(extra or {})
            if label != "compare":
                extra.update({"fields": FIELDS, "memo_tokens": MEMO_TOKENS, "gate": G.GATE,
                              "form_system": {f: form_system(P.Names("generic"), f) for f in FIELDS}})
            return orig(args, url, extra=extra, summary=summary)

        rf.write_meta = write_meta
        return rf

    V.run_log = types.SimpleNamespace(RunFiles=files)
    V.__doc__ = __doc__
    import builtins
    V.print = lambda *a, **k: builtins.print(
        *[str(x).replace("llm_memo_variants.py", "llm_memo_guard2.py") for x in a], **k)
    return made


def main():
    made = _install()
    compare = "--compare" in sys.argv
    if not compare:
        if not any(a.startswith("--variants") for a in sys.argv):
            sys.argv += ["--variants", DEFAULT]
        if not any(a.startswith("--start") for a in sys.argv):
            sys.argv += ["--start", str(DEFAULT_START)]
    V.main()
    if compare and made:
        folders = [f for f in sys.argv[sys.argv.index("--compare") + 1:] if not f.startswith("--")]
        wins, decs, memos = G._load(folders)
        G.guard_table(decs, made[-1])
        pairs(wins, made[-1])
        fields_table(memos, made[-1])


if __name__ == "__main__":
    main()
