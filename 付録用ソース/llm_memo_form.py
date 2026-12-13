"""対策メモの「形」を決める：必須の欄を作ると、ボスの勝率と行動が戻るかを調べる

■ 目的
  ボスはメモに書いたことに従う。勝率に効く行動（自己回復・自己浄化・とどめ）を欄として必ず書かせれば、
  その「従う力」が味方になるかを確かめる。

■ やり方
  メモを自由に書かせず、次の4つの欄を必ず埋めさせる。
    パーティの傾向     : 誰がどんな行動をよく使うか、どんな順番や組み合わせで動くか
    自分の管理         : 自分のHPや異常状態がどうなったら自己回復・自己浄化を使うか
    とどめを狙う相手   : 通常攻撃で倒せる相手が出たとき、誰を優先して倒すか
    控える行動         : 効果がない、または無駄になりやすい行動と、そのときの状態
  【やり方（--variants）】none（メモなし）・trend（傾向だけのメモを最後に置く）・
    form（4つの欄のメモを最後に置く）・form_front（先頭に置く、任意）。既定は none,trend,form

■ 回し方
  python llm_memo_form.py --label 4B-Q4 --parties switch --n 1 --verbose   # 中身を見る
  python llm_memo_form.py --label 4B-Q4                                    # 4パーティ×100戦（約4～5時間）
  python llm_memo_form.py --compare results/4B-Q4/memo-form-<日付-時刻>

■ 保存先
  results/<label>/memo-form-<日付-時刻>/（llm_memo_variants.py と同じファイル。memos_*.jsonl には4つの欄がそのまま入る）
  --compare のときは results/compare/compare-<日付-時刻>/ に compare_*.csv と
  compare_form_fields.csv（各欄に何が書かれたか）を作る
"""
from __future__ import annotations

import csv
import glob
import json
import os
import re
import sys
import types
from collections import defaultdict

import battle_sim as B
import prompt_formats as P
import run_log
import llm_closed_loop_memo as M
import llm_memo_variants as V
from llm_battle import chat
from llm_experiment import reorder

FORM = {"form", "form_front"}
FRONT = {"form_front"}
FORM_TOKENS = 500            # 4つの欄で最大280字。余裕をもたせる

# 欄の名前と字数の上限（並びはメモの中でもこの順）
FIELDS = [("パーティの傾向", 80), ("自分の管理", 80), ("とどめを狙う相手", 60), ("控える行動", 60)]

# llm_memo_variants.py のやり方の一覧に、このプログラムのやり方を足す（このプログラムの中だけ）
V.FLAGS["form"] = (False, False, False, True)          # 前回のメモを渡す（trend・memo と同じ）
V.FLAGS["form_front"] = V.FLAGS["form"]
V.VARIANT_LABEL.update({"trend": "傾向だけ（最後に置く）", "form": "4つの欄のメモ（最後に置く）",
                        "form_front": "4つの欄のメモを先頭に置く"})
V.VARIANTS[:] = ["none", "memo", "trend", "form", "form_front"]
V.DEFAULT_VARIANTS = "none,trend,form"


# ================================================================ メモのプロンプト
def form_system(nm: P.Names) -> str:
    """P.memo_system と同じルール説明で、課題と出力だけを4つの欄に差し替える"""
    base = P.memo_system(nm)
    head, _, _ = base.partition("# 出力")
    head = head.replace("パーティの戦い方の傾向と、ボスとしての対策を考えてください。"
                        "対策は、これからの行動選択でそのまま使います。",
                        "決まった4つの欄を埋めて、ボスとしてのメモを作ってください。"
                        "メモは、これからの行動選択でそのまま使います。")
    s = nm.skill
    return (head + "# 出力\n"
            "JSONで " + "{" + ", ".join(f'"{k}": （{n}字以内）' for k, n in FIELDS) + "} を返す。各欄に書くこと：\n"
            "- パーティの傾向：誰がどんな行動をよく使うか、どんな順番や組み合わせで動くか。\n"
            f"- 自分の管理（必ず書く）：自分のHPや異常状態がどうなったら{s('自己回復')}・{s('自己浄化')}を使うかを、"
            "「〜のときは〜を使う」の形で書く。\n"
            f"- とどめを狙う相手：{s('通常攻撃')}で倒せる相手が出たとき、誰を優先して倒すか。\n"
            "- 控える行動：効果がない、または無駄になりやすい行動と、そのときの状態。")


def form_schema() -> dict:
    props = {k: {"type": "string", "maxLength": n} for k, n in FIELDS}
    props["自分の管理"]["minLength"] = 5      # 必須の欄は空にさせない
    return {"type": "object", "properties": props, "required": [k for k, _ in FIELDS],
            "additionalProperties": False}


def form_lines(memo) -> str:
    return "\n".join(f"{k}: {memo[k]}" for k, _ in FIELDS)


def form_prompt(st, fmt, abst, prev):
    """いまの状態（行動選択と同じ表現）＋パーティの行動履歴＋前回のメモ（4つの欄）"""
    nm = P.Names("generic")
    p = P.memo_prompt(st, fmt, abst, "generic", None)
    user = p["user"]
    if prev:
        user += (f"\n\n# 前回のメモ（ターン{prev['turn']}に作成）\n" + form_lines(prev)
                 + "\n前回から変わった点があれば書き直す。")
    return {"system": form_system(nm), "user": user, "schema": form_schema()}


def form_text(memo) -> str:
    """行動選択のプロンプトに足す部分（最後に置くときは前に空行、先頭に置くときは strip して使う）"""
    if not memo:
        return ""
    return (f"\n\n# 自分で書いたメモ（ターン{memo['turn']}に、パーティの行動履歴を読んで作成）\n"
            + form_lines(memo))


# ================================================================ LLM ボス
class FormBoss(V.VariantBoss):
    """llm_memo_variants.VariantBoss と同じ並べ替え・同じ記録。form のやり方だけ、メモを4つの欄にする。
    none と trend は llm_memo_variants.py とまったく同じプロンプトになる"""

    def _update_memo(self, st):
        if self.variant not in FORM:
            return super()._update_memo(st)
        p = form_prompt(st, self.fmt, self.abst, self.memo)
        out, raw, sec, ti, to = chat(self.a.url, p, FORM_TOKENS, self.a.timeout)
        self.stats["memo_calls"] += 1
        self.stats["memo_sec"] += sec
        ok = all(isinstance(out.get(k), str) for k, _ in FIELDS)
        if ok:
            self.memo = {"turn": st["turn"], **{k: out[k] for k, _ in FIELDS}}
        else:
            self.stats["memo_fail"] += 1
        if self.memo_file:
            rest = " / ".join(f"{k}: {out.get(k)}" for k, _ in FIELDS[1:])
            self.memo_file.write(json.dumps({"seed": self.seed, "party": self.party, "variant": self.variant,
                                             "turn": st["turn"], **{k: out.get(k) for k, _ in FIELDS},
                                             "傾向": out.get("パーティの傾向"), "対策": rest,
                                             "ok": ok, "sec": round(sec, 3), "in_tok": ti, "out_tok": to,
                                             "system_tail": p["system"][-300:], "user": p["user"]},
                                            ensure_ascii=False) + "\n")
        if self.a.verbose:
            print(f"  [{self.variant} メモ T{st['turn']}]\n" + "\n".join(f"      {k}: {out.get(k)}"
                                                                     for k, _ in FIELDS))

    def __call__(self, bt: B.Battle):
        st = P.capture(bt)
        if self.variant != "none" and P.is_memo_turn(st["turn"]) and (self.memo is None
                                                                      or self.memo["turn"] != st["turn"]):
            self._update_memo(st)
        # 並び順の乱数は（シード, 何回目の行動選択か）。メモの呼び出しは数えないので、メモなしと同じ並びになる
        st = reorder(st, self.a.order, self.seed * 1000 + self.stats["calls"])
        p = P.build_prompt(st, self.fmt, self.abst, "full", "generic")
        if self.variant in FORM:
            txt = form_text(self.memo)
            if txt and self.variant in FRONT:     # メモ → （空行）→ いまの状態 … 使える行動
                p["user"] = txt.strip() + "\n\n" + p["user"]
            else:
                p["user"] += txt
        elif self.variant != "none":
            p["user"] += V.memo_text_variant(self.memo, self.variant)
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
        if not ok:
            self.stats["invalid"] += 1
            action, target = B.boss_random(bt)
        if self.dec:
            self.dec.writerow(M.decision_row(bt, self.seed, self.party, self.cond, self.variant, call,
                                             self.memo if self.variant != "none" else None, action, target))
        if self.a.verbose:
            print(f"  T{st['turn']} ボス→{action}" + (f"（{target}）" if target else ""))
        return action, target


# ================================================================ 欄ごとの中身（--compare のときに足す）
HEAL_RE = r"自己回復|回復"
CLEANSE_RE = r"自己浄化|浄化"
NONE_RE = r"^\s*(なし|特になし|いない|該当なし|ない)\s*[。.]?\s*$"
NAMES = ["戦士", "騎士", "僧侶", "魔法使い", "アサシン", "盗賊", "狩人", "踊り子"]


def form_fields(folders, out):
    """4つの欄のメモについて、各欄に何が書かれたかを数える"""
    ms = defaultdict(list)
    for fo in folders:
        for p in glob.glob(os.path.join(fo, "memos_*.jsonl")):
            for line in open(p, encoding="utf-8"):
                m = json.loads(line)
                if m.get("variant") in FORM and m.get("ok"):
                    ms[(m["variant"], m["party"])].append(m)
    if not ms:
        return
    rate = lambda L_, f: round(sum(bool(f(m)) for m in L_) / len(L_), 4) if L_ else ""
    with open(out.path("compare_form_fields.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "party", "memos", "manage_heal_rate", "manage_cleanse_rate", "manage_both_rate",
                    "kill_names_someone_rate", "kill_none_rate", "avoid_none_rate", "mean_len_manage",
                    "mean_len_kill", "mean_len_avoid"])
        for v in ["form", "form_front"]:
            for party in M.PARTIES + ["ALL"]:
                L_ = [m for (vv, pp), xs in ms.items() if vv == v and (party == "ALL" or pp == party) for m in xs]
                if not L_:
                    continue
                g = lambda m, k: m.get(k) or ""
                w.writerow([v, party, len(L_),
                            rate(L_, lambda m: re.search(HEAL_RE, g(m, "自分の管理"))),
                            rate(L_, lambda m: re.search(CLEANSE_RE, g(m, "自分の管理"))),
                            rate(L_, lambda m: re.search(HEAL_RE, g(m, "自分の管理"))
                                 and re.search(CLEANSE_RE, g(m, "自分の管理"))),
                            rate(L_, lambda m: any(n in g(m, "とどめを狙う相手") for n in NAMES)),
                            rate(L_, lambda m: re.match(NONE_RE, g(m, "とどめを狙う相手"))),
                            rate(L_, lambda m: re.match(NONE_RE, g(m, "控える行動"))),
                            round(sum(len(g(m, "自分の管理")) for m in L_) / len(L_), 1),
                            round(sum(len(g(m, "とどめを狙う相手")) for m in L_) / len(L_), 1),
                            round(sum(len(g(m, "控える行動")) for m in L_) / len(L_), 1)])
    print("  compare_form_fields.csv（4つの欄のメモに何が書かれたか）")


# ================================================================ 差し替えと起動
def _install():
    """llm_memo_variants.run() と compare() が使うボスと保存先の名前を、このプログラム用に差し替える"""
    V.VariantBoss = FormBoss
    made = []

    def files(label, prefix=""):
        rf = run_log.RunFiles(label, prefix="memo-form-" if prefix.startswith("memo-variants") else prefix)
        made.append(rf)
        orig = rf.write_meta

        def write_meta(args, url=None, extra=None, summary=None):   # メモの欄と指示文も meta.json に残す
            extra = dict(extra or {})
            if label != "compare":
                extra.update({"form_fields": FIELDS, "form_tokens": FORM_TOKENS,
                              "form_system": form_system(P.Names("generic"))})
            return orig(args, url, extra=extra, summary=summary)

        rf.write_meta = write_meta
        return rf

    V.run_log = types.SimpleNamespace(RunFiles=files)
    V.__doc__ = __doc__
    import builtins
    V.print = lambda *a, **k: builtins.print(
        *[str(x).replace("llm_memo_variants.py", "llm_memo_form.py") for x in a], **k)
    return made


def main():
    made = _install()
    if not any(a.startswith("--variants") for a in sys.argv) and "--compare" not in sys.argv:
        sys.argv += ["--variants", V.DEFAULT_VARIANTS]
    V.main()
    if "--compare" in sys.argv and made:
        folders = sys.argv[sys.argv.index("--compare") + 1:]
        folders = [f for f in folders if not f.startswith("--")]
        form_fields(folders, made[-1])


if __name__ == "__main__":
    main()
