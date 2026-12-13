"""文の長さの対照実験：履歴の集計の「中身」と「文が長くなること」を切り分ける

■ 目的
  履歴の集計（hist）を足すと自己回復・自己浄化が減った。それが集計の中身のせいか、
  文が長くなっただけのせいかを分ける。同じ比較を9Bでも回せる。
    対照（pad）でも同じように崩れる → 文が長くなるだけで崩れる
    対照では崩れない                 → 集計の中身が判断を乱している

■ やり方
  llm_history_facts.py の集計と、llm_memo_variants.py の部品（実行の流れ・判断ごとの記録・比較）を使う。
  【やり方（--variants）】
    none  : メモなし・集計なし（基準）
    hist  : 履歴の集計（ターン2から毎ターン、判断の材料のすぐ後に入れる）
    pad   : 対照。hist と同じ場所・同じタイミングに、同じ長さの「判断に関係のない文」を入れる
    trend : 傾向だけのメモ（LLMが書く）
  既定は none,hist,pad。9Bでは none,trend,hist,pad。
  【対照の文】その局面で hist が入れるはずの集計を実際に作り、サーバの /tokenize で数えたトークン数が同じになるように
    切りそろえる。中身は城の広間の様子など、判断に使えない文だけ（数字・キャラ名・スキル名は入れない）。
    文の並びはターンごとにずらす

■ 回し方
  python llm_history_control.py --show-example          # 集計と対照の文を並べて表示（サーバ不要）
  python llm_history_control.py --label 4B-Q4           # none・hist・pad、4パーティ×100戦（約3～4時間）
  python llm_history_control.py --label 9B-Q4 --variants none,trend,hist,pad
  python llm_history_control.py --compare results/4B-Q4/history-control-<日付-時刻>

■ 保存先
  results/<label>/history-control-<日付-時刻>/
    llm_history_facts.py と同じファイル（loop_*.csv・calls.jsonl・decisions_*.csv・hist_*.jsonl など）
    pad_<パーティ>_<条件>.jsonl   毎回の対照の文と、その文字数・トークン数、hist が入れるはずだった集計の長さ
  --compare のときは results/compare/compare-<日付-時刻>/ に compare_*.csv と
  compare_lengths.csv（1回あたりの入力トークン。hist と pad の長さがそろっているかの確認）を作る
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys
import types
import urllib.request
from collections import defaultdict

import battle_sim as B
import prompt_formats as P
import run_log
import llm_closed_loop_memo as M
import llm_history_facts as HF          # 読み込むと llm_memo_variants のやり方の一覧に hist が足される
import llm_memo_variants as V
from llm_battle import chat
from llm_experiment import reorder

PAD = {"pad"}
PAD_SENTENCES = [
    "戦いの場は古い城の大広間である", "広間の床は灰色の石でできている", "壁には色あせた旗が並んでいる",
    "天井は高く、梁は黒い木でできている", "窓は西の壁にだけある", "外はくもり空で、風は弱い",
    "広間の奥には大きな木の扉がある", "燭台の明かりはゆれていない", "床には古い絨毯が敷かれている",
    "柱はどれも同じ太さである", "城のまわりには水をたたえた堀がある", "遠くで鐘の音が聞こえる",
    "広間の空気は少しひんやりしている", "扉の取っ手は鉄でできている", "壁の旗には鳥の模様が描かれている",
    "窓の外には森が見える", "絨毯は赤い色をしている", "梁にはほこりが積もっている",
    "広間の隅には古い木箱が置かれている", "城の塔は広間からは見えない",
]

# llm_memo_variants.py のやり方の一覧に、このプログラムのやり方を足す（このプログラムの中だけ）
V.FLAGS["pad"] = (False, False, False, False)
V.VARIANT_LABEL.update({"pad": "対照：同じ長さの関係ない文", "hist": "履歴の集計（プログラム）",
                        "trend": "傾向だけのメモ（LLMが書く）"})
V.VARIANTS[:] = ["none", "memo", "trend", "hist", "hist3", "pad"]
V.DEFAULT_VARIANTS = "none,hist,pad"


# ================================================================ 対照の文
def pad_text(target_len: int, fmt: str, t0: int) -> str:
    """hist の集計と同じ文字数の、判断に関係のない文。見出しの形もそろえる"""
    if target_len <= 0:
        return ""
    head = f"戦場の様子の記録（ターン1〜{t0 - 1}、プログラムが記したもの）"
    head += "として、" if fmt == "nl" else ":\n"
    sep, end = ("。", "。") if fmt == "nl" else ("\n- ", "")
    body, i = ("" if fmt == "nl" else "- "), t0 % len(PAD_SENTENCES)
    while len(head) + len(body) < target_len:
        body += PAD_SENTENCES[i % len(PAD_SENTENCES)] + sep
        i += 1
    txt = (head + body)[:max(target_len - len(end), len(head) + 1)]
    return txt.rstrip("。、\n- ") + end


def count_tokens(url: str, text: str, timeout=10):
    """llama.cpp サーバの /tokenize でトークン数を数える。使えなければ None"""
    try:
        req = urllib.request.Request(url + "/tokenize", data=json.dumps({"content": text}).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return len(json.loads(r.read().decode("utf-8"))["tokens"])
    except Exception:
        return None


def pad_matched(url: str, real: str, fmt: str, t0: int):
    """real と同じトークン数になるように対照の文の長さを決める。サーバが数えられなければ文字数でそろえる。
    戻り値：(対照の文, real のトークン数, 対照の文のトークン数)。数えられないときトークン数は None"""
    want = count_tokens(url, real)
    if want is None:
        return pad_text(len(real), fmt, t0), None, None
    lo, hi = 1, len(real) * 3
    best = (None, None, None)
    while lo <= hi:              # 文字数を二分探索して、トークン数が want に一番近い長さを探す
        mid = (lo + hi) // 2
        txt = pad_text(mid, fmt, t0)
        n = count_tokens(url, txt)
        if n is None:
            return pad_text(len(real), fmt, t0), None, None
        if best[0] is None or abs(n - want) < abs(best[2] - want):
            best = (txt, want, n)
        if n == want:
            break
        lo, hi = (mid + 1, hi) if n < want else (lo, mid - 1)
    return best


# ================================================================ LLM ボス
class ControlBoss(HF.HistBoss):
    pad = ""
    """llm_history_facts.HistBoss と同じ。pad のやり方だけ、集計の代わりに同じ長さの対照の文を入れる。
    none・trend・hist は llm_history_facts.py とまったく同じプロンプトになる"""

    def _update_memo(self, st):
        if self.variant in PAD:
            return
        return super()._update_memo(st)

    def __call__(self, bt: B.Battle):
        if self.variant not in PAD:
            return super().__call__(bt)
        st = P.capture(bt)
        t0 = st["turn"]
        if t0 not in self.snaps:
            self.snaps[t0] = HF.snapshot(st)
        if self.hist_turn != t0:      # hist と同じタイミングで、入れるはずだった集計を作り、長さだけ使う
            self.hist = HF.history_facts(st, self.snaps, self.names)
            self.hist_turn = t0
            real = HF.hist_text(self.hist, self.fmt, t0)
            self.pad, tr, tp = pad_matched(self.a.url, real, self.fmt, t0) if real else ("", None, None)
            if self.memo_file and self.pad:
                self.memo_file.write(json.dumps({"seed": self.seed, "party": self.party, "variant": self.variant,
                                                 "turn": t0, "pad_len": len(self.pad), "hist_len": len(real),
                                                 "pad_tok": tp, "hist_tok": tr, "pad": self.pad},
                                                ensure_ascii=False) + "\n")
        st = reorder(st, self.a.order, self.seed * 1000 + self.stats["calls"])
        p = P.build_prompt(st, self.fmt, self.abst, "full", "generic")
        txt = self.pad
        p["user"] = HF.insert_hist(p["user"], txt, self.fmt)
        if self.a.verbose and txt and getattr(self, "_shown", None) != t0:
            self._shown = t0
            print(f"  [pad T{t0}] {txt}")
        out, raw, sec, ti, _ = chat(self.a.url, p, 64, self.a.timeout)
        call = self.stats["calls"]
        self.stats["calls"] += 1
        self.stats["sec"] += sec
        self.stats["in_tok"] += ti
        if self.log_file:
            self.log_file.write(json.dumps({"seed": self.seed, "turn": t0, "user": p["user"],
                                            "output": raw, "sec": round(sec, 3)}, ensure_ascii=False) + "\n")
        action, target = P.parse_output(out, self.names)
        ok = action in st["available"] and (target in st["targets"] if action in P.TARGETED else target is None)
        if not ok:
            self.stats["invalid"] += 1
            action, target = B.boss_random(bt)
        if self.dec:
            self.dec.writerow(M.decision_row(bt, self.seed, self.party, self.cond, self.variant, call,
                                             None, action, target))
        if self.a.verbose:
            print(f"  T{t0} ボス→{action}" + (f"（{target}）" if target else ""))
        return action, target


# ================================================================ 長さの確認（--compare のときに足す）
def lengths(folders, out):
    """やり方ごとの、1回の行動選択あたりの入力トークン（loop_*.csv の in_tok ÷ calls）"""
    agg = defaultdict(lambda: [0, 0, 0])
    for fo in folders:
        label = os.path.basename(os.path.dirname(os.path.abspath(fo)))
        for p in glob.glob(os.path.join(fo, "loop_*.csv")):
            if p.endswith("loop_summary.csv"):
                continue
            for r in csv.DictReader(open(p, encoding="utf-8-sig")):
                for key in [(label, r["variant"], r["party"]), (label, r["variant"], "ALL")]:
                    a = agg[key]
                    a[0] += int(r["in_tok"]); a[1] += int(r["calls"]); a[2] += 1
    pads = defaultdict(lambda: [0, 0, 0])
    for fo in folders:
        for p in glob.glob(os.path.join(fo, "pad_*.jsonl")):
            for line in open(p, encoding="utf-8"):
                m = json.loads(line)
                a = pads[m["party"]]
                a[0] += m.get("pad_tok") or m["pad_len"]; a[1] += m.get("hist_tok") or m["hist_len"]; a[2] += 1
    with open(out.path("compare_lengths.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "variant", "party", "battles", "calls", "mean_in_tok_per_call"])
        for (label, v, party), (tok, calls, n) in sorted(agg.items()):
            w.writerow([label, v, party, n, calls, round(tok / calls, 1) if calls else ""])
        if pads:
            w.writerow([])
            w.writerow(["pad_check", "party", "records", "mean_pad_tokens", "mean_hist_tokens"])
            for party, (pl, hl, n) in sorted(pads.items()):
                w.writerow(["pad_check", party, n, round(pl / n, 1), round(hl / n, 1)])
    print("  compare_lengths.csv（やり方ごとの1回あたりの入力トークン。hist と pad の長さの確認）")


# ================================================================ 見本の表示（サーバ不要）
def show_example(party="switch", seed=0):
    nm = P.Names("generic")
    snaps = {}

    def boss(bt):
        st = P.capture(bt)
        if st["turn"] not in snaps:
            snaps[st["turn"]] = HF.snapshot(st)
            if st["turn"] in (4, 7, 10):
                real = HF.hist_text(HF.history_facts(st, snaps, nm), "nl", st["turn"])
                pad = pad_text(len(real), "nl", st["turn"])
                print(f"\n----- ターン{st['turn']}（集計 {len(real)}字／対照 {len(pad)}字）-----")
                print("[hist] " + real)
                print("[pad ] " + pad)
        return B.boss_smart(bt)

    print("（見本は文字数でそろえている。本番では llama.cpp サーバの /tokenize でトークン数をそろえる）")
    B.Battle(seed=seed).run(M.party_policy(party, seed), boss)


# ================================================================ 差し替えと起動
def _install():
    V.VariantBoss = ControlBoss
    made = []

    def files(label, prefix=""):
        rf = run_log.RunFiles(label, prefix="history-control-" if prefix.startswith("memo-variants") else prefix)
        made.append(rf)
        path, orig = rf.path, rf.write_meta

        def path2(name):   # メモの記録ファイルの名前を、hist では hist_、pad では pad_ にする
            if name.startswith("memos_"):
                for v, pre in [("hist3", "hist_"), ("hist", "hist_"), ("pad", "pad_")]:
                    if f"-{v}-" in name or name.endswith(f"-{v}.jsonl"):
                        return path(pre + name[len("memos_"):])
            return path(name)

        def write_meta(args, url=None, extra=None, summary=None):
            extra = dict(extra or {})
            if label != "compare":
                extra.update({"hist_recent": HF.RECENT, "hist_top": HF.TOP,
                              "pad_sentences": PAD_SENTENCES,
                              "pad_rule": "hist が入れるはずの集計と同じ文字数・同じ場所・同じタイミング"})
            return orig(args, url, extra=extra, summary=summary)

        rf.path, rf.write_meta = path2, write_meta
        return rf

    V.run_log = types.SimpleNamespace(RunFiles=files)
    V.__doc__ = __doc__
    import builtins
    V.print = lambda *a, **k: builtins.print(
        *[str(x).replace("llm_memo_variants.py", "llm_history_control.py") for x in a], **k)
    return made


def main():
    if "--show-example" in sys.argv:
        return show_example()
    made = _install()
    if not any(a.startswith("--variants") for a in sys.argv) and "--compare" not in sys.argv:
        sys.argv += ["--variants", V.DEFAULT_VARIANTS]
    V.main()
    if "--compare" in sys.argv and made:
        folders = [f for f in sys.argv[sys.argv.index("--compare") + 1:] if not f.startswith("--")]
        lengths(folders, made[-1])


if __name__ == "__main__":
    main()
