"""対策メモの「位置」を前に移すと、ボスの勝率と行動が戻るかを調べる

■ 目的
  対策メモをプロンプトの最後に置くと、ボスはメモに強く引っぱられた。置き場所を変えれば戻るかを確かめる。

■ やり方
  llm_memo_variants.py の部品（メモの作り方・判断ごとの記録・比較）を使い、メモを置く場所だけを変える。
  【やり方（--variants）】
    none        : メモなし（基準）
    memo        : いまの状態 → 判断の材料 → 使える行動 → メモ（メモが最後）
    front       : メモ → いまの状態 → 判断の材料 → 使える行動（使える行動が最後）
    trend・trend_front : 傾向だけのメモを最後／先頭に置く（任意）
  既定は none,memo,front。メモの中身は memo と front で同じなので、違いは置き場所だけになる。

■ 回し方
  python llm_memo_position.py --label 4B-Q4 --parties balanced --n 1 --verbose   # 中身を見る
  python llm_memo_position.py --label 4B-Q4                                      # 4パーティ×100戦（約4～5時間）
  python llm_memo_position.py --compare results/4B-Q4/memo-position-<日付-時刻>

■ 保存先
  results/<label>/memo-position-<日付-時刻>/（llm_memo_variants.py と同じファイル）
  --compare のときは results/compare/compare-<日付-時刻>/ に compare_*.csv を作る
"""
from __future__ import annotations

import json
import sys
import types

import battle_sim as B
import prompt_formats as P
import run_log
import llm_closed_loop_memo as M
import llm_memo_variants as V
from llm_battle import chat
from llm_experiment import reorder

FRONT = {"front", "trend_front"}

# llm_memo_variants.py のやり方の一覧に、置き場所を変えたものを足す（このプログラムの中だけ）
V.FLAGS["front"] = V.FLAGS["memo"]
V.FLAGS["trend_front"] = V.FLAGS["trend"]
V.VARIANT_LABEL.update({"memo": "前回と同じメモ（最後に置く）", "front": "同じメモを先頭に置く",
                        "trend": "傾向だけ（最後に置く）", "trend_front": "傾向だけを先頭に置く"})
V.VARIANTS[:] = ["none", "memo", "front", "trend", "trend_front"]
V.DEFAULT_VARIANTS = "none,memo,front"


class PositionBoss(V.VariantBoss):
    """llm_memo_variants.VariantBoss と同じ。front のやり方だけ、メモを行動選択のプロンプトの先頭に置く"""

    def __call__(self, bt: B.Battle):
        st = P.capture(bt)
        if self.variant != "none" and P.is_memo_turn(st["turn"]) and (self.memo is None
                                                                      or self.memo["turn"] != st["turn"]):
            self._update_memo(st)
        st = reorder(st, self.a.order, self.seed * 1000 + self.stats["calls"])
        p = P.build_prompt(st, self.fmt, self.abst, "full", "generic")
        if self.variant != "none":
            memo_txt = V.memo_text_variant(self.memo, self.variant)
            if self.variant in FRONT:
                if memo_txt:   # メモ → （空行）→ いまの状態 … 使える行動
                    p["user"] = memo_txt.strip() + "\n\n" + p["user"]
            else:
                p["user"] += memo_txt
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


def _install():
    """llm_memo_variants.run() が使うボスと保存先の名前を、このプログラム用に差し替える"""
    V.VariantBoss = PositionBoss
    V.run_log = types.SimpleNamespace(
        RunFiles=lambda label, prefix="": run_log.RunFiles(
            label, prefix="memo-position-" if prefix.startswith("memo-variants") else prefix))
    # 使い方の説明と、終わりに表示するコマンドも、このファイルのものにする
    V.__doc__ = __doc__
    import builtins
    V.print = lambda *a, **k: builtins.print(
        *[str(x).replace("llm_memo_variants.py", "llm_memo_position.py") for x in a], **k)


def main():
    _install()
    if not any(a.startswith("--variants") for a in sys.argv) and "--compare" not in sys.argv:
        sys.argv += ["--variants", V.DEFAULT_VARIANTS]
    V.main()


if __name__ == "__main__":
    main()
