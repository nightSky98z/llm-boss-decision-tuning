"""項目の除去実験の続き：自己回復を外したときの勝率、2項目だけの判断の材料、9Bでの確認

■ 目的
  (1) 「自己回復が使えるか」を外すと（minus_heal）開ループでは良くなったが、閉ループの勝率も上がるか
  (2) 外すと勝率が大きく下がった2項目（異常状態・自己浄化／通常攻撃で倒せる相手）だけで、
      判断の材料すべてと同じくらい勝てるか
  (3) 9Bでも同じことが言えるか

■ やり方
  llm_facts_ablation.py と同じ流れ（open・loop・compare）に、やり方 keep_ail_kill を足した。
  【やり方（variant）】
    none          : 判断の材料すべて
    minus_<項目>  : その項目だけを外す（例 minus_heal・minus_ail・minus_kill）
    keep_ail_kill : 異常状態・自己浄化と、通常攻撃で倒せる相手だけを残す（prompt_facts_keep.py）
    nofacts       : 判断の材料をすべて外す（＝計算済み）
  既定は none,minus_heal,keep_ail_kill。

■ 回し方（llama.cpp のサーバを先に起動しておく）
  python llm_facts_keep.py open --label 4B-Q4                    # 3000局面 × 3（4Bで40分前後）
  python llm_facts_keep.py loop --label 4B-Q4                    # 4パーティ×100戦 × 3（4Bで3時間前後）
  python llm_facts_keep.py loop --label 9B-Q4 --variants none,nofacts --parties debuff,switch
  python llm_facts_keep.py compare results/4B-Q4/facts-keep-loop-<日付-時刻> [ほかのフォルダ ...]
  時間の目安：open は1つのやり方あたり 4B 約12分・9B 約16分、loop は1つのやり方あたり約1時間

■ 保存先
  open:    results/<label>/facts-keep-open-<日付-時刻>/    open_<やり方>.csv・open_summary.csv・open_judge.csv
  loop:    results/<label>/facts-keep-loop-<日付-時刻>/
  compare: results/compare/facts-keep-compare-<日付-時刻>/
"""
from __future__ import annotations

import sys
import types

import prompt_facts_keep as K     # 抽象度 "facts_keep_..."
import llm_facts_ablation as FA   # やり方の一覧・open・loop の本体（import するとメモなしの閉ループが設定される）
import llm_memo_variants as V
import run_log

KEEP = {"keep_ail_kill": ["ail", "kill"]}
DEFAULT = "none,minus_heal,keep_ail_kill"

# ---------------------------------------------------------------- やり方を足す
for v, items in KEEP.items():
    if v not in FA.VARIANTS:
        FA.VARIANTS.insert(len(FA.VARIANTS) - 1, v)          # nofacts の前に入れる
    FA.LABEL[v] = "＋".join(FA.A.ITEM_LABEL[i] for i in items) + "だけ"
    V.FLAGS[v] = (False, False, False, False)
V.VARIANTS[:] = FA.VARIANTS
V.VARIANT_LABEL.update(FA.LABEL)
V.DEFAULT_VARIANTS = DEFAULT

_abst_for = FA.abst_for


def abst_for(variant: str, base_abst: str = "facts") -> str:
    if variant in KEEP:
        return K.abst_name(KEEP[variant])
    return _abst_for(variant, base_abst)


FA.abst_for = abst_for

# ---------------------------------------------------------------- 保存先の名前を facts-keep- にする
FA.run_log = types.SimpleNamespace(
    RunFiles=lambda label, prefix="": run_log.RunFiles(label, prefix=prefix.replace("facts-ablation-", "facts-keep-")))


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("open", "loop", "compare"):
        raise SystemExit(__doc__)
    if sys.argv[1] in ("open", "loop") and not any(a.startswith("--variants") for a in sys.argv):
        sys.argv += ["--variants", DEFAULT]
    if sys.argv[1] != "open":
        install = FA._install_loop

        def _install():
            install()
            import builtins
            V.print = lambda *a, **k: builtins.print(
                *[str(x).replace("python llm_memo_variants.py --compare", "python llm_facts_keep.py compare")
                  .replace("python llm_facts_ablation.py compare", "python llm_facts_keep.py compare") for x in a], **k)
        FA._install_loop = _install
    FA.main()


if __name__ == "__main__":
    main()
