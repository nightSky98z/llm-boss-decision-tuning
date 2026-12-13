"""判断の材料のうち、決めた項目だけを残した抽象度 facts_keep_<項目+項目> を足す部品

■ 目的
  項目の除去実験で、外すと勝率が大きく下がった2項目だけで、判断の材料すべてと同じくらい勝てるかを調べる
  （llm_facts_keep.py）ためのプロンプトを作る。

■ やり方
  import したときだけ、抽象度 "facts_keep_<項目+項目>" が加わる。
    facts_keep_ail+kill : 「あなたの異常状態・自己浄化」と「通常攻撃で倒せる相手」だけを残す
  項目の名前は prompt_facts_ablate.py と同じ。残した項目の文言と並び順は facts と同じ。

■ 回し方
  python prompt_facts_keep.py [ail+kill]     # プロンプトの見本を表示する
  ほかのファイルからは import して使う

■ 保存先
  なし（画面に表示するだけ）
"""
from __future__ import annotations

import json
import sys

import prompt_formats as P
import prompt_facts as PF
import prompt_facts_ablate as A

PREFIX = "facts_keep_"


def keep_items(abst: str) -> list:
    items = abst[len(PREFIX):].split("+")
    bad = [i for i in items if i not in A.ITEM_LABEL]
    if bad or not items:
        raise ValueError(f"項目がない: {bad}")
    return items


def abst_name(items) -> str:
    return PREFIX + "+".join(items)


def facts_keep(st: dict, names: P.Names, keep: list) -> list:
    return [(k, v) for k, v in PF.facts(st, names) if A.item_of(k, names) in keep]


def _wrap(render, fmt):
    """abst="facts_keep_..." のときは calc として書き出し、残した項目だけの判断の材料を差し込む。
    書き方は prompt_facts.py の facts とまったく同じ"""
    def f(st, names, abst, info):
        if not abst.startswith(PREFIX):
            return render(st, names, abst, info)
        keep = keep_items(abst)
        base = render(st, names, "calc", info)
        if info == "self":
            return base
        fs = facts_keep(st, names, keep)
        if fmt == "json":
            obj = json.loads(base)
            acts = obj.pop("使える行動")
            obj["判断の材料"] = {k: v for k, v in fs}
            obj["使える行動"] = acts
            return json.dumps(obj, ensure_ascii=False, indent=1)
        head, last = base.rsplit("\n", 1)
        if fmt == "nl":
            mid = "判断の材料として、" + "。".join(f"{k}は{v}" for k, v in fs) + "。"
        else:
            mid = "判断の材料:\n" + "\n".join(f"- {k}: {v}" for k, v in fs)
        return head + "\n" + mid + "\n" + last
    f._keep_wrapped = True
    return f


def install():
    for fmt, render in list(P.RENDER.items()):
        if not getattr(render, "_keep_wrapped", False):
            P.RENDER[fmt] = _wrap(render, fmt)


install()


if __name__ == "__main__":
    import judge_test as J
    import llm_experiment as E
    items = (sys.argv[1] if len(sys.argv) > 1 else "ail+kill").split("+")
    states = J.collect(3000)
    i, o = next((i, o) for i, o in enumerate(states) if o["state"]["boss"]["ailments"])
    st = E.reorder(o["state"], "shuffle", i)
    cut = P.build_prompt(st, "nl", abst_name(items))["user"].splitlines()
    print(f"######## {abst_name(items)}（{i + 1}番目の局面）########")
    print(next(l for l in cut if l.startswith("判断の材料")))
