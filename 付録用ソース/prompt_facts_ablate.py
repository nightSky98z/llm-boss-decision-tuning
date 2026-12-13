"""判断の材料を1項目ずつ外した抽象度 facts_minus_<項目> を足す部品

■ 目的
  項目の除去実験（llm_facts_ablation.py）で、どの項目が効いているかを調べるためのプロンプトを作る。

■ やり方
  import したときだけ、facts から1項目だけを外した抽象度 "facts_minus_<項目>" が加わる。
  ほかの項目の文言と並び順は facts と同じ。自分の異常状態と自己浄化は、異常状態があるときだけ出る組なので1つにまとめる。
  【項目】hp（残りHP）・heal（自己回復）・ail（異常状態と自己浄化）・priest（僧侶の状態）・purify（僧侶の浄化）・
    buffed（攻撃強化・魔力増幅の相手）・nbuff（バフの数）・targets（狙える相手）・kill（通常攻撃で倒せる相手）・
    sleepable（眠りの息が効く相手）・asleep（眠っている相手）・poisoned（毒の相手）・party_hp（パーティの残りHP）

■ 回し方
  python prompt_facts_ablate.py [項目]     # プロンプトの見本を表示する
  ほかのファイルからは import して使う

■ 保存先
  なし（画面に表示するだけ）
"""
from __future__ import annotations

import json
import sys

import prompt_formats as P
import prompt_facts as PF

PREFIX = "facts_minus_"
ITEMS = [
    ("hp", "あなたの残りHP"),
    ("heal", "自己回復が使えるか"),
    ("ail", "あなたの異常状態・自己浄化"),
    ("priest", "僧侶（回復役）の状態"),
    ("purify", "僧侶の浄化が使えるか"),
    ("buffed", "攻撃強化・魔力増幅がかかっている相手"),
    ("nbuff", "パーティのバフの数"),
    ("targets", "単体行動で狙える相手（挑発）"),
    ("kill", "通常攻撃で倒せる相手"),
    ("sleepable", "眠りの息が効く相手"),
    ("asleep", "眠っている相手"),
    ("poisoned", "毒の相手"),
    ("party_hp", "パーティの残りHP（合計）"),
]
ITEM_IDS = [i for i, _ in ITEMS]
ITEM_LABEL = dict(ITEMS)


def item_of(key: str, names: P.Names) -> str:
    """判断の材料の項目名から、どの項目かを返す"""
    s, n, p = names.skill, names.char, names.pskill
    table = {
        "あなたの残りHP": "hp",
        s("自己回復"): "heal",
        "あなたの異常状態": "ail",
        s("自己浄化"): "ail",
        f"{n('僧侶')}（回復役）": "priest",
        "攻撃強化・魔力増幅がかかっている相手": "buffed",
        "パーティにかかっているバフの数": "nbuff",
        "単体行動で狙える相手": "targets",
        f"{s('通常攻撃')}で倒せる相手": "kill",
        f"{s('眠りの息')}が効く相手": "sleepable",
        "眠っている相手": "asleep",
        "毒の相手": "poisoned",
        "パーティの残りHP（合計）": "party_hp",
    }
    if key in table:
        return table[key]
    if key.startswith(f"{n('僧侶')}の{p('浄化')}"):
        return "purify"
    raise KeyError(f"判断の材料の項目が分からない: {key}")


def facts_minus(st: dict, names: P.Names, drop: str) -> list:
    return [(k, v) for k, v in PF.facts(st, names) if item_of(k, names) != drop]


def abst_name(item: str) -> str:
    return PREFIX + item


def _wrap(render, fmt):
    """abst="facts_minus_<id>" のときは calc として書き出し、判断の材料（その項目を外したもの）を差し込む。
    書き方は prompt_facts.py の facts とまったく同じ"""
    def f(st, names, abst, info):
        if not abst.startswith(PREFIX):
            return render(st, names, abst, info)
        drop = abst[len(PREFIX):]
        if drop not in ITEM_LABEL:
            raise ValueError(f"項目がない: {drop}")
        base = render(st, names, "calc", info)
        if info == "self":
            return base
        fs = facts_minus(st, names, drop)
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
    f._ablate_wrapped = True
    return f


def install():
    for fmt, render in list(P.RENDER.items()):
        if not getattr(render, "_ablate_wrapped", False):
            P.RENDER[fmt] = _wrap(render, fmt)


install()


if __name__ == "__main__":
    import judge_test as J
    import llm_experiment as E
    item = sys.argv[1] if len(sys.argv) > 1 else "kill"
    states = J.collect(3000)
    i, o = next((i, o) for i, o in enumerate(states) if o["state"]["boss"]["ailments"])
    st = E.reorder(o["state"], "shuffle", i)
    full = P.build_prompt(st, "nl", "facts")["user"].splitlines()
    cut = P.build_prompt(st, "nl", abst_name(item))["user"].splitlines()
    print(f"######## facts（{i + 1}番目の局面）########")
    print(next(l for l in full if l.startswith("判断の材料")))
    print(f"\n######## facts_minus_{item}（{ITEM_LABEL[item]}を外す）########")
    print(next(l for l in cut if l.startswith("判断の材料")))
