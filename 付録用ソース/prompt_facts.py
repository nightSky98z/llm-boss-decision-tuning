"""抽象度 facts（計算済み＋判断の材料）を prompt_formats に足す部品

■ 目的
  状態から機械的に言える事実（判断の材料）を添えると、LLMボスの判断が良くなるかを調べるためのプロンプトを作る。

■ やり方
  import したときだけ、prompt_formats に抽象度 "facts" が加わる（raw・disc・calc のプロンプトは1文字も変わらない）。
  facts は calc と同じ内容（期待ダメージなど）の後ろ、「いま使える行動」の直前に、判断の材料14項目を並べる。
  どの行動がよいかは書かない。
  使うファイル：llm_experiment_facts.py（開ループ）・llm_closed_loop_facts.py（閉ループ）など

■ 回し方
  python prompt_facts.py     # プロンプトの見本を表示する
  ほかのファイルからは import して使う

■ 保存先
  なし（画面に表示するだけ）
"""
from __future__ import annotations

import json

import battle_sim as B
import prompt_formats as P

ABST_FACTS = "facts"


def facts(st: dict, names: P.Names) -> list:
    """状態から機械的に求めた事実を (項目, 内容) の並びで返す。行動の良し悪しは書かない"""
    b, s, n, p = st["boss"], names.skill, names.char, names.pskill
    cds = b["cooldowns"]
    ready = lambda a: "使える" if a in st["available"] else (
        f"クールタイム中（残{cds[a]}ターン）" if a in cds else "使えない")
    out = [("あなたの残りHP", f"{round(100 * b['hp'] / b['max_hp'])}%（フェーズ{b['phase']}）"),
           (s("自己回復"), f"{ready('自己回復')}（最大HPの{round(B.SELF_HEAL_RATIO * 100)}%回復）")]
    ail = "、".join(k + (f"（毎ターン{b['poison_dmg']}）" if k == "毒" else "") for k in b["ailments"]) or "なし"
    out.append(("あなたの異常状態", ail))
    if b["ailments"]:
        out.append((s("自己浄化"), ready("自己浄化")))
    alive = [h for h in st["heroes"] if h["hp"] > 0]
    pr = next((h for h in st["heroes"] if h["name"] == "僧侶"), None)
    if pr is None or pr["hp"] == 0:
        pr_state, cl = "戦闘不能", "使えない（僧侶が戦闘不能）"
    elif "眠り" in pr["ailments"]:
        pr_state, cl = "眠っていて次の行動ができない", "使えない（僧侶が眠っている）"
    elif "浄化" in pr["cooldowns"]:
        pr_state, cl = "動ける", f"クールタイム中（残{pr['cooldowns']['浄化']}ターン）"
    elif pr["mp"] < B.COST["浄化"]:
        pr_state, cl = "動ける", "MP不足で使えない"
    else:
        pr_state, cl = "動ける", "すぐ使える"
    out.append((f"{n('僧侶')}（回復役）", pr_state))
    out.append((f"{n('僧侶')}の{p('浄化')}（パーティ全員の異常状態を解除）", cl))
    up = [f"{n(h['name'])}（" + "・".join(f"{k}残{t}" for k, t in h["buffs"].items() if k in ("攻撃強化", "魔力増幅"))
          + "）" for h in alive if any(k in h["buffs"] for k in ("攻撃強化", "魔力増幅"))]
    out.append(("攻撃強化・魔力増幅がかかっている相手", "、".join(up) or "いない"))
    out.append(("パーティにかかっているバフの数", f"{sum(len(h['buffs']) for h in alive)}個"))
    targets = [h for h in alive if h["name"] in st["targets"]]
    taunt = len(targets) == 1 and len(alive) > 1
    out.append(("単体行動で狙える相手", f"{n(targets[0]['name'])}だけ（挑発中）" if taunt
                else "、".join(n(h["name"]) for h in targets)))
    kill = [f"{n(h['name'])}（HP{h['hp']}）" for h in targets if h.get("calc", {}).get("kill")]
    out.append((f"{s('通常攻撃')}で倒せる相手", "、".join(kill) or "いない"))
    sleepable = [n(h["name"]) for h in targets if "眠り" not in h["ailments"] and not h["sleep_guard"]]
    out.append((f"{s('眠りの息')}が効く相手", "、".join(sleepable) or "いない"))
    out.append(("眠っている相手", "、".join(n(h["name"]) for h in alive if "眠り" in h["ailments"]) or "いない"))
    out.append(("毒の相手", "、".join(n(h["name"]) for h in alive if "毒" in h["ailments"]) or "いない"))
    hp_sum, hp_max = sum(h["hp"] for h in alive), sum(h["max_hp"] for h in st["heroes"])
    out.append(("パーティの残りHP（合計）", f"{round(100 * hp_sum / hp_max)}%（立っているのは{len(alive)}人）"))
    return out


def _wrap(render, fmt):
    """abst="facts" のときは calc として書き出し、「いま使える行動」の前に判断の材料を差し込む"""
    def f(st, names, abst, info):
        if abst != ABST_FACTS:
            return render(st, names, abst, info)
        base = render(st, names, "calc", info)
        if info == "self":
            return base
        fs = facts(st, names)
        if fmt == "json":
            obj = json.loads(base)
            acts = obj.pop("使える行動")
            obj["判断の材料"] = {k: v for k, v in fs}
            obj["使える行動"] = acts
            return json.dumps(obj, ensure_ascii=False, indent=1)
        head, last = base.rsplit("\n", 1)   # 最後の行は「いま使える行動」
        if fmt == "nl":
            mid = "判断の材料として、" + "。".join(f"{k}は{v}" for k, v in fs) + "。"
        else:
            mid = "判断の材料:\n" + "\n".join(f"- {k}: {v}" for k, v in fs)
        return head + "\n" + mid + "\n" + last
    f._facts_wrapped = True
    return f


def install():
    """prompt_formats.RENDER に "facts" の書き出しを足す（何度呼んでも1回だけ）"""
    for fmt, render in list(P.RENDER.items()):
        if not getattr(render, "_facts_wrapped", False):
            P.RENDER[fmt] = _wrap(render, fmt)


install()


if __name__ == "__main__":
    import llm_experiment as E
    st = E.collect_states(6)[5]
    for fmt in ("lines", "json", "nl"):
        print(f"===== {fmt} × facts =====")
        print(P.build_prompt(st, fmt, ABST_FACTS)["user"])
        print()
