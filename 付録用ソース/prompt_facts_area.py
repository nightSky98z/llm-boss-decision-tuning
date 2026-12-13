"""抽象度 facts_area（判断の材料に「全体攻撃でその相手を倒せるか」を足したもの）を足す部品

■ 目的
  とどめの誤りへの対策（案1、llm_area_facts.py）のためのプロンプトを作る。LLMは倒せる相手を知っていても、
  全体攻撃で倒せると思い込んで全体攻撃を選ぶことが多かった。

■ やり方
  import したときだけ、抽象度 "facts_area" が加わる。判断の材料の「通常攻撃で倒せる相手」のすぐ後に、
  いま使える全体攻撃ごとの「〇〇で倒せる相手」を足す。どの行動がよいかは書かない。
    例）通常攻撃で倒せる相手は魔法使い（HP96）。なぎ払いで倒せる相手はいない。
        毒の霧で倒せる相手はいない（毒の霧は直接のダメージがない）。
  「倒せる」の決め方は通常攻撃と同じ（期待ダメージ×0.9 がいまのHP以上）。全体攻撃は挑発に関係なく全員に当たるので、
  立っている全員について調べる。期待ダメージは prompt_formats.capture のときに求めて、各キャラの "area" に入れておく。

■ 回し方
  python prompt_facts_area.py     # プロンプトの見本を表示する
  ほかのファイルからは import して使う

■ 保存先
  なし（画面に表示するだけ）
"""
from __future__ import annotations

import json

import battle_sim as B
import prompt_formats as P
import prompt_facts as PF

ABST_FACTS_AREA = "facts_area"
AREA = ["なぎ払い", "炎のブレス", "冷気のブレス"]
KILL_RATIO = 0.9          # 通常攻撃の「倒せる」と同じ基準


# ---------------------------------------------------------------- 局面の記録に全体攻撃の期待ダメージを足す
def _area_expected(bt: B.Battle, h) -> dict:
    return {"なぎ払い": bt.boss_phys_expected(h, B.SWEEP_POWER),
            "炎のブレス": bt.breath_expected(h, "炎"),
            "冷気のブレス": bt.breath_expected(h, "冷")}


def _wrap_capture(capture):
    def f(bt):
        st = capture(bt)
        for d, h in zip(st["heroes"], bt.heroes):
            if h.alive:
                exp = _area_expected(bt, h)
                d["area"] = {a: round(v) for a, v in exp.items()}
                d["area_kill"] = {a: v * KILL_RATIO >= h.hp for a, v in exp.items()}
        return st
    f._area_wrapped = True
    return f


# ---------------------------------------------------------------- 判断の材料
def area_facts(st: dict, names: P.Names) -> list:
    """いま使える全体攻撃ごとの「倒せる相手」を (項目, 内容) の並びで返す"""
    s, n = names.skill, names.char
    alive = [h for h in st["heroes"] if h["hp"] > 0]
    out = []
    for a in AREA:
        if a not in st["available"]:
            continue
        kill = [f"{n(h['name'])}（HP{h['hp']}）" for h in alive if h.get("area_kill", {}).get(a)]
        out.append((f"{s(a)}で倒せる相手", "、".join(kill) or "いない"))
    if "毒の霧" in st["available"]:
        out.append((f"{s('毒の霧')}で倒せる相手", f"いない（{s('毒の霧')}は直接のダメージがない）"))
    return out


def facts_area(st: dict, names: P.Names) -> list:
    fs = PF.facts(st, names)
    key = f"{names.skill('通常攻撃')}で倒せる相手"
    i = next(j for j, (k, _) in enumerate(fs) if k == key)
    return fs[:i + 1] + area_facts(st, names) + fs[i + 1:]


def _wrap(render, fmt):
    """abst="facts_area" のときは calc として書き出し、「いま使える行動」の前に判断の材料（全体攻撃つき）を差し込む。
    書き方は prompt_facts.py の facts とまったく同じ"""
    def f(st, names, abst, info):
        if abst != ABST_FACTS_AREA:
            return render(st, names, abst, info)
        base = render(st, names, "calc", info)
        if info == "self":
            return base
        fs = facts_area(st, names)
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
    f._area_wrapped = True
    return f


def install():
    """capture と RENDER を差し替える（何度呼んでも1回だけ）"""
    if not getattr(P.capture, "_area_wrapped", False):
        P.capture = _wrap_capture(P.capture)
    for fmt, render in list(P.RENDER.items()):
        if not getattr(render, "_area_wrapped", False):
            P.RENDER[fmt] = _wrap(render, fmt)


install()


if __name__ == "__main__":
    import judge_test as J
    import llm_experiment as E
    states = J.collect(3000)
    i, o = next((i, o) for i, o in enumerate(states) if any(it["sub"] == "kill" for it in o["items"]))
    st = E.reorder(o["state"], "shuffle", i)
    for fmt in ("nl", "lines"):
        print(f"\n######## {fmt}-facts_area（{i + 1}番目の局面）########")
        print(P.build_prompt(st, fmt, ABST_FACTS_AREA)["user"])
