"""判断の材料の先頭に「魔法使いの大技」と「パーティのバフ」を目立たせて足した抽象度を足す部品

■ 目的
  バフ重視への対策（案b、llm_buff_alert.py）で、LLM自身が大技への備えとバフ解除を判断できるかを調べるための
  プロンプトを作る。

■ やり方
  import したときだけ、次の抽象度が加わる。どちらも「どの行動がよいか」は書かない。
    facts_alert        : facts の先頭に2項目を足す
                           魔法使いの大技（BP・魔力増幅の有無と残りターン・眠りの息が効くか・
                           次の大魔法の予想ダメージ（あなたの最大HPに対する割合も）・いま撃てるか）、
                           パーティのバフ（合計の個数と、誰に何がかかっているか）
    facts_alert_effect : facts_alert に、打ち消す手段の効果を書き足す
                           （眠らせると次の行動を1回止められる／魔力増幅を消すと威力は2/3／バフ解除でバフはすべて消える）
  予想ダメージは battle_sim と同じ式で、乱数は含めない。魔法使いはBPを最大3つぎ込める。

■ 回し方
  python prompt_facts_alert.py     # プロンプトの見本を表示する
  ほかのファイルからは import して使う

■ 保存先
  なし（画面に表示するだけ）
"""
from __future__ import annotations

import json

import battle_sim as B
import prompt_formats as P
import prompt_facts as PF

ABSTS = ("facts_alert", "facts_alert_effect")


def nuke_expected(mage: dict) -> float:
    """次の大魔法の予想ダメージ（battle_sim.hero_mag_expected × (1+BP) と同じ。乱数なし）"""
    mag = B.HERO_DEFS["魔法使い"][3] * (B.MAG_UP if "魔力増幅" in mage["buffs"] else 1.0)
    mult = B.DMG_UP if "攻撃強化" in mage["buffs"] else 1.0
    use = min(B.BP_USE_MAX, mage["bp"])
    return mag * B.MAG_POWER["大魔法"] * B.ratio(B.BOSS_DEF["mdf"]) * mult * (1 + use)


def alert_items(st: dict, names: P.Names, effect: bool) -> list:
    n, p = names.char, names.pskill
    out = []
    mage = next(h for h in st["heroes"] if h["name"] == "魔法使い")
    key = f"{n('魔法使い')}の大技"
    if mage["hp"] <= 0:
        out.append((key, f"{n('魔法使い')}は戦闘不能"))
    else:
        amp = mage["buffs"].get("魔力増幅")
        use = min(B.BP_USE_MAX, mage["bp"])
        alive = [h for h in st["heroes"] if h["hp"] > 0]
        taunt = len(st["targets"]) == 1 and len(alive) > 1 and "魔法使い" not in st["targets"]
        if "眠り" in mage["ailments"]:
            sleep = "眠っている"
        elif mage["sleep_guard"]:
            sleep = f"{names.skill('眠りの息')}が効かない（目覚めた直後）"
        elif taunt:
            sleep = f"挑発中なので{names.skill('眠りの息')}で狙えない"
        else:
            sleep = f"{names.skill('眠りの息')}が効く"
        dmg = nuke_expected(mage)
        pct = round(100 * dmg / st["boss"]["max_hp"])
        cannot = []
        if "眠り" in mage["ailments"]:
            cannot.append("眠っている")
        if mage["mp"] < B.COST["大魔法"]:
            cannot.append("MP不足")
        if "大魔法" in mage["cooldowns"]:
            cannot.append(f"クールタイム中（残{mage['cooldowns']['大魔法']}ターン）")
        v = (f"BP{mage['bp']}（大技に{use}つぎ込める）、{p('魔力増幅')}"
             + (f"あり（残{amp}ターン）" if amp else "なし") + f"、{sleep}。"
             + f"次の{p('大魔法')}の予想ダメージは約{round(dmg)}（あなたの最大HPの{pct}%）"
             + (f"。ただしいまは撃てない（{'・'.join(cannot)}）" if cannot else "、いま撃てる"))
        if effect:
            v += (f"。眠らせると{n('魔法使い')}の次の行動を1回止められ、"
                  f"{names.skill('バフ解除')}で{p('魔力増幅')}を消すと威力は2/3になる")
        out.append((key, v))
    alive = [h for h in st["heroes"] if h["hp"] > 0]
    total = sum(len(h["buffs"]) for h in alive)
    detail = "、".join(f"{n(h['name'])}：" + "・".join(h["buffs"]) for h in alive if h["buffs"])
    v = f"合計{total}個" + (f"（{detail}）" if detail else "")
    if effect and total:
        v += f"。{names.skill('バフ解除')}を使うと、これらはすべて消える"
    out.append(("パーティのバフ", v))
    return out


def facts_alert(st: dict, names: P.Names, effect: bool) -> list:
    return alert_items(st, names, effect) + PF.facts(st, names)


def _wrap(render, fmt):
    """abst が facts_alert(_effect) のときは calc として書き出し、判断の材料を差し込む。書き方は prompt_facts.py と同じ"""
    def f(st, names, abst, info):
        if abst not in ABSTS:
            return render(st, names, abst, info)
        base = render(st, names, "calc", info)
        if info == "self":
            return base
        fs = facts_alert(st, names, effect=abst == "facts_alert_effect")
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
    f._alert_wrapped = True
    return f


def install():
    for fmt, render in list(P.RENDER.items()):
        if not getattr(render, "_alert_wrapped", False):
            P.RENDER[fmt] = _wrap(render, fmt)


install()


if __name__ == "__main__":
    import judge_test as J
    import llm_experiment as E
    states = J.collect(3000)
    i = next(i for i, o in enumerate(states)
             if any(it["sub"] == "nuke" for it in o["items"]) and sum(len(h["buffs"]) for h in o["state"]["heroes"]) >= 3)
    st = E.reorder(states[i]["state"], "shuffle", i)
    for abst in ("facts",) + ABSTS:
        line = next(l for l in P.build_prompt(st, "nl", abst)["user"].splitlines() if l.startswith("判断の材料"))
        print(f"######## {abst}（{i + 1}番目の局面）########\n{line}\n")
