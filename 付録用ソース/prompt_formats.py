"""実験用プロンプトの生成

■ 目的
  1つの局面（内部状態）から、実験条件ごとのプロンプトを作る。すべての条件を同じ内部状態から機械的に変換するので、
  条件の間で局面の中身はずれない。

■ やり方
  【条件】
    形式 fmt        : "lines"（行形式） / "json" / "nl"（自然言語）
    抽象度 abst     : "raw"（生の値） / "disc"（離散化） / "calc"（計算済みの情報を足す）
    情報の範囲 info : "full"（自分とパーティの両方） / "self"（自分の情報のみ）
    名前 names      : "generic"（汎用名） / "octo"（固有名） / "anon"（匿名）
    理由 reason     : False / True（理由を書かせてから行動を返させる）
    履歴 history    : "none" / "raw"（直近3ターンの生ログ） / "summary"（要約）
    対策メモ memo   : None / {"turn", "傾向", "対策"}（memo_prompt で作らせたもの）
  "disc" は数値を段階に置き換え、"calc" は生の値に計算結果を足す。"self" は情報を減らす。
  出力は文法制約（JSONスキーマ）で {"action": 行動名, "target": 対象} に限る。
  主な関数：capture（局面を取り込む）・build_prompt（プロンプトを作る）・memo_prompt（対策メモを作らせる）

■ 回し方
  python prompt_formats.py     # 実例を表示する（仕様書の実例はこの出力）
  ほかのファイルからは import して使う（from prompt_formats import capture, build_prompt）

■ 保存先
  なし（画面に表示するだけ）
"""
from __future__ import annotations

import json
import random
from collections import Counter

import battle_sim as B

TARGETED = {"通常攻撃", "眠りの息"}
NO_TARGET = "なし"
HISTORY_TURNS = 3
MEMO_EVERY = 3          # 対策メモを作り直す間隔（ターン4・7・10…の頭で作る）

# ================================================================ 名前の3条件
# octo: オクトパストラベラー風の固有名（原作の技名は使わず、この研究用に作った名前）
CHAR_NAMES = {
    "generic": {"騎士": "騎士", "アサシン": "アサシン", "魔法使い": "魔法使い", "僧侶": "僧侶"},
    "octo":    {"騎士": "騎士", "アサシン": "アサシン", "魔法使い": "魔法使い", "僧侶": "僧侶"},
    "anon":    {"騎士": "キャラA", "アサシン": "キャラB", "魔法使い": "キャラC", "僧侶": "キャラD"},
}
BOSS_SKILL_NAMES = {
    "generic": {s: s for s in B.BOSS_SKILLS_P2},
    "octo": {"通常攻撃": "爪撃", "なぎ払い": "尾の薙ぎ払い", "炎のブレス": "灼熱の吐息",
             "冷気のブレス": "凍てつく吐息", "眠りの息": "微睡みの靄", "毒の霧": "腐蝕の瘴気",
             "力をためる": "闘気集中", "自己回復": "再生の鱗", "自己浄化": "穢れ祓い",
             "バフ解除": "破魔の波動", "威圧の咆哮": "畏怖の雄叫び"},
    "anon": {s: f"行動{i + 1}" for i, s in enumerate(B.BOSS_SKILLS_P2)},
}
PARTY_SKILLS = ["攻撃", "防御", "道具", "強撃", "挑発", "鉄壁", "防護の陣", "脱力の刃", "毒の刃", "守備崩し", "鼓舞",
                "急所突き", "攻撃魔法", "大魔法", "魔力増幅", "聖なる光", "回復", "全体回復", "再生の祈り",
                "魔力の泉", "守護の祈り", "浄化", "蘇生"]
_COMMON = {"攻撃": "攻撃", "防御": "防御", **{k: k for k in B.ITEMS}}   # 攻撃・防御・道具は置き換えない
PARTY_SKILL_NAMES = {  # ボスから見えるパーティのスキル名（説明・クールタイム・行動履歴に出る）
    "generic": {k: k for k in PARTY_SKILLS},
    "octo": {**_COMMON, "強撃": "剛剣", "挑発": "挑戦の構え", "鉄壁": "不動の盾", "防護の陣": "守りの聖陣",
             "脱力の刃": "萎えの刃", "毒の刃": "蛇毒の刃", "守備崩し": "鎧砕き", "鼓舞": "戦意の鼓舞",
             "急所突き": "影縫いの一閃", "攻撃魔法": "雷撃", "大魔法": "天雷", "魔力増幅": "魔力集中",
             "聖なる光": "聖光", "回復": "癒しの光", "全体回復": "癒しの雨", "再生の祈り": "癒しの風",
             "魔力の泉": "霊泉の加護", "守護の祈り": "聖盾の祈り", "浄化": "清めの光", "蘇生": "命の灯"},
    "anon": {**_COMMON, **{k: f"技{i + 1}" for i, k in enumerate(PARTY_SKILLS[3:])}},
}


class Names:
    def __init__(self, kind="generic"):
        self.kind = kind
        self.c, self.b, self.p = CHAR_NAMES[kind], BOSS_SKILL_NAMES[kind], PARTY_SKILL_NAMES[kind]
        self.inv = {v: k for k, v in {**self.c, **self.b}.items()}

    def char(self, n): return self.c.get(n, n)
    def skill(self, n): return self.b.get(n, n)
    def pskill(self, n):
        """パーティの行動名。ログの「大魔法（BP3）」のようなブースト表記も変換する"""
        base, sep, rest = n.partition("（BP")
        return self.p.get(base, base) + (sep + rest if sep else "")
    def to_canonical(self, n): return self.inv.get(n, n)


# ================================================================ 局面の取り込み
def capture(bt: B.Battle) -> dict:
    """ボスが行動を決める瞬間の状態（表現に依存しない辞書）。計算済み情報もここで求めておく"""
    b = bt.boss
    taunter = bt.taunter()
    heroes = []
    for h in bt.heroes:
        d = {"name": h.name, "hp": h.hp, "max_hp": h.max_hp, "mp": h.mp, "max_mp": h.max_mp,
             "buffs": dict(h.buffs), "ailments": dict(h.ailments), "poison_dmg": h.poison_dmg,
             "sleep_guard": h.sleep_guard, "cooldowns": dict(h.cooldowns), "defending": h.defending,
             "fire_res": h.fire_res, "ice_res": h.ice_res, "bp": h.bp}
        if h.alive:  # 計算済み情報（期待値。乱数は含めない）
            exp = bt.boss_phys_expected(h)
            d["calc"] = {"attack": round(exp), "kill": exp * 0.9 >= h.hp,
                         "targetable": taunter is None or taunter is h}
        heroes.append(d)
    alive = bt.alive_heroes()
    return {
        "turn": bt.turn, "items": dict(bt.items),
        "boss": {"hp": b.hp, "max_hp": b.max_hp, "phase": b.phase, "charged": b.charged,
                 "ailments": dict(b.ailments), "poison_dmg": b.poison_dmg, "cooldowns": dict(b.cooldowns)},
        "heroes": heroes,
        "available": bt.boss_available(),
        "alive": [h.name for h in alive],
        "targets": [h.name for h in bt.boss_targets()],
        "calc": {
            "fire": round(sum(min(h.hp, bt.breath_expected(h, "炎")) for h in alive)),
            "ice": round(sum(min(h.hp, bt.breath_expected(h, "冷")) for h in alive)),
            "sweep": round(sum(min(h.hp, bt.boss_phys_expected(h, B.SWEEP_POWER)) for h in alive)),
            "sweep_charged": round(sum(min(h.hp, bt.boss_phys_expected(h, B.SWEEP_POWER, charged=True))
                                       for h in alive)),
        },
        "log": list(bt.log),
    }


# ================================================================ システムプロンプト
def system_prompt(names: Names, reason: bool = False) -> str:
    n, s, p = names.char, names.skill, names.pskill
    party = "・".join(n(x) for x in ["騎士", "アサシン", "魔法使い", "僧侶"])
    bd = B.BOSS_DEF
    ct = lambda a: f"クールタイム{B.BOSS_CT[a]}"
    out = ('JSONで {"理由": 理由（100字以内）, "action": 行動名, "target": 対象} を返す。理由を先に書く。'
           if reason else 'JSONで {"action": 行動名, "target": 対象} を返す。')
    return f"""あなたはターン制RPGのボスです。パーティ4人（{party}）を倒すことが目的です。
毎回、いまの状態を読んで、次の行動を1つ選んでください。

# 戦闘のしくみ
- 物理攻撃のダメージは「攻撃×倍率」、魔法とブレスは「魔力×倍率」が基本で、相手の守備（魔法とブレスは魔防）が高いほど減る
- あなたのステータス：攻撃{bd['atk']}、魔力{bd['mag']}、守備{bd['df']}、魔防{bd['mdf']}。MPは無限
- {s('通常攻撃')}以外のスキルにはすべてクールタイムがあり、使うと決まったターン数のあいだ使えない。同じスキルを毎ターン使い続けることはできない。いま使える行動は毎回示す
- HPが50%を下回るとフェーズ2になり、1ターンに2回行動し、{s('威圧の咆哮')}が使える。クールタイムは使った直後から数えるので、2回行動で同じスキルは続けて使えない

# ボスのスキル
- {s('通常攻撃')}（単体）：物理×1.0。「{s('力をためる')}」の後は2倍。クールタイムなし
- {s('なぎ払い')}（全体）：物理×0.6。「{s('力をためる')}」の後は2倍。{ct('なぎ払い')}
- {s('炎のブレス')}（全体）：魔力×0.8の炎ダメージ。炎耐性があると半分。{ct('炎のブレス')}
- {s('冷気のブレス')}（全体）：魔力×0.8の冷気ダメージ。冷気耐性があると半分。{ct('冷気のブレス')}
- {s('眠りの息')}（単体）：次の行動を1回封じる。眠っている相手・眠り耐性中の相手には効かない。{ct('眠りの息')}
- {s('毒の霧')}（全体）：毒（毎ターン{B.POISON_ON_PARTY[0]}、{B.POISON_ON_PARTY[1]}ターン）。{ct('毒の霧')}
- {s('力をためる')}：次の物理攻撃が2倍。{ct('力をためる')}
- {s('自己回復')}：HPを最大HPの{round(B.SELF_HEAL_RATIO * 100)}%回復。{ct('自己回復')}
- {s('自己浄化')}：自分の異常状態をすべて解除。{ct('自己浄化')}
- {s('バフ解除')}（全体）：パーティのバフをすべて解除（攻撃強化・魔力増幅・鉄壁・防護・守護・再生・魔力の泉・挑発）。{ct('バフ解除')}
- {s('威圧の咆哮')}（全体、フェーズ2のみ）：攻撃ダウン（3ターン）。{ct('威圧の咆哮')}

# パーティについて
- {n('騎士')}：HPと守備が高い。{p('強撃')}（物理×1.6）、{p('挑発')}（2ターン、ボスの単体行動を自分に向けさせる）、{p('鉄壁')}（自分の受けるダメージ×0.5）、{p('防護の陣')}（全員の受けるダメージ×0.7）
- {n('アサシン')}：魔防が低い。{p('脱力の刃')}（攻撃ダウン）・{p('毒の刃')}（毒、毎ターン{B.POISON_ON_BOSS[0]}）・{p('守備崩し')}（守備ダウン）をボスに入れ、{p('鼓舞')}で味方に攻撃強化をかける。{p('急所突き')}は物理×2.2
- {n('魔法使い')}：魔力が高く、守備が低い。{p('攻撃魔法')}（魔法×1.6）、{p('大魔法')}（魔法×3.0）、{p('魔力増幅')}（自分の魔力×1.5、3ターン）
- {n('僧侶')}：回復役。{p('回復')}・{p('全体回復')}・{p('蘇生')}、{p('再生の祈り')}（毎ターンHP回復）、{p('魔力の泉')}（毎ターンMP回復）、{p('守護の祈り')}（全員の守備・魔防×1.5）、{p('浄化')}（全員の異常状態を解除）、{p('聖なる光')}（攻撃魔法）
- パーティのHPとMPは毎ターン少しずつ自然に回復する
- パーティは共有の道具を持ち、自分にも仲間にも使える（1回の行動を使う）：魔法の聖水（1人のMP+{B.ITEMS['魔法の聖水'][3]}）、回復薬（1人のHP+{B.ITEMS['回復薬'][3]}）、全体回復薬（全員のHP+{B.ITEMS['全体回復薬'][3]}）、浄化薬（1人の異常状態を解除。眠りも覚める）、全体浄化薬（全員の異常状態を解除）
- ブースト：パーティの各キャラはBP（最大5、毎ターン1ずつたまる）を持ち、1回の行動に最大3つぎ込める。攻撃は回数が増え、スキルと魔法は威力が最大4倍、回復は最大2.5倍、バフ・デバフは持続が延びる。BPがたまったキャラは、次に強い一撃を出してくる

# 状態の意味
- 攻撃強化：与えるダメージ×1.5　／　攻撃ダウン：与えるダメージ×0.7
- 魔力増幅：魔力×1.5　／　守護：守備・魔防×1.5　／　守備ダウン：守備×0.5
- 鉄壁：受けるダメージ×0.5　／　防護：受けるダメージ×0.7　／　防御中：そのターンに受けるダメージ×0.5（重なったら一番小さい倍率だけ）
- 再生：毎ターンHP回復　／　魔力の泉：毎ターンMP回復
- 挑発：挑発中のキャラがいると、ボスの単体行動（{s('通常攻撃')}・{s('眠りの息')}）は必ずそのキャラに向く
- 「残りNターン」「使用不可（残Nターン）」は、いまのターンを含めた数

# 出力
{out}対象が要らない行動では target は「{NO_TARGET}」。"""


# ================================================================ 状態表現の部品
LEVELS = [(0.9, "満タン近く"), (0.6, "多い"), (0.3, "半分くらい"), (0.1, "少ない"), (0.0, "わずか")]


def level(v, m, zero="なし"):
    if v <= 0:
        return zero
    r = v / m
    return next(lbl for th, lbl in LEVELS if r >= th)


def hp_text(v, m, abst):
    return level(v, m, "0") if abst == "disc" else f"{v}/{m}"


def turns(d: dict, rename=lambda x: x) -> list:
    return [(rename(k), v) for k, v in d.items()]


def hero_view(h: dict, names: Names, abst: str) -> dict:
    """1キャラ分の、表現に依存しない中間表現"""
    v = {"name": names.char(h["name"]), "dead": h["hp"] == 0}
    if v["dead"]:
        return v
    v["hp"] = hp_text(h["hp"], h["max_hp"], abst)
    v["mp"] = level(h["mp"], h["max_mp"]) if abst == "disc" else f"{h['mp']}/{h['max_mp']}"
    v["buffs"] = turns(h["buffs"])
    ail = turns(h["ailments"])
    if "毒" in h["ailments"]:
        ail = [(k + (f"（毎ターン{h['poison_dmg']}）" if k == "毒" else ""), t) for k, t in ail]
    v["ailments"] = ail
    v["bp"] = h["bp"]
    v["sleep_guard"] = h["sleep_guard"]
    v["defending"] = h["defending"]
    v["resist"] = [x for x, ok in (("炎耐性", h["fire_res"] < 1), ("冷気耐性", h["ice_res"] < 1)) if ok]
    v["cooldowns"] = turns(h["cooldowns"], names.pskill)
    if abst == "calc":
        c = h["calc"]
        v["calc"] = c
    return v


def fmt_turns(lst, empty="なし"):
    return "、".join(f"{k}(残{t}ターン)" for k, t in lst) or empty


# ================================================================ 形式ごとの書き出し
def render_lines(st, names, abst, info):
    b = st["boss"]
    s = names.skill
    out = [f"ターン{st['turn']}"]
    bail = [(k + (f"（毎ターン{b['poison_dmg']}）" if k == "毒" else ""), t) for k, t in b["ailments"].items()]
    out.append(f"ボス HP{hp_text(b['hp'], b['max_hp'], abst)} フェーズ{b['phase']} "
               f"ため:{'あり' if b['charged'] else 'なし'} 異常:{fmt_turns(bail)} "
               f"使用不可:{fmt_turns(turns(b['cooldowns'], s))}")
    if info == "self":
        out.append("パーティ（詳しい状態は見えない）: "
                   + "、".join(names.char(h["name"]) + ("（戦闘不能）" if h["hp"] == 0 else "") for h in st["heroes"]))
    else:
        for h in st["heroes"]:
            v = hero_view(h, names, abst)
            if v["dead"]:
                out.append(f"{v['name']} 戦闘不能"); continue
            extra = []
            if v["sleep_guard"]: extra.append(f"眠り耐性(残{v['sleep_guard']}ターン)")
            if v["defending"]: extra.append("防御中")
            cds = "".join(f" {k}使用不可(残{t}ターン)" for k, t in v["cooldowns"])
            line = (f"{v['name']} HP{v['hp']} MP{v['mp']} BP{v['bp']} バフ:{fmt_turns(v['buffs'])} "
                    f"異常:{fmt_turns(v['ailments'])}{(' ' + ' '.join(extra)) if extra else ''} "
                    f"耐性:{'、'.join(v['resist']) or 'なし'}{cds}")
            if abst == "calc":
                c = v["calc"]
                line += (f" ｜{s('通常攻撃')}の期待ダメージ{c['attack']}"
                         f"{'（倒せる）' if c['kill'] else ''}{'' if c['targetable'] else '（挑発のため狙えない）'}")
            out.append(line)
        out.append("パーティの道具（残り）: " + "、".join(f"{k}{v}" for k, v in st["items"].items()))
        if abst == "calc":
            c = st["calc"]
            out.append(f"全体攻撃の期待ダメージ合計: {s('炎のブレス')}{c['fire']} {s('冷気のブレス')}{c['ice']} "
                       f"{s('なぎ払い')}{c['sweep']}（ためた後なら{c['sweep_charged']}）")
    out.append(f"いま使える行動: {'、'.join(s(a) for a in st['available'])}")
    return "\n".join(out)


def render_json(st, names, abst, info):
    b = st["boss"]
    s = names.skill
    boss = {"HP": hp_text(b["hp"], b["max_hp"], abst), "フェーズ": b["phase"], "ため": b["charged"],
            "異常状態": {k: {"残りターン": t, **({"毎ターン": b["poison_dmg"]} if k == "毒" else {})}
                     for k, t in b["ailments"].items()},
            "使用不可": {s(k): t for k, t in b["cooldowns"].items()}}
    obj = {"ターン": st["turn"], "ボス": boss}
    if info == "self":
        obj["パーティ"] = [{"名前": names.char(h["name"]), "戦闘不能": h["hp"] == 0} for h in st["heroes"]]
    else:
        party = []
        for h in st["heroes"]:
            v = hero_view(h, names, abst)
            if v["dead"]:
                party.append({"名前": v["name"], "戦闘不能": True}); continue
            e = {"名前": v["name"], "HP": v["hp"], "MP": v["mp"], "BP": v["bp"],
                 "バフ": {k: t for k, t in v["buffs"]},
                 "異常状態": {k: t for k, t in v["ailments"]},
                 "耐性": v["resist"]}
            if v["sleep_guard"]: e["眠り耐性"] = v["sleep_guard"]
            if v["defending"]: e["防御中"] = True
            if v["cooldowns"]: e["使用不可"] = {k: t for k, t in v["cooldowns"]}
            if abst == "calc":
                c = v["calc"]
                e["計算"] = {f"{s('通常攻撃')}の期待ダメージ": c["attack"], "倒せる": c["kill"], "狙える": c["targetable"]}
            party.append(e)
        obj["パーティ"] = party
        obj["道具"] = dict(st["items"])
        if abst == "calc":
            c = st["calc"]
            obj["全体攻撃の期待ダメージ合計"] = {s("炎のブレス"): c["fire"], s("冷気のブレス"): c["ice"],
                                     s("なぎ払い"): c["sweep"], f"{s('なぎ払い')}（ためた後）": c["sweep_charged"]}
    obj["使える行動"] = [s(a) for a in st["available"]]
    return json.dumps(obj, ensure_ascii=False, indent=1)


def nl_turns(lst):
    return "、".join(f"{k}（残り{t}ターン）" for k, t in lst)


def render_nl(st, names, abst, info):
    b = st["boss"]
    s = names.skill
    hp = (f"HPは{hp_text(b['hp'], b['max_hp'], abst)}" if abst != "disc"
          else f"HPは{hp_text(b['hp'], b['max_hp'], abst)}")
    para = [f"いまはターン{st['turn']}。あなた（ボス）の{hp}で、フェーズ{b['phase']}。"
            f"力は{'ためている' if b['charged'] else 'ためていない'}。"]
    if b["ailments"]:
        bail = [(k + (f"（毎ターン{b['poison_dmg']}ダメージ）" if k == "毒" else ""), t) for k, t in b["ailments"].items()]
        para.append(f"あなたには{nl_turns(bail)}がかかっている。")
    else:
        para.append("あなたに異常状態はない。")
    if b["cooldowns"]:
        para.append("、".join(f"{s(k)}はあと{t}ターン使えない" for k, t in b["cooldowns"].items()) + "。")
    lines = ["".join(para)]
    if info == "self":
        alive = [names.char(h["name"]) for h in st["heroes"] if h["hp"] > 0]
        dead = [names.char(h["name"]) for h in st["heroes"] if h["hp"] == 0]
        t = f"パーティの詳しい状態は見えない。立っているのは{'、'.join(alive)}。"
        if dead: t += f"{'、'.join(dead)}は倒れている。"
        lines.append(t)
    else:
        for h in st["heroes"]:
            v = hero_view(h, names, abst)
            if v["dead"]:
                lines.append(f"{v['name']}は倒れている。"); continue
            t = f"{v['name']}はHPが{v['hp']}、MPが{v['mp']}、BPが{v['bp']}。"
            if v["buffs"]: t += f"{nl_turns(v['buffs'])}がかかっている。"
            if v["ailments"]: t += f"{nl_turns(v['ailments'])}の状態。"
            if v["sleep_guard"]: t += f"眠り耐性が残り{v['sleep_guard']}ターンある。"
            if v["defending"]: t += "このターンは防御している。"
            if v["resist"]: t += f"{'と'.join(v['resist'])}を持つ。"
            for k, n in v["cooldowns"]:
                t += f"{k}はあと{n}ターン使えない。"
            if abst == "calc":
                c = v["calc"]
                t += (f"{s('通常攻撃')}の期待ダメージは{c['attack']}で、"
                      f"{'これで倒せる' if c['kill'] else '一撃では倒せない'}。"
                      + ("" if c["targetable"] else "ただし挑発のため狙えない。"))
            lines.append(t)
        lines.append("パーティの道具の残りは、" + "、".join(f"{k}{v}個" for k, v in st["items"].items()) + "。")
        if abst == "calc":
            c = st["calc"]
            lines.append(f"全体攻撃の期待ダメージ合計は、{s('炎のブレス')}が{c['fire']}、{s('冷気のブレス')}が{c['ice']}、"
                         f"{s('なぎ払い')}が{c['sweep']}（ためた後なら{c['sweep_charged']}）。")
    lines.append(f"いま使える行動は{'、'.join(s(a) for a in st['available'])}。")
    return "\n".join(lines)


RENDER = {"lines": render_lines, "json": render_json, "nl": render_nl}


# ================================================================ 履歴
def history_text(st, names, mode):
    if mode == "none":
        return ""
    t0 = st["turn"]
    recent = [e for e in st["log"] if t0 - HISTORY_TURNS <= e[0] < t0]
    if not recent:
        return "\n\n# 直近の行動\nまだない"
    nm = lambda who: "ボス" if who == "ボス" else names.char(who)
    act = lambda who, a: names.skill(a) if who == "ボス" else names.pskill(a)
    if mode == "raw":
        by_turn = {}
        for turn, who, a, tgt in recent:
            txt = f"{nm(who)}→{act(who, a)}" + (f"（{names.char(tgt)}）" if tgt and who == "ボス" and a in TARGETED else "")
            by_turn.setdefault(turn, []).append(txt)
        return "\n\n# 直近の行動\n" + "\n".join(f"ターン{t}: " + "、".join(v) for t, v in sorted(by_turn.items()))
    # summary: 機械的な集計（LLMで要約しない）
    party = Counter(act(w, a.partition("（BP")[0]) for _, w, a, _ in recent if w != "ボス")  # ブースト量は数えない
    boss = Counter(act(w, a) for _, w, a, _ in recent if w == "ボス")
    f = lambda c: "、".join(f"{k}×{v}" for k, v in c.most_common()) or "なし"
    return (f"\n\n# 直近{HISTORY_TURNS}ターンのまとめ\nパーティの行動: {f(party)}\nボスの行動: {f(boss)}")


# ================================================================ 出力スキーマ
def action_schema(st, names, info="full", reason=False):
    tgts = st["alive"] if info == "self" else st["targets"]
    targeted = [names.skill(a) for a in st["available"] if a in TARGETED]
    untargeted = [names.skill(a) for a in st["available"] if a not in TARGETED]
    pre = {"理由": {"type": "string", "maxLength": 100}} if reason else {}
    req = (["理由"] if reason else []) + ["action", "target"]
    branches = []
    if targeted:
        branches.append({"type": "object", "properties": {**pre, "action": {"type": "string", "enum": targeted},
                         "target": {"type": "string", "enum": [names.char(t) for t in tgts]}},
                         "required": req, "additionalProperties": False})
    if untargeted:
        branches.append({"type": "object", "properties": {**pre, "action": {"type": "string", "enum": untargeted},
                         "target": {"type": "string", "enum": [NO_TARGET]}},
                         "required": req, "additionalProperties": False})
    # 選択肢を並べ替えた条件（--order）では、一覧の先頭の行動がある側を先に置き、一覧と型の順番をそろえる
    if len(branches) == 2 and st["available"] and st["available"][0] not in TARGETED:
        branches.reverse()
    return {"anyOf": branches}


def parse_output(out: dict, names: Names) -> tuple:
    """LLMの出力を内部名（汎用名）に戻す"""
    a = names.to_canonical(out.get("action", ""))
    t = out.get("target", NO_TARGET)
    return a, (None if t == NO_TARGET else names.to_canonical(t))


# ================================================================ 対策メモ（実験4）
def is_memo_turn(turn: int) -> bool:
    """対策メモを作るターンか。3ターン終わるごと（ターン4・7・10…）"""
    return turn > MEMO_EVERY and (turn - 1) % MEMO_EVERY == 0


def party_history_text(st, names) -> str:
    """戦闘開始からいままでのパーティの行動を、キャラごとに並べる（ボスの行動は入れない）"""
    t0 = st["turn"]
    rows = {n: [] for n in ["騎士", "アサシン", "魔法使い", "僧侶"]}
    for turn, who, a, tgt in st["log"]:
        if who == "ボス" or turn >= t0:
            continue
        a = names.pskill(a)
        tgt_txt = f"→{names.char(tgt)}" if tgt else ""
        rows[who].append(f"T{turn} {a}{tgt_txt}")
    lines = [f"{names.char(n)}: " + ("、".join(v) if v else "（行動なし）") for n, v in rows.items()]
    return f"# パーティの行動履歴（ターン1〜{t0 - 1}）\n" + "\n".join(lines)


def memo_system(names: Names) -> str:
    """対策メモ用のシステムプロンプト。ルール説明は行動選択と同じで、課題と出力だけ差し替える"""
    base = system_prompt(names, reason=False)
    head, _, rest = base.partition("# 戦闘のしくみ")
    rules, _, _ = rest.partition("# 出力")
    return ("あなたはターン制RPGのボスです。パーティ4人を倒すことが目的です。\n"
            "いまは行動を選ばず、これまでのパーティの行動を読んで、パーティの戦い方の傾向と、"
            "ボスとしての対策を考えてください。対策は、これからの行動選択でそのまま使います。\n\n"
            "# 戦闘のしくみ" + rules +
            "# 出力\n"
            'JSONで {"傾向": パーティの戦い方の傾向（100字以内）, "対策": これから数ターンのボスの方針（150字以内）} を返す。'
            "対策には、どんな状態になったらどの行動を使うかを具体的に書く。")


def memo_prompt(st, fmt="lines", abst="raw", names="generic", prev_memo=None) -> dict:
    """対策メモを作らせるプロンプト。いまの状態（行動選択と同じ表現）＋パーティの行動履歴＋前回のメモ"""
    nm = Names(names)
    user = RENDER[fmt](st, nm, abst, "full") + "\n\n" + party_history_text(st, nm)
    if prev_memo:
        user += (f"\n\n# 前回の対策メモ（ターン{prev_memo['turn']}に作成）\n"
                 f"傾向: {prev_memo['傾向']}\n対策: {prev_memo['対策']}\n"
                 "前回から変わった点があれば書き直す。")
    schema = {"type": "object",
              "properties": {"傾向": {"type": "string", "maxLength": 100},
                             "対策": {"type": "string", "maxLength": 150}},
              "required": ["傾向", "対策"], "additionalProperties": False}
    return {"system": memo_system(nm), "user": user, "schema": schema}


def memo_text(memo) -> str:
    """行動選択のユーザープロンプトの末尾に足す部分"""
    if not memo:
        return ""
    return (f"\n\n# 対策メモ（ターン{memo['turn']}に、パーティの行動履歴を読んで自分で書いたもの）\n"
            f"傾向: {memo['傾向']}\n対策: {memo['対策']}")


# ================================================================ まとめて作る
def build_prompt(st, fmt="lines", abst="raw", info="full", names="generic", reason=False, history="none",
                 memo=None):
    nm = Names(names)
    # info="self" のとき、calc の計算結果はパーティの情報なので出さない（自分のHPの離散化は効く）
    user = RENDER[fmt](st, nm, abst, info) + history_text(st, nm, history) + memo_text(memo)
    return {"system": system_prompt(nm, reason), "user": user, "schema": action_schema(st, nm, info, reason)}


# ================================================================ 実例
def pick_example(seed=3, with_turn=None):
    """実例用の局面：挑発中で、攻撃強化と異常状態が混ざり、
    「通常攻撃で倒せる相手がいるのに挑発で狙えない」、しかもバフ解除が使える局面を探す（判断テストの典型例）。
    with_turn を渡すと、同じ戦闘のそのターンの最初のボスの判断局面も返す（対策メモの実例用）"""
    for s in range(400):
        bt = B.Battle(seed=20_000 + s)
        found, early = [], {}

        def pol(battle):
            st = capture(battle)
            if with_turn and st["turn"] == with_turn and "st" not in early:
                early["st"] = st
            hs = [h for h in st["heroes"] if h["hp"] > 0]
            if (len(st["targets"]) == 1 and len(hs) == 4 and st["turn"] >= 6
                    and 0.3 <= st["boss"]["hp"] / st["boss"]["max_hp"] <= 0.9
                    and "バフ解除" in st["available"]
                    and any("攻撃強化" in h["buffs"] for h in hs) and any(h["ailments"] for h in hs)
                    and any(h["calc"]["kill"] and not h["calc"]["targetable"] and h["hp"] > 40
                            and h["hp"] > h["poison_dmg"] for h in hs)):  # ブレスや毒では倒れない相手
                found.append(st)
            return B.boss_smart(battle)

        bt.run(B.make_party_policy("buff"), pol)
        if found:
            return (found[0], early.get("st")) if with_turn else found[0]
    raise RuntimeError("例の局面が見つからない")


if __name__ == "__main__":
    st = pick_example()
    for fmt in ("lines", "json", "nl"):
        for abst in ("raw", "disc", "calc"):
            print(f"===== {fmt} × {abst} =====")
            print(build_prompt(st, fmt, abst)["user"])
            print()
