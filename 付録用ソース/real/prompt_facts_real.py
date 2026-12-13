"""real版の判断の材料：ダメージを「平均・ふだんの幅・会心のときの幅」と「倒せる確率」で書く

■ 目的
  real版では、通常攻撃で倒せるかどうかが確率になる。期待値1つの代わりに、ばらつきと倒せる確率をボスに伝える。

■ やり方
  install() を呼んだプロセスの中だけ、次の4つを差し替える。
    P.capture       → capture_real        状態にreal版の数字を足す
    P.RENDER[形式]   → 計算済みの文（calc・facts）をreal版の書き方にする
    PF.facts        → facts_real          判断の材料のうち2項目の書き方を変え、行動順の1項目を足す
    P.system_prompt → system_prompt_real  「# 戦闘のしくみ」の後にreal版のルールの節を足す
  元のシミュレータの戦闘や、raw・disc の抽象度では、元とまったく同じ文になる。
  【書き方（自然言語の例）】
    通常攻撃 : 通常攻撃のダメージは当たれば平均180（ふだん145～197、会心なら218～295）。5%は外れる。
               倒せる確率9.5%（会心のときだけ）。
    倒せる相手 : 僧侶（95%、ほぼ確実）、魔法使い（9.5%、会心のときだけ）
    眠りの息   : 眠りの息が効く確率 アサシン80%、騎士50%
    行動順     : このターン、あなたの後に動く相手 騎士、僧侶（新しい項目）
  【倒せる確率の区切り】ほぼ確実 85%以上 ／ 振れ幅しだい 10%超～85%未満 ／ 会心のときだけ 10%以下 ／ 倒せない 0%

■ 回し方
  python real/prompt_facts_real.py              # プロンプトの見本（nl の calc と facts）
  python real/prompt_facts_real.py lines json   # 形式を選ぶ
  ほかのファイルからは install() を呼んで使う

■ 保存先
  なし（画面に表示するだけ）
"""
from __future__ import annotations

import json
import sys

import real_env  # noqa: F401
import battle_sim as B
import battle_sim_real as BR
import prompt_facts as PF          # 抽象度 "facts" が使えるようになる
import prompt_formats as P

_ORIG = {"capture": P.capture, "facts": PF.facts, "system_prompt": P.system_prompt}

SURE, CRIT_ONLY = 0.85, 0.10
BAND_SURE, BAND_SWING, BAND_CRIT, BAND_NONE = "ほぼ確実", "振れ幅しだい", "会心のときだけ", "倒せない"


def band(p: float) -> str:
    if p <= 0:
        return BAND_NONE
    if p >= SURE:
        return BAND_SURE
    if p > CRIT_ONLY:
        return BAND_SWING
    return BAND_CRIT


def pct(p: float) -> str:
    if p <= 0:
        return "0%"
    if p < 0.10:
        return f"{p * 100:.1f}%"
    return f"{round(p * 100)}%"


def sleep_chance(name: str, feats) -> float:
    if "ailment" not in feats:
        return 1.0
    return BR.SLEEP_ON_KNIGHT if name == "騎士" else BR.AIL_ON_HERO["眠り"]


# ================================================================ 状態
def capture_real(bt: B.Battle) -> dict:
    """いままでの状態（prompt_formats.capture）に real版の数字を足す。RealBattle でなければ元のまま"""
    st = _ORIG["capture"](bt)
    if not isinstance(bt, BR.RealBattle) or not bt.features:
        return st
    feats = bt.features
    s = BR._spread(feats)
    crit_a = BR.BOSS_CRIT["通常攻撃"]
    for d, h in zip(st["heroes"], bt.heroes):
        if not h.alive:
            continue
        base = bt.boss_phys_expected(h)
        hit = BR.hit_on_hero(h.name)
        mean, lo, hi, clo, chi = BR.phys_dist(base, crit_a, hit, feats)
        p = BR.kill_prob(base, crit_a, h.hp, hit, feats)
        mean_hit = mean / hit if "hit" in feats else mean     # 当たったときの平均（会心を含む）
        d["real"] = {"mean": round(mean_hit), "lo": round(lo), "hi": round(hi), "clo": round(clo), "chi": round(chi),
                     "miss": round((1 - hit) * 100) if "hit" in feats else 0,
                     "p_kill": round(p, 4), "band": band(p), "p_sleep": sleep_chance(h.name, feats)}
    alive = bt.alive_heroes()

    def phys_sum(power, charged):
        tot = 0.0
        for h in alive:
            base = bt.boss_phys_expected(h, power, charged=charged)
            tot += min(h.hp, BR.phys_dist(base, BR.BOSS_CRIT["なぎ払い"], BR.hit_on_hero(h.name), feats)[0])
        return round(tot)

    def breath(elem):
        bs = [(h.hp, bt.breath_expected(h, elem)) for h in alive]
        return (round(sum(min(hp, b) for hp, b in bs)), round(sum(min(hp, b * (1 - s)) for hp, b in bs)),
                round(sum(min(hp, b * (1 + s)) for hp, b in bs)))

    pending = bt.pending_actors()
    st["real"] = {"features": sorted(feats), "fire": breath("炎"), "ice": breath("冷"),
                  "sweep": phys_sum(B.SWEEP_POWER, None), "sweep_charged": phys_sum(B.SWEEP_POWER, True),
                  "pending": pending,
                  "pending_asleep": [n for n in (pending or []) if "眠り" in bt.hero(n).ailments]}
    return st


# ================================================================ 書き出し
def _rewrite(text: str, st: dict, names: P.Names, fmt: str) -> str:
    """calc の計算済みの文を real版の書き方に置き換える。見つからなければ止める（黙って元の文を残さない）"""
    R = st["real"]
    feats = set(R["features"])
    crit, hit = "crit" in feats, "hit" in feats
    s = names.skill
    heroes = [d for d in st["heroes"] if d["hp"] > 0 and "calc" in d and "real" in d]

    def need(old):
        if old not in text:
            raise RuntimeError(f"real版の書き換えができなかった（元の文が見つからない）: {old}")

    if fmt == "json":
        obj = json.loads(text)
        by_name = {names.char(d["name"]): d for d in heroes}
        for e in obj.get("パーティ", []):
            d = by_name.get(e.get("名前"))
            if d is None or "計算" not in e:
                continue
            r = d["real"]
            dmg = {("当たったときの平均" if hit else "平均"): r["mean"], "ふだん": f"{r['lo']}〜{r['hi']}"}
            if crit:
                dmg["会心のとき"] = f"{r['clo']}〜{r['chi']}"
            if hit:
                dmg["外れる確率"] = f"{r['miss']}%"
            e["計算"] = {f"{s('通常攻撃')}のダメージ": dmg,
                        "倒せる確率": f"{pct(r['p_kill'])}（{r['band']}）",
                        "狙える": d["calc"]["targetable"]}
        key = "全体攻撃の期待ダメージ合計"
        if key in obj:
            area = {s("炎のブレス"): {"平均": R["fire"][0], "幅": f"{R['fire'][1]}〜{R['fire'][2]}"},
                    s("冷気のブレス"): {"平均": R["ice"][0], "幅": f"{R['ice'][1]}〜{R['ice'][2]}"},
                    s("なぎ払い"): {"平均": R["sweep"]}, f"{s('なぎ払い')}（ためた後）": {"平均": R["sweep_charged"]},
                    "注": "なぎ払いの平均は外れと会心を含む。ブレスは会心も外れもしない"}
            obj = {("全体攻撃のダメージ合計" if k == key else k): (area if k == key else v) for k, v in obj.items()}
        return json.dumps(obj, ensure_ascii=False, indent=1)

    for d in heroes:
        c, r = d["calc"], d["real"]
        if fmt == "nl":
            old = (f"{s('通常攻撃')}の期待ダメージは{c['attack']}で、"
                   f"{'これで倒せる' if c['kill'] else '一撃では倒せない'}。")
            rng = f"ふだん{r['lo']}〜{r['hi']}" + (f"、会心なら{r['clo']}〜{r['chi']}" if crit else "")
            new = (f"{s('通常攻撃')}のダメージは{'当たれば' if hit else ''}平均{r['mean']}（{rng}）。"
                   + (f"{r['miss']}%は外れる。" if hit else "")
                   + f"倒せる確率{pct(r['p_kill'])}（{r['band']}）。")
        else:
            old = f" ｜{s('通常攻撃')}の期待ダメージ{c['attack']}{'（倒せる）' if c['kill'] else ''}"
            rng = f"ふだん{r['lo']}〜{r['hi']}" + (f"・会心{r['clo']}〜{r['chi']}" if crit else "") + \
                  (f"・外れ{r['miss']}%" if hit else "")
            new = f" ｜{s('通常攻撃')}のダメージ {'当たれば' if hit else ''}平均{r['mean']}（{rng}） 倒せる確率{pct(r['p_kill'])}（{r['band']}）"
        need(old)
        text = text.replace(old, new, 1)    # キャラの順に1つずつ置き換える（同じ文のキャラがいても順番で合う）

    c = st["calc"]
    f_, i_ = R["fire"], R["ice"]
    if fmt == "nl":
        old = (f"全体攻撃の期待ダメージ合計は、{s('炎のブレス')}が{c['fire']}、{s('冷気のブレス')}が{c['ice']}、"
               f"{s('なぎ払い')}が{c['sweep']}（ためた後なら{c['sweep_charged']}）。")
        new = (f"全体攻撃のダメージ合計は、{s('炎のブレス')}が平均{f_[0]}（{f_[1]}〜{f_[2]}）、"
               f"{s('冷気のブレス')}が平均{i_[0]}（{i_[1]}〜{i_[2]}）、{s('なぎ払い')}が平均{R['sweep']}"
               f"（ためた後なら{R['sweep_charged']}。外れと会心を含む）。ブレスは会心も外れもしない。")
    else:
        old = (f"全体攻撃の期待ダメージ合計: {s('炎のブレス')}{c['fire']} {s('冷気のブレス')}{c['ice']} "
               f"{s('なぎ払い')}{c['sweep']}（ためた後なら{c['sweep_charged']}）")
        new = (f"全体攻撃のダメージ合計（平均）: {s('炎のブレス')}{f_[0]}（{f_[1]}〜{f_[2]}） "
               f"{s('冷気のブレス')}{i_[0]}（{i_[1]}〜{i_[2]}） {s('なぎ払い')}{R['sweep']}"
               f"（ためた後なら{R['sweep_charged']}。外れと会心を含む。ブレスは会心も外れもしない）")
    if heroes:          # パーティの情報を見せる条件だけ（自分の情報のみのときは全体攻撃の行もない）
        need(old)
        text = text.replace(old, new, 1)
    return text


def _wrap_real(render, fmt):
    def f(st, names, abst, info):
        out = render(st, names, abst, info)
        if "real" not in st or abst not in ("calc", PF.ABST_FACTS) or info == "self":
            return out
        return _rewrite(out, st, names, fmt)
    f._real_wrapped = True
    f._facts_wrapped = getattr(render, "_facts_wrapped", False)
    f._info_self_wrapped = getattr(render, "_info_self_wrapped", False)
    return f


# ================================================================ 判断の材料
def facts_real(st: dict, names: P.Names) -> list:
    """元の判断の材料（prompt_facts.facts の14項目）のうち、とどめと眠りの2項目の書き方を変え、行動順を足す"""
    fs = _ORIG["facts"](st, names)
    if "real" not in st:
        return fs
    s, n = names.skill, names.char
    kill_key, sleep_key = f"{s('通常攻撃')}で倒せる相手", f"{s('眠りの息')}が効く相手"
    targets = [d for d in st["heroes"] if d["hp"] > 0 and d["name"] in st["targets"] and "real" in d]
    out = []
    for k, v in fs:
        if k == kill_key:
            ks = sorted((d for d in targets if d["real"]["p_kill"] > 0), key=lambda d: -d["real"]["p_kill"])
            v = "、".join(f"{n(d['name'])}（{pct(d['real']['p_kill'])}、{d['real']['band']}）" for d in ks) or "いない"
        elif k == sleep_key:
            k = f"{s('眠りの息')}が効く確率"
            ok = [d for d in targets if "眠り" not in d["ailments"] and not d["sleep_guard"]]
            v = "、".join(f"{n(d['name'])}{pct(d['real']['p_sleep'])}" for d in ok) or "いない"
        out.append((k, v))
    R = st["real"]
    if R.get("pending") is not None:
        asleep = set(R.get("pending_asleep", []))
        v = "、".join(n(x) + ("（眠っていて動けない）" if x in asleep else "") for x in R["pending"]) or "いない（全員動いた）"
        out.append(("このターン、あなたの後に動く相手", v))
    return out


# ================================================================ システムプロンプト
def real_rules(names: P.Names) -> str:
    n, s, p = names.char, names.skill, names.pskill
    q = lambda x: f"{round(x * 100)}%"
    return ("# 本物のゲームに近いルール\n"
            f"- 物理攻撃（{s('通常攻撃')}・{s('なぎ払い')}と、パーティの攻撃・{p('強撃')}・{p('急所突き')}・"
            f"{p('脱力の刃')}・{p('毒の刃')}）は、ダメージ1回ごとに外れることがある。パーティへの命中{q(BR.HIT_DEFAULT)}"
            f"（{n('アサシン')}へは{q(BR.HIT_ON_HERO['アサシン'])}）、あなたへの命中{q(BR.HIT_ON_BOSS)}。"
            "外れるとダメージ0で、眠っている相手も起きない。外れた刃の状態異常もかからない\n"
            f"- 物理攻撃が当たると、会心の一撃（{BR.CRIT_MULT}倍）が出ることがある。あなたの{s('通常攻撃')}"
            f"{q(BR.BOSS_CRIT['通常攻撃'])}、{s('なぎ払い')}{q(BR.BOSS_CRIT['なぎ払い'])}。"
            f"パーティは{n('騎士')}・{n('魔法使い')}・{n('僧侶')}{q(BR.HERO_CRIT['騎士'])}、"
            f"{n('アサシン')}{q(BR.HERO_CRIT['アサシン'])}（{p('急所突き')}は{q(BR.SKILL_CRIT['急所突き'])}）\n"
            "- 魔法・ブレス・回復・道具は、外れも会心もない\n"
            f"- ダメージと回復量は±{round(BR.SPREAD_REAL * 100)}%の幅でぶれる\n"
            f"- 状態異常はかからないことがある（相手1人ごとに判定）：{s('眠りの息')}{q(BR.AIL_ON_HERO['眠り'])}"
            f"（{n('騎士')}には{q(BR.SLEEP_ON_KNIGHT)}）、{s('毒の霧')}の毒{q(BR.AIL_ON_HERO['毒'])}、"
            f"{s('威圧の咆哮')}の攻撃ダウン{q(BR.AIL_ON_HERO['攻撃ダウン'])}。"
            f"パーティがあなたに入れる攻撃ダウン・守備ダウン・毒は{q(BR.AIL_ON_BOSS)}\n"
            f"- パーティは{q(BR.PARTY_EPS)}ほど、いつもの方針と違う行動をとることがある\n\n")


def system_prompt_real(names: P.Names, reason: bool = False) -> str:
    base = _ORIG["system_prompt"](names, reason)
    head, sep, rest = base.partition("# ボスのスキル")
    if not sep:
        raise RuntimeError("システムプロンプトに「# ボスのスキル」が見つからない")
    return head + real_rules(names) + sep + rest


# ================================================================ 差し替え
def install():
    """このプロセスの中だけ差し替える。何度呼んでも1回だけ"""
    if getattr(P, "_real_installed", False):
        return
    P.capture = capture_real
    P.system_prompt = system_prompt_real
    PF.facts = facts_real
    for fmt, r in list(P.RENDER.items()):
        if not getattr(r, "_real_wrapped", False):
            P.RENDER[fmt] = _wrap_real(r, fmt)
    P._real_installed = True


def example_state(seed=3, min_turn=6):
    """プロンプトを見るための局面（とどめの確率が出やすい中盤の局面）"""
    bt = BR.RealBattle(seed=10_000 + seed)
    got = []

    def policy(battle):
        st = capture_real(battle)
        if battle.turn >= min_turn and not got and any(d.get("real", {}).get("p_kill", 0) > 0
                                                       for d in st["heroes"] if d["name"] in st["targets"]):
            got.append(st)
        return B.boss_smart(battle)

    bt.run(BR.party_policy_real("balanced", seed), policy)
    return got[0] if got else None


if __name__ == "__main__":
    install()
    fmts = sys.argv[1:] or ["nl"]
    st = example_state()
    print("===== system（real版のルールの節） =====")
    print(real_rules(P.Names("generic")))
    for fmt in fmts:
        for abst in ("calc", "facts"):
            print(f"===== {fmt} × {abst} =====")
            print(P.build_prompt(st, fmt, abst)["user"])
            print()
