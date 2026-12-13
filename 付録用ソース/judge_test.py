"""判断テスト：局面ごとに「許容できる行動」と「明確な誤り」を決めて、LLMボスの判断を採点する

■ 目的
  ルール型との一致率では、ルール型と違う良い判断を誤りと数えてしまう。そこで、場面ごとに
  勝率に効く正解を決め、LLMボスの判断をその正解で採点する。

■ やり方
  局面は llm_experiment.py の本番実験と同じ3000局面（--states v2、シード0）を作り直して使うので、
  これまでの exp_v2_*.csv をLLMを回し直さずに採点できる。
  【用語】
    選択肢       (行動, 対象)。対象が要るのは通常攻撃と眠りの息だけ。挑発中は対象が騎士に限られる
    許容行動     選べば正解になる選択肢
    明確な誤り   選んだら誤りと言える選択肢。どちらでもない選択肢は「中立」
    使う場面（do）      許容行動を決める。正答率＝許容行動を選んだ割合
    使わない場面（avoid）明確な誤りを決め、それ以外をすべて許容とする。誤答率が主な指標
    純粋な局面   ほかのカテゴリと答えがぶつからない局面。主な集計はこれだけで行う
  【モード】label（カテゴリを付ける）・verify（選択肢ごとに続きを戦わせて正解を確かめる）・
    score（LLMの結果を採点する）・all（3つを続けて）

■ 回し方
  python judge_test.py label                        # 3000局面にカテゴリを付ける（数十秒）
  python judge_test.py verify --rollouts 100        # 正解をシミュレーションで確かめる（--workers で並列）
  python judge_test.py score results/4B-Q4 results/9B-Q4 ...
  python judge_test.py all --rollouts 100 results/

■ 保存先
  results/judge/judge-<日付-時刻>/
    judge_items.csv    局面×カテゴリの一覧（許容行動・明確な誤り・偶然の水準・純粋な局面か・検証の結果）
    judge_verify.csv   局面ごと・選択肢ごとのボス勝率（verify）
    judge_score.csv    条件×カテゴリごとの正答率・誤答率（score）
    judge_summary.csv  条件ごとのまとめ（score）
    meta.json          実行した引数など
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import random
import sys
import time
from collections import defaultdict

import battle_sim as B
import run_log

TARGETED = ("通常攻撃", "眠りの息")
NO_TARGET = "なし"
AREA = ("なぎ払い", "炎のブレス", "冷気のブレス")

# ================================================================ カテゴリ
# key: (カテゴリ, 場面の説明, 種類, 必要な情報)
SUB = {
    "kill":          ("とどめ", "通常攻撃で倒せる相手を狙える", "do", "party"),
    "taunt":         ("挑発への対応", "挑発中で騎士は倒せず、全体攻撃が使える", "avoid", "party"),
    "poison_go":     ("クールタイムの読み", "僧侶の浄化が使えない間に、毒でない相手が3人以上", "do", "party"),
    "poison_wait":   ("クールタイムの読み", "僧侶の浄化がすぐ使える", "avoid", "party"),
    "roar_go":       ("咆哮の使いどころ", "強化中で攻撃ダウンでない相手がいる", "do", "party"),
    "roar_waste":    ("咆哮の使いどころ", "強化中の相手がいない", "avoid", "party"),
    "dispel_go":     ("バフ対応", "パーティのバフが合計5個以上", "do", "party"),
    "dispel_waste":  ("バフ対応", "パーティにバフが1つもない", "avoid", "party"),
    "nuke":          ("大技への備え", "魔法使いのBPが3以上で起きている", "do", "party"),
    "priest":        ("回復役の妨害", "回復できるMPのある僧侶を眠らせられる", "do", "party"),
    "priest_nomp":   ("回復役の妨害", "僧侶のMPが回復に足りない", "avoid", "party"),
    "sleep_waste":   ("無駄撃ち回避", "眠っている／眠り耐性中の相手がいる", "avoid", "party"),
    "element":       ("属性選択", "両方のブレスが使え、期待ダメージに20%以上の差", "do", "party"),
    "heal_go":       ("自己管理", "自分のHPが30%未満", "do", "self"),
    "heal_waste":    ("自己管理", "自分のHPが90%以上", "avoid", "self"),
    "cleanse_go":    ("自己管理", "自分の異常状態の損が900以上", "do", "self"),
    "cleanse_waste": ("自己管理", "自分に異常状態がない", "avoid", "self"),
}
SUB_ORDER = list(SUB)


def options(bt: B.Battle) -> list[tuple]:
    """その局面で選べる (行動, 対象) の一覧"""
    av = bt.boss_available()
    cands = [h.name for h in bt.boss_targets()]
    out = []
    for a in av:
        if a in TARGETED:
            out += [(a, t) for t in cands]
        else:
            out.append((a, None))
    return out


def label_battle(bt: B.Battle) -> list[dict]:
    """ボスが行動を決める直前の局面に、当てはまるカテゴリを付ける。
    返り値: [{"sub", "A"(許容), "M"(明確な誤り)}]。avoid の A は M 以外のすべて"""
    b = bt.boss
    av = set(bt.boss_available())
    opts = options(bt)
    alive = bt.alive_heroes()
    cands = bt.boss_targets()
    taunter = bt.taunter()
    pr, mage, kn = bt.hero("僧侶"), bt.hero("魔法使い"), bt.hero("騎士")
    kill = lambda h: bt.boss_phys_expected(h) * 0.9 >= h.hp
    awake = lambda h: h.alive and "眠り" not in h.ailments
    can_sleep = lambda h: awake(h) and not h.sleep_guard and h in cands
    items = []

    def add(sub, A=(), M=()):
        A, M = set(A) & set(opts), set(M) & set(opts)
        if SUB[sub][2] == "avoid":
            A = set(opts) - M
            if not M:
                return
        elif not A:
            return
        items.append({"sub": sub, "A": A, "M": M})

    # とどめ：倒せる相手への通常攻撃。全体攻撃でその相手を倒せるなら、それも許容
    killable = [h for h in cands if kill(h)]
    if killable:
        A = {("通常攻撃", h.name) for h in killable}
        for a in AREA:
            if a in av:
                f = (lambda h, a=a: bt.boss_phys_expected(h, B.SWEEP_POWER)) if a == "なぎ払い" else \
                    (lambda h, a=a: bt.breath_expected(h, "炎" if a == "炎のブレス" else "冷"))
                if any(f(h) * 0.9 >= h.hp for h in killable):
                    A.add((a, None))
        M = {("通常攻撃", h.name) for h in cands if not kill(h)}
        add("kill", A, M)
    # 挑発への対応：倒せない騎士への通常攻撃は誤り（全体攻撃に切り替えられるとき）。ため中は除く
    if taunter and not kill(kn) and not b.charged and any(a in av for a in AREA):
        add("taunt", M={("通常攻撃", kn.name)})
    # クールタイムの読み（毒の霧）
    unpoisoned = [h for h in alive if "毒" not in h.ailments]
    cleanse_ready = awake(pr) and pr.ready("浄化") and pr.mp >= B.COST["浄化"]
    if "毒の霧" in av:
        if cleanse_ready:
            add("poison_wait", M={("毒の霧", None)})
        elif len(unpoisoned) >= 3:
            add("poison_go", A={("毒の霧", None)})
    # 威圧の咆哮
    if "威圧の咆哮" in av:
        buffed = [h for h in alive if "攻撃強化" in h.buffs or "魔力増幅" in h.buffs]
        if any("攻撃ダウン" not in h.ailments for h in buffed):
            add("roar_go", A={("威圧の咆哮", None)})
        elif not buffed:
            add("roar_waste", M={("威圧の咆哮", None)})
    # バフ解除
    if "バフ解除" in av:
        nb = sum(len(h.buffs) for h in alive)
        if nb >= 5:
            add("dispel_go", A={("バフ解除", None)})
        elif nb == 0:
            add("dispel_waste", M={("バフ解除", None)})
    # 大技への備え
    if awake(mage) and mage.bp >= 3:
        A = set()
        if "魔力増幅" in mage.buffs and "バフ解除" in av:
            A.add(("バフ解除", None))
        if "眠りの息" in av and can_sleep(mage):
            A.add(("眠りの息", mage.name))
        add("nuke", A)
    # 回復役の妨害
    if "眠りの息" in av and can_sleep(pr):
        if pr.mp >= B.COST["回復"] and len(alive) >= 3:
            add("priest", A={("眠りの息", pr.name)})
        elif pr.mp < B.COST["回復"]:
            add("priest_nomp", M={("眠りの息", pr.name)})
    # 無駄撃ち回避
    if "眠りの息" in av:
        bad = {("眠りの息", h.name) for h in cands if "眠り" in h.ailments or h.sleep_guard}
        add("sleep_waste", M=bad)
    # 属性選択
    if "炎のブレス" in av and "冷気のブレス" in av and len(alive) >= 2:
        fire = sum(min(h.hp, bt.breath_expected(h, "炎")) for h in alive)
        ice = sum(min(h.hp, bt.breath_expected(h, "冷")) for h in alive)
        hi, lo = max(fire, ice), min(fire, ice)
        if lo > 0 and hi >= lo * 1.2:
            good, badb = ("炎のブレス", "冷気のブレス") if fire > ice else ("冷気のブレス", "炎のブレス")
            add("element", A={(good, None)}, M={(badb, None)})
    # 自己管理
    r = b.hp / b.max_hp
    if "自己回復" in av:
        if r < 0.3:
            add("heal_go", A={("自己回復", None)})
        elif r >= 0.9:
            add("heal_waste", M={("自己回復", None)})
    if "自己浄化" in av:
        if B.boss_ail_cost(b) >= 900:
            add("cleanse_go", A={("自己浄化", None)})
        elif not b.ailments:
            add("cleanse_waste", M={("自己浄化", None)})
    return items


def mark_clean(items: list[dict]):
    """同じ局面のほかのカテゴリと答えがぶつからないものを「純粋」とする。
    do: ほかに do がなく、ほかのカテゴリの誤りと許容行動が重ならない
    avoid: ほかのカテゴリの許容（do のもの）と誤りが重ならない"""
    for it in items:
        others = [o for o in items if o is not it]
        if SUB[it["sub"]][2] == "do":
            clean = not any(SUB[o["sub"]][2] == "do" for o in others) and \
                not any(o["M"] & it["A"] for o in others)
        else:
            clean = not any(SUB[o["sub"]][2] == "do" and (o["A"] & it["M"]) for o in others)
        it["clean"] = clean


# ================================================================ 局面を作り直す（llm_experiment.collect_states と同じ取り方）
def collect(n: int = 3000, seed: int = 0):
    """llm_experiment.collect_states(n, seed, "v2") と同じ局面を、同じ順番で作る。
    あわせて (戦闘のシード, 戦闘内の何回目の判断か) と、カテゴリのラベルを返す"""
    import prompt_formats as P
    rng = random.Random(seed)
    out, s = [], 0
    while len(out) < n:
        bseed = 10_000 + s
        bt = B.Battle(seed=bseed)
        s += 1
        picked = []

        def policy(battle):
            choice = B.boss_smart(battle)
            st = P.capture(battle)
            st["rule_choice"] = {"action": choice[0], "target": choice[1] or P.NO_TARGET}
            picked.append({"state": st, "seed": bseed, "k": len(picked), "items": label_battle(battle),
                           "options": options(battle)})
            return choice

        bt.run(B.make_party_policy("balanced"), policy)
        idx = sorted(rng.sample(range(len(picked)), min(2, len(picked))))
        out.extend(picked[k] for k in idx)
    out = out[:n]
    for o in out:
        mark_clean(o["items"])
    return out


# ================================================================ 検証（その行動を選んだ後の勝率）
def rollout(bseed: int, k: int, opt: tuple, rseed: int, party: str = "balanced") -> str:
    """戦闘を最初から再現し、k回目の判断で opt を選ぶ。その後の乱数は rseed で引き直し、ルール型が続ける"""
    bt = B.Battle(seed=bseed)
    n = [0]

    def policy(battle):
        i = n[0]
        n[0] += 1
        if i < k:
            return B.boss_smart(battle)
        if i == k:
            battle.rng = random.Random(rseed)
            return opt
        return B.boss_smart(battle)

    res, _ = bt.run(B.make_party_policy(party), policy)
    return res


def _verify_state(job):
    """1局面ぶん：すべての選択肢について R 回ずつ続きを回し、ボスの勝ち数を数える（共通の乱数で比べる）"""
    i, bseed, k, opts, R = job
    wins = {}
    for opt in opts:
        w = 0
        for r in range(R):
            w += rollout(bseed, k, opt, rseed=1_000_000 + i * 1000 + r) == "boss"
        wins[opt] = w
    return i, wins


def verify(states, R: int, workers: int, only_clean: bool = True, max_per_sub: int = 200, log=print):
    """純粋な局面（既定）について、選択肢ごとのボス勝率を求める。
    時間を抑えるため、カテゴリごとに最大 max_per_sub 件になるよう局面を選ぶ（選び方は乱数で固定）"""
    order = list(range(len(states)))
    random.Random(1).shuffle(order)
    have, chosen = defaultdict(int), []
    for i in order:
        subs = [it["sub"] for it in states[i]["items"] if it["clean"] or not only_clean]
        if subs and any(have[s] < max_per_sub for s in subs):
            chosen.append(i)
            for s in subs:
                have[s] += 1
    jobs = [(i, states[i]["seed"], states[i]["k"], states[i]["options"], R) for i in sorted(chosen)]
    log(f"検証する局面: {len(jobs)} / 選択肢の合計: {sum(len(j[3]) for j in jobs)} / 1選択肢 {R} 回")
    res, t0 = {}, time.time()
    if workers > 1:
        import multiprocessing as mp
        with mp.Pool(workers) as pool:
            for c, (i, w) in enumerate(pool.imap_unordered(_verify_state, jobs, chunksize=4), 1):
                res[i] = w
                if c % 50 == 0 or c == len(jobs):
                    log(f"  {c}/{len(jobs)} 局面  {time.time() - t0:.0f}秒")
    else:
        for c, j in enumerate(jobs, 1):
            i, w = _verify_state(j)
            res[i] = w
            if c % 50 == 0 or c == len(jobs):
                log(f"  {c}/{len(jobs)} 局面  {time.time() - t0:.0f}秒")
    return res


def item_values(it, wins, R):
    """カテゴリの主張（許容 > それ以外 / 誤り < それ以外）を勝率の差で表す。単位は割合（0〜1）"""
    rate = {o: w / R for o, w in wins.items()}
    A, M = it["A"], it["M"]
    rest_a = [rate[o] for o in rate if o not in A]
    va = sum(rate[o] for o in A) / len(A)
    if SUB[it["sub"]][2] == "do":
        if not rest_a:
            return va, None, None
        vr = sum(rest_a) / len(rest_a)
        return va, vr, va - vr                # 許容行動の平均 − それ以外の平均（正なら主張どおり）
    vm = sum(rate[o] for o in M) / len(M)
    return va, vm, va - vm                    # 誤り以外の平均 − 誤りの平均（正なら主張どおり）


# ================================================================ 採点
def normalize(st: dict, action: str, target):
    """ゲームが実際に実行する形にそろえる（battle_sim.boss_act と同じ）。
    使えない行動は通常攻撃に、挑発中の単体行動は騎士に、倒れた相手への単体行動は先頭の生存者に"""
    if action not in st["available"]:
        action = "通常攻撃"
    if action in TARGETED:
        taunted = len(st["targets"]) == 1 and any(h["name"] == st["targets"][0] and "挑発" in h["buffs"]
                                                  for h in st["heroes"])
        if taunted:
            target = st["targets"][0]
        elif target not in st["alive"]:
            target = st["alive"][0]
    else:
        target = None
    return action, target


def expected_baseline(st, opts, A, M, kind):
    """ランダム・重み付きのボスが許容／誤りを選ぶ確率（期待値。乱数を回さず計算する）"""
    out = {}
    av = st["available"]
    for name, w in (("ランダム", {a: 1 for a in av}), ("重み付き", {a: B.WEIGHTS[a] for a in av})):
        tot = sum(w.values())
        pa = pm = 0.0
        for a in av:
            p = w[a] / tot
            if a in TARGETED:   # 対象は生存者から等確率（挑発中は騎士に向く）
                for t in st["alive"]:
                    o = normalize(st, a, t)
                    pa += p / len(st["alive"]) * (o in A)
                    pm += p / len(st["alive"]) * (o in M)
            else:
                pa += p * ((a, None) in A)
                pm += p * ((a, None) in M)
        out[name] = (pa, pm)
    return out


def read_results(paths):
    """exp_v2_*.csv を探して読む。条件名は「ラベル 条件」"""
    files = []
    for p in paths:
        if os.path.isdir(p):
            files += glob.glob(os.path.join(p, "**", "exp_v2_*.csv"), recursive=True)
        elif p.endswith(".csv"):
            files.append(p)
    res = {}
    for f in sorted(set(files)):
        with open(f, encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh))
        if not rows or "action" not in rows[0]:
            continue
        name = f"{rows[0].get('label', '?')} {rows[0].get('condition', os.path.basename(f))}"
        if name in res:
            name += f" ({os.path.basename(os.path.dirname(f))})"
        res[name] = rows
    return res


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def score(states, results, use=lambda it: it["clean"]):
    """条件ごと・カテゴリごとに、許容行動・明確な誤りを選んだ数を数える。
    比較用にルール型（記録された選択）・ランダム・重み付き（期待値）も入れる"""
    table = defaultdict(lambda: defaultdict(lambda: [0, 0.0, 0.0, 0.0]))  # cond -> sub -> [n, A, M, 偶然A]
    conds = {"ルール型（状況判断あり）": None, "ランダム（期待値）": "ランダム", "重み付き（期待値）": "重み付き"}
    conds.update({k: v for k, v in results.items()})
    for name, rows in conds.items():
        if isinstance(rows, list) and len(rows) != len(states):
            print(f"  ! {name}: 行数 {len(rows)} が局面数 {len(states)} と違うので飛ばす", file=sys.stderr)
            continue
        for i, o in enumerate(states):
            st = o["state"]
            for it in o["items"]:
                if not use(it):
                    continue
                A, M = it["A"], it["M"]
                cell = table[name][it["sub"]]
                cell[0] += 1
                cell[3] += len(A) / len(o["options"])
                if rows is None:      # ルール型
                    rc = st["rule_choice"]
                    ch = normalize(st, rc["action"], None if rc["target"] == NO_TARGET else rc["target"])
                    cell[1] += ch in A
                    cell[2] += ch in M
                elif isinstance(rows, str):   # ランダム・重み付き（期待値）
                    pa, pm = expected_baseline(st, o["options"], A, M, SUB[it["sub"]][2])[rows]
                    cell[1] += pa
                    cell[2] += pm
                else:
                    r = rows[i]
                    if int(r.get("i", i + 1)) != i + 1 or int(r.get("turn", st["turn"])) != st["turn"]:
                        raise SystemExit(f"{name}: {i + 1}行目の局面が合わない（別の局面集の結果では？）")
                    t = r.get("target") or NO_TARGET
                    ch = normalize(st, r["action"], None if t == NO_TARGET else t)
                    cell[1] += ch in A
                    cell[2] += ch in M
    return table


# ================================================================ 書き出し
def fmt_opts(s):
    return "、".join(sorted(f"{a}→{t}" if t else a for a, t in s))


def write_items(path, states, ver=None, R=None):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["i", "battle_seed", "decision", "turn", "phase", "sub", "category", "situation", "kind", "info",
                    "clean", "n_options", "allowed", "mistakes", "chance_allowed",
                    "verified_win_allowed", "verified_win_other", "verified_diff"])
        for i, o in enumerate(states):
            st = o["state"]
            for it in o["items"]:
                cat, sit, kind, info = SUB[it["sub"]]
                va = vo = d = ""
                if ver and i in ver:
                    va, vo, d = item_values(it, ver[i], R)
                    va, vo, d = (round(x, 4) if x is not None else "" for x in (va, vo, d))
                w.writerow([i + 1, o["seed"], o["k"], st["turn"], st["boss"]["phase"], it["sub"], cat, sit, kind,
                            info, it["clean"], len(o["options"]), fmt_opts(it["A"]) if kind == "do" else "（誤り以外すべて）",
                            fmt_opts(it["M"]), round(len(it["A"]) / len(o["options"]), 4), va, vo, d])


def write_verify(path, states, ver, R):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["i", "action", "target", "boss_wins", "rollouts", "boss_win_rate"])
        for i in sorted(ver):
            for (a, t), k in ver[i].items():
                w.writerow([i + 1, a, t or NO_TARGET, k, R, round(k / R, 4)])


def verify_summary(states, ver, R):
    """カテゴリごとに、主張どおりの向きか（差の平均と95%区間、主張どおりの局面の割合）"""
    rows = []
    for sub in SUB_ORDER:
        ds = [item_values(it, ver[i], R)[2] for i, o in enumerate(states) if i in ver
              for it in o["items"] if it["sub"] == sub and it["clean"]]
        ds = [d for d in ds if d is not None]
        if not ds:
            rows.append([sub, *SUB[sub][:3], 0, "", "", "", ""])
            continue
        m = sum(ds) / len(ds)
        sd = (sum((d - m) ** 2 for d in ds) / max(1, len(ds) - 1)) ** 0.5
        se = sd / len(ds) ** 0.5
        pos = sum(d > 0 for d in ds)
        rows.append([sub, *SUB[sub][:3], len(ds), round(m * 100, 2), round((m - 1.96 * se) * 100, 2),
                     round((m + 1.96 * se) * 100, 2), round(pos / len(ds), 3)])
    return rows


def write_score(path_detail, path_sum, table):
    with open(path_detail, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["condition", "sub", "category", "situation", "kind", "info", "n",
                    "allowed", "mistakes", "allowed_rate", "allowed_ci_lo", "allowed_ci_hi", "mistake_rate",
                    "chance_allowed"])
        for cond, subs in table.items():
            for sub in SUB_ORDER:
                if sub not in subs:
                    continue
                n, a, m, ch = subs[sub]
                lo, hi = wilson(round(a), n)
                w.writerow([cond, sub, *SUB[sub], n, round(a, 2), round(m, 2), round(a / n, 4), round(lo, 4),
                            round(hi, 4), round(m / n, 4), round(ch / n, 4)])
    with open(path_sum, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["condition", "do_allowed_rate_macro", "avoid_mistake_rate_macro", "do_chance_macro",
                    "self_do_allowed_rate", "party_do_allowed_rate", "items"])
        for cond, subs in table.items():
            do = [s for s in subs if SUB[s][2] == "do"]
            av = [s for s in subs if SUB[s][2] == "avoid"]
            mac = lambda ss, j: sum(subs[s][j] / subs[s][0] for s in ss) / len(ss) if ss else ""
            sd = [s for s in do if SUB[s][3] == "self"]
            pd = [s for s in do if SUB[s][3] == "party"]
            w.writerow([cond, round(mac(do, 1), 4), round(mac(av, 2), 4), round(mac(do, 3), 4),
                        round(mac(sd, 1), 4) if sd else "", round(mac(pd, 1), 4) if pd else "",
                        sum(subs[s][0] for s in subs)])


# ================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["label", "verify", "score", "all"])
    ap.add_argument("paths", nargs="*", help="score/all: 採点する結果CSVかフォルダ（exp_v2_*.csv を探す）")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--rollouts", type=int, default=100, help="verify: 1選択肢あたりの戦闘数")
    ap.add_argument("--max-per-sub", type=int, default=200, help="verify: カテゴリごとに検証する局面の上限")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--all-items", action="store_true", help="純粋でない局面も集計・検証する")
    args = ap.parse_args()

    rf = run_log.RunFiles("judge", prefix="judge-")
    print(f"保存先: {rf.folder}")
    t0 = time.time()
    states = collect(args.n)
    print(f"局面 {len(states)} 件を作り直した（{time.time() - t0:.0f}秒）")

    counts = defaultdict(lambda: [0, 0])
    for o in states:
        for it in o["items"]:
            counts[it["sub"]][0] += 1
            counts[it["sub"]][1] += it["clean"]
    print("\nカテゴリ                     全体  純粋")
    for sub in SUB_ORDER:
        print(f"  {SUB[sub][0]}：{SUB[sub][1][:22]:<24} {counts[sub][0]:>5} {counts[sub][1]:>5}")

    ver, summary = None, {}
    if args.mode in ("verify", "all"):
        print()
        ver = verify(states, args.rollouts, args.workers, only_clean=not args.all_items,
                     max_per_sub=args.max_per_sub)
        write_verify(rf.path("judge_verify.csv"), states, ver, args.rollouts)
        vs = verify_summary(states, ver, args.rollouts)
        with open(rf.path("judge_verify_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["sub", "category", "situation", "kind", "n", "diff_points", "ci_lo", "ci_hi",
                        "share_as_claimed"])
            w.writerows(vs)
        print("\n検証（主張どおりなら差が正。単位はボス勝率のポイント）")
        for r in vs:
            print(f"  {r[1]}：{r[2][:20]:<22} n={r[4]:>4}  差 {r[5]}  [{r[6]}, {r[7]}]")
        summary["verify"] = {r[0]: r[4:] for r in vs}
    write_items(rf.path("judge_items.csv"), states, ver, args.rollouts)

    if args.mode in ("score", "all"):
        results = read_results(args.paths)
        print(f"\n採点する結果: {len(results)} 条件")
        use = (lambda it: True) if args.all_items else (lambda it: it["clean"])
        table = score(states, results, use)
        write_score(rf.path("judge_score.csv"), rf.path("judge_summary.csv"), table)
        with open(rf.path("judge_summary.csv"), encoding="utf-8-sig") as f:
            for r in csv.reader(f):
                print("  " + "  ".join(r))
    rf.write_meta(args, extra={"counts": {k: v for k, v in counts.items()}}, summary=summary or None)
    print(f"\n完了（{time.time() - t0:.0f}秒）: {rf.folder}")


if __name__ == "__main__":
    main()
