"""バフ重視のパーティに大きく負ける理由を調べる

■ 目的
  4B・判断の材料ありのLLMボスは、バフ重視に勝率7～12%しか取れないが、ルール型は同じシードで54%勝つ。
  ほかのパーティより差が飛び抜けて大きい理由を特定する。

■ やり方
  【rules】ルール型の判断（12段）を1段ずつ外して、どの段がバフ重視への勝率を支えているかを見る
  【replay】LLMの戦闘を記録どおりに再現し、各判断で「ルール型なら何をしたか」と比べる。
    戦闘の中身（バフの数・挑発の長さ・受けたダメージの出どころ）も、同じシードのルール型と並べる
  【hybrid】LLMボスに、ルール型の段を借りさせる（その段が当てはまる局面だけルール型の行動を使う）。
    借りて勝率が戻る段が負けの原因。やり方は none・rule<段>（例 rule5、rule4+5+10）・rule_buffs
    ルール型の段を求めるときに使う乱数は、求めた後で元に戻す（借りない局面の戦闘は変わらない）
  【compare】hybrid の結果を none と同じシードどうしで比べる
  【ルール型の段】1 とどめ ／ 2 挑発でとどめを狙えないならバフ解除 ／ 3 自己浄化 ／ 4 大技への備え ／
    5 バフ5個以上でバフ解除 ／ 6 HP30%未満で自己回復 ／ 7 僧侶を眠らせる ／ 8 毒の霧 ／
    9 ため後の一撃 ／ 10 威圧の咆哮 ／ 11 全体攻撃 ／ 12 力をためる ／ 13 それ以外は通常攻撃

■ 回し方
  python llm_buff_gap.py rules                       # 4パーティ × 1000戦 × 12段（1～2分）
  python llm_buff_gap.py replay --loop 4B=results/4B-Q4/facts-ablation-loop-20261127-001605
  python llm_buff_gap.py hybrid --label 4B-Q4        # バフ重視100戦 × 6つのやり方（サーバが要る）
  python llm_buff_gap.py compare results/4B-Q4/buff-gap-hybrid-<日付-時刻>

■ 保存先
  rules:   results/analysis/buff-gap-rules-<日付-時刻>/rules_ablation.csv
  replay:  results/analysis/buff-gap-replay-<日付-時刻>/
             replay_summary.csv（戦闘の中身）・replay_steps.csv（段ごとのルール型との一致）・
             replay_damage.csv（ダメージの出どころ）・replay_battles.csv（1戦1行）
  hybrid:  results/<label>/buff-gap-hybrid-<日付-時刻>/  loop_*.csv（借りた回数を含む）・calls_*.jsonl
  compare: 同じフォルダの compare.csv
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import re
import sys
import time
import urllib.error

import battle_sim as B
import prompt_facts  # noqa: F401  抽象度 "facts"
import prompt_formats as P
import llm_closed_loop_memo as M
import run_log
from battle_sim import COST, PRIORITY, SWEEP_POWER, boss_ail_cost
from llm_battle import chat
from llm_experiment import reorder

STEP_LABEL = {1: "とどめ", 2: "挑発のせいで倒せない→バフ解除", 3: "自己浄化", 4: "魔法使いの大技に備える",
              5: "バフ5個以上→バフ解除", 6: "HP30%未満→自己回復", 7: "僧侶を眠らせる", 8: "毒の霧",
              9: "ため済みの攻撃", 10: "強化中→威圧の咆哮", 11: "全体攻撃（ブレス）", 12: "力をためる",
              13: "通常攻撃（それ以外）"}
PARTY_LABEL = {"balanced": "バランス型", "buff": "バフ重視", "debuff": "デバフ重視", "switch": "切り替え型",
               "defensive": "守り重視", "aggressive": "攻撃一辺倒"}
RULE = "ルール型"


# ================================================================ ルール型の段
def rule_step(bt: B.Battle, skip=frozenset()):
    """battle_sim.boss_smart と同じ判断。(行動, 対象, 当てはまった段) を返す。skip の段は飛ばす"""
    b, alive = bt.boss, bt.alive_heroes()
    av = set(bt.boss_available())
    pr, mage = bt.hero("僧侶"), bt.hero("魔法使い")
    taunter = bt.taunter()
    cands = bt.boss_targets()
    cleanse_ready = pr.alive and "眠り" not in pr.ailments and pr.ready("浄化") and pr.mp >= COST["浄化"]
    kill = lambda h: bt.boss_phys_expected(h) * 0.9 >= h.hp
    can_sleep = lambda h: h.alive and "眠り" not in h.ailments and not h.sleep_guard and not taunter
    killable = [h for h in cands if kill(h)]
    if 1 not in skip and killable:
        return "通常攻撃", max(killable, key=lambda h: PRIORITY[h.name]).name, 1
    if 2 not in skip and taunter and "バフ解除" in av and any(kill(h) for h in alive if h is not taunter):
        return "バフ解除", None, 2
    if 3 not in skip and boss_ail_cost(b) >= 900 and "自己浄化" in av:
        return "自己浄化", None, 3
    if 4 not in skip and mage.alive and mage.bp >= 3 and "眠り" not in mage.ailments:
        if "魔力増幅" in mage.buffs and "バフ解除" in av:
            return "バフ解除", None, 4
        if "眠りの息" in av and can_sleep(mage):
            return "眠りの息", "魔法使い", 4
    if 5 not in skip and "バフ解除" in av and sum(len(h.buffs) for h in alive) >= 5:
        return "バフ解除", None, 5
    if 6 not in skip and b.hp / b.max_hp < 0.3 and "自己回復" in av:
        return "自己回復", None, 6
    if 7 not in skip and "眠りの息" in av and can_sleep(pr) and pr.mp >= COST["回復"] and len(alive) >= 3:
        return "眠りの息", "僧侶", 7
    if 8 not in skip and "毒の霧" in av and len([h for h in alive if "毒" not in h.ailments]) >= 3 \
            and not cleanse_ready:
        return "毒の霧", None, 8
    single_t = min(cands, key=lambda h: h.hp - bt.boss_phys_expected(h))
    single = min(single_t.hp, bt.boss_phys_expected(single_t))
    if b.charged:
        sweep = sum(min(h.hp, bt.boss_phys_expected(h, SWEEP_POWER)) for h in alive)
        if "なぎ払い" in av and sweep > single:
            return "なぎ払い", None, 9
        return "通常攻撃", single_t.name, 9
    if 10 not in skip and "威圧の咆哮" in av and any(("攻撃強化" in h.buffs or "魔力増幅" in h.buffs) for h in alive) \
            and not any("攻撃ダウン" in h.ailments for h in alive):
        return "威圧の咆哮", None, 10
    if 11 not in skip and len(alive) >= 3:
        opts = []
        if "炎のブレス" in av:
            opts.append((sum(min(h.hp, bt.breath_expected(h, "炎")) for h in alive), "炎のブレス"))
        if "冷気のブレス" in av:
            opts.append((sum(min(h.hp, bt.breath_expected(h, "冷")) for h in alive), "冷気のブレス"))
        if opts:
            best = max(opts)
            if best[0] > single * 1.3:
                return best[1], None, 11
    if 12 not in skip and "力をためる" in av and bt.rng.random() < 0.5:
        return "力をためる", None, 12
    return "通常攻撃", single_t.name, 13


def peek_rule(bt: B.Battle):
    """戦闘の乱数を変えずに、ルール型の判断を求める"""
    s = bt.rng.getstate()
    try:
        return rule_step(bt)
    finally:
        bt.rng.setstate(s)


def same_choice(bt, a1, t1, a2, t2):
    """同じ行動か（単体行動は、挑発中なら騎士に向くので対象を問わない）"""
    if a1 != a2:
        return False
    if a1 in ("通常攻撃", "眠りの息") and not bt.taunter():
        return t1 == t2
    return True


# ================================================================ 1. rules
def run_rules(args):
    folder = run_log.RunFiles("analysis", prefix="buff-gap-rules-").folder
    parties = args.parties.split(",")
    rows = []
    print(f"{'パーティ':<8}{'ルール型':>8}  " + " ".join(f"{k:>6}" for k in range(1, 13) if k != 9))
    for party in parties:
        def winrate(skip):
            w = 0
            for s in range(args.n):
                bt = B.Battle(seed=s)
                r, _ = bt.run(M.party_policy(party, s), lambda b: rule_step(b, skip)[:2])
                w += r == "boss"
            return w / args.n
        base = winrate(frozenset())
        line = []
        for k in [x for x in range(1, 13) if x != 9]:
            wr = winrate(frozenset([k]))
            rows.append([party, PARTY_LABEL[party], args.n, k, STEP_LABEL[k], round(base, 4), round(wr, 4),
                         round((wr - base) * 100, 1)])
            line.append(f"{(wr - base) * 100:+6.1f}")
        print(f"{PARTY_LABEL[party]:<8}{base:>8.1%}  " + " ".join(line))
    with open(os.path.join(folder, "rules_ablation.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["party", "party_label", "n", "step", "step_label", "win_rule", "win_without_step", "diff_pt"])
        w.writerows(rows)
    print(f"\n（数字は、その段を外したときの勝率の変化。9段目は外せないので除いた）\n記録: {folder}")


# ================================================================ 2. replay
LOG_RE = re.compile(r"T(\d+)([^→、]+)(?:→([^、]+))?")


def parse_boss_log(s):
    return [(m.group(2), m.group(3) or None) for m in LOG_RE.finditer(s or "")]


class Recorder:
    """1戦の中身を数える。ボスの判断ごとに「ルール型ならどうしたか」も記録する"""

    def __init__(self, bt: B.Battle):
        self.bt = bt
        self.dmg = collections.Counter()      # ボスが受けたダメージの出どころ
        self.hero_cmds = collections.Counter()
        self.dec = []                          # (段, ルール型の行動, 実際の行動, 同じか, バフの合計, 挑発中か)
        self.actor = None
        orig_hero_act, orig_damage_boss, orig_eot = bt.hero_act, bt.damage_boss, bt.end_of_turn

        def hero_act(h, cmd, target=None, bp=0):
            self.actor = f"{h.name}:{cmd}"
            self.hero_cmds[self.actor] += 1
            try:
                return orig_hero_act(h, cmd, target, bp)
            finally:
                self.actor = None

        def damage_boss(d):
            before = bt.boss.hp
            orig_damage_boss(d)
            self.dmg[self.actor or "毒など"] += before - bt.boss.hp

        def end_of_turn():
            self.actor = "毒など"
            try:
                return orig_eot()
            finally:
                self.actor = None

        bt.hero_act, bt.damage_boss, bt.end_of_turn = hero_act, damage_boss, end_of_turn

    def note(self, action, target):
        bt = self.bt
        ra, rt, step = peek_rule(bt)
        buffs = sum(len(h.buffs) for h in bt.alive_heroes())
        self.dec.append((step, ra, action, same_choice(bt, action, target, ra, rt), buffs, bool(bt.taunter()),
                         bt.boss.phase))


def replay_battle(party, seed, actions):
    """記録した行動の順にボスを動かす。戻り値: (Recorder, 結果, ターン, 記録が足りたか)"""
    bt = B.Battle(seed=seed)
    rec = Recorder(bt)
    it = iter(actions)
    short = [False]

    def boss(b):
        try:
            a, t = next(it)
        except StopIteration:
            short[0] = True
            a, t = "通常攻撃", None
        rec.note(a, t)
        return a, t

    r, turns = bt.run(M.party_policy(party, seed), boss)
    return rec, r, turns, not short[0]


def rule_battle(party, seed):
    bt = B.Battle(seed=seed)
    rec = Recorder(bt)

    def boss(b):
        ra, rt, step = peek_rule(b)
        rec.note(ra, rt)            # 先に記録する（12段目の乱数を使う前の状態で比べる）
        a, t, _ = rule_step(b)
        return a, t

    r, turns = bt.run(M.party_policy(party, seed), boss)
    return rec, r, turns


def battle_row(model, party, seed, rec, result, turns):
    d = rec.dec
    n = max(1, len(d))
    acts = collections.Counter(x[2] for x in d)
    total_dmg = sum(rec.dmg.values())
    mage_nuke = sum(v for k, v in rec.dmg.items() if k == "魔法使い:大魔法")
    return {"model": model, "party": party, "seed": seed, "boss_win": result == "boss", "turns": turns,
            "decisions": len(d), "same_as_rule": round(sum(x[3] for x in d) / n, 4),
            "buffs_mean": round(sum(x[4] for x in d) / n, 2), "buffs5_share": round(sum(x[4] >= 5 for x in d) / n, 4),
            "taunt_share": round(sum(x[5] for x in d) / n, 4),
            "dispel": acts["バフ解除"], "roar": acts["威圧の咆哮"], "breath": acts["炎のブレス"] + acts["冷気のブレス"],
            "sweep": acts["なぎ払い"], "attack": acts["通常攻撃"], "sleep": acts["眠りの息"], "charge": acts["力をためる"],
            "boss_dmg_taken": total_dmg, "dmg_per_turn": round(total_dmg / max(1, turns), 1),
            "mage_nuke_dmg": mage_nuke, "mage_nukes": rec.hero_cmds["魔法使い:大魔法"]}


def run_replay(args):
    folder = run_log.RunFiles("analysis", prefix="buff-gap-replay-").folder
    print(f"保存先: {folder}")
    parties = args.parties.split(",")
    models = []
    for p in args.loop:
        name, fs = p.split("=", 1)
        models.append((name, fs.split(",")))
    battles, steps, dmg = [], collections.defaultdict(lambda: collections.Counter()), collections.defaultdict(
        collections.Counter)
    step_n = collections.defaultdict(collections.Counter)
    step_same = collections.defaultdict(collections.Counter)
    mism = 0
    seeds_by_party = collections.defaultdict(set)
    for name, fs in models:
        for party in parties:
            rows = []
            for f in fs:
                p = os.path.join(f, f"loop_{party}_nl-facts-{args.variant}-shuf.csv")
                if os.path.exists(p):
                    rows += list(csv.DictReader(open(p, encoding="utf-8-sig")))
            if not rows:
                continue
            for r in rows:
                seed = int(r["seed"])
                rec, res, turns, ok = replay_battle(party, seed, parse_boss_log(r["boss_log"]))
                if not ok or (res == "boss") != (r["boss_win"] == "True") or turns != int(r["turns"]):
                    mism += 1
                battles.append(battle_row(name, party, seed, rec, res, turns))
                seeds_by_party[party].add(seed)
                for x in rec.dec:
                    step_n[(name, party)][x[0]] += 1
                    step_same[(name, party)][x[0]] += x[3]
                    steps[(name, party, x[0])][x[2]] += 1
                dmg[(name, party)].update(rec.dmg)
            print(f"  {name} {PARTY_LABEL[party]}: {len(rows)}戦を再現")
    for party in parties:
        for seed in sorted(seeds_by_party[party]):
            rec, res, turns = rule_battle(party, seed)
            battles.append(battle_row(RULE, party, seed, rec, res, turns))
            for x in rec.dec:
                step_n[(RULE, party)][x[0]] += 1
                step_same[(RULE, party)][x[0]] += 1
                steps[(RULE, party, x[0])][x[2]] += 1
            dmg[(RULE, party)].update(rec.dmg)
    if mism:
        print(f"注意: 記録と結果（勝敗・ターン数）が合わない戦闘が {mism} 戦あった（シミュレータが変わった可能性）")

    keys = ["boss_win", "turns", "decisions", "same_as_rule", "buffs_mean", "buffs5_share", "taunt_share", "dispel",
            "roar", "breath", "sweep", "attack", "sleep", "charge", "boss_dmg_taken", "dmg_per_turn",
            "mage_nuke_dmg", "mage_nukes"]
    order = [m for m, _ in models] + [RULE]
    with open(os.path.join(folder, "replay_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["model", "party", "n"] + keys)
        print(f"\n{'':<8}{'パーティ':<8}{'勝率':>6}{'ターン':>7}{'ルール型と同じ':>10}{'バフ平均':>8}{'5個以上':>8}"
              f"{'挑発中':>7}{'解除/戦':>8}{'咆哮/戦':>8}{'ブレス/戦':>9}{'被ダメ/T':>9}{'大魔法':>8}")
        for party in parties:
            for m in order:
                bs = [b for b in battles if b["model"] == m and b["party"] == party]
                if not bs:
                    continue
                avg = {k: sum(float(b[k]) for b in bs) / len(bs) for k in keys}
                w.writerow([m, party, len(bs)] + [round(avg[k], 4) for k in keys])
                print(f"{m:<8}{PARTY_LABEL[party]:<8}{avg['boss_win']:>6.0%}{avg['turns']:>7.1f}"
                      f"{avg['same_as_rule']:>10.0%}{avg['buffs_mean']:>8.1f}{avg['buffs5_share']:>8.0%}"
                      f"{avg['taunt_share']:>7.0%}{avg['dispel']:>8.1f}{avg['roar']:>8.1f}{avg['breath']:>9.1f}"
                      f"{avg['dmg_per_turn']:>9.0f}{avg['mage_nuke_dmg'] / max(1, avg['boss_dmg_taken']):>8.0%}")
    with open(os.path.join(folder, "replay_steps.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["model", "party", "step", "step_label", "n", "share_of_decisions", "same_as_rule", "top_actions"])
        for (m, party), cnt in step_n.items():
            tot = sum(cnt.values())
            for k in sorted(cnt):
                top = steps[(m, party, k)].most_common(4)
                w.writerow([m, party, k, STEP_LABEL[k], cnt[k], round(cnt[k] / tot, 4),
                            round(step_same[(m, party)][k] / cnt[k], 4),
                            "、".join(f"{a}{c / cnt[k]:.0%}" for a, c in top)])
    with open(os.path.join(folder, "replay_damage.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["model", "party", "source", "damage_per_battle", "share"])
        for (m, party), c in dmg.items():
            nb = sum(1 for b in battles if b["model"] == m and b["party"] == party)
            tot = sum(c.values())
            for src, v in c.most_common():
                w.writerow([m, party, src, round(v / nb, 1), round(v / tot, 4)])
    with open(os.path.join(folder, "replay_battles.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(battles[0]))
        w.writeheader()
        w.writerows(battles)
    print(f"\n（被ダメ/T＝ボスが1ターンに受けたダメージ、大魔法＝そのうち魔法使いの大魔法の割合）\n記録: {folder}")


# ================================================================ 3. hybrid
def parse_variant(v):
    if v == "none":
        return frozenset()
    if v == "rule_buffs":
        return frozenset([4, 5, 10])
    if not v.startswith("rule"):
        raise SystemExit(f"使えないやり方: {v}（none・rule<段>・rule4+5・rule_buffs）")
    try:
        ks = frozenset(int(x) for x in v[4:].split("+"))
    except ValueError:
        raise SystemExit(f"使えないやり方: {v}")
    if not ks <= set(range(1, 14)):
        raise SystemExit(f"段は1〜13: {v}")
    return ks


class HybridBoss:
    """none のときは llm_facts_ablation.AblateBoss（none）と同じプロンプト・同じ並べ替え"""

    def __init__(self, a, variant, seed, log_file):
        self.a, self.variant, self.seed, self.log_file = a, variant, seed, log_file
        self.borrow = parse_variant(variant)
        self.names = P.Names("generic")
        self.stats = {"calls": 0, "invalid": 0, "sec": 0.0, "in_tok": 0, "borrowed": 0}
        self.boss_log = []

    def __call__(self, bt: B.Battle):
        ra, rt, step = peek_rule(bt)
        if step in self.borrow:
            self.stats["borrowed"] += 1
            action, target = ra, rt
            how = f"ルール{step}"
        else:
            st = P.capture(bt)
            t0 = st["turn"]
            st = reorder(st, "shuffle", self.seed * 1000 + self.stats["calls"])
            p = P.build_prompt(st, "nl", "facts", "full", "generic")
            out, raw, sec, ti, _ = chat(self.a.url, p, 64, self.a.timeout)
            self.stats["calls"] += 1
            self.stats["sec"] += sec
            self.stats["in_tok"] += ti
            if self.log_file:
                self.log_file.write(json.dumps({"seed": self.seed, "turn": t0, "rule_step": step, "user": p["user"],
                                                "output": raw, "sec": round(sec, 3)}, ensure_ascii=False) + "\n")
            action, target = P.parse_output(out, self.names)
            ok = action in st["available"] and (target in st["targets"] if action in P.TARGETED else target is None)
            if not ok:
                self.stats["invalid"] += 1
                action, target = B.boss_random(bt)
            how = "LLM"
        tgt = bt.taunter().name if (bt.taunter() and action in ("通常攻撃", "眠りの息")) else target
        self.boss_log.append(f"T{bt.turn}{action}" + (f"→{tgt}" if tgt and action in P.TARGETED else ""))
        if self.a.verbose:
            print(f"  [{self.variant}] T{bt.turn} ボス→{action}" + (f"（{target}）" if target else "") + f"  {how}")
        return action, target


LOOP_FIELDS = ["label", "boss", "cond", "variant", "party", "seed", "result", "boss_win", "turns", "boss_hp_left",
               "boss_hp_rate", "heroes_alive", "calls", "invalid", "borrowed", "sec_llm", "in_tok", "wall_sec",
               "boss_actions", "boss_log"]


def run_hybrid(args):
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    for v in variants:
        parse_variant(v)
    if "none" not in variants:
        variants = ["none"] + variants
    folder = run_log.RunFiles(args.label, prefix="buff-gap-hybrid-").folder
    print(f"保存先: {folder}\nパーティ: {PARTY_LABEL[args.party]} ／ シード {args.start}〜{args.start + args.n - 1} ／ "
          f"やり方: {'・'.join(variants)}")
    fhs, ws, logs = {}, {}, {}
    for v in variants:
        fhs[v] = open(os.path.join(folder, f"loop_{args.party}_nl-facts-{v}-shuf.csv"), "w", newline="",
                      encoding="utf-8-sig")
        ws[v] = csv.DictWriter(fhs[v], fieldnames=LOOP_FIELDS)
        ws[v].writeheader()
        logs[v] = open(os.path.join(folder, f"calls_{args.party}_{v}.jsonl"), "w", encoding="utf-8")
    wins = collections.Counter()
    t_start = time.perf_counter()
    try:
        for k, seed in enumerate(range(args.start, args.start + args.n), 1):
            for v in variants:      # 1戦ごとにやり方を入れ替える（llm_memo_variants.py と同じ）
                bt = B.Battle(seed=seed)
                boss = HybridBoss(args, v, seed, logs[v])
                t0 = time.perf_counter()
                try:
                    res, turns = bt.run(M.party_policy(args.party, seed), boss)
                except (urllib.error.URLError, TimeoutError) as e:
                    raise SystemExit(f"サーバに接続できません: {e}")
                win = res == "boss"
                wins[v] += win
                acts = [x.split("→")[0] for x in boss.boss_log]
                acts = [re.sub(r"^T\d+", "", a) for a in acts]
                ws[v].writerow({"label": args.label, "boss": "llm", "cond": f"nl-facts-{v}-shuf", "variant": v,
                                "party": args.party, "seed": seed, "result": res, "boss_win": win, "turns": turns,
                                "boss_hp_left": bt.boss.hp, "boss_hp_rate": round(bt.boss.hp / bt.boss.max_hp, 4),
                                "heroes_alive": len(bt.alive_heroes()), "calls": boss.stats["calls"],
                                "invalid": boss.stats["invalid"], "borrowed": boss.stats["borrowed"],
                                "sec_llm": round(boss.stats["sec"], 2), "in_tok": boss.stats["in_tok"],
                                "wall_sec": round(time.perf_counter() - t0, 2), "boss_actions": "、".join(acts),
                                "boss_log": "、".join(boss.boss_log)})
            for fh in list(fhs.values()) + list(logs.values()):
                fh.flush()
            el = time.perf_counter() - t_start
            print(f"[{k:>3}/{args.n}] 経過{el / 60:.1f}分 残り約{el / k * (args.n - k) / 60:.0f}分  " +
                  "  ".join(f"{v} {wins[v]}/{k}" for v in variants))
    finally:
        for fh in list(fhs.values()) + list(logs.values()):
            fh.close()
    meta = {"command": "llm_buff_gap.py hybrid " + " ".join(sys.argv[1:]), "args": vars(args), "variants": variants,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "step_label": STEP_LABEL}
    with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    print(f"\n記録: {folder}\n比べるとき: python llm_buff_gap.py compare {folder}")
    run_compare(types_ns(folder=folder))


def types_ns(**kw):
    return argparse.Namespace(**kw)


# ================================================================ 4. compare
def sign_p(a, b):
    n, k = a + b, min(a, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def run_compare(args):
    folder = args.folder
    files = sorted(f for f in os.listdir(folder) if f.startswith("loop_") and f.endswith(".csv"))
    data = {}
    for f in files:
        m = re.match(r"loop_([a-z]+)_nl-facts-(.+)-shuf\.csv", f)
        if not m:
            continue
        party, v = m.groups()
        data[(party, v)] = {int(r["seed"]): r for r in csv.DictReader(open(os.path.join(folder, f), encoding="utf-8-sig"))}
    rule_cache = {}
    rows = []
    print(f"\n{'パーティ':<8}{'やり方':<14}{'戦':>4}{'勝率':>7}{'差':>7}{'こちらだけ':>9}{'noneだけ':>9}{'p':>8}"
          f"{'借りた/戦':>9}{'ターン':>7}")
    for (party, v), d in sorted(data.items(), key=lambda x: (x[0][0], x[0][1] != "none", x[0][1])):
        base = data.get((party, "none"), {})
        seeds = sorted(set(d) & set(base)) if base else sorted(d)
        n = len(seeds)
        if not n:
            continue
        win = lambda r: r["boss_win"] == "True"
        wv = sum(win(d[s]) for s in seeds)
        wb = sum(win(base[s]) for s in seeds) if base else wv
        ov = sum(win(d[s]) and not win(base[s]) for s in seeds) if base else 0
        ob = sum(win(base[s]) and not win(d[s]) for s in seeds) if base else 0
        if party not in rule_cache:
            rule_cache[party] = {s: rule_battle(party, s)[1] == "boss" for s in seeds}
        rw = sum(rule_cache[party].get(s, False) for s in seeds)
        bor = sum(int(d[s].get("borrowed") or 0) for s in seeds) / n
        tr = sum(float(d[s]["turns"]) for s in seeds) / n
        rows.append([party, v, n, round(wv / n, 4), round((wv - wb) / n * 100, 1), ov, ob, round(sign_p(ov, ob), 4),
                     round(bor, 2), round(tr, 2), round(rw / n, 4)])
        print(f"{PARTY_LABEL[party]:<8}{v:<14}{n:>4}{wv / n:>7.1%}{(wv - wb) / n * 100:>+7.1f}{ov:>9}{ob:>9}"
              f"{sign_p(ov, ob):>8.4f}{bor:>9.1f}{tr:>7.1f}")
    for party in sorted({r[0] for r in rows}):
        r0 = next(r for r in rows if r[0] == party)
        print(f"{PARTY_LABEL[party]:<8}{'（ルール型）':<14}{r0[2]:>4}{r0[10]:>7.1%}")
    with open(os.path.join(folder, "compare.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["party", "variant", "n", "win_rate", "diff_pt_vs_none", "only_variant", "only_none", "p_sign",
                    "borrowed_per_battle", "turns_mean", "rule_win_rate_same_seeds"])
        w.writerows(rows)
    print(f"\n記録: {os.path.join(folder, 'compare.csv')}")


# ================================================================ 起動
def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("rules", "replay", "hybrid", "compare"):
        raise SystemExit(__doc__)
    mode = sys.argv.pop(1)
    ap = argparse.ArgumentParser(description="バフ重視のパーティに大きく負ける理由を調べる")
    if mode == "rules":
        ap.add_argument("--n", type=int, default=1000)
        ap.add_argument("--parties", default="buff,balanced,debuff,switch")
        return run_rules(ap.parse_args())
    if mode == "replay":
        ap.add_argument("--loop", nargs="+", required=True, help="モデル名=loop のフォルダ（複数はカンマ）")
        ap.add_argument("--parties", default="buff,balanced,debuff,switch")
        ap.add_argument("--variant", default="none", help="再現するやり方（loop_*_nl-facts-<やり方>-shuf.csv）")
        return run_replay(ap.parse_args())
    if mode == "compare":
        ap.add_argument("folder")
        return run_compare(ap.parse_args())
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--label", default="model")
    ap.add_argument("--party", default="buff", choices=list(PARTY_LABEL))
    ap.add_argument("--variants", default="none,rule1,rule4,rule5,rule10,rule_buffs")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--verbose", action="store_true")
    return run_hybrid(ap.parse_args())


if __name__ == "__main__":
    main()
