"""real版の判断テスト（R0）：real版の戦闘で局面を集め直し、カテゴリの正解が勝率に効くかを確かめ直す

■ 目的
  元のルールで決めた判断テストの正解が、乱数のあるreal版でも勝率に効くかを確かめ、R1の採点に使う正解を決める。

■ やり方
  カテゴリの判定は judge_test.label_battle を使い、次のところだけreal版にする。
    局面      : RealBattle × 操作のばらつき5%のバランス型。取り方は judge_test.collect と同じ（3000局面）
    とどめ    : 「通常攻撃で倒せる」を倒せる確率で決め、3つに分ける
                  kill_sure ほぼ確実（85%以上）／ kill_swing 振れ幅しだい（10%超～85%未満）／ kill_crit 会心のときだけ（10%以下）
                全体攻撃は、その帯の相手を85%以上で倒せるときだけ許容に足す。誤りは倒せる確率0%の相手への通常攻撃
    挑発      : 「騎士は倒せない」を、騎士を倒せる確率10%以下にする
    自己回復  : heal_mid（HP30%以上50%未満）と、参考に heal_hi（50%以上90%未満）を足す
    検証      : 局面のあとはルール型v2が続ける。戦闘の乱数とパーティのばらつきの乱数を、局面のあとで引き直す
  ほかのカテゴリは元の定義のまま。judge_test の SUB への追加は、このプロセスの中だけ。
  【モード】label（カテゴリを付ける）・verify（正解が勝率に効くか）・score（LLMの結果を採点する）・all

■ 回し方（kenkyu フォルダから。real フォルダからなら real/ を外す）
  python real/judge_test_real.py label
  python real/judge_test_real.py verify --rollouts 60 --max-per-sub 300 --workers 8    # R0（CPUで1～2時間）
  python real/judge_test_real.py score real/results/4B-Q4/real-r1-open-… --verified real/results/judge/real-r0-verify-…

■ 保存先
  real/results/judge/real-r0-<モード>-<日付-時刻>/
    judge_items.csv（局面×カテゴリ）・judge_counts.csv（カテゴリごとの数）
    verify : judge_verify.csv・judge_verify_summary.csv（カテゴリごとの差の平均・95%区間・正解に入れるか）
    score  : judge_score.csv・judge_summary.csv・judge_verified_score_main.csv（R0でも効いたもの）・
             judge_verified_score_extra.csv（R0で新しく効いたもの、参考）
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import random
import time
from collections import defaultdict

import real_env
import battle_sim as B
import battle_sim_real as BR
import judge_test as J
import prompt_facts_real as PR
import prompt_formats as P
import rule_boss_v2 as R2

# ================================================================ カテゴリ（judge_test.SUB に足す）
SUB_NEW = {
    "kill_sure":  ("とどめ", "通常攻撃でほぼ確実に倒せる相手を狙える（85%以上）", "do", "party"),
    "kill_swing": ("とどめ", "倒せるかは振れ幅しだい（10%超〜85%未満）", "do", "party"),
    "kill_crit":  ("とどめ", "会心が出たときだけ倒せる（10%以下）", "do", "party"),
    "heal_mid":   ("自己管理", "自分のHPが30%以上50%未満（自己回復）", "do", "self"),
    "heal_hi":    ("自己管理", "自分のHPが50%以上90%未満（自己回復・参考）", "do", "self"),
}
REAL_ORDER = ["kill_sure", "kill_swing", "kill_crit"] + [k for k in J.SUB_ORDER if k != "kill"] + ["heal_mid", "heal_hi"]
J.SUB.update(SUB_NEW)            # このプロセスの中だけ。"kill" は残すが、real版のラベルには出ない
J.SUB_ORDER[:] = REAL_ORDER
# 元の判断テストで「勝率に効く」と確かめた8カテゴリ（元の kill は3つに分けたので、とどめは3つとも見る）
ORIG_VERIFIED = ["kill_sure", "kill_swing", "kill_crit", "taunt", "sleep_waste", "heal_go", "cleanse_go", "nuke",
                 "dispel_go", "heal_mid"]
# R1 の採点に使う正解の分け方（R0 の検証で区間が0を含まないカテゴリのうち）
#   main  : 元の8カテゴリ（ORIG_VERIFIED）に入るもの。元の結果とそのまま比べられる
#   extra : real版で新しく効いたもの（参考として別に集計）
#   heal_hi は続きの相手（ルール型v2）がHP30%未満でしか回復しないため価値が大きく見えやすいので、どれにも入れない
REFERENCE_ONLY = {"heal_hi"}
ANSWER_SETS = ("main", "extra", "all")
ANSWER_SET_JA = {"main": "元の8カテゴリのうち real版でも効いたもの", "extra": "real版で新しく効いたもの（参考）",
                 "all": "main と extra の両方"}


def answer_set_of(sub: str, use: bool) -> str:
    if not use:
        return ""
    if sub in REFERENCE_ONLY:
        return "reference"
    return "main" if sub in ORIG_VERIFIED else "extra"


def answer_subs(vd: dict, which: str = "main") -> list:
    """read_verified の結果から、採点に使うカテゴリを選ぶ"""
    sets = {k: [s for s in REAL_ORDER if s in vd and answer_set_of(s, vd[s][4]) == k] for k in ("main", "extra")}
    sets["all"] = sets["main"] + sets["extra"]
    return sets[which]


HEAL = ("自己回復", None)
SIDE = ("heal_mid", "heal_hi")   # 横に足すカテゴリ：ほかのカテゴリの「純粋」の判定には入れない（judge_heal_mid.py と同じ）
AREA = ("なぎ払い", "炎のブレス", "冷気のブレス")


# ================================================================ ラベル
def attack_kill_p(bt, h):
    return BR.boss_attack_kill_prob(bt, h)


def area_kill_p(bt, h, a):
    feats = bt.features
    if a == "なぎ払い":
        return BR.kill_prob(bt.boss_phys_expected(h, B.SWEEP_POWER), BR.BOSS_CRIT["なぎ払い"], h.hp,
                            BR.hit_on_hero(h.name), feats)
    base = bt.breath_expected(h, "炎" if a == "炎のブレス" else "冷")
    return BR.kill_prob(base, 0.0, h.hp, 1.0, feats)      # ブレスは会心も外れもしない


def label_real(bt: BR.RealBattle) -> list[dict]:
    """judge_test.label_battle のうち、とどめ・挑発を real版の定義に置き換え、heal_mid・heal_hi を足す"""
    items = [it for it in J.label_battle(bt) if it["sub"] not in ("kill", "taunt")]
    opts = set(J.options(bt))
    av = set(bt.boss_available())
    b = bt.boss

    def add(sub, A=(), M=()):
        A, M = set(A) & opts, set(M) & opts
        if J.SUB[sub][2] == "avoid":
            A = opts - M
            if not M:
                return
        elif not A:
            return
        items.append({"sub": sub, "A": A, "M": M})

    cands = bt.boss_targets()
    ps = {h.name: attack_kill_p(bt, h) for h in cands}
    if ps and max(ps.values()) > 0 and "通常攻撃" in av:
        top = PR.band(max(ps.values()))
        sub = {PR.BAND_SURE: "kill_sure", PR.BAND_SWING: "kill_swing", PR.BAND_CRIT: "kill_crit"}[top]
        group = [h for h in cands if PR.band(ps[h.name]) == top]
        A = {("通常攻撃", h.name) for h in group}
        for a in AREA:
            if a in av and any(area_kill_p(bt, h, a) >= PR.SURE for h in group):
                A.add((a, None))
        M = {("通常攻撃", h.name) for h in cands if ps[h.name] <= 0}
        add(sub, A, M)
    kn, taunter = bt.hero("騎士"), bt.taunter()
    if taunter and kn.alive and attack_kill_p(bt, kn) <= PR.CRIT_ONLY and not b.charged and any(a in av for a in AREA):
        add("taunt", M={("通常攻撃", kn.name)})
    r = b.hp / b.max_hp
    if "自己回復" in av and HEAL in opts:
        if 0.3 <= r < 0.5:
            add("heal_mid", A={HEAL})
        elif 0.5 <= r < 0.9:
            add("heal_hi", A={HEAL})
    return items


# ================================================================ 局面
def collect(n: int = 3000, seed: int = 0, party: str = "balanced"):
    """judge_test.collect と同じ取り方で、real版の戦闘から n 局面を集める。
    返り値の各要素: state（capture_real の状態）, seed（戦闘のシード）, sidx（パーティの乱数の番号）, k（戦闘内の判断の番号）,
    items（カテゴリ）, options（選べる行動）"""
    rng = random.Random(seed)
    out, s = [], 0
    while len(out) < n:
        bseed, sidx = 10_000 + s, s
        bt = BR.RealBattle(seed=bseed)
        s += 1
        picked = []

        def policy(battle):
            choice = B.boss_smart(battle)
            st = PR.capture_real(battle)
            st["rule_choice"] = {"action": choice[0], "target": choice[1] or P.NO_TARGET}
            picked.append({"state": st, "seed": bseed, "sidx": sidx, "k": len(picked), "items": label_real(battle),
                           "options": J.options(battle)})
            return choice

        bt.run(BR.party_policy_real(party, sidx), policy)
        idx = sorted(rng.sample(range(len(picked)), min(2, len(picked))))
        out.extend(picked[k] for k in idx)
    out = out[:n]
    for o in out:
        mark_clean_real(o["items"])
    return out


def mark_clean_real(items):
    """元のカテゴリは judge_test.mark_clean のまま。heal_mid・heal_hi は横に足すだけで、ほかの純粋の判定を変えない。
    heal_mid・heal_hi が純粋なのは、ほかに do のカテゴリがなく、自己回復がほかのカテゴリの誤りでないとき"""
    main = [it for it in items if it["sub"] not in SIDE]
    J.mark_clean(main)
    for it in items:
        if it["sub"] in SIDE:
            it["clean"] = not any(J.SUB[o["sub"]][2] == "do" for o in main) and not any(HEAL in o["M"] for o in main)


def fingerprint(states) -> str:
    """局面集の指紋（LLMの結果と局面集が同じかを確かめる）"""
    import hashlib
    h = hashlib.md5()
    for o in states:
        st = o["state"]
        h.update(f"{o['seed']},{o['k']},{st['turn']},{st['boss']['hp']},{','.join(st['available'])};".encode())
    return h.hexdigest()[:12]


# ================================================================ 検証
def rollout(bseed: int, sidx: int, k: int, opt: tuple, rseed: int, turn: int, party: str = "balanced") -> str:
    """戦闘を最初から再現し、k回目の判断で opt を選ぶ。そのあと戦闘の乱数とパーティのばらつきの乱数を rseed で
    引き直し、ルール型v2が続ける"""
    bt = BR.RealBattle(seed=bseed)
    before = BR.party_policy_real(party, sidx)
    after = BR.party_policy_real(party, rseed)
    n, switched = [0], [False]

    def party_policy(battle, h):
        return (after if switched[0] else before)(battle, h)

    def policy(battle):
        i = n[0]
        n[0] += 1
        if i < k:
            return B.boss_smart(battle)
        if i == k:
            if battle.turn != turn:
                raise RuntimeError(f"局面が再現できない（シード{bseed}、{k}回目の判断）")
            battle.rng = random.Random(rseed)
            switched[0] = True
            return opt
        return R2.boss_smart_v2(battle)

    res, _ = bt.run(party_policy, policy)
    return res


def _verify_state(job):
    i, bseed, sidx, k, turn, opts, R = job
    wins = {}
    for opt in opts:
        wins[opt] = sum(rollout(bseed, sidx, k, opt, 1_000_000 + i * 1000 + r, turn) == "boss" for r in range(R))
    return i, wins


def verify(states, R: int, workers: int, only_clean=True, max_per_sub=300, log=print):
    """judge_test.verify と同じ選び方（カテゴリごとに最大 max_per_sub 局面、選び方は乱数で固定）"""
    order = list(range(len(states)))
    random.Random(1).shuffle(order)
    have, chosen = defaultdict(int), []
    for i in order:
        subs = [it["sub"] for it in states[i]["items"] if it["clean"] or not only_clean]
        if subs and any(have[s] < max_per_sub for s in subs):
            chosen.append(i)
            for s in subs:
                have[s] += 1
    jobs = [(i, states[i]["seed"], states[i]["sidx"], states[i]["k"], states[i]["state"]["turn"],
             states[i]["options"], R) for i in sorted(chosen)]
    log(f"検証する局面: {len(jobs)} / 選択肢の合計: {sum(len(j[5]) for j in jobs)} / 1選択肢 {R} 回")
    res, t0 = {}, time.time()

    def tick(c):
        if c % 50 == 0 or c == len(jobs):
            el = time.time() - t0
            log(f"  {c}/{len(jobs)} 局面  {el:.0f}秒（残り約{el / c * (len(jobs) - c) / 60:.0f}分）")

    if workers > 1:
        import multiprocessing as mp
        with mp.Pool(workers) as pool:
            for c, (i, w) in enumerate(pool.imap_unordered(_verify_state, jobs, chunksize=2), 1):
                res[i] = w
                tick(c)
    else:
        for c, j in enumerate(jobs, 1):
            i, w = _verify_state(j)
            res[i] = w
            tick(c)
    return res


def read_verified(folder_or_csv) -> dict:
    """judge_verify_summary.csv から {sub: (n, 差, 下限, 上限, 正解に入れるか)}"""
    p = folder_or_csv
    if os.path.isdir(p):
        p = os.path.join(p, "judge_verify_summary.csv")
    out = {}
    with open(p, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["n"] in ("", "0"):
                continue
            out[r["sub"]] = (int(r["n"]), float(r["diff_points"]), float(r["ci_lo"]), float(r["ci_hi"]),
                             r.get("use_as_answer", "") == "1")
    return out


# ================================================================ 採点
def read_open(paths) -> dict:
    """llm_real.py open の open_*.csv を読む。条件名は「ラベル 条件」"""
    files = []
    for p in paths:
        if os.path.isdir(p):
            files += glob.glob(os.path.join(p, "**", "open_*.csv"), recursive=True)
        elif p.endswith(".csv"):
            files.append(p)
    res = {}
    for f in sorted(set(files)):
        with open(f, encoding="utf-8-sig") as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            continue
        name = f"{rows[0].get('label', '?')} {rows[0].get('condition', os.path.basename(f))}"
        if name in res:
            name += f" ({os.path.basename(os.path.dirname(f))})"
        res[name] = rows
    return res


def correct(it, ch) -> bool:
    return (ch in it["A"]) if J.SUB[it["sub"]][2] == "do" else (ch not in it["M"])


def item_correct(states, rows, use) -> dict:
    """{(局面番号, sub): 正しいか}。rows は1局面1行（i は1から）"""
    out = {}
    by_i = {int(r["i"]): r for r in rows}
    for i, o in enumerate(states):
        r = by_i.get(i + 1)
        if r is None:
            continue
        if int(r["turn"]) != o["state"]["turn"]:
            raise SystemExit(f"{i + 1}行目の局面が合わない（別の局面集の結果では？）")
        st = o["state"]
        t = r.get("target") or P.NO_TARGET
        ch = J.normalize(st, r["action"], None if t == P.NO_TARGET else t)
        for it in o["items"]:
            if use(it):
                out[(i, it["sub"])] = correct(it, ch)
    return out


def verified_score(states, results, subs, use):
    """確かめたカテゴリだけの正答率（カテゴリごとと、カテゴリの平均）"""
    rows = []
    for name, rs in results.items():
        ic = item_correct(states, rs, use)
        per = {}
        for sub in subs:
            v = [c for (i, s), c in ic.items() if s == sub]
            if v:
                per[sub] = (sum(v), len(v))
        macro = sum(k / n for k, n in per.values()) / len(per) if per else None
        rows.append((name, per, macro))
    return rows


# ================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["label", "verify", "score", "all"])
    ap.add_argument("paths", nargs="*", help="score/all: llm_real.py open の結果フォルダか open_*.csv")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--rollouts", type=int, default=60, help="verify: 1選択肢あたりの戦闘数")
    ap.add_argument("--max-per-sub", type=int, default=300, help="verify: カテゴリごとに検証する局面の上限")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--all-items", action="store_true", help="純粋でない局面も集計・検証する")
    ap.add_argument("--verified", default=None, help="score: verify の結果フォルダ（正解に入れるカテゴリを読む）")
    args = ap.parse_args()

    rf = real_env.real_run_files("judge", prefix=f"{args.mode}-", tag="r0")
    print(f"保存先: {rf.folder}")
    t0 = time.time()
    states = collect(args.n)
    fp = fingerprint(states)
    print(f"real版の局面 {len(states)} 件を集めた（{time.time() - t0:.0f}秒、指紋 {fp}）")

    counts = defaultdict(lambda: [0, 0])
    for o in states:
        for it in o["items"]:
            counts[it["sub"]][0] += 1
            counts[it["sub"]][1] += it["clean"]
    with open(rf.path("judge_counts.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["sub", "category", "situation", "kind", "info", "items", "clean"])
        for sub in REAL_ORDER:
            w.writerow([sub, *J.SUB[sub], *counts[sub]])
    print("\nカテゴリ                                   全体  純粋")
    for sub in REAL_ORDER:
        print(f"  {sub:<14}{J.SUB[sub][1][:24]:<26} {counts[sub][0]:>5} {counts[sub][1]:>5}")

    ver, summary = None, {"fingerprint": fp}
    use = (lambda it: True) if args.all_items else (lambda it: it["clean"])
    if args.mode in ("verify", "all"):
        print()
        ver = verify(states, args.rollouts, args.workers, only_clean=not args.all_items, max_per_sub=args.max_per_sub)
        J.write_verify(rf.path("judge_verify.csv"), states, ver, args.rollouts)
        vs = J.verify_summary(states, ver, args.rollouts)
        with open(rf.path("judge_verify_summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["sub", "category", "situation", "kind", "n", "diff_points", "ci_lo", "ci_hi",
                        "share_as_claimed", "use_as_answer", "in_original_8", "answer_set"])
            for r in vs:
                use_it = bool(r[4] and r[6] != "" and float(r[6]) > 0)
                w.writerow(r + [int(use_it), int(r[0] in ORIG_VERIFIED), answer_set_of(r[0], use_it)])
        print("\n検証（主張どおりなら差が正。単位はボス勝率のポイント。区間が0を含まないものを正解に入れる）")
        for r in vs:
            mark = "○" if r[4] and r[6] != "" and float(r[6]) > 0 else "　"
            print(f"  {mark} {r[0]:<12}{r[2][:22]:<24} n={r[4]:>4}  差 {r[5]}  [{r[6]}, {r[7]}]")
        summary["verify"] = {r[0]: r[4:] for r in vs}
    J.write_items(rf.path("judge_items.csv"), states, ver, args.rollouts)

    if args.mode in ("score", "all"):
        results = read_open(args.paths)
        print(f"\n採点する結果: {len(results)} 条件")
        table = J.score(states, results, use)
        J.write_score(rf.path("judge_score.csv"), rf.path("judge_summary.csv"), table)
        if args.verified or ver:
            vd = read_verified(args.verified) if args.verified else read_verified(rf.path("judge_verify_summary.csv"))
            for sname in ("main", "extra"):
                subs = answer_subs(vd, sname)
                print(f"\n正解（{sname}・{ANSWER_SET_JA[sname]}）: {subs or 'なし'}")
                if not subs:
                    continue
                rows = verified_score(states, results, subs, use)
                with open(rf.path(f"judge_verified_score_{sname}.csv"), "w", newline="", encoding="utf-8-sig") as f:
                    w = csv.writer(f)
                    w.writerow(["condition", "macro_rate", *[f"{s}_rate" for s in subs], *[f"{s}_n" for s in subs]])
                    for name, per, macro in rows:
                        w.writerow([name, round(macro, 4) if macro is not None else "",
                                    *[round(per[s][0] / per[s][1], 4) if s in per else "" for s in subs],
                                    *[per[s][1] if s in per else 0 for s in subs]])
                        print(f"  {name:<40} 正答率（カテゴリの平均） {macro:.1%}" if macro is not None else name)
    rf.write_meta(args, extra={"counts": {k: v for k, v in counts.items()}, "fingerprint": fp,
                               "continuation": R2.NAME}, summary=summary)
    print(f"\n完了（{time.time() - t0:.0f}秒）: {rf.folder}")


if __name__ == "__main__":
    main()
