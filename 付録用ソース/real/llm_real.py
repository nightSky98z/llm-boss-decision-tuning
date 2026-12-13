"""real版の実験 R1～R5 を回し、元の結果と比べる

■ 目的
  元の実験の主な比較を、実際のゲームに近いreal版のルールで回し直し、結論が再現するかを確かめる。

■ やり方
  元のスクリプトの部品をそのまま使い、このプロセスの中だけreal版に差し替える（real_env.install）。
    戦闘       battle_sim.Battle → RealBattle
    パーティ   llm_closed_loop_memo.party_policy → party_policy_real（操作のばらつき5%）
    プロンプト 状態・計算済みの文・判断の材料・システムプロンプト → prompt_facts_real
    保存先     run_log.RunFiles → real/results/<ラベル>/real-<実験>-…/
  1回の実行で1つの実験だけを回す（元のスクリプトどうしが同じモジュールを別々に差し替えるため）。
  【実験】
    R1 open    判断テスト（開ループ）。real版の3000局面。既定の条件 nl-calc-full・nl-facts-full
    R2 loop r2 判断の材料（閉ループ）。nl-calc・nl-facts、4パーティ×100戦
    R3 loop r3 情報の範囲。nl-facts × full・self
    R4 loop r4 対策メモ。nl-facts × none・memo・form3_gate
    R5 loop r5 直近の履歴。nl-facts × none・raw・summary
  【比べ方（compare）】元の値（ORIG）と並べ、同じシード（開ループは同じ局面）どうしの差・95%区間・p値から判定する
    再現した：向きが元と同じで p<0.05（元が「差なし」のときは p≥0.05）／弱まった：向きは同じだが p≥0.05／
    変わった：向きが逆で p<0.05。閉ループの p は符号検定、開ループは局面の再標本化
  基準の条件（none・self など）は、比べる条件と必ず同じ実行で回す。同じプロンプトでも回し直すと
  判断の約5%が変わるため。60秒を超えた判断はスリープなどで止まっていたとみなし、応答時間の平均から外す。
  実験のあいだは Windows が自動でスリープしないようにする。

■ 回し方（kenkyu フォルダから。サーバはモデルごとに起動し直す。全体は 回し方_real.txt）
  python real/llm_real.py check                                         # 差し替えとプロンプトの確認
  python real/llm_real.py open --label 4B-Q4 --conds nl-calc-full,nl-facts-full,nl-facts-self
  python real/llm_real.py loop r2 --label 4B-Q4
  python real/llm_real.py compare r1 2B=<フォルダ> 4B=<フォルダ> 9B=<フォルダ> --verified <R0 の verify フォルダ>
  python real/llm_real.py compare r2 <フォルダ> ...

■ 保存先
  real/results/<ラベル>/real-r1-open-<日付-時刻>/       open_<条件>.csv
  real/results/<ラベル>/real-r<2～5>-…-<日付-時刻>/     元のスクリプトと同じ形（loop_*.csv・decisions_*.csv など）
  real/results/compare/real-r<番号>-compare-<日付-時刻>/
    real_paired.csv（差・区間・p・判定）・real_winrate.csv（パーティごとの勝率）・real_time.csv（応答時間）
    r1 は real_open_accuracy.csv・real_open_paired.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import random
import re
import statistics
import sys
import time
import urllib.error
from collections import defaultdict

import real_env

PARTIES = ["balanced", "buff", "debuff", "switch"]
PARTY_JA = {"balanced": "バランス型", "buff": "バフ重視", "debuff": "デバフ重視", "switch": "切り替え型",
            "ALL": "4パーティ合計", "NOBUFF": "バフ重視を除く合計"}
SLOW_SEC = 1.0          # 応答時間の目安
STALL_SEC = 60.0        # これより長い1回の判断は、PCのスリープなどで止まっていたものとして応答時間の統計から外す


def keep_awake():
    """実験のあいだ Windows がスリープしないようにする（画面は消えてよい）。プロセスが終わると元に戻る。
    Windows 以外では何もしない。ふたを閉じる・手でスリープにする、は防げない"""
    if os.name != "nt":
        return
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        if ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED):
            print("（実験が終わるまで、このPCは自動ではスリープしません）")
    except Exception as e:      # スリープを止められなくても実験は続ける
        print(f"（スリープを止められませんでした: {e}）")

# 元の結果（real版 研究計画書の表）。数値はボス勝率・正答率のポイント（real版の差＝比べる側−基準）
#   "zero"      : 元は差がなかった（real版でも差が出なければ「再現した」）
#   "not_lower" : 元は「基準より下がらない」だけを見る
# モデルごとに違うものは {"2B": …, "4B": …}。値がないモデルは判定せず、差だけを出す。
ORIG = {
    # NOTE: r1 の値は開ループの一致率の伸び。判断テストの正答率の伸びは 2B +8.6・4B +5.0・9B +4.5（論文の表5.22）。
    #       どちらで比べても判定は「再現した」で変わらない
    "r1": [("nl-facts-full", "nl-calc-full", {"2B": 5.3, "4B": 5.9, "9B": 5.5}, "判断の材料（あり−なし）"),
           ("nl-facts-self", "nl-facts-full", None, "自分の情報のみ−両方（参考）")],
    "r2": [("nl-facts", "nl-calc", {"2B": 6.8, "4B": 18.5}, "判断の材料（あり−なし）")],
    "r3": [("full", "self", {"4B": -11.5}, "パーティの情報（両方−自分のみ）")],
    "r4": [("memo", "none", {"4B": -16.5}, "対策メモ（傾向＋対策−なし）"),
           ("form3_gate", "none", {"4B": "not_lower"}, "3つの欄・効く場面では出さない−なし"),
           ("form3_gate", "memo", None, "3つの欄・出さない−傾向＋対策（参考）")],
    "r5": [("summary", "none", {"4B": -8.5}, "履歴の要約−なし"),
           ("raw", "none", {"4B": "zero"}, "生ログ−なし")],
}
R1_MODEL_ORDER = ("4B", "9B", 3.0)   # 「4Bが9Bより良い」：nl-facts-full の正答率 4B−9B（元は正。値は向きだけを見る）

LOOP = {   # 実験 → (使う以前のスクリプト, 既定の引数)
    "r2": ("llm_memo_variants", ["--conds", "nl-calc,nl-facts", "--variants", "none"]),
    "r3": ("llm_info_range", ["--conds", "nl-facts", "--variants", "full,self"]),
    "r4": ("llm_memo_guard", ["--conds", "nl-facts", "--variants", "none,memo,form3_gate"]),
    "r5": ("llm_history_loop", ["--conds", "nl-facts", "--variants", "none,raw,summary"]),
}


# ================================================================ 統計
def sign_p(a, b):
    n, k = a + b, min(a, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def mean_ci(xs):
    n = len(xs)
    if n == 0:
        return None, None, None
    m = sum(xs) / n
    if n < 2:
        return m, m, m
    sd = statistics.stdev(xs)
    h = 1.96 * sd / math.sqrt(n)
    return m, m - h, m + h


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def model_of(label: str) -> str:
    m = re.match(r"(\d+(?:\.\d+)?B)", label or "")
    return m.group(1) if m else (label or "?")


def orig_for(spec, label):
    if spec is None:
        return None
    return spec.get(model_of(label))


def verdict(orig, d, lo, hi, p):
    """(判定, 元の差がreal版の95%区間に入るか)。d・lo・hi・orig はポイント"""
    if orig is None or d is None:
        return "（元の値なし）", ""
    if orig == "zero":
        return ("再現した（差なし）" if p >= 0.05 else "変わった（差が出た）"), ""
    if orig == "not_lower":
        return ("再現した（下がらない）" if not (d < 0 and p < 0.05) else "変わった（下がった）"), ""
    inside = "入る" if lo <= orig <= hi else "入らない"
    if d == 0:
        return "再現しなかった（差なし）", inside
    same = d != 0 and (d > 0) == (orig > 0)
    if same and p < 0.05:
        return "再現した", inside
    if same:
        return "弱まった", inside
    if p < 0.05:
        return "変わった", inside
    return "再現しなかった（向きが逆・有意でない）", inside


def orig_text(o):
    return {"zero": "差なし", "not_lower": "下がらない", None: ""}.get(o, o) if not isinstance(o, (int, float)) else o


def pt(x):
    return "" if x is None else round(x * 100, 2)


# ================================================================ サーバのモデルとラベルが合っているか
def check_model(url: str, label: str, skip: bool = False):
    """llama-server が読み込んでいるモデルの大きさ（2B・4B・9B）が --label と合っているかを確かめる。
    --label は記録用の名前にすぎず、実際に答えるのはサーバに読み込まれているモデルなので、
    9B のサーバのまま --label 4B-Q4 で回すと、9B の結果が 4B として残ってしまう。それを防ぐ"""
    import run_log
    want = model_of(label)
    info = run_log.server_info(url)
    text = " ".join([str(info.get("model_path") or "")] + [str(x) for x in info.get("models") or []])
    sizes = sorted({m.upper() for m in re.findall(r"(?<![\d.])(\d+(?:\.\d+)?B)(?![A-Za-z])", text, re.I)})
    if not info:
        print(f"！ サーバ（{url}）からモデルの情報を読めなかった。--label {label} と同じモデルか、自分で確かめてください")
        return
    print(f"サーバのモデル: {info.get('model_path') or info.get('models')}  ／ --label {label}")
    if not sizes:
        print("！ モデルの大きさがファイル名から分からなかった。--label と同じモデルか、自分で確かめてください")
        return
    if want not in sizes:
        msg = (f"サーバに読み込まれているのは {'・'.join(sizes)} のモデルで、--label は {want}。"
               f"llama-server を {want} のモデルで起動し直してから回してください")
        if skip:
            print("！ " + msg + "（--no-model-check のため続ける）")
        else:
            raise SystemExit(msg + "（確かめずに回すときは --no-model-check）")


def _pop_flag(argv, flag):
    return [a for a in argv if a != flag], flag in argv


def _opt(argv, name, default):
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return default


# ================================================================ R1 開ループ
OPEN_FIELDS = ["label", "condition", "i", "turn", "action", "target", "valid", "agree_rule", "sec", "over_1s",
               "prompt_tokens", "completion_tokens", "output"]


def run_open(argv):
    ap = argparse.ArgumentParser(prog="llm_real.py open", description="R1 判断テスト（開ループ）")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--label", default="model", help="例: 4B-Q4（モデル名は先頭の 2B・4B・9B で見分ける）")
    ap.add_argument("--conds", default="nl-calc-full,nl-facts-full", help="形式-抽象度-範囲（nl-facts-self も可）")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--limit", type=int, default=0, help="各条件の先頭から何局面だけ回すか（下見用。0=すべて）")
    ap.add_argument("--timeout", type=float, default=120)
    ap.add_argument("--resume", default=None, help="止まった open フォルダ。続きから回す")
    ap.add_argument("--dry-run", action="store_true", help="サーバに送らず、各条件の最初のプロンプトを表示する")
    ap.add_argument("--no-model-check", action="store_true", help="サーバのモデルと --label が合うかを確かめない")
    a = ap.parse_args(argv)
    if not a.dry_run:
        check_model(a.url, a.label, a.no_model_check)
    conds = [c.strip() for c in a.conds.split(",") if c.strip()]
    for c in conds:
        parts = c.split("-")
        if len(parts) != 3 or parts[0] not in ("lines", "json", "nl") or parts[1] not in ("calc", "facts", "raw", "disc") \
                or parts[2] not in ("full", "self"):
            raise SystemExit(f"--conds の書き方が違います: {c}（例: nl-facts-full）")
    if any(c.endswith("-self") for c in conds):
        import llm_info_range  # noqa: F401  自分の情報のみのときの判断の材料（差し替えより先に読み込む）
    real_env.install("r1")
    real_env.check_installed()
    import judge_test_real as JR
    import llm_experiment as E
    import prompt_formats as P
    import run_log

    t0 = time.time()
    states = JR.collect(a.n)
    fp = JR.fingerprint(states)
    print(f"real版の局面 {len(states)} 件（{time.time() - t0:.0f}秒、指紋 {fp}）／ 条件: {conds}")
    names = P.Names("generic")
    if a.dry_run:
        for c in conds:
            f, ab, info = c.split("-")
            p = P.build_prompt(E.reorder(states[0]["state"], "shuffle", 0), f, ab, info, "generic")
            print(f"\n===== {c} =====\n=== user ===\n{p['user']}")
        print("\n=== system ===\n" + p["system"])
        return

    if a.resume:
        folder = a.resume
        path = lambda name: os.path.join(folder, name)
    else:
        rf = run_log.RunFiles(a.label, prefix="open-")
        folder, path = rf.folder, rf.path
    print(f"保存先: {folder}")
    n_all = a.limit or len(states)
    total, done, stopped, t_start = n_all * len(conds), 0, False, time.perf_counter()
    summary = {}
    for c in conds:
        f, ab, info = c.split("-")
        out = path(f"open_{c}.csv")
        have = 0
        if a.resume and os.path.exists(out):
            with open(out, encoding="utf-8-sig") as fh:
                have = len(list(csv.DictReader(fh)))
        mode = "a" if have else "w"
        secs = []
        print(f"\n----- {c}（{have}局面まで済み）-----")
        with open(out, mode, newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=OPEN_FIELDS)
            if not have:
                w.writeheader()
            for i in range(have + 1, n_all + 1):
                st = E.reorder(states[i - 1]["state"], "shuffle", i - 1)
                try:
                    r = E.query(a.url, P.build_prompt(st, f, ab, info, "generic"), a.timeout, 64)
                except (urllib.error.URLError, TimeoutError) as e:
                    print(f"[{i}] サーバに接続できません: {e}\n続きから: python real/llm_real.py open --label {a.label} "
                          f"--conds {a.conds} --resume {folder}")
                    stopped = True
                    break
                action, target = P.parse_output(r["out"], names)
                valid = E.is_valid(st, action, target, info)
                rc = st["rule_choice"]
                w.writerow({"label": a.label, "condition": c, "i": i, "turn": st["turn"],
                            "action": action if valid else "（無効）", "target": (target or P.NO_TARGET) if valid else "",
                            "valid": valid, "agree_rule": valid and action == rc["action"]
                            and (target or P.NO_TARGET) == rc["target"], "sec": round(r["sec"], 3),
                            "over_1s": r["sec"] > SLOW_SEC, "prompt_tokens": r["prompt_tokens"],
                            "completion_tokens": r["completion_tokens"], "output": r["raw"]})
                fh.flush()
                secs.append(r["sec"])
                done += 1
                if i % 100 == 0 or i == n_all:
                    el = time.perf_counter() - t_start
                    print(f"[{i:>4}/{n_all}] {r['sec']:.2f}s {r['raw']}  （残り約{el / done * (total - done) / 60:.0f}分）")
        if secs:
            summary[c] = {"n_new": len(secs), "sec_mean": round(statistics.mean(secs), 3),
                          "over_1s": round(sum(s > SLOW_SEC for s in secs) / len(secs), 4)}
        if stopped:
            break
    meta = {"label": a.label, "server": run_log.server_info(a.url), "conds": conds, "n": a.n, "limit": a.limit, "fingerprint": fp,
            "real": real_env.real_params(), "summary": summary, "url": a.url,
            "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "command": " ".join(sys.argv)}
    with open(path("meta.json" if not a.resume else f"meta_resume_{time.strftime('%H%M%S')}.json"), "w",
              encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    print(f"\n記録: {folder}\n比べるとき: python real/llm_real.py compare r1 {model_of(a.label)}={folder} "
          f"--verified <R0 の verify フォルダ>")


# ================================================================ R2〜R5 閉ループ
def run_loop(exp, argv):
    if exp not in LOOP:
        raise SystemExit(f"loop の実験は {list(LOOP)} から")
    modname, defaults = LOOP[exp]
    argv, skip = _pop_flag(list(argv), "--no-model-check")
    if "--compare" not in argv:
        check_model(_opt(argv, "--url", "http://127.0.0.1:8080"), _opt(argv, "--label", "model"), skip)
    for k in range(0, len(defaults), 2):
        if not any(x == defaults[k] or x.startswith(defaults[k] + "=") for x in argv):
            argv += defaults[k:k + 2]
    mod = __import__(modname)          # 以前のスクリプトを先に読み込み、そのあと差し替える
    real_env.install(exp)
    real_env.check_installed()
    print(f"[real版 {exp}] {modname}.py の部品で回す（このプロセスの中だけ real版に差し替え済み）\n引数: {' '.join(argv)}")
    if exp == "r3":
        mod.run_loop(argv)
    else:
        sys.argv = [f"{modname}.py"] + argv
        mod.main()
    made = real_env.made_folders()
    if made:
        print(f"\n（上に出た「比べるとき」の行は以前のスクリプトのもの。real版は次で比べる）\n"
              f"比べるとき: python real/llm_real.py compare {exp} " + " ".join(made))


# ================================================================ 比べる：閉ループ
def _key(exp, row):
    cond = row["cond"][:-5] if row["cond"].endswith("-shuf") else row["cond"]
    if exp == "r2":
        return "-".join(cond.split("-")[:2])         # nl-calc / nl-facts
    return row.get("variant") or cond.split("-")[2]


def load_loops(exp, folders):
    wins = defaultdict(dict)       # (label, key, party) -> {seed: 0/1}
    times = defaultdict(list)      # (label, key, kind) -> [sec]
    for fo in folders:
        for p in glob.glob(os.path.join(fo, "**", "loop_*.csv"), recursive=True):
            if p.endswith("loop_summary.csv"):
                continue
            label = k = None
            with open(p, encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    if exp != "r2" and not r["cond"].startswith("nl-facts"):
                        continue        # r3〜r5 は判断の材料あり（nl-facts）だけを読む
                    k = _key(exp, r)
                    wins[(r["label"], k, r["party"])][int(r["seed"])] = int(r["boss_win"] in ("True", "1", "true"))
                    label = r["label"]
            if label is None:
                continue
            base = p[:-4]
            if os.path.exists(base + ".calls.jsonl"):
                with open(base + ".calls.jsonl", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            times[(label, k, "判断")].append(json.loads(line)["sec"])
            mp = os.path.join(os.path.dirname(p), os.path.basename(base).replace("loop_", "memos_", 1) + ".jsonl")
            if os.path.exists(mp):
                with open(mp, encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            times[(label, k, "メモ")].append(json.loads(line).get("sec", 0))
    return wins, times


def paired(wins, label, t, b, parties):
    d = []
    for party in parties:
        wt, wb = wins.get((label, t, party), {}), wins.get((label, b, party), {})
        d += [wt[s] - wb[s] for s in sorted(set(wt) & set(wb))]
    return d


def compare_loop(exp, folders):
    wins, times = load_loops(exp, folders)
    if not wins:
        raise SystemExit("loop_*.csv が見つからない")
    out = real_env.real_run_files("compare", prefix="compare-", tag=exp)
    labels = sorted({k[0] for k in wins})
    keys = sorted({k[1] for k in wins})
    # 勝率
    with open(out.path("real_winrate.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["label", "condition", "party", "n", "boss_wins", "win_rate", "ci_lo", "ci_hi"])
        for lab in labels:
            for k in keys:
                for party in PARTIES + ["ALL", "NOBUFF"]:
                    ps = PARTIES if party == "ALL" else [p for p in PARTIES if p != "buff"] if party == "NOBUFF" \
                        else [party]
                    v = [x for p in ps for x in wins.get((lab, k, p), {}).values()]
                    if v:
                        lo, hi = wilson(sum(v), len(v))
                        w.writerow([lab, k, PARTY_JA.get(party, party), len(v), sum(v), round(sum(v) / len(v), 4),
                                    round(lo, 4), round(hi, 4)])
    # 同じシードどうしの差と判定
    rows = []
    for lab in labels:
        for t, b, spec, title in ORIG[exp]:
            if not any((lab, t, p) in wins for p in PARTIES) or not any((lab, b, p) in wins for p in PARTIES):
                continue
            orig = orig_for(spec, lab)
            for party in PARTIES + ["ALL", "NOBUFF"]:
                ps = PARTIES if party == "ALL" else [p for p in PARTIES if p != "buff"] if party == "NOBUFF" \
                    else [party]
                d = paired(wins, lab, t, b, ps)
                if not d:
                    continue
                m, lo, hi = mean_ci(d)
                p = sign_p(sum(x > 0 for x in d), sum(x < 0 for x in d))
                v, inside = verdict(orig, m * 100, lo * 100, hi * 100, p) if party in ("ALL", "NOBUFF") else ("", "")
                rows.append([lab, title, t, b, PARTY_JA[party], len(d), pt(m), pt(lo), pt(hi), round(p, 4),
                             orig_text(orig), v, inside])
    with open(out.path("real_paired.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["label", "comparison", "treat", "base", "party", "pairs", "diff_points", "ci_lo", "ci_hi",
                    "sign_p", "original_points", "verdict", "original_in_ci"])
        w.writerows(rows)
    write_times(out, times)
    print(f"\n===== real版 {exp}：同じシードどうしの差（ボス勝率のポイント）=====")
    for r in rows:
        if r[4] in (PARTY_JA["ALL"], PARTY_JA["NOBUFF"]):
            print(f"  {r[0]:<8}{r[1]:<26}{r[4]:<12} 差 {r[6]:>7}  [{r[7]}, {r[8]}]  p={r[9]:<7} 元 {r[10]!s:<10} → {r[11]}"
                  + (f"（元の差は区間に{r[12]}）" if r[12] else ""))
    out.write_meta(argparse.Namespace(exp=exp, folders=folders))
    print(f"\n保存先: {out.folder}\n  real_paired.csv（差と判定）・real_winrate.csv（勝率）・real_time.csv（応答時間）")


def write_times(out, times):
    """STALL_SEC を超えた判断（スリープなどで止まっていたもの）は数と合計時間だけを出し、平均などからは外す"""
    with open(out.path("real_time.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["label", "condition", "kind", "calls", "sec_mean", "sec_p50", "sec_p95", f"over_{SLOW_SEC:g}s_share",
                    f"stalled_calls_over_{STALL_SEC:g}s", "stalled_hours"])
        for (lab, k, kind), xs in sorted(times.items()):
            s = sorted(x for x in xs if x <= STALL_SEC)
            st = [x for x in xs if x > STALL_SEC]
            if not s:
                continue
            w.writerow([lab, k, kind, len(s), round(statistics.mean(s), 3), round(s[len(s) // 2], 3),
                        round(s[min(len(s) - 1, int(len(s) * 0.95))], 3), round(sum(x > SLOW_SEC for x in s) / len(s), 4),
                        len(st), round(sum(st) / 3600, 2)])
    print(f"\n応答時間（1回の判断が1秒を超えた割合。{STALL_SEC:g}秒を超えたものは止まっていたとみなして外す）")
    for (lab, k, kind), xs in sorted(times.items()):
        s = [x for x in xs if x <= STALL_SEC]
        st = [x for x in xs if x > STALL_SEC]
        if s:
            print(f"  {lab:<8}{k:<16}{kind:<4} {len(s):>6}回  平均{statistics.mean(s):.2f}秒  "
                  f"1秒超 {sum(x > SLOW_SEC for x in s) / len(s):.1%}"
                  + (f"  止まっていた判断 {len(st)}回（合計{sum(st) / 3600:.1f}時間）" if st else ""))


# ================================================================ 比べる：R1 開ループ
def compare_open(argv):
    ap = argparse.ArgumentParser(prog="llm_real.py compare r1")
    ap.add_argument("models", nargs="+", help="モデル名=open のフォルダ（例: 4B=real/results/4B-Q4/real-r1-open-…）")
    ap.add_argument("--verified", required=True, help="R0（judge_test_real.py verify）の結果フォルダ")
    ap.add_argument("--answers", default="main,extra",
                    help="採点に使う正解（カンマ区切り）。main：元の8カテゴリのうち R0 でも効いたもの（元の値と比べて判定する）、"
                         "extra：R0 で新しく効いたもの（参考）、all：main と extra の両方。heal_hi はどれにも入れない")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--boot", type=int, default=2000, help="カテゴリ平均の差の95%%区間を出すときの再標本化の回数")
    a = ap.parse_args(argv)
    import judge_test_real as JR
    vd = JR.read_verified(a.verified)
    sets = [x.strip() for x in a.answers.split(",") if x.strip()]
    bad = [x for x in sets if x not in JR.ANSWER_SETS]
    if bad:
        raise SystemExit(f"--answers に使えないもの: {bad}（{'・'.join(JR.ANSWER_SETS)}）")
    set_subs = {x: JR.answer_subs(vd, x) for x in sets}
    for x, ss in set_subs.items():
        print(f"正解（{x}・{JR.ANSWER_SET_JA[x]}）: {ss or 'なし'}")
    if not any(set_subs.values()):
        raise SystemExit("正解に入れるカテゴリがない（R0 の verify の結果を確かめる）")
    states = JR.collect(a.n)
    fp = JR.fingerprint(states)
    use = lambda it: it["clean"]
    data, agree, secs = {}, {}, defaultdict(list)     # (model, cond) -> {(i, sub): 0/1} / {i: 0/1}
    for spec in a.models:
        model, _, folder = spec.partition("=")
        mp = os.path.join(folder, "meta.json")
        if os.path.exists(mp):
            with open(mp, encoding="utf-8") as f:
                mfp = json.load(f).get("fingerprint")
            if mfp and mfp != fp:
                raise SystemExit(f"{folder}: 局面集の指紋が違う（{mfp} と {fp}）")
        for name, rows in JR.read_open([folder]).items():
            cond = rows[0]["condition"]
            data[(model, cond)] = {k: int(v) for k, v in JR.item_correct(states, rows, use).items()}
            agree[(model, cond)] = {int(r["i"]) - 1: int(r["agree_rule"] == "True") for r in rows}
            secs[(model, cond)] += [float(r["sec"]) for r in rows]
    out = real_env.real_run_files("compare", prefix="compare-", tag="r1")

    def macro(ic, subs):
        per = []
        for s in subs:
            v = [c for (i, ss), c in ic.items() if ss == s]
            if v:
                per.append(sum(v) / len(v))
        return sum(per) / len(per) if per else None

    def boot_ci(ic_t, ic_b, subs, reps):
        items = sorted({i for i, _ in ic_t} & {i for i, _ in ic_b})
        rng, ds = random.Random(0), []
        for _ in range(reps):
            cnt = defaultdict(int)
            for _ in items:
                cnt[items[rng.randrange(len(items))]] += 1

            def mac(ic):
                per = []
                for s in subs:
                    k = n = 0
                    for i, c in cnt.items():
                        if (i, s) in ic:
                            k += ic[(i, s)] * c
                            n += c
                    if n:
                        per.append(k / n)
                return sum(per) / len(per) if per else 0
            ds.append(mac(ic_t) - mac(ic_b))
        ds.sort()
        # 両側の p 値：再標本化した差が0の反対側に出た割合の2倍（カテゴリの平均という指標そのものの検定）
        p = min(1.0, 2 * min(sum(x <= 0 for x in ds), sum(x >= 0 for x in ds)) / reps)
        return ds[int(reps * 0.025)], ds[int(reps * 0.975) - 1], p

    models = sorted({m for m, _ in data})
    acc_rows, pair_rows = [], []
    for sname, subs in set_subs.items():
        if not subs:
            continue
        judged = sname == "main"          # 元の値と比べて判定するのは main だけ
        for (model, cond), ic in sorted(data.items()):
            ic_s = {k: v for k, v in ic.items() if k[1] in subs}
            ag = agree[(model, cond)]
            per = {x: [c for (i, s), c in ic_s.items() if s == x] for x in subs}
            acc_rows.append([sname, model, cond, len(ic_s), pt(macro(ic_s, subs)),
                             pt(sum(ag.values()) / len(ag)) if ag else "",
                             "・".join(f"{x} {pt(sum(v) / len(v))}" for x, v in per.items() if v)])

        def pair_row(model_t, cond_t, model_b, cond_b, orig, title):
            it, ib = data.get((model_t, cond_t)), data.get((model_b, cond_b))
            if it is None or ib is None:
                return None
            common = {k for k in set(it) & set(ib) if k[1] in subs}
            if not common:
                return None
            it2, ib2 = {k: it[k] for k in common}, {k: ib[k] for k in common}
            d = macro(it2, subs) - macro(ib2, subs)
            lo, hi, p = boot_ci(it2, ib2, subs, a.boot)
            up = sum(it2[k] > ib2[k] for k in common)
            down = sum(it2[k] < ib2[k] for k in common)
            p_items = sign_p(up, down)     # 参考：全カテゴリの局面を合わせた符号検定（局面の多いカテゴリに引っぱられる）
            v, inside = verdict(orig if judged else None, d * 100, lo * 100, hi * 100, p)
            at, ab = agree.get((model_t, cond_t), {}), agree.get((model_b, cond_b), {})
            ci = sorted(set(at) & set(ab))
            ad = (sum(at[i] for i in ci) - sum(ab[i] for i in ci)) / len(ci) if ci else None
            row = [sname, title, f"{model_t} {cond_t}", f"{model_b} {cond_b}", len(common), pt(d), pt(lo), pt(hi),
                   round(p, 4), up, down, round(p_items, 4), orig_text(orig) if judged else "", v, inside, pt(ad)]
            pair_rows.append(row)
            return row

        for t, b, spec, title in ORIG["r1"]:
            for model in models:
                pair_row(model, t, model, b, (spec or {}).get(model) if spec else None, title)
        mt, mb, _ = R1_MODEL_ORDER
        r = pair_row(mt, "nl-facts-full", mb, "nl-facts-full", None, f"モデルの比較（{mt}−{mb}、元は{mt}が良い）")
        if r is not None and judged:
            d = r[5]
            r[13] = ("再現した（向きが同じ）" if d != "" and d > 0 and r[8] < 0.05 else
                     "弱まった（向きは同じ）" if d != "" and d > 0 else
                     "変わった（向きが逆）" if r[8] < 0.05 else "再現しなかった（向きが逆・有意でない）")

    with open(out.path("real_open_accuracy.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["answer_set", "model", "condition", "items", "verified_macro_points", "agree_rule_points",
                    "per_category_points"])
        w.writerows(acc_rows)
    with open(out.path("real_open_paired.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["answer_set", "comparison", "treat", "base", "items", "diff_points", "ci_lo", "ci_hi", "boot_p",
                    "items_up", "items_down", "items_sign_p_reference", "original_points", "verdict", "original_in_ci",
                    "agree_rule_diff_points"])
        w.writerows(pair_rows)
    write_times(out, {(m, c, "判断"): v for (m, c), v in secs.items()})
    for sname in set_subs:
        ra = [r for r in acc_rows if r[0] == sname]
        if not ra:
            continue
        print(f"\n===== real版 R1：正解（{sname}・{JR.ANSWER_SET_JA[sname]}）の正答率（カテゴリの平均、ポイント）=====")
        for r in ra:
            print(f"  {r[1]:<5}{r[2]:<16} {r[4]}  （ルール型との一致 {r[5]}）")
        print("  同じ局面どうしの差")
        for r in [r for r in pair_rows if r[0] == sname]:
            print(f"  {r[1]:<28}{r[2]:<20}−{r[3]:<20} 差 {r[5]:>6}  [{r[6]}, {r[7]}]  p={r[8]:<7} "
                  f"元 {r[12]!s:<5} → {r[13]}" + (f"（元の差は区間に{r[14]}）" if r[14] else ""))
    out.write_meta(argparse.Namespace(models=a.models, verified=a.verified, answers=a.answers),
                   extra={"answer_subs": set_subs, "fingerprint": fp})
    print(f"\n保存先: {out.folder}\n  real_open_accuracy.csv・real_open_paired.csv・real_time.csv")


# ================================================================ 確かめる
def run_check():
    import llm_info_range  # noqa: F401
    real_env.install("check")
    ok = real_env.check_installed()
    print("差し替え: " + "、".join(f"{k} {'OK' if v else 'NG'}" for k, v in ok.items()))
    import prompt_formats as P
    import prompt_facts_real as PR
    st = PR.example_state()
    for cond in ("nl-calc-full", "nl-facts-full", "nl-facts-self"):
        f, ab, info = cond.split("-")
        print(f"\n===== {cond} =====\n{P.build_prompt(st, f, ab, info)['user']}")
    print(f"\n===== system（real版の節）=====\n{PR.real_rules(P.Names('generic'))}")
    print(f"結果の置き場所: {real_env.RESULTS_ROOT}（このコマンドではフォルダを作らない）")


# ================================================================ main
def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return
    mode, rest = sys.argv[1], sys.argv[2:]
    if mode == "open":
        keep_awake()
        run_open(rest)
    elif mode == "loop":
        if not rest:
            raise SystemExit("loop の後に実験（r2・r3・r4・r5）を書く")
        keep_awake()
        run_loop(rest[0], rest[1:])
    elif mode == "compare":
        if not rest:
            raise SystemExit("compare の後に実験（r1〜r5）を書く")
        if rest[0] == "r1":
            compare_open(rest[1:])
        elif rest[0] in LOOP:
            if len(rest) < 2:
                raise SystemExit("比べる loop フォルダを1つ以上書く")
            compare_loop(rest[0], rest[1:])
        else:
            raise SystemExit("compare の後は r1〜r5")
    elif mode == "check":
        run_check()
    else:
        raise SystemExit(f"使えないモード: {mode}（open・loop・compare・check）")


if __name__ == "__main__":
    main()
