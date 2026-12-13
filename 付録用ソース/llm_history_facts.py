"""パーティの行動履歴をプログラムが集計して「判断の材料」に足す（LLMにメモを書かせない）

■ 目的
  RQ5：履歴の情報が役に立たないのか、LLMに要約や作戦を書かせると壊れるのかを切り分ける。
  履歴の要約をLLMに書かせず、コードで数えた事実として行動選択のプロンプトに入れる。
  集計は事実だけを書き、行動の良し悪しは書かない（判断の材料と同じ方針）。

■ やり方
  llm_memo_variants.py の部品（実行の流れ・判断ごとの記録・比較）を使い、行動選択のプロンプトだけを変える。
  【やり方（--variants）】
    none  : メモなし・集計なし（基準）
    trend : 傾向だけのメモ（LLMが書く）
    hist  : 履歴の集計を判断の材料のすぐ後に足す。ターン2から毎ターン数え直す
    hist3 : 同じ集計を、メモと同じタイミング（ターン4・7・10…）でだけ数え直す（任意）
  既定は none,trend,hist。
  【集計の項目】ターン1からいまの1つ前のターンまで
    キャラごとの行動回数（多い順に5つまで）と直近3ターンの回数 ／ 僧侶の浄化の回数と最後に使ったターン ／
    あなたの毒の霧のうち、次のターンが終わるまでに浄化で消された回数 ／ 魔法使いの大魔法の回数・BP3の回数・平均の間隔 ／
    パーティのバフの数の平均と最大 ／ 挑発がかかっていたターンの数 ／ あなたのHPの1ターンあたりの減り方

■ 回し方
  python llm_history_facts.py --show-example                       # 集計の見本（サーバ不要）
  python llm_history_facts.py --label 4B-Q4 --parties switch --n 1 --verbose   # 中身を見る
  python llm_history_facts.py --label 4B-Q4                        # 4パーティ×100戦（約4～5時間）
  python llm_history_facts.py --compare results/4B-Q4/history-facts-<日付-時刻>

■ 保存先
  results/<label>/history-facts-<日付-時刻>/
    llm_memo_variants.py と同じファイル（loop_*.csv・calls.jsonl・decisions_*.csv。trend だけ memos_*.jsonl）
    hist_<パーティ>_<条件>.jsonl   毎回の集計（hist・hist3）
  --compare のときは results/compare/compare-<日付-時刻>/ に compare_*.csv を作る
"""
from __future__ import annotations

import json
import sys
import types
from collections import Counter

import battle_sim as B
import prompt_formats as P
import run_log
import llm_closed_loop_memo as M
import llm_memo_variants as V
from llm_battle import chat
from llm_experiment import reorder

HIST = {"hist", "hist3"}
RECENT = 3                    # 「直近」のターン数
TOP = 5                       # キャラごとに挙げる行動の数
HEROES = ["騎士", "アサシン", "魔法使い", "僧侶"]
CLEANSES = {"浄化", "全体浄化薬", "浄化薬"}
SKIP = {"眠っていて動けない"}

# llm_memo_variants.py のやり方の一覧に、このプログラムのやり方を足す（このプログラムの中だけ）
V.FLAGS["hist"] = V.FLAGS["hist3"] = (False, False, False, False)
V.VARIANT_LABEL.update({"trend": "傾向だけのメモ（LLMが書く）", "hist": "履歴の集計（プログラム・毎ターン）",
                        "hist3": "履歴の集計（プログラム・3ターンごと）"})
V.VARIANTS[:] = ["none", "memo", "trend", "hist", "hist3"]
V.DEFAULT_VARIANTS = "none,trend,hist"


# ================================================================ 集計
def base_action(a: str) -> str:
    return a.partition("（BP")[0]


def counts_text(c: Counter, nm: P.Names, top=TOP) -> str:
    items = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:top]
    return "・".join(f"{nm.pskill(a)}{n}回" for a, n in items) if items else "なし"


def history_facts(st: dict, snaps: dict, nm: P.Names) -> list:
    """パーティの行動履歴（ターン1〜いまの1つ前）と、ボスが見てきた状態の記録から、事実を (項目, 内容) で返す。
    行動の良し悪しは書かない"""
    t0 = st["turn"]
    log = [e for e in st["log"] if e[0] < t0]
    if t0 <= 1:
        return []
    out = []
    # 1) キャラごとの行動回数（これまで／直近3ターン）
    for name in HEROES:
        acts = [(t, base_action(a)) for t, who, a, _ in log if who == name and a not in SKIP]
        allc = Counter(a for _, a in acts)
        rec = Counter(a for t, a in acts if t >= t0 - RECENT)
        out.append((f"{nm.char(name)}の行動回数",
                    f"これまで{counts_text(allc, nm)}、直近{RECENT}ターンは{counts_text(rec, nm)}"))
    # 2) 僧侶の浄化
    cl = [t for t, who, a, _ in log if who == "僧侶" and base_action(a) == "浄化"]
    out.append((f"{nm.char('僧侶')}の{nm.pskill('浄化')}",
                f"{len(cl)}回" + (f"（最後はターン{cl[-1]}）" if cl else "")))
    # 3) 毒の霧のあと、次のターンが終わるまでに浄化で消されたか
    fogs = [(i, t) for i, (t, who, a, _) in enumerate(log) if who == "ボス" and a == "毒の霧"]
    if fogs:
        gone = sum(any(who != "ボス" and base_action(a) in CLEANSES and t2 <= t + 1
                       for t2, who, a, _ in log[i + 1:]) for i, t in fogs)
        out.append((f"あなたの{nm.skill('毒の霧')}",
                    f"{len(fogs)}回使い、次のターンが終わるまでに浄化で消されたのは{gone}回"))
    # 4) 魔法使いの大魔法
    nk = [(t, a) for t, who, a, _ in log if who == "魔法使い" and base_action(a) == "大魔法"]
    if nk:
        bp3 = sum("（BP3）" in a for _, a in nk)
        txt = f"{len(nk)}回（BP3をつぎ込んだのは{bp3}回）"
        if len(nk) >= 2:
            txt += f"、平均{(nk[-1][0] - nk[0][0]) / (len(nk) - 1):.1f}ターンおき"
        out.append((f"{nm.char('魔法使い')}の{nm.pskill('大魔法')}", txt))
    else:
        out.append((f"{nm.char('魔法使い')}の{nm.pskill('大魔法')}", "まだ使っていない"))
    # 5) バフの数・挑発（ボスが行動を選ぶときに見た状態。いまのターンは含めない）
    past = [snaps[t] for t in sorted(snaps) if t < t0]
    if past:
        bf = [s["buffs"] for s in past]
        out.append(("パーティのバフの数", f"これまでの平均{sum(bf) / len(bf):.1f}個、最大{max(bf)}個"))
        out.append(("挑発がかかっていたターン", f"{len(past)}ターン中{sum(s['taunt'] for s in past)}ターン"))
    # 6) あなたのHPの減り方（差し引き。最大HPに対する割合）
    hp = [(t, snaps[t]["boss_hp"]) for t in sorted(snaps) if t <= t0]
    if len(hp) >= 2:
        d = [(a[1] - b[1]) for a, b in zip(hp, hp[1:])]
        rec = d[-RECENT:]
        out.append(("あなたのHPの減り方（1ターンあたり、自己回復を差し引き）",
                    f"これまでの平均{100 * sum(d) / len(d):.1f}%、直近{len(rec)}ターンの平均{100 * sum(rec) / len(rec):.1f}%"))
    return out


def snapshot(st: dict) -> dict:
    alive = [h for h in st["heroes"] if h["hp"] > 0]
    return {"buffs": sum(len(h["buffs"]) for h in alive),
            "taunt": len(st["targets"]) == 1 and len(alive) > 1,
            "boss_hp": st["boss"]["hp"] / st["boss"]["max_hp"]}


def hist_text(fs: list, fmt: str, t0: int) -> str:
    if not fs:
        return ""
    head = f"パーティの行動履歴の集計（ターン1〜{t0 - 1}、プログラムが数えたもの）"
    if fmt == "nl":
        return head + "として、" + "。".join(f"{k}は{v}" for k, v in fs) + "。"
    return head + ":\n" + "\n".join(f"- {k}: {v}" for k, v in fs)


def insert_hist(user: str, txt: str, fmt: str) -> str:
    """判断の材料のすぐ後、「いま使える行動」の行の前に入れる（json は末尾に足す）"""
    if not txt:
        return user
    if fmt == "json":
        return user + "\n\n" + txt
    head, last = user.rsplit("\n", 1)
    return head + "\n" + txt + "\n" + last


# ================================================================ LLM ボス
class HistBoss(V.VariantBoss):
    """llm_memo_variants.VariantBoss と同じ並べ替え・同じ記録。hist・hist3 だけ、集計を判断の材料の後に足す。
    none と trend は llm_memo_variants.py とまったく同じプロンプトになる"""

    def __init__(self, args, fmt, abst, variant, seed, party, cond, log_file, memo_file, dec_writer):
        # hist・hist3 はメモを書かないので、メモの記録ファイルを集計の記録に使う
        super().__init__(args, fmt, abst, variant, seed, party, cond, log_file, memo_file, dec_writer)
        self.snaps, self.hist, self.hist_turn = {}, [], None

    def _update_memo(self, st):
        if self.variant in HIST:
            return
        return super()._update_memo(st)

    def __call__(self, bt: B.Battle):
        st = P.capture(bt)
        t0 = st["turn"]
        if t0 not in self.snaps:
            self.snaps[t0] = snapshot(st)
        if self.variant == "trend" and P.is_memo_turn(t0) and (self.memo is None or self.memo["turn"] != t0):
            self._update_memo(st)
        if self.variant in HIST:
            fresh = self.variant == "hist" or P.is_memo_turn(t0)
            if fresh and self.hist_turn != t0:
                self.hist = history_facts(st, self.snaps, self.names)
                self.hist_turn = t0
                if self.memo_file and self.hist:
                    self.memo_file.write(json.dumps({"seed": self.seed, "party": self.party,
                                                     "variant": self.variant, "turn": t0,
                                                     "facts": self.hist}, ensure_ascii=False) + "\n")
                if self.a.verbose and self.hist:
                    print(f"  [{self.variant} 集計 T{t0}] " + hist_text(self.hist, "nl", t0))
        # 並び順の乱数は（シード, 何回目の行動選択か）。メモの呼び出しは数えないので、メモなしと同じ並びになる
        st = reorder(st, self.a.order, self.seed * 1000 + self.stats["calls"])
        p = P.build_prompt(st, self.fmt, self.abst, "full", "generic")
        if self.variant in HIST:
            p["user"] = insert_hist(p["user"], hist_text(self.hist, self.fmt, self.hist_turn or t0), self.fmt)
        elif self.variant != "none":
            p["user"] += V.memo_text_variant(self.memo, self.variant)
        out, raw, sec, ti, _ = chat(self.a.url, p, 64, self.a.timeout)
        call = self.stats["calls"]
        self.stats["calls"] += 1
        self.stats["sec"] += sec
        self.stats["in_tok"] += ti
        if self.log_file:
            self.log_file.write(json.dumps({"seed": self.seed, "turn": t0, "user": p["user"],
                                            "output": raw, "sec": round(sec, 3)}, ensure_ascii=False) + "\n")
        action, target = P.parse_output(out, self.names)
        ok = action in st["available"] and (target in st["targets"] if action in P.TARGETED else target is None)
        if not ok:
            self.stats["invalid"] += 1
            action, target = B.boss_random(bt)
        if self.dec:
            self.dec.writerow(M.decision_row(bt, self.seed, self.party, self.cond, self.variant, call,
                                             self.memo if self.variant == "trend" else None, action, target))
        if self.a.verbose:
            print(f"  T{t0} ボス→{action}" + (f"（{target}）" if target else ""))
        return action, target


# ================================================================ 見本の表示（サーバ不要）
def show_example(party="switch", seed=0):
    nm = P.Names("generic")
    snaps = {}

    def boss(bt):
        st = P.capture(bt)
        if st["turn"] not in snaps:
            snaps[st["turn"]] = snapshot(st)
            if st["turn"] in (4, 7, 10):
                print(f"\n----- ターン{st['turn']} -----\n" + hist_text(history_facts(st, snaps, nm), "nl", st["turn"]))
        return B.boss_smart(bt)

    B.Battle(seed=seed).run(M.party_policy(party, seed), boss)


# ================================================================ 差し替えと起動
def _install():
    """llm_memo_variants.run() が使うボス・保存先の名前・記録ファイル名を、このプログラム用に差し替える"""
    V.VariantBoss = HistBoss

    def files(label, prefix=""):
        rf = run_log.RunFiles(label, prefix="history-facts-" if prefix.startswith("memo-variants") else prefix)
        path, orig = rf.path, rf.write_meta

        def path2(name):   # hist のときは memos_ の代わりに hist_ という名前で集計を残す
            if name.startswith("memos_") and any(f"-{v}-" in name or name.endswith(f"-{v}.jsonl") for v in HIST):
                name = "hist_" + name[len("memos_"):]
            return path(name)

        def write_meta(args, url=None, extra=None, summary=None):
            extra = dict(extra or {})
            if label != "compare":
                extra.update({"hist_recent": RECENT, "hist_top": TOP,
                              "hist_items": ["キャラごとの行動回数（これまで／直近）", "僧侶の浄化", "毒の霧のあとの浄化",
                                             "魔法使いの大魔法", "パーティのバフの数", "挑発のターン",
                                             "あなたのHPの減り方"]})
            return orig(args, url, extra=extra, summary=summary)

        rf.path, rf.write_meta = path2, write_meta
        return rf

    V.run_log = types.SimpleNamespace(RunFiles=files)
    V.__doc__ = __doc__
    import builtins
    V.print = lambda *a, **k: builtins.print(
        *[str(x).replace("llm_memo_variants.py", "llm_history_facts.py") for x in a], **k)


def main():
    if "--show-example" in sys.argv:
        return show_example()
    _install()
    if not any(a.startswith("--variants") for a in sys.argv) and "--compare" not in sys.argv:
        sys.argv += ["--variants", V.DEFAULT_VARIANTS]
    V.main()


if __name__ == "__main__":
    main()
