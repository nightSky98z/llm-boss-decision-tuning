"""real版の共通の準備：元のファイルの読み込み先・結果の置き場所・元のモジュールの差し替え

■ 目的
  元のファイルを1つも書き換えずに、元のスクリプトの部品をreal版のルールで動かす。

■ やり方
  【import でしていること】
    - 親フォルダ（元のファイルの場所）を import の探し先に足す。real/ が先に探されるので、
      real/ のファイル名は元のファイル名と重ならないようにしてある（*_real.py・real_env.py・llm_real.py）
    - 結果の置き場所 RESULTS_ROOT を real/results にする（どこから実行しても同じ場所になる）
  【install(tag) でしていること】そのプロセスの中だけ差し替える
    - battle_sim.Battle                 → battle_sim_real.RealBattle
    - llm_closed_loop_memo.party_policy → battle_sim_real.party_policy_real
    - prompt_formats・prompt_facts の状態の取り方・書き出し・判断の材料・システムプロンプト → real版
    - run_log.RunFiles                  → 置き場所を real/results に、フォルダ名の頭に real-<tag>- を付ける。
                                          meta.json に real版の設定（REAL_PARAMS）を足す
  差し替えたかどうかは installed() で分かる。1つのプロセスで1つの実験だけを回す。
  【フォルダの構成】
    kenkyu/                元のファイルと results/（元の結果）
    kenkyu/real/           real_env.py・battle_sim_real.py・prompt_facts_real.py・judge_test_real.py・
                           llm_real.py・回し方_real.txt・results/（real版の結果）

■ 回し方
  real/ の中のスクリプトが最初に import する（import real_env）

■ 保存先
  なし（結果の置き場所 real/results を決めるだけ）
"""
from __future__ import annotations

import os
import sys

REAL_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(REAL_DIR)
RESULTS_ROOT = os.path.join(REAL_DIR, "results")

if PARENT_DIR not in sys.path:
    # real/ を先に、以前のファイルの場所をその次に探す
    pos = sys.path.index(REAL_DIR) + 1 if REAL_DIR in sys.path else 0
    sys.path.insert(pos, PARENT_DIR)
if REAL_DIR not in sys.path:
    sys.path.insert(0, REAL_DIR)

_installed = {"tag": None}


def installed():
    return _installed["tag"]


def real_params() -> dict:
    """meta.json に書く real版の設定"""
    import battle_sim_real as BR
    return {"features": sorted(BR.FEATURES), "boss_hp": BR.REAL_BOSS_HP, "crit_mult": BR.CRIT_MULT,
            "boss_crit": BR.BOSS_CRIT, "hero_crit": BR.HERO_CRIT, "skill_crit": BR.SKILL_CRIT,
            "hit_on_hero": BR.HIT_ON_HERO, "hit_default": BR.HIT_DEFAULT, "hit_on_boss": BR.HIT_ON_BOSS,
            "ail_on_hero": BR.AIL_ON_HERO, "sleep_on_knight": BR.SLEEP_ON_KNIGHT, "ail_on_boss": BR.AIL_ON_BOSS,
            "spread": BR.SPREAD_REAL, "party_eps": BR.PARTY_EPS}


def real_run_files(label: str, prefix: str = "", tag: str | None = None):
    """real/results/<label>/real-<tag>-<prefix><日付-時刻>/ を作る（以前の run_log.RunFiles と同じ使い方）"""
    import run_log
    base = _orig_run_files() if installed() else run_log.RunFiles
    tag = tag if tag is not None else installed()
    head = "real-" + (f"{tag}-" if tag else "")

    class _RF(base):
        def write_meta(self, args, url=None, extra=None, summary=None):
            extra = dict(extra or {})
            extra["real"] = real_params()
            extra["results_root"] = RESULTS_ROOT
            return super().write_meta(args, url, extra=extra, summary=summary)

    return _RF(label, root=RESULTS_ROOT, prefix=head + prefix)


_ORIG = {}
_MADE = []


def made_folders():
    """install のあとに作られた結果フォルダ"""
    return list(_MADE)


def _orig_run_files():
    return _ORIG["RunFiles"]


def install(tag: str):
    """以前のモジュールを real版に差し替える（このプロセスの中だけ）。2回目は何もしない"""
    if installed():
        if installed() != tag:
            raise RuntimeError(f"すでに {installed()} 用に差し替え済み。1つのプロセスで1つの実験だけを回す")
        return
    import battle_sim as B
    import battle_sim_real as BR
    import llm_closed_loop_memo as M
    import prompt_facts_real as PR
    import run_log

    _ORIG.update(Battle=B.Battle, party_policy=M.party_policy, RunFiles=run_log.RunFiles)
    B.Battle = BR.RealBattle
    M.party_policy = BR.party_policy_real
    PR.install()

    class RealRunFiles(_ORIG["RunFiles"]):
        def __init__(self, label, root=None, prefix=""):
            super().__init__(label, root=RESULTS_ROOT, prefix=f"real-{tag}-" + prefix)
            _MADE.append(self.folder)

        def write_meta(self, args, url=None, extra=None, summary=None):
            extra = dict(extra or {})
            extra["real"] = real_params()
            extra["results_root"] = RESULTS_ROOT
            return super().write_meta(args, url, extra=extra, summary=summary)

    run_log.RunFiles = RealRunFiles
    _installed["tag"] = tag


def check_installed():
    """差し替えが効いているかを確かめる（llm_real.py loop が回す前に呼ぶ）"""
    import battle_sim as B
    import battle_sim_real as BR
    import llm_closed_loop_memo as M
    import prompt_formats as P
    import prompt_facts as PF
    import prompt_facts_real as PR
    import run_log
    bt = B.Battle(seed=0)
    ok = {"Battle": isinstance(bt, BR.RealBattle) and bt.boss.max_hp == BR.REAL_BOSS_HP,
          "party_policy": M.party_policy is BR.party_policy_real,
          "capture": P.capture is PR.capture_real,
          "facts": PF.facts is PR.facts_real,
          "render": all(getattr(r, "_real_wrapped", False) for r in P.RENDER.values()),
          "system_prompt": P.system_prompt is PR.system_prompt_real,
          "run_log": run_log.RunFiles.__name__ == "RealRunFiles"}
    bad = [k for k, v in ok.items() if not v]
    if bad:
        raise RuntimeError(f"real版への差し替えが効いていない: {bad}")
    return ok
