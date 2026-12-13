"""判断テストの検証を、続きの相手を「ルール型v2（起こさない）」にしてやり直す

■ 目的
  いまのルール型は眠らせた相手を全体攻撃で起こしてしまうので、「眠らせる」系の判断の価値が
  検証で小さく出ていた。続きの相手をルール型v2に替えて、正解を確かめ直す。

■ やり方
  局面・カテゴリ・許容行動・採点の仕方は judge_test.py とまったく同じ。変わるのは続きの相手だけ。
    局面に来るまで（k回目の判断の前まで）  いまのルール型（局面が再現される）
    k回目の判断                            調べる選択肢
    k回目より後                            ルール型v2（起こさない）

■ 回し方（引数は judge_test.py と同じ）
  python judge_test_v2.py verify --rollouts 100 --max-per-sub 200
  python judge_test_v2.py verify --rollouts 30 --max-per-sub 60      # 早く見たいとき
  python judge_test_v2.py all --rollouts 100 results/

■ 保存先
  results/judge/judge-v2-<日付-時刻>/（ファイルの種類は judge_test.py と同じ）
"""
from __future__ import annotations

import random
import types

import battle_sim as B
import judge_test as J
import rule_boss_v2 as R2
import run_log

CONTINUATION = R2.NAME


def rollout_v2(bseed: int, k: int, opt: tuple, rseed: int, party: str = "balanced") -> str:
    """戦闘を最初から再現し、k回目の判断で opt を選ぶ。その後の乱数は rseed で引き直し、ルール型v2が続ける"""
    bt = B.Battle(seed=bseed)
    n = [0]

    def policy(battle):
        i = n[0]
        n[0] += 1
        if i < k:
            return B.boss_smart(battle)      # 局面の再現は今のルール型で
        if i == k:
            battle.rng = random.Random(rseed)
            return opt
        return R2.boss_smart_v2(battle)

    res, _ = bt.run(B.make_party_policy(party), policy)
    return res


def _verify_state_v2(job):
    """judge_test._verify_state と同じ（続きの相手だけ v2）"""
    i, bseed, k, opts, R = job
    wins = {}
    for opt in opts:
        w = 0
        for r in range(R):
            w += rollout_v2(bseed, k, opt, rseed=1_000_000 + i * 1000 + r) == "boss"
        wins[opt] = w
    return i, wins


def _install():
    """judge_test の続きの相手と保存先の名前を差し替える（このファイルを読み込んだときに必ず行う。
    並列実行で子プロセスがこのファイルを読み込み直しても、同じ差し替えになる）"""
    J.rollout = rollout_v2
    J._verify_state = _verify_state_v2
    orig_cls = run_log.RunFiles

    def files(label, prefix=""):
        rf = orig_cls(label, prefix="judge-v2-" if prefix == "judge-" else prefix)
        orig_meta = rf.write_meta

        def write_meta(args, url=None, extra=None, summary=None):
            extra = dict(extra or {})
            extra["continuation_boss"] = CONTINUATION
            extra["replay_boss"] = "ルール型（状況判断あり）"
            return orig_meta(args, url, extra=extra, summary=summary)

        rf.write_meta = write_meta
        return rf

    J.run_log = types.SimpleNamespace(RunFiles=files)
    J.__doc__ = __doc__


_install()

if __name__ == "__main__":
    J.main()
