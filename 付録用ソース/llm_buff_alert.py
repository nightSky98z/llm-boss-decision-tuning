"""バフ重視への対策（案b）：判断の材料に「魔法使いの大技」と「パーティのバフ」を目立たせて足す

■ 目的
  ルール型の段4（大技への備え）・段5（バフ5個以上でバフ解除）を借りるとバフ重視への勝率が上がった。
  借りずに、判断の材料でその局面を目立たせれば、LLM自身が同じ判断をするかを試す。

■ やり方
  【やり方（variant）】どれも「どの行動がよいか」は書かない
    none         : 判断の材料すべて（これまでと同じ）
    alert        : 判断の材料の先頭に2項目を足す（prompt_facts_alert.py の facts_alert）
                     魔法使いの大技（BP・魔力増幅・眠りの息が効くか・次の大魔法の予想ダメージ・いま撃てるか）、
                     パーティのバフ（合計の個数と、誰に何がかかっているか）
    alert_effect : alert に、打ち消す手段の効果（眠らせると1回止まる、魔力増幅を消すと威力2/3、
                   バフ解除でバフがすべて消える）を書き足す
  【open】判断テスト（3000局面）。nuke・dispel_go の正答率が上がるか、ほかが崩れないかを見る
  【loop】バフ重視100戦。ルール型からは何も借りない

■ 回し方（llama.cpp のサーバを先に起動しておく）
  python prompt_facts_alert.py                                 # プロンプトを見る（サーバ不要）
  python llm_buff_alert.py open --label 4B-Q4                  # 3000局面 × 3（40分前後）
  python llm_buff_alert.py loop --label 4B-Q4                  # バフ重視100戦 × 3（45分前後）
  python llm_buff_alert.py open --label 4B-Q4 --resume results/4B-Q4/buff-alert-open-<日付-時刻>
  python llm_buff_alert.py compare results/4B-Q4/buff-alert-loop-<日付-時刻>

■ 保存先
  open: results/<label>/buff-alert-open-<日付-時刻>/   open_<やり方>.csv・open_summary.csv・open_judge.csv
  loop: results/<label>/buff-alert-loop-<日付-時刻>/   loop_<パーティ>_nl-facts-<やり方>-shuf.csv・calls_*.jsonl・compare.csv
"""
from __future__ import annotations

import json
import sys
import types

import prompt_facts_alert  # noqa: F401  抽象度 facts_alert・facts_alert_effect
import llm_facts_ablation as FA
import llm_memo_variants as V
import llm_buff_gap as G
import battle_sim as B
import prompt_formats as P
import run_log
from llm_battle import chat
from llm_experiment import reorder

ALERT = {"alert": "facts_alert", "alert_effect": "facts_alert_effect"}
LABEL = {"alert": "＋大技とバフを目立たせる", "alert_effect": "＋大技とバフを目立たせる（打ち消す手段の効果つき）"}
DEFAULT = "none,alert,alert_effect"

# ---------------------------------------------------------------- open：llm_facts_ablation にやり方を足す
for v in ALERT:
    if v not in FA.VARIANTS:
        FA.VARIANTS.insert(len(FA.VARIANTS) - 1, v)
    FA.LABEL[v] = LABEL[v]
    V.FLAGS[v] = (False, False, False, False)
V.VARIANTS[:] = FA.VARIANTS
V.VARIANT_LABEL.update(FA.LABEL)

_abst_for = FA.abst_for


def abst_for(variant: str, base_abst: str = "facts") -> str:
    return ALERT[variant] if variant in ALERT else _abst_for(variant, base_abst)


FA.abst_for = abst_for
FA.run_log = types.SimpleNamespace(
    RunFiles=lambda label, prefix="": run_log.RunFiles(label, prefix=prefix.replace("facts-ablation-", "buff-alert-")))

# ---------------------------------------------------------------- loop：llm_buff_gap の hybrid にやり方を足す
_parse = G.parse_variant


def parse_variant(v):
    return frozenset() if v in ALERT else _parse(v)


G.parse_variant = parse_variant
G.run_log = types.SimpleNamespace(
    RunFiles=lambda label, prefix="": run_log.RunFiles(label, prefix=prefix.replace("buff-gap-hybrid-", "buff-alert-loop-")))


class AlertBoss(G.HybridBoss):
    """llm_buff_gap.HybridBoss と同じ。プロンプトの抽象度だけ、やり方に合わせて替える（none は facts のまま）"""

    def __call__(self, bt: B.Battle):
        if self.variant not in ALERT:
            return super().__call__(bt)
        st = P.capture(bt)
        t0 = st["turn"]
        _, _, step = G.peek_rule(bt)
        st = reorder(st, "shuffle", self.seed * 1000 + self.stats["calls"])
        p = P.build_prompt(st, "nl", ALERT[self.variant], "full", "generic")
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
        tgt = bt.taunter().name if (bt.taunter() and action in ("通常攻撃", "眠りの息")) else target
        self.boss_log.append(f"T{bt.turn}{action}" + (f"→{tgt}" if tgt and action in P.TARGETED else ""))
        if self.a.verbose:
            print(f"  [{self.variant}] T{bt.turn} ボス→{action}" + (f"（{target}）" if target else "") + "  LLM")
        return action, target


G.HybridBoss = AlertBoss


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("open", "loop", "compare"):
        raise SystemExit(__doc__)
    mode = sys.argv[1]
    if mode in ("open", "loop") and not any(a.startswith("--variants") for a in sys.argv):
        sys.argv += ["--variants", DEFAULT]
    if mode == "open":
        return FA.main()
    if mode == "loop":
        sys.argv[1] = "hybrid"
    return G.main()


if __name__ == "__main__":
    main()
