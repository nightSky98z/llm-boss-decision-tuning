"""本番実験と同じ3000局面を、抽象度 facts（計算済み＋判断の材料）で記録する

■ 目的
  判断の材料を足したときの判断を、本番実験と同じ局面で比べられるように記録する。

■ やり方
  prompt_facts.py を読み込んで抽象度 facts を足し、llm_experiment.py をそのまま呼ぶ。
  既定は --abst facts --n 3000 --order shuffle --states v2（本番実験と同じ局面・同じ並び順）。

■ 回し方（llama.cpp のサーバを先に起動しておく）
  python llm_experiment_facts.py --label 4B-Q4 --fmt nl,lines
  python llm_experiment_facts.py --dry-run --fmt lines         # サーバなしでプロンプトだけ表示

■ 保存先
  results/<label>/exp-<日付-時刻>/exp_v2_<形式>-facts-full-generic-shuf.csv ほか（llm_experiment.py と同じ）
"""
import sys

import prompt_facts  # noqa: F401  抽象度 "facts" を足す
import llm_experiment as E

if "facts" not in E.ABSTS:
    E.ABSTS.append("facts")
if not any(a == "--abst" or a.startswith("--abst=") for a in sys.argv[1:]):
    sys.argv += ["--abst", "facts"]   # 指定しなければ facts だけを回す

if __name__ == "__main__":
    E.main()
