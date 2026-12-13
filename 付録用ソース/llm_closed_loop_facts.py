"""閉ループ実験を、抽象度 facts（計算済み＋判断の材料）で回す

■ 目的
  判断の材料を足したLLMボスの勝率を測る。

■ やり方
  prompt_facts.py を読み込んで抽象度 facts を足し、llm_closed_loop.py をそのまま呼ぶ。
  既定は llm_closed_loop.py と同じ（--parties balanced,buff,debuff --n 100 --order shuffle）。

■ 回し方（llama.cpp のサーバを先に起動しておく）
  python llm_closed_loop_facts.py --label 4B-Q4 --conds nl-facts,lines-facts
  python llm_closed_loop_facts.py --label 9B-Q4 --conds lines-facts --parties balanced --n 3 --verbose

■ 保存先
  results/<label>/loop-<日付-時刻>/loop_<パーティ>_<形式>-facts-shuf.csv ほか（llm_closed_loop.py と同じ）
"""
import prompt_facts  # noqa: F401  抽象度 "facts" を足す
import llm_closed_loop as L

if "facts" not in L.ABSTS:
    L.ABSTS.append("facts")

if __name__ == "__main__":
    L.main()
