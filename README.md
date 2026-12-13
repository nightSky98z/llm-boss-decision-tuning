# LLMを利用した意思決定機構のゲーム向けチューニング

修士論文「LLMを利用した意思決定機構のゲーム向けチューニング」のプログラム・実験の結果・分析シートです。提出したフォルダと同じ構成です。

```
git clone https://github.com/nightSky98z/llm-boss-decision-tuning.git
```

オクトパストラベラー風のターン制ボス戦を再現したシミュレータを作り、家庭用GPUで動く小さいLLM（Qwen3.5 の 2B・4B・9B）をボスの思考ルーチンとして使いました。プロンプトに何をどう書けば判断が良くなり、実際に強くなるかを調べています。

## 研究課題と主な結果

| RQ | 問い | 主な結果 |
|---|---|---|
| RQ1 | 状態の表現（形式・抽象度）で判断は変わるか | 一致率の差は3ポイント以内．2Bは一覧の位置で答えを決める |
| RQ2 | 判断の材料（状態から言える結論）はどれだけ効くか | 判断テストの正答率が +4.2～+9.4 ポイント上がる |
| RQ3 | 直近の行動履歴を見せると適応できるか | 勝率は上がらない |
| RQ4 | パーティの情報も見せると強くなるか | 4Bの勝率が 11.5～20.75 ポイント下がる |
| RQ5 | 行動履歴から対策メモを書かせると強くなるか | 勝率が下がる |

プロンプトに情報・メモ・履歴を足すと、LLMボスはそこに書かれた行動に誘導され、自己回復・自己浄化を後回しにします（自己管理の押しのけ）。主な結果は、会心・命中・状態異常の成功率などを入れた「実際のゲームに近いルール（real版）」でも確かめました。

## フォルダの構成

```
（ルートフォルダ）
├── README.md
├── 戦闘ルール・プロンプトの仕様書，研究の紹介などのファイル
├── 付録用ソース/       プログラム（Python）
│   └── real/           real版のプログラム
├── result/             元のルールの実験の結果
├── real/
│   ├── result/         real版の実験の結果（R0～R6）
│   └── 戦闘ルール仕様書  real版の戦闘ルール
└── 分析/               分析シート（Excel）
```

- **付録用ソース/**：論文の付録6（付表5）に一覧を載せた43本です。どのファイルも、先頭の説明を「目的・やり方・回し方・保存先」の順にそろえています。
- **result/・real/result/**：実験ごとのフォルダに、局面や戦闘ごとの記録（CSV・JSONL）と実行の記録（meta.json）が入っています。
- **分析/**：論文の表の値を元データから計算した分析シートです。

## 実行環境

| 項目 | 内容 |
|---|---|
| OS | Windows 11（ビルド 26300） |
| GPU | NVIDIA GeForce RTX 3080 Ti（VRAM 12GB） |
| プログラミング言語 | Python 3.14.6 |
| ライブラリ | Pythonの標準ライブラリのみ（外部のライブラリは不要） |
| 推論サーバ | llama.cpp の llama-server（ビルド b12375，コミット 9d25e0014） |
| モデル | Qwen3.5 の 2B・4B・9B（unsloth が配布する GGUF，Q4_K_M） |
| 推論の設定 | コンテキスト長 8192，温度 0，思考モードなし，出力は JSON スキーマで制約 |

## 準備

1. llama.cpp を用意し、llama-server を `http://127.0.0.1:8080` で起動します。モデルを替えるときは、サーバを起動し直します。

   ```
   llama-server -hf unsloth/Qwen3.5-4B-GGUF:Q4_K_M -c 8192 --port 8080
   ```

   GPUに載せる層の数などのオプションは、環境に合わせて足してください。

2. プログラムは `付録用ソース` フォルダから実行します。

   ```
   cd 付録用ソース
   ```

   プログラムの説明にある「kenkyu フォルダから」は、このフォルダのことです。

## 回し方

サーバがなくても動くものから試せます。

```
python battle_sim.py                          # ボスAI × パーティの戦い方ごとの勝率（サーバ不要）
python llm_experiment.py --dry-run --fmt nl --abst disc   # プロンプトだけ表示（サーバ不要）
```

### 元のルールの実験

| RQ | 主なファイル | 例 |
|---|---|---|
| RQ1 | llm_experiment.py | `python llm_experiment.py --label 9B-Q4` |
| RQ2 | judge_test.py，llm_closed_loop_facts.py，llm_facts_ablation.py，llm_facts_scale.py | `python judge_test.py all --rollouts 100 results/` |
| RQ3 | llm_history_loop.py | |
| RQ4 | llm_info_range.py | |
| RQ5 | llm_memo_variants.py，llm_memo_guard.py，llm_memo_noisy.py，llm_memo_scale.py | `python llm_memo_variants.py --label 4B-Q4 --parties balanced,buff` |

ほかの引数は、各ファイルの先頭の「回し方」を見てください。`--label` はモデルの名前（2B-Q4・4B-Q4・9B-Q4）で、起動したサーバのモデルと合わせます。

### real版の実験（R0～R6）

```
python real/battle_sim_real.py                       # 元とreal版のルール型ボスの勝率（サーバ不要）
python real/llm_real.py check                        # 差し替えとプロンプトの確認
python real/judge_test_real.py verify --rollouts 60 --max-per-sub 300 --workers 8   # R0（CPUで1～2時間）
python real/llm_real.py open --label 4B-Q4 --conds nl-calc-full,nl-facts-full,nl-facts-self   # R1
python real/llm_real.py loop r2 --label 4B-Q4        # R2（r3・r4・r5 も同じ形）
python real/llm_real.py compare r1 2B=<フォルダ> 4B=<フォルダ> 9B=<フォルダ> --verified <R0 の verify フォルダ>
python real/llm_real.py compare r2 <フォルダ> ...
```

R6（RQ1をreal版の2Bで確かめ直したもの）は、R1と同じ `open` で9条件を指定して実行しました。

```
python real/llm_real.py open --label 2B-Q4 --conds lines-raw-full,lines-disc-full,lines-calc-full,json-raw-full,json-disc-full,json-calc-full,nl-raw-full,nl-disc-full,nl-calc-full
```

## 注意

- **結果の保存先**：プログラムは、結果を `付録用ソース/results/`（real版は `付録用ソース/real/results/`）に新しいフォルダとして書き出します。公開した `result/`・`real/result/` は上書きしません。
- **再現性**：温度0でも、推論サーバを起動し直すと出力がまれに変わります。同じ条件を再実行すると判断の約5%が変わるので、条件の比較は同じ実行の中で交互に行っています（論文5.9節）。
- **実行時間**：閉ループの実験は、1戦あたり 2B 約6秒・4B 約9秒・9B 約10秒（対策メモありは4Bで約14秒）かかります。4パーティ×100戦で数時間です。

## 論文

F.Y.: LLMを利用した意思決定機構のゲーム向けチューニング，修士論文，神奈川工科大学大学院（2027）．
