"""実験結果の保存先をそろえる部品

■ 目的
  あとで「どの設定で取った結果か」を確かめられるように、1回の実行ごとに結果のフォルダと設定の記録を作る。

■ やり方
  1回の実行ごとにフォルダを1つ作り、meta.json に、実行したコマンドの引数・日時・
  llama.cpp サーバが返したモデル情報・シミュレータの主なパラメータ・結果のまとめを書く。
  同じ秒に2回走らせても上書きしないよう、フォルダがあれば末尾に -2, -3 … を付ける。

■ 回し方
  ほかのファイルから import して使う（RunFiles）

■ 保存先
  results/<モデル名>/<頭の文字><日付-時刻>/
    例）results/2B-Q4/20261118-203810/smoke_lines-raw-full-generic.csv・meta.json
        results/9B-Q4/exp-20261119-010203/（本番実験のフォルダは exp- で始まる）
"""
from __future__ import annotations

import datetime
import json
import os
import platform
import re
import sys
import urllib.request

RESULTS_ROOT = "results"


def _safe(name: str) -> str:
    """Windows のファイル名に使えない文字を _ に置き換える"""
    return re.sub(r'[\\/:*?"<>|\s]+', "_", name).strip("._") or "model"


class RunFiles:
    def __init__(self, label: str, root: str = RESULTS_ROOT, prefix: str = ""):
        base = os.path.join(root, _safe(label), prefix + datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
        self.folder, n = base, 1
        while os.path.exists(self.folder):
            n += 1
            self.folder = f"{base}-{n}"
        os.makedirs(self.folder)
        self.started = datetime.datetime.now().isoformat(timespec="seconds")

    def path(self, name: str) -> str:
        """フォルダ内のファイルのパス（name は "smoke_lines-raw-full-generic.csv" など）"""
        return os.path.join(self.folder, name)

    def write_meta(self, args, url: str | None = None, extra: dict | None = None, summary: dict | None = None):
        import battle_sim as B
        meta = {
            "started": self.started,
            "finished": datetime.datetime.now().isoformat(timespec="seconds"),
            "command": " ".join([os.path.basename(sys.argv[0])] + sys.argv[1:]),
            "args": vars(args),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "sim": {"boss": B.BOSS_DEF, "turn_limit": B.TURN_LIMIT,
                    "items": {k: v[0] for k, v in B.ITEMS.items()}},
            "server": server_info(url) if url else None,
        }
        if extra:
            meta.update(extra)
        if summary:
            meta["summary"] = summary
        with open(self.path("meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)


def server_info(url: str, timeout: float = 5) -> dict:
    """llama.cpp サーバが返すモデル情報（読めなければ空）。/v1/models と /props を試す"""
    info = {}
    for ep in ("/v1/models", "/props"):
        try:
            with urllib.request.urlopen(url + ep, timeout=timeout) as r:
                data = json.loads(r.read().decode("utf-8"))
        except Exception:
            continue
        if ep == "/v1/models":
            info["models"] = [m.get("id") for m in data.get("data", [])]
        else:
            info["model_path"] = data.get("model_path")
            info["build_info"] = data.get("build_info")
            gs = data.get("default_generation_settings") or {}
            info["n_ctx"] = gs.get("n_ctx") or data.get("n_ctx")
    return info
