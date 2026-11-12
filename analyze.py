# -*- coding: utf-8 -*-
"""
搶票結果分析 / 畫圖（讀 log.csv，輸出對照長條圖）
--------------------------------------------------
讀假售票網站產生的 log.csv，算出：
  1. 真人 vs 機器人 各搶到幾張
  2. 各種防禦擋下多少請求
並畫成長條圖存成 PNG，給報告用。

執行：
    pip install matplotlib
    python analyze.py              # 讀 log.csv，輸出 result.png
    python analyze.py 某輪.csv 全關  # 指定檔名和這一輪的標籤
"""

import csv
import sys
import re
import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")  # 不開視窗，直接存檔
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 挑一個「系統真的有」的中文字型，避免中文變方塊
_available = {f.name for f in font_manager.fontManager.ttflist}
for font in ["Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC",
             "Noto Sans TC", "Heiti TC", "Arial Unicode MS", "SimHei"]:
    if font in _available:
        matplotlib.rcParams["font.sans-serif"] = [font]
        break
else:
    print("（提醒：找不到中文字型，圖上的中文可能顯示為方塊。"
          "Windows 內建微軟正黑體、Mac 內建蘋方，通常本機跑就正常。）")
matplotlib.rcParams["axes.unicode_minus"] = False

# 防禦代碼 → 中文名稱
REASON_ZH = {
    "closed": "尚未開賣",
    "rate_limited": "流量限制",
    "queued": "排隊",
    "captcha_failed": "驗證碼",
    "limit_reached": "實名制",
    "sold_out": "售完",
    "error": "錯誤",
}

LOG = sys.argv[1] if len(sys.argv) > 1 else "log.csv"
LABEL = sys.argv[2] if len(sys.argv) > 2 else ""


def qty_of(detail):
    """從紀錄的 detail 欄（例如「訂單 #3，A 區 x2」）抓張數，抓不到當 1。"""
    m = re.search(r"x(\d+)", detail or "")
    return int(m.group(1)) if m else 1


def main():
    if not os.path.exists(LOG):
        print(f"找不到 {LOG}。請先跑一輪 Demo（開賣 + 機器人/真人搶票）產生 log.csv。")
        return

    got = {"真人": 0, "機器人": 0}   # 搶到的張數
    blocked = Counter()              # 被擋原因次數
    with open(LOG, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["result"] == "success":
                got[row["type"]] += qty_of(row["detail"])
            else:
                blocked[REASON_ZH.get(row["result"], row["result"])] += 1

    # ---- 文字摘要 ----
    title_run = f"（{LABEL}）" if LABEL else ""
    print(f"=== 搶票結果{title_run} ===")
    print(f"  真人搶到：{got['真人']} 張")
    print(f"  機器人搶到：{got['機器人']} 張")
    print("  被擋下：", dict(blocked) or "無")

    # ---- 畫圖：左邊搶到張數，右邊被擋原因 ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax1.bar(["真人", "機器人"], [got["真人"], got["機器人"]],
            color=["#1a9c4a", "#e4007f"])
    ax1.set_title(f"真人 vs 機器人 搶到張數{title_run}")
    ax1.set_ylabel("張數")
    for i, v in enumerate([got["真人"], got["機器人"]]):
        ax1.text(i, v, str(v), ha="center", va="bottom")

    if blocked:
        names = list(blocked.keys())
        vals = [blocked[n] for n in names]
        ax2.bar(names, vals, color="#888")
        ax2.set_title("被擋下的請求（依原因）")
        ax2.set_ylabel("次數")
        for i, v in enumerate(vals):
            ax2.text(i, v, str(v), ha="center", va="bottom")
    else:
        ax2.text(0.5, 0.5, "這一輪沒有請求被擋", ha="center", va="center")
        ax2.axis("off")

    fig.tight_layout()
    out = f"result_{LABEL}.png" if LABEL else "result.png"
    fig.savefig(out, dpi=130)
    print(f"已輸出圖檔：{out}")


if __name__ == "__main__":
    main()
