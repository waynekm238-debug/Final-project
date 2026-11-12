# -*- coding: utf-8 -*-
"""
Requests 版搶票機器人（黃牛爬蟲開發者的主程式）
--------------------------------------------------
對「本機假售票網站」(app.py) 執行：
  1. 監控爬蟲：不斷輪詢 /api/status，偵測到開賣就動作
  2. 高並發送單：同時放出多個機器人帳號，瞬間打 /api/purchase 搶票

重要：預設只打 127.0.0.1 的模擬網站，不可對任何真實售票平台使用。

執行方式（先確定 app.py 已經在跑）：
    pip install requests
    python bot_requests.py                 # 預設 50 個機器人、各重試 3 次
    python bot_requests.py --bots 100       # 放 100 個機器人
    python bot_requests.py --url http://127.0.0.1:5000

搭配 Demo：先到 /admin 切好防禦開關、按「立即開賣」，再跑這支。
"""

import time
import threading
import argparse
from collections import Counter

import requests


# ---- 統計（多執行緒共用，要上鎖）----
results = Counter()
lock = threading.Lock()


def record(key):
    with lock:
        results[key] += 1


def classify_reason(status_code, reason):
    """把伺服器回的失敗原因歸類，方便統計。"""
    if "排隊" in reason:
        return "被排隊擋下"
    if status_code == 429 or "流量" in reason:
        return "被流量限制擋下"
    if "驗證碼" in reason:
        return "卡在驗證碼"
    if "上限" in reason:
        return "被實名制擋下"
    if "售完" in reason or status_code == 410:
        return "來不及，已售完"
    if "尚未開賣" in reason:
        return "尚未開賣"
    return f"其他（{reason}）"


# ==========================================================
# 1. 監控爬蟲：輪詢直到開賣
# ==========================================================
def monitor(base, interval=0.3, timeout=180):
    print("🔍 監控開賣中…（輪詢 /api/status）")
    start = time.time()
    while time.time() - start < timeout:
        try:
            r = requests.get(f"{base}/api/status", timeout=3).json()
            remaining = r.get("remaining")
            if r.get("sale_open"):
                print(f"🚀 偵測到開賣！剩餘 {remaining} 張，防禦設定：{r.get('defenses')}")
                return r
        except requests.RequestException:
            pass
        time.sleep(interval)
    print("⌛ 等不到開賣（逾時）。請先到 /admin 按『立即開賣』。")
    return None


# ==========================================================
# 2. 搶購：單一機器人帳號的嘗試（含重試）
# ==========================================================
def grab(base, account, retries, barrier):
    # 所有機器人等在同一條起跑線上，一起衝（模擬開賣瞬間的洗版）
    try:
        barrier.wait(timeout=30)
    except threading.BrokenBarrierError:
        pass

    for _ in range(retries + 1):
        payload = {"account": account, "client": "bot"}
        # 註：若伺服器開了驗證碼，機器人拿不到答案（本專案不寫破解），
        #     這裡刻意不帶 captcha，直接送出 → 會被擋，正是 Demo 的對照點。
        try:
            r = requests.post(f"{base}/api/purchase", json=payload, timeout=3)
            d = r.json()
        except requests.RequestException:
            record("連線錯誤")
            return

        if d.get("ok"):
            record("搶到票")
            return

        reason = d.get("reason", "")
        # 限流 / 排隊是暫時性的 → 稍等重試；其餘（驗證碼、實名、售完）直接放棄
        if r.status_code == 429 or "排隊" in reason:
            time.sleep(0.25)
            continue
        record(classify_reason(r.status_code, reason))
        return

    record("重試用盡仍被擋")


# ==========================================================
# 主流程
# ==========================================================
def run(base, n_bots, retries):
    status = monitor(base)
    if not status:
        return

    print(f"🤖 放出 {n_bots} 個機器人帳號，並發搶票…")
    barrier = threading.Barrier(n_bots)
    threads = []
    t0 = time.time()
    for i in range(1, n_bots + 1):
        t = threading.Thread(target=grab, args=(base, f"bot_{i:03d}", retries, barrier))
        threads.append(t)
        t.start()
    for t in threads:
        t.join()
    dt = time.time() - t0

    # ---- 結果摘要 ----
    print("\n" + "=" * 40)
    print(f"機器人出動：{n_bots} 個帳號，耗時 {dt:.2f} 秒")
    print("-" * 40)
    for k, v in results.most_common():
        print(f"  {k:<16}{v}")
    print("=" * 40)
    print("（伺服器端完整統計可看 http://127.0.0.1:5000/admin 或 /api/stats）")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Requests 版搶票機器人（只打本機模擬網站）")
    p.add_argument("--url", default="http://127.0.0.1:5000", help="假售票網站網址")
    p.add_argument("--bots", type=int, default=50, help="機器人帳號數量（並發數）")
    p.add_argument("--retries", type=int, default=3, help="被暫時擋下時的重試次數")
    args = p.parse_args()
    run(args.url, args.bots, args.retries)
