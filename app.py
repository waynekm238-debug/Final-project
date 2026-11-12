# -*- coding: utf-8 -*-
"""
假售票網站 — 後端（模擬搶票系統 Demo 用）
--------------------------------------------------
只跑在本機 localhost 的模擬售票網站，用來做「機器人 vs 真人」搶票對照。
前端（畫面）在 index.html / admin.html / static/，本檔只負責後端邏輯與 API。
購票流程參考台灣售票網站，但使用虛構品牌，不冒充任何真實平台（ibon、KKTIX 等）。

重要：僅供課程報告的封閉模擬，不可對任何真實售票平台使用。

執行：
    pip install flask
    python app.py
瀏覽器：
    http://127.0.0.1:5000/         （真人購票頁）
    http://127.0.0.1:5000/admin    （控制台：開賣、切換防禦、看統計）
"""

import time
import threading
import random
import csv
import os
from uuid import uuid4
from datetime import datetime

from flask import Flask, request, jsonify, Response

BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder="static", static_url_path="/static")

# ======================================================================
# 虛構活動資訊（純展示用，非真實演出）
# ======================================================================
EVENT = {
    "title": "2026 星夜演唱會（模擬場）",
    "artist": "Demo 樂團",
    "date": "2026/12/20 (六) 19:30",
    "venue": "模擬小巨蛋",
    "zones": [
        {"name": "VIP 搖滾區", "price": 5800},
        {"name": "A 區", "price": 3800},
        {"name": "B 區", "price": 2800},
        {"name": "C 區", "price": 1800},
    ],
}

# ======================================================================
# 設定（可在 /admin 控制台即時調整）
# ======================================================================
CONFIG = {
    "total_tickets": 500,
    "max_per_account": 4,
    "rate_limit_per_sec": 5,
    "queue_release_per_sec": 20,
    "defenses": {
        "rate_limit": False,
        "queue": False,
        "captcha": False,
        "real_name": False,
    },
}

# ======================================================================
# 執行期狀態
# ======================================================================
state = {
    "sale_open": False,
    "queue_start_time": None,
    "sold": 0,
    "orders": [],
    "account_bought": {},
    "ip_hits": {},
    "captcha_store": {},
    "queue_numbers": {},
    "queue_counter": 0,
    "blocked": {},
    "logs": [],
}
lock = threading.Lock()
LOG_FILE = os.path.join(BASE, "log.csv")


# ======================================================================
# 小工具
# ======================================================================
def now_ts():
    return time.time()


def classify(account):
    return "機器人" if str(account).lower().startswith("bot") else "真人"


def log_event(account, ip, result, detail=""):
    row = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
        "account": account,
        "type": classify(account),
        "ip": ip,
        "result": result,
        "detail": detail,
    }
    state["logs"].append(row)
    if result != "success":
        state["blocked"][result] = state["blocked"].get(result, 0) + 1
    new_file = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["time", "account", "type", "ip", "result", "detail"])
        if new_file:
            w.writeheader()
        w.writerow(row)


def check_rate_limit(ip):
    limit = CONFIG["rate_limit_per_sec"]
    t = now_ts()
    hits = [h for h in state["ip_hits"].get(ip, []) if t - h < 1.0]
    hits.append(t)
    state["ip_hits"][ip] = hits
    return len(hits) > limit


def queue_now_serving():
    if state["queue_start_time"] is None:
        return 0
    elapsed = now_ts() - state["queue_start_time"]
    return int(elapsed * CONFIG["queue_release_per_sec"])


def check_queue(account):
    if account not in state["queue_numbers"]:
        state["queue_counter"] += 1
        state["queue_numbers"][account] = state["queue_counter"]
    my_no = state["queue_numbers"][account]
    serving = queue_now_serving()
    return (my_no > serving, my_no, serving)


def gen_captcha():
    """伺服器只回傳 token 和 SVG 圖，答案留後端。純 API 機器人拿不到答案 → 卡關。"""
    code = "".join(random.choices("ABCDEFGHJKLMNPQRSTUVWXY2345679", k=4))
    token = uuid4().hex
    state["captcha_store"][token] = {"answer": code, "expire": now_ts() + 120}
    chars = ""
    for i, ch in enumerate(code):
        x = 18 + i * 28
        y = 35 + random.randint(-4, 4)
        rot = random.randint(-25, 25)
        chars += (f'<text x="{x}" y="{y}" font-size="30" font-family="monospace" '
                  f'fill="#2b2b2b" transform="rotate({rot} {x} {y})">{ch}</text>')
    noise = ""
    for _ in range(4):
        x1, y1 = random.randint(0, 130), random.randint(0, 50)
        x2, y2 = random.randint(0, 130), random.randint(0, 50)
        noise += f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#bbb" stroke-width="1"/>'
    svg = (f'<svg width="130" height="50" xmlns="http://www.w3.org/2000/svg">'
           f'<rect width="130" height="50" fill="#f0f0f0"/>{noise}{chars}</svg>')
    return token, svg


def verify_captcha(token, answer):
    rec = state["captcha_store"].get(token)
    if not rec:
        return False
    if now_ts() > rec["expire"]:
        state["captcha_store"].pop(token, None)
        return False
    ok = str(answer).strip().upper() == rec["answer"]
    if ok:
        state["captcha_store"].pop(token, None)
    return ok


# ======================================================================
# API
# ======================================================================
@app.get("/api/event")
def api_event():
    return jsonify(EVENT)


@app.get("/api/status")
def api_status():
    return jsonify({
        "sale_open": state["sale_open"],
        "remaining": CONFIG["total_tickets"] - state["sold"],
        "total": CONFIG["total_tickets"],
        "defenses": CONFIG["defenses"],
        "server_time": datetime.now().strftime("%H:%M:%S"),
    })


@app.get("/api/captcha")
def api_captcha():
    token, svg = gen_captcha()
    return jsonify({"token": token, "svg": svg})


@app.post("/api/purchase")
def api_purchase():
    """購票：機器人和真人都打這個端點，依序通過各道防禦。
    payload: {account, qty?, zone?, captcha_token?, captcha_answer?}"""
    data = request.get_json(silent=True) or {}
    account = str(data.get("account", "")).strip() or "anonymous"
    ip = request.remote_addr or "0.0.0.0"
    try:
        qty = max(1, min(4, int(data.get("qty", 1))))
    except (ValueError, TypeError):
        qty = 1
    zone = str(data.get("zone", "") or "未指定")

    if not state["sale_open"]:
        log_event(account, ip, "closed")
        return jsonify({"ok": False, "reason": "尚未開賣"}), 403

    if CONFIG["defenses"]["rate_limit"] and check_rate_limit(ip):
        log_event(account, ip, "rate_limited")
        return jsonify({"ok": False, "reason": "請求太頻繁，已被流量限制擋下"}), 429

    if CONFIG["defenses"]["queue"]:
        blocked, my_no, serving = check_queue(account)
        if blocked:
            log_event(account, ip, "queued", f"號碼 {my_no}，叫號到 {serving}")
            return jsonify({"ok": False, "reason": f"排隊中：你是第 {my_no} 號，目前叫號到 {serving} 號"}), 403

    if CONFIG["defenses"]["captcha"]:
        if not verify_captcha(data.get("captcha_token"), data.get("captcha_answer")):
            log_event(account, ip, "captcha_failed")
            return jsonify({"ok": False, "reason": "驗證碼錯誤或未填"}), 403

    if CONFIG["defenses"]["real_name"]:
        bought = state["account_bought"].get(account, 0)
        if bought + qty > CONFIG["max_per_account"]:
            log_event(account, ip, "limit_reached", f"已買 {bought} 張")
            return jsonify({"ok": False, "reason": f"此帳號超過購買上限（{CONFIG['max_per_account']} 張）"}), 403

    with lock:
        if state["sold"] + qty > CONFIG["total_tickets"]:
            log_event(account, ip, "sold_out")
            return jsonify({"ok": False, "reason": "剩餘票數不足／已售完"}), 410
        first_no = state["sold"] + 1
        state["sold"] += qty
        state["account_bought"][account] = state["account_bought"].get(account, 0) + qty
        state["orders"].append({"order_no": first_no, "account": account, "qty": qty, "zone": zone, "time": now_ts()})

    log_event(account, ip, "success", f"訂單 #{first_no}，{zone} x{qty}")
    return jsonify({"ok": True, "order_no": first_no, "qty": qty, "zone": zone,
                    "remaining": CONFIG["total_tickets"] - state["sold"]})


# ======================================================================
# Admin API
# ======================================================================
@app.get("/api/config")
def api_config():
    return jsonify(CONFIG)


@app.post("/api/config")
def api_set_config():
    data = request.get_json(silent=True) or {}
    for k in ("total_tickets", "max_per_account", "rate_limit_per_sec", "queue_release_per_sec"):
        if k in data:
            try:
                CONFIG[k] = int(data[k])
            except (ValueError, TypeError):
                pass
    if "defenses" in data and isinstance(data["defenses"], dict):
        for k, v in data["defenses"].items():
            if k in CONFIG["defenses"]:
                CONFIG["defenses"][k] = bool(v)
    return jsonify({"ok": True, "config": CONFIG})


@app.post("/admin/start")
def admin_start():
    state["sale_open"] = True
    state["queue_start_time"] = now_ts()
    return jsonify({"ok": True, "sale_open": True})


@app.post("/admin/reset")
def admin_reset():
    state.update({
        "sale_open": False,
        "queue_start_time": None,
        "sold": 0,
        "orders": [],
        "account_bought": {},
        "ip_hits": {},
        "captcha_store": {},
        "queue_numbers": {},
        "queue_counter": 0,
        "blocked": {},
        "logs": [],
    })
    if os.path.exists(LOG_FILE):
        os.remove(LOG_FILE)
    return jsonify({"ok": True})


@app.get("/api/stats")
def api_stats():
    by_type = {"真人": 0, "機器人": 0}
    for o in state["orders"]:
        by_type[classify(o["account"])] += o.get("qty", 1)
    top = sorted(state["account_bought"].items(), key=lambda x: -x[1])[:10]
    return jsonify({
        "sale_open": state["sale_open"],
        "total": CONFIG["total_tickets"],
        "sold": state["sold"],
        "remaining": CONFIG["total_tickets"] - state["sold"],
        "success_by_type": by_type,
        "blocked": state["blocked"],
        "top_accounts": top,
        "defenses": CONFIG["defenses"],
    })


# ======================================================================
# 頁面（讀外部 HTML 檔，前端程式碼不寫在這支 Python 裡）
# ======================================================================
def serve(name):
    with open(os.path.join(BASE, name), encoding="utf-8") as f:
        return Response(f.read(), mimetype="text/html")


@app.get("/")
def index():
    return serve("index.html")


@app.get("/admin")
def admin():
    return serve("admin.html")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, threaded=True)
