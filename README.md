# 假售票網站（模擬搶票系統 Demo）

課程期末報告用的**封閉本機模擬**。用來做「機器人 vs 真人」搶票對照，
展示防禦機制開關後，機器人怎麼被一道一道擋下來。

購票頁參考台灣售票網站的**真實流程**（活動頁 → 選區域/張數 → 驗證碼 → 等待頁 → 完成），
但使用**虛構品牌「售票模擬網 TicketSim」與虛構活動**，不冒充 ibon、KKTIX 或任何真實平台。

> ⚠️ 只跑在自己電腦的 localhost，**不可**對任何真實售票平台使用。

---

## 一、怎麼跑起來

```bash
pip install -r requirements.txt     # 或 pip install flask
python app.py
```

啟動後打開瀏覽器：

| 網址 | 用途 |
| --- | --- |
| http://127.0.0.1:5000/ | 真人購票頁（點按購票） |
| http://127.0.0.1:5000/admin | 控制台（開賣、切換防禦、看統計） |

---

## 二、Demo 操作流程

1. 開兩個分頁：一個 `/admin`、一個 `/`（購票頁）。
2. 在 `/admin` 設定**總票數**（預設 500，想快點看效果可改 100）。
3. 一開始**防禦全關**，按 **▶ 立即開賣**。
4. 讓機器人（下一支程式）去打 API，觀察 `/admin` 的「機器人搶到」數字暴衝、
   「真人搶到」幾乎是 0 → 這就是「秒殺」。
5. 按 **↺ 重置重跑**，這次打開 **流量限制**，再跑一次 → 機器人被 429 擋掉一部分。
6. 再重跑，加開 **排隊系統** → 機器人失去搶快優勢。
7. 最後加開 **驗證碼 + 實名制** → 純 API 機器人卡在驗證碼，真人佔比明顯回升。

每一輪的數據都會寫進 `log.csv`，之後交給分析程式畫對照長條圖。

---

## 三、四個防禦機制（都可在控制台開關）

| 機制 | 擋什麼 | 機器人會怎樣 |
| --- | --- | --- |
| 流量限制 | 同 IP 每秒請求太多 | 超過上限回 **429**，洗版被擋 |
| 排隊系統 | 開賣瞬間的搶快 | 沒輪到叫號就被擋，和真人一起排 |
| 驗證碼 | 純打 API 的腳本 | 答案只在後端，看不到圖就答不出來 → 卡關 |
| 實名制一人一票 | 大量掃票囤積 | 同帳號買到上限就不能再買 |

> 驗證碼的設計：`/api/captcha` 只回傳 token 和一張 SVG 圖，**答案留在伺服器**。
> 純用 Requests 的機器人拿不到答案，這就是「機器人卡在驗證碼」的展示點。
> 本專案**不寫**任何破解/辨識驗證碼的程式。

---

## 四、API 一覽（給機器人／分析程式打）

| 方法 | 路徑 | 說明 |
| --- | --- | --- |
| GET | `/api/status` | 查開賣狀態、剩餘票數（**監控爬蟲**打這個） |
| GET | `/api/captcha` | 取一張驗證碼圖（答案不回傳） |
| POST | `/api/purchase` | 購票，body: `{"account":"bot_01"}`（開驗證碼時要加 `captcha_token`、`captcha_answer`） |
| GET | `/api/stats` | 統計摘要（真人/機器人各搶到幾張、被擋原因） |
| POST | `/admin/start` | 立即開賣 |
| POST | `/admin/reset` | 重置重跑 |
| GET / POST | `/api/config` | 查詢 / 修改設定與防禦開關 |

**帳號命名規則**：`bot` 開頭算機器人，其餘算真人（統計用這個分類）。

購票請求範例：

```bash
curl -X POST http://127.0.0.1:5000/api/purchase \
     -H "Content-Type: application/json" \
     -d '{"account":"bot_01"}'
```

---

## 五、產出的檔案

- `log.csv`：每一筆請求的紀錄（時間、帳號、類型、結果、原因），分析程式讀這個。

---

## 六、搶票機器人（你的角色：黃牛爬蟲開發者）

### bot_requests.py（Requests 版，已完成）

監控爬蟲輪詢 `/api/status`，一偵測到開賣就放出多個機器人帳號並發打 `/api/purchase`。

```bash
pip install requests
python bot_requests.py                 # 預設 50 個機器人、各重試 3 次
python bot_requests.py --bots 100       # 放 100 個機器人
```

跑之前先到 `/admin` 切好防禦開關、按「立即開賣」。實測對照：

| 防禦設定 | 機器人結果（60 個帳號） |
| --- | --- |
| 全關 | 60 個全部搶到，約 0.1 秒秒殺 |
| 驗證碼 + 實名制 | 60 個全部卡在驗證碼，0 張 |

### bot_playwright.js（Playwright 版，JavaScript，已完成）

瀏覽器模擬的對照組：用 **Node + Playwright** 驅動真實瀏覽器走真人流程
（開頁 → 等開賣 → 填帳號 → 點購票 → 讀結果）。

```bash
npm install playwright
npx playwright install chromium
node bot_playwright.js              # 預設 5 個瀏覽器機器人
node bot_playwright.js --bots 10
node bot_playwright.js --headful    # 想看到瀏覽器視窗
```

報告對照重點（API vs 瀏覽器）：Requests 版可以輕鬆開 60 個、0.1 秒秒殺；
Playwright 版每開一個都要跑一顆瀏覽器，慢很多、也很難開到幾十個——
這就是「速度 vs 隱蔽性」的實際差別。

### analyze.py（分析 / 畫圖，Python，已完成）

讀 `log.csv`，算真人 vs 機器人各搶到幾張、各防禦擋下多少，畫成長條圖存成 PNG。

```bash
pip install matplotlib
python analyze.py                  # 讀 log.csv，輸出 result.png
python analyze.py log.csv 全關      # 指定檔名和這一輪的標籤，輸出 result_全關.png
```

多情境對照做法：每跑完一輪就先把 `log.csv` 另存（例如 `全關.csv`），
最後對每個檔各跑一次 `analyze.py`，就能得到各情境的對照圖放進報告。

> 圖上中文若變方塊：代表系統沒中文字型。Windows（微軟正黑體）、Mac（蘋方）本機跑通常正常。

---

## 七、檔案結構與語言分布

前端已經從 Python 拆成獨立檔案，所以語言大約對半（Python ≈ 50%）。

```
ticket-sim/
├── app.py            後端 API 與邏輯          （Python）
├── bot_requests.py   Requests 版搶票機器人     （Python）
├── bot_playwright.js Playwright 版搶票機器人   （JavaScript）
├── index.html        購票頁結構               （HTML）
├── admin.html        控制台結構               （HTML）
├── static/
│   ├── style.css     購票頁樣式               （CSS）
│   ├── admin.css     控制台樣式               （CSS）
│   ├── main.js       購票頁邏輯               （JavaScript）
│   └── admin.js      控制台邏輯               （JavaScript）
├── requirements.txt  Python 套件
├── package.json      JS 套件
└── README.md
```

實測行數：**Python 約 50%**，其餘為 JavaScript / HTML / CSS。
兩種語言、兩種搶票路線，剛好對應報告的技術比較。
